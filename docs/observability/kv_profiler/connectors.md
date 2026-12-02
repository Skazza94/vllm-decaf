# Connector adapters (L1)

At L1 the profiler records connector events: handoffs, handshakes, transfers,
notifications and failures, as seen by the KV connector in each process of the
prefill (P) and decode (D) instances. There is one adapter per connector: NIXL
and Mooncake. Both are enabled from the connector's `kv_connector_extra_config`.

## NIXL adapter (L1)

Use this adapter when your P/D deployment moves KV with the NIXL connector. It
records each READ together with the handoff, handshake and notifications around
it.

### Enable it

Enable it on both the prefill and the decode instance with the same run ID:

```json
{"kv_connector_extra_config": {"network_profiler": {
  "level": "l1", "run_id": "<UUID shared by P and D>", "output_dir": "/profiles",
  "clock_port_offset": 1000}}}
```

- The backend list comes from the connector's `backends`.
- The transport is not configured: each recorder derives it per backend (see
  [Transport derivation and evidence](transport.md)).

### What it requires and refuses

- Invalid options (an unknown key among them) are refused when the connector is
  built.
- The push connector is refused when the connector is built.
- The key is not part of the NIXL compatibility hash, so a profiled instance
  pairs with an unprofiled one.

### Which processes record

Each scheduler, worker and frontend process owns one recorder and writes its own
`events.jsonl`:

- One worker and one scheduler record per rank.
- The frontend profiler is owned by the `AsyncLLM` or `LLMEngine` that builds the
  input processor, and is closed with it.

### What it records

Events are recorded at control points that already run once per request or
transfer. The polling of unfinished transfers is untouched.

| Control point | What is recorded |
| --- | --- |
| Prefill handoff | The handoff and its block count. |
| Handshake | Begin, per-peer end, each waiting request, the listener's served reply, and NIXL's own signed clock offset in nanoseconds as a cross-check. |
| Each READ | `transfer_bind` with the descriptors vLLM selected; `post_return`; `complete_observed` with NIXL's bytes, merged descriptors and its own post/transfer microseconds; `transfer_retire`. One per handle, including the legs of mixed-memory reads. |
| Notifications | Every notification sent or observed. |
| All consumers | All-consumers done. |
| Scheduler | The scheduler's aggregated receive-finished and release permission. |
| Failures | Every failure: request-scoped from the connector's `failure_type` constants, transfer-scoped with the handle. |

#### Which durations are NIXL's

- Native durations (`aux0`/`aux1` of `complete_observed`) are NIXL's.
- The interval between the `post_return` and `complete_observed` timestamps is
  the first poll that saw DONE, not a NIXL timestamp.

### Post passes and the `post_groups` view

Each `transfer_bind` also carries the **post pass**: a per-process counter of the
worker's `start_load_kv` calls (one call per engine step, `load_pass`, which
records nothing). It is stored in the bind's first value word, which that kind
leaves otherwise unset (bytes belong to the completion).

- The sink decodes it as `post_pass` and leaves `bytes` unset on that row.
- The exporter shows it as `post_pass`, never as bytes.
- The capture's `capabilities.post_pass` advertises it.

The post pass is what makes the **`post_groups`** view possible. No existing
record marks a pass (ring adjacency merges adjacent passes and splits one by
records from inside it). So a capture without it has no groups
(`post_group unavailable` in `not_available`), and no heuristic is applied.

A `post_group` is the independent reads one worker posted in one pass, keyed by
the capture and the pass. It is a derived view over the reads, not a transport
call and not an additive duration (the reads overlap). It lists:

- The prepared attempts with their outcomes (a failed post or an unused
  mixed-memory leg has no accepted post).
- The sums of bytes and descriptors (whole only when every read completed).
- The posting span (first prepared to last accepted post).
- The completion span (**first accepted post to last observed completion**).
- The sums of the reads' own NIXL microseconds, labelled as sums.

| Status | When |
| --- | --- |
| `exact` | Only if the capture shows no loss, its last pass is not unfinished (a pass counter alone does not prove the last pass finished), and every prepared read has a known fate. |
| `observed_only` | Otherwise. Whole-pass totals and spans are withheld, and what was seen is reported under `*_observed` names. |

### Request identity

Request identity is bound where it exists:

- The frontend records the exact `X-Request-Id` header (or whether the body
  supplied the ID or it was generated), the API parent and item IDs, the engine
  ID with its random suffix, and the child engine ID of a `n > 1` request.
- The connectors record the P and D engine IDs and the handoff between them.

Joins are exact equality of recorded IDs, never a parse of an ID's text, and
repeated IDs stay separate occurrences.

### What it does not record

- Socket or queue-pair identity.
- The return of blocks to the pool (only the scheduler's permission to free
  them).
- Push-mode transfers.
- Requests of endpoints other than completions and chat (their router ID is
  unknown).

### Clocks

The P and D clocks are aligned through a clock server on the producer and a
calibration on the consumer.

- A producer's scheduler starts a clock server at its NIXL side-channel port plus
  `clock_port_offset`.
- A consumer's scheduler calibrates each new peer (first seen in a handoff) on one
  background thread, with a bounded peer table (`clock_max_peers`). An exchange
  that fails is retried twice, with backoff.
- At shutdown it takes every peer's end anchor at the same time under one
  budget (`clock_end_budget_s`, capped by `shutdown_timeout_s`), so a peer that
  no longer answers costs no other peer its anchor.
- Peers that cannot be reached or finish after the budget are listed with their
  status in `calibration.json`.

The exporter treats processes with the same boot ID, time namespace and clock
source as one clock; endpoints spanning hosts stay unaligned.

### Fine print

#### Hook errors and loss

Hooks never raise into the connector. A hook error disables the profiler and is
counted (`hook_errors`, `first_error` and any `shutdown_failures` in
`profiler.json`; no log handler is called from a hook or from shutdown). A full
ring is counted loss.

Hooks build at most a few small transient integers (a length, a sum) and retain
nothing; formatting, I/O and waiting stay out of them.

#### Engine shutdown

The scheduler and worker recorders live in the engine-core process and close
when it tears down.

- With the default `--shutdown-timeout 0` the API server signals the engine-core
  process and force-kills it at once, before its recorders close. Their manifests
  stay `open`, no `profiler.json` is written and the end flush is lost (the
  frontend recorders, in the API-server process, still complete).
- When the request and process timeouts are both zero, an explicitly set
  `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` gives the engine-core process that much
  cleanup grace. Set it above the profiler's close deadlines (two recorders,
  `shutdown_timeout_s` each, plus the clock budget).
- A positive `--shutdown-timeout` is a shared shutdown budget that in-flight
  requests can consume, so it does not by itself guarantee that the recorders
  close.

#### Shutdown with data parallelism

With data parallelism vLLM runs an API server process for each DP rank (its
`--api-server-count` default), each with its own frontend recorder. At
`--shutdown-timeout 0` the serving process force-kills them right after SIGTERM,
before they close:

- With `flush="end"` their recorders keep only their metadata row, which records
  the timeout in effect (`shutdown_timeout_s`, `close_at_shutdown`).
- With `flush="background"` the rows already written survive, and the capture is
  still incomplete.

Every frontend records its process name as `api_server`:

| Deployment | Process name |
| --- | --- |
| One API server | `MainProcess` |
| Several API servers | `ApiServer_<i>` |
| A DP rank's own server | `APIServer_DPRank_<r>` |

Give such deployments a positive `--shutdown-timeout`, above the recorders' close
deadlines. The e2e harness passes the profiler's shutdown grace for every profiled
server with data parallelism. It fails a run unless each server node has, all of
the side's KV role and each whole and closed:

- Exactly the frontends of its launch's API server slots.
- A scheduler per DP rank.
- A worker per (DP rank, TP rank) on its rank's engine.

The check is the observer package's
`--check-core <profiles directory> --run-id <UUID>` (stream, terminal row and
manifest); it exits 2 when one is not.

## Mooncake adapter (L1)

Use this adapter when your P/D deployment moves KV with the Mooncake connector.
Mooncake's producer writes KV into the consumer, so the adapter records write
batches on the prefill side and receive completions on the decode side.

### Enable it

The same `network_profiler` namespace in the Mooncake connector's
`kv_connector_extra_config` enables it, on the prefill (producer) and decode
(consumer) instances with one run ID:

```json
{"kv_connector_extra_config": {"network_profiler": {
  "level": "l1", "run_id": "<UUID shared by P and D>", "output_dir": "/profiles"}}}
```

Clocks need no option (see "Clocks" below).

### What it requires and refuses

The enabled-level rule is the shared configuration's
(`NetworkProfilerConfig.enabled`), never a literal level in the connector:

- An absent namespace or `off` attaches nothing (no recorder, helper or clock
  thread).
- An invalid one is refused when the connector is built.

### What it records: write batches

Mooncake's producer writes KV into the consumer, so the unit is a **write batch**:
the requests one pull found ready for one consumer rank. Each batch has its own
generation, in the frame that owns it (`send_kv_to_decode`), and the sequence is:

```text
transfer_bind -> prepared -> post_begin -> post_return
    -> complete_observed | failed -> batch_member / request failures -> transfer_retire
```

| Event | Meaning |
| --- | --- |
| `transfer_bind` | Preparation. Peer: the consumer's `host:port`; subject: its TP rank; `aux0`: the members. |
| `prepared` | The executor thread picking the batch up (queue time). |
| `post_begin`, `post_return` | Bracket the synchronous `batch_transfer_sync_write` call. |
| `complete_observed` | The connector's own totals (bytes and descriptors posted) and its own timer around the call (`duration0_ns`, read as `mooncake_write_duration_ns`; an observation interval, not engine telemetry, and never rendered under a NIXL name). |
| `failed` | A write that returns non-zero, raises or is cancelled (never a fabricated `post_return`). |
| `request_bind` with subject `batch_member` | Each member's outcome. Its `transfer` is the batch; it is not a request occurrence. A rejected member also has a request-scoped `failed`. |
| `transfer_retire` | Runs in the batch's `finally`, once, after every record that needs the generation. |

There is no asynchronous in-flight interval for a blocking write.

#### Batches that post nothing

- A batch that moves nothing (a replica of a replicated producer) has a
  `complete_observed` with explicit zero bytes and descriptors and status 2.
- A batch whose every member was rejected has a transfer-scoped `failed`.
- Neither has `post_begin`/`post_return`.

### Member shares

A member row carries its **share** of the batch as the connector built it
(`bytes` and `selected_descriptors` of the row, read as `member_bytes` and
`member_descriptors`). The build keeps each request's descriptors as a contiguous
slice of the flat lists (coalescing never crosses requests), so the shares
partition the batch's measured totals exactly.

The share is the connector's posted descriptors after its own coalescing, not the
engine's. TENT's merging of adjacent descriptors inside the engine across members
is counted at transport level and never attributed to a member. A member has no
duration of its own (one call).

| Share | When |
| --- | --- |
| *posted* | The batch's write succeeded. |
| *planned* | The write failed (kept, never confirmed). |
| **absent, never zero** | The build had not finished (an exception or cancellation before it). |
| explicit zero | A rejected member, a member with no blocks and a replica's members. |

The shares are only recorded for an observed batch and cost one boundary note per
request and one slice sum per member there; nothing for an unobserved one.

### The `write_batches` view

The summary's **`write_batches`** view has one entry per batch (one transport
call). It lists the members and checks the partition:

| Status | Meaning |
| --- | --- |
| `exact` | Only if the declared member count equals the distinct recorded identities (a missing zero-byte member is detected, not only a wrong sum), every share is known and the sums equal the posted totals (and the completion's). |
| `mismatch`, `member_mismatch`, `shares_unavailable`, `not_posted` | Say otherwise. |
| `observed_only` | The sums match but cannot certify the partition: the capture has loss (a member row may be missing) or the adapter's own record (`profiler.json`) reports a problem, each named in `partition.reasons`. Such a batch is never `exact`. |

Each batch's `write` says how it ended: `written`, `no_data`, `failed`,
`interrupted` (the profiler closed while it was live) or `incomplete`.

A request's entry lists its batch memberships (associations, never request
occurrences) with posted, planned-unconfirmed and unknown shares kept apart.

### Request-scoped events

Outside a batch, the adapter records these request-scoped events:

- The producer answering a pull with an error or for an expired lease.
- The readiness timeout (`ready_timeout`, a missing producer, not a transport
  failure; recorded before the response is sent).
- The producer worker's pairing of its request with the shared transfer ID
  (`request_bind`, subject `handoff_identity`, never a canonical handoff).
- The lease expiry.
- `senders_done`.

The scheduler records:

- The producer's handoff (after the checks that make the request deferred; a
  decode request cancelled before its pull is not one) and the consumer's,
  joined by the shared transfer ID.
- `request_bound`.
- The aggregation of finished receives (`recv_finished_all`; not proof of
  success, a failed request also reports finished, status 1 when its failure was
  reported by request).
- The release permission.

The consumer's worker records:

- The bootstrap query (`handshake_begin`/`handshake_end`).
- Each request's rank-local receive completion, only when every peer answered and
  none failed (the failure flag is sticky: a later peer's success does not heal an
  earlier peer's failure).
- `failed(receive_failed)`.

### Receive completions in the summary

A receive completion names the request and its transfer ID, never a generation
(the write's generation is the producer's). The summary keeps it in the request's
row, not as a transfer event:

- Every such receipt is in `receive_completions` (transfer ID and time; a reused
  request ID keeps each).
- `receive_completed_time_ns`/`receive_transfer_id` are set when there is exactly
  one.

The rank moves no transfer of its own, so its receive completion is the request
row's proof of movement (`completed`), under the same failure rules: a required
failure before it keeps the request failed. It is recognized only where the
capture declares `receive_completion` (in its metadata, or else its context);
elsewhere a worker completion without a generation is still an orphan.

### What it does not record

A recovered `LAYOUT_MISS` retry is not observed; only a terminal failure is.

### Clocks

Nothing is configured. Producers serve and advertise their clocks through the
instance's bootstrap server, and the consumer's scheduler discovers and
calibrates them.

#### How a producer serves its clock

- Each producer engine's clock (with data parallelism each DP rank is an engine of
  its own, vLLM's `<engine ID>_dp<rank>`) is served by its TP0/PP0 worker, on the
  host the worker serves KV from (the address it registers) and an ephemeral port.
- It is advertised to the instance's bootstrap server under one more route,
  `/kv_profiler/clocks`: its run, engine ID, registration DP rank, endpoint and
  the worker recorder's `clock_id`.
- The embedded bootstrap server gets the route when the profiler is on; the
  bootstrap server's own `/register` and `/query` are unchanged.
- The worker retries in the background (the registry may start later) for
  `clock_discovery_s`. `profiler.json` reports `clock.server` and
  `clock.advertised`: `ok`, or why not (an external or older registry without
  the route answers HTTP 404; only a recognized acknowledgement counts).

The clocks themselves order registrations, never a timestamp:

- The registry accepts one only if its endpoint answers as its engine with its
  generation.
- Another generation of the same engine replaces the stored one only if the
  stored clock no longer answers.
- Two live clocks of one engine are a conflict.

A late retry of a retired worker therefore never displaces its successor; an
identical retry changes nothing.

#### How the consumer calibrates

- The consumer's scheduler looks each new remote engine up at the
  `remote_bootstrap_addr` of the request that names it, on its clock thread (never
  in a hook), with its lookups and exchanges on a few I/O workers.
- One lookup is in flight per bootstrap server and serves all its engines,
  bounded by the time left in their windows, so a slow registry delays no other
  one.
- A missing engine is looked up again with backoff until `clock_discovery_s`
  ends. An exchange that fails within it (a moved endpoint, another generation)
  refreshes the listing and retries.
- The first and last exchanges require the advertised engine and generation, and
  an entry without a generation UUID is never measured.

Calibrating an engine's worker aligns every capture of its clock domain (boot ID,
time namespace, clock source), its scheduler on that host included; a process in
another domain stays unaligned.

#### When calibration fails

- An engine never advertised, an unusable endpoint (malformed, or a port past
  65535), an unreachable clock or a registry without the route fails that peer
  with its `detail` and endpoint in `calibration.json` (bootstrap URLs and
  details with their credentials redacted). Local recording is unaffected.
- A handoff without a bootstrap address is listed in `profiler.json`
  (`clock.unaddressed_engines`).

The clock probes travel on the worker's KV address, and a few kilobytes of them
count in that interface's bytes.

### Fine print

#### Interrupted observations

The adapter keeps a bounded registry of open generations (`inflight_cap`). If the
profiler closes while a generation is open:

- It records `failed(interrupted)` and the retire for it first.
- It marks the capture **incomplete observation** in `profiler.json`
  (`observation_complete: false`, `interrupted_generations`), even when no record
  was dropped.
- A later call for that generation records nothing, so a late success cannot turn
  an interrupted observation into a complete one.

An overflow of the registry (`inflight_overflow`) is the same. The offline reader
reports such a capture with `loss: true` and names the interruption
(`failure_class: observation_interrupted`), distinct from a connector-reported
failure. Closing does not wait for a transfer and serving shutdown is unchanged.

#### Capabilities by role

Capabilities are by process role and KV role (`capabilities` in the metadata): a
worker or scheduler without the producer role does not claim write batches or
handoff blocks.
