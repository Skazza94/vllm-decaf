# Summarizing a run

This page covers the offline summary of a profiled run and the per-request
timelines it builds, including the decode stall attribution.

## Produce the offline summary

Run the summary over a run's capture directory:

```console
.venv/bin/python -m vllm.kv_profiling.summary \
  /profiles/run --output summary.json [--calibration calibration-0.json ...]
```

It writes the summary document to the `--output` file and prints a table of the
same results. `--output` is required.

### What the printed table shows

Each column of the table is sized to its widest value. The table shows, in
order:

- the transfer aggregates and the handshakes per key;
- one row per worker with:
    - its backend;
    - its declared candidates;
    - the effective value its library reported;
    - what its own evidence observed;
    - the operation (`READ` or `WRITE`) and key its transfers are aggregated
      under;
    - the proof's basis, or the reason none holds;
- each evidence row attributed to a worker, as one line naming what was
  measured and where it came from;
- a count of the attributed and unmatched transport evidence.

### Which inputs are read

Directories are searched for `events.jsonl`. Each file is classified by its
first record; only an empty line is skipped, as the readers skip it.

A capture cut in its last row (the writer killed mid-row, a full disk, a copy
taken while live) is still read: the cut line is dropped and the capture is
reported as lost (`loss_detail.truncated`). A line that does not parse anywhere
else is an error, and so is a recorder row whose fixed field has another type
than the writer gives it (text where a thread ID, a reference or a count
belongs): the error names the row's sequence and the field. A capture may be
someone else's file, and nothing of such a row is read on. Lines of a
collector capture that do not parse are skipped and counted in a
`collector_damaged_rows` problem.

| First record | Handling |
|---|---|
| An L3 endpoint observer's capture | Skipped and listed under `skipped_inputs` |
| Missing, not UTF-8, not JSON, not a metadata header, or without the capture's identity (`run_id`, `process_id`) | Skipped and listed under `skipped_inputs` |
| An L2 collector's capture | Taken as transport evidence |

When no recorder capture remains, the error names the skipped inputs.
Identical copies of one process capture fold into one source; conflicting
copies are rejected.

### What the summary reports

- Per process and per transfer: the handshake, prepared-to-posted and
  posted-to-completed durations, with transfer throughput and NIXL's own
  integer microseconds.
- Per request: handoffs, releases and failures.
- Per backend and per transport: percentiles.

#### The interval a transfer is timed over

Each transfer names its interval in `transfer_interval`:

| Connector | Posted | Completed | `transfer_interval` |
|---|---|---|---|
| NIXL (an asynchronous READ) | the post's return | the completion the worker observed | `post_return_to_complete_observed` |
| Mooncake (one synchronous WRITE call) | the call's entry | the call's return | `post_begin_to_post_return` |

Throughput is the transfer's bytes over that interval. For NIXL the
completion is the first poll that saw DONE, so the interval is an observation
and NIXL's own microseconds are the tighter figure.

#### Transfer outcomes in the aggregates

Each key counts its transfers as `completed`, `failed`, `interrupted`,
`unused` or `incomplete`:

- `failed` is a failure the transport or the connector reported;
- `interrupted` is a Mooncake write the profiler stopped observing while it
  was live (its result is unknown);
- `unused` is a NIXL READ leg released without a post, because an earlier leg
  failed.

### How transfers are keyed

Handshakes are keyed by each process's declared transport. READs use the same
key unless the process's own evidence proves one transport for every path they
take: they are then keyed `<backend>/<kind> (process-proven)` (see
"Process-proven READ keys" in [Transport derivation](transport.md)).

A derived process without that proof is keyed `<backend>/unknown`. TCP and RDMA
are therefore separate keys only when configured (older captures) or
process-proven.

### When a request counts as completed

A request completes only when every one of its transfers completed and no
required failure was recorded.

- Receive-finished and senders-done are terminal notifications. They are
  recorded with their times but never establish success.
- Only an identified cleanup or notification failure after the completed
  movement stays cleanup: a late notification, a failed notification or a
  failed release.
- Failure codes outside that set, and any failure before the movement boundary,
  keep the request failed.

### Clocks, unpaired events and missing data

Durations stay inside one process's recorded clock. Cross-process
handoff-to-first-post spans require saved calibrations and keep the
projection's uncertainty.

The summary never invents a value:

- Every event that could not be paired is listed in `problems`.
- A metric the records do not carry is listed in `not_available`. For example,
  the block-pool return (`BLOCKS_RELEASED`) is recorded by no adapter, so
  `release_requested_time_ns` is the scheduler's permission only.

A missing end record means completeness is unknown, not that the capture is
empty. Rows flushed before the stop are summarized; rows left in a ring that
was never closed are lost.

## Request timelines and decode stall attribution

The summary's `timelines` show, per request, where the time went from arrival
to the first token and through decode. Use them to tell waiting for KV apart
from queueing, preemption and the steps that ran.

### Where the timeline records come from

Two native record kinds carry the wall-clock compute timeline of a request at
L1: `request_phase` (kind 29) and `step_span` (kind 30). Both connector
adapters (NIXL and Mooncake) and the frontend record them.

They are recorded at points that already run once per request or per prefill
chunk; nothing is recorded per token or per descriptor. The row count scales
with request transitions and prefill chunks, never with decode tokens.

The modeled step track of `import_modeled_steps` (kind 20) is a different,
simulated clock. The summary never adds it to or compares it with these
wall-clock records.

### Phase transitions: `request_phase` (kind 29)

There is one row per transition. The `subject` is the phase, and the value
words are named per phase (`step`, `computed_tokens`, `scheduled_tokens`,
`prefill_tokens`, `output_tokens`, `external_tokens`, `prompt_tokens`).

| phase | recorded by | meaning |
|---|---|---|
| `queued` | scheduler | the engine core accepted the request |
| `load_prepared` | scheduler | the connector was told blocks are allocated for an external load. This is the connector's submission preparation, not the scheduler's park: it follows the park when the load is deferred and precedes it on the immediate path |
| `admitted` | scheduler | the request is in `scheduled_new_reqs`: its first schedule, a decode node's admission once the KV is in, or a re-send after preemption (`status` 1). `prefill_tokens` is the effective prefill length, which includes generated tokens on a resume |
| `prefill_chunk`, `prefill_done` | scheduler | a middle chunk; the step that schedules the last token of the effective prefill |
| `preempted`, `finished` | scheduler | preemption; `request_finished` (`status` 0 done, 1 aborted, 2 error) |
| `first_token_output` | frontend | the first output with a non-empty token list of this request state (once per child; streaming input records its first chunk's first token only) |
| `output_finished` | frontend | the final output was processed (`status` 0), the request was aborted (1: aborted locally, or the engine delivered an abort) or failed (2: an error finish, or rejected on arrival); frontend processing, not delivery to the client |

### Step spans: `step_span` (kind 30)

The scheduler marks, in the connector metadata, the steps that carry a phase
transition:

| Metadata field | Meaning |
|---|---|
| `profiler_step` | the step's ordinal |
| `profiler_scope` | its generation |
| `profiler_flags` | whether the step is marked or carried no tokens |

A worker records one `step` row per marked step, with the hook's own clock
readings (`begin_ns`, `end_ns`):

- `begin_ns`: when the connector received the step's metadata;
- `end_ns`: when the runner called `finish_forward`.

The row's timestamp is its publication time and is never a step bound.

#### What a step span measures

A step's end is the runner's `finish_forward`: the host-side end of the
forward. On asynchronous device execution this is the dispatch return rather
than device completion. In a simulated worker it excludes the device deadline
wait that follows.

The summary therefore calls the span `step_host_span`, shared by every request
in the step's batch, and never compute.

#### Rollup windows

Every worker step that carries the scheduler's metadata, marked or not, also
feeds a rollup window. Every scheduler step feeds the scheduler's window. The
window length is `step_window_s`: 1 s by default, up to 60, and 0 disables it.

- A **worker window** (`step_span` subject 2) counts its steps (`marked_steps`
  among them), their busy (summed) and maximum time, and the zero-token polls
  apart (`empty_steps`, whose time is not busy).
- A **scheduler window** (subject 3) counts its steps with tokens, their
  `scheduled_tokens`, the most requests in one step (`max_requests`), and its
  empty and marked steps.

A window opens at its first step. It is published by the first step at least
`step_window_s` after that, or at close. Windows are therefore not on a fixed
grid, and none is written while idle: they are driven by the step hooks, with
no thread or timer.

A worker step without that metadata feeds no window and is counted
(`timeline_steps_without_marker`).

### The `timelines` entries

The summary's `timelines` has one entry per scheduler-side request occurrence.
Each entry is joined from:

- the scheduler;
- the workers of the same engine, by the marker's scheduler generation, so a
  restart that reuses step numbers never joins the old one;
- the frontend, by the existing identity edges.

| Field | Contents |
|---|---|
| `api` | the serving layer's entry (`arrival_ns`, not the HTTP accept), `first_token_output_ns`, `output_finished_ns` and their token counts |
| `scheduler` | the phase times, every admission (`later_admissions` lists those after the first token, which stay out of the first-token stall), preemptions |
| `tokens` | `tokens_remaining_at_admission` is `prefill_tokens - computed_at_admission`. It is not the number of tokens a failed load invalidated, which no hook sees (`tokens_attributed_to_failure` stays `None`) |
| `kv.outcome` | the outcome of the request's KV; see [KV outcome and recomputation](#kv-outcome-and-recomputation) |
| `sequences` | the record sequences of the scheduler capture this occurrence owns; see [Record sequences and handoffs](#record-sequences-and-handoffs) |
| `kv_writes` | Mooncake only: the producers' write batches; see [Mooncake write batches](#mooncake-write-batches-kv_writes) |
| `steps` | per step: the per-rank spans, the expected and present ranks (from the scheduler's recorded parallel layout), `complete`, and the shared `host_span_ns` and skews, which are withheld, with the reason, when a rank's capture or row is missing, the layout is unknown or the clocks differ |
| `intervals_ns`, `stall` | the time buckets up to the first token; see [Stall buckets](#stall-buckets-intervals_ns-and-stall) |
| `decode_window` | exact frontend times and, only for a normal finish with both token counts, `mean_time_per_token_after_first_ns`. No inter-output mean is derived. `node_cadence` is the workers' rollup windows lying entirely inside the window, node-level and shared by the batch |
| `cross_node` | the producer join and cross-node ordering; see [Cross-node ordering](#cross-node-ordering-cross_node) |

#### KV outcome and recomputation

`kv.outcome` is one of:

- `received`;
- `load_failed`: a failure was reported;
- `load_failed_recomputed`: a failure, and an admission after the load that
  starts below the whole prefix a successful load leaves cached, which is the
  evidence of recomputation;
- `local_hit`, `none` or `unknown`.

`recomputation_shown` is true or false from that rule (false when no admission
followed the load), and `null` when the records cannot establish it.

The rule counts the local prefix:

- The connector's external token count is incremental to the tokens the local
  cache held when it was asked (`local_cached_at_load`, recorded at
  `load_prepared`).
- A successful load resumes at `min(local + external, prefill_length - 1)`; the
  last prompt token stays with the scheduler.
- An admission below that position is the evidence.
- A replay policy moves that position, so with one the result is `null`.

Worker failures are assigned to the request only from workers that recorded the
scheduler generation's marker; others are listed apart (`failures_unlinked`). A
failed load is paired with its first admission after the load, whichever later
admission finishes the prefill. An explicit abort or error keeps its terminal
`state` even before admission.

#### Record sequences and handoffs

`sequences` holds the record sequences of the scheduler capture this occurrence
owns, from its first row to the next occurrence's first (`end` `null`: to the
end). A handoff of the request lies in exactly one occurrence's range. Each join
carries its incoming and outgoing handoff sequences
(`consumer_handoff_sequence`, `producer_handoff_sequence`).

#### Mooncake write batches (`kv_writes`)

`kv_writes` lists the producers' write batches. Each batch is listed once, from
the producer's own records, whether or not the consumer capture is present. It
carries:

- its recorded call and completion times (`times`);
- bytes and descriptors;
- members (decode request, transfer ID, share).

Each member lists the consumer occurrences linked to it through the producer
engine, the transfer ID of that occurrence's incoming handoff and the member
row. A link is made only when exactly one incoming handoff names that
(producer engine, transfer ID, request); a reused identity leaves the write in
the inventory without a link.

`kv.writes` on a consumer timeline references the batch and the request's
share, so the write and its bytes are counted once in aggregate.

#### Stall buckets (`intervals_ns` and `stall`)

The buckets cover the time from the basis start to the first token output. The
basis start is `api_arrival`, or `scheduler_queued` when the frontend rows are
missing.

- `pre_engine`
- `queue`
- `waiting_for_kv`
- `earlier_admissions`: the work of admissions before the one that finished the
  prefill, up to their preemption
- `preempted`: the wait from each preemption to the next admission
- `step_host_span`
- `between_steps`
- `after_step_to_first_token`: sampling, output transport and frontend
  processing; never charged to compute
- `other`

Every interval between two recorded boundaries is counted in one bucket. A
negative remainder is a problem, never clipped.

`first_step_host_span` and `prefill_done_step_host_span` are different steps
when the prefill ran in chunks. Each step carries its own
`scheduler_to_step_begin_ns`.

#### Cross-node ordering (`cross_node`)

`cross_node` holds:

- the producer join: NIXL on producer engine and request; Mooncake on producer
  engine and transfer ID;
- the signed `consumer_queued_minus_producer_handoff_ns` (a concurrently
  launched consumer can queue before the producer's handoff);
- `ordering` and `producer_pending_ns`, with the calibration's uncertainty;
- `prepared_to_producer_handoff_ns`, the signed difference
  `producer_pending_ns` is cut from (it is kept inside the consumer's wait);
- `drift_known` and `extrapolated`, for a calibrated difference.

Without a calibration or a shared clock domain they are unavailable.

The uncertainty is the calibration exchange's RTT, added over the mappings a
time crosses when the consumer is not the reference clock's (see [Several
calibrating schedulers](setup.md#several-calibrating-schedulers)). With a start-only
calibration (no end anchor) the drift is unknown (`drift_known: false`), and a
time away from the anchors is `extrapolated`: `ordering` and the assignment of
rows to occurrences across clocks are then provisional. The summary's
`not_available` counts such differences.

### Which occurrence a row belongs to

Receives, failures, frontend rows and handoffs belong to the occurrence they
fall in: by sequence inside the scheduler, and by time in other processes.

Occurrences of one request ID in captures of the same KV role are related in
one of two ways:

- **Sequential**: one certainly ended (its scheduler finish) before another was
  queued, for example a restart or the next use of a completed ID.
- **Concurrent**: anything else, for example independent engines that overlap,
  a missing finish, or clocks that cannot be compared.

A row of another process belongs to an occurrence from its queueing on. The
next sequential occurrence takes it from its own queueing; the boundary row is
the successor's.

A row belongs to neither occurrence with a concurrent occurrence of the same
ID that may have started, and within the clocks' uncertainty of a boundary.

### How the API entry is matched

The API entry is matched through the call the prompt belongs to, not through
the external ID alone. A call records, in order:

1. its entry;
2. one parent-to-item bind per prompt;
3. the engine binds of its prompts, after all of its item binds.

With an item stage the engine binds name the prompt IDs; without one they name
the parent.

#### Blocks of one parent

The events of one parent are cut into blocks. Each block stays open until its
engine binds balance its item binds and every entry in it has its first prompt:
the item bind recorded with prompt index 0 (the index is recorded with the
bind, not read off the item ID).

- A block holding exactly one entry and no item ID twice belongs to that call,
  so all its engine binds have that entry.
- A block with several entries could give any prompt to any of them
  (ambiguous).
- A block with no entry (an entry that was not recorded), or one that never
  closes, assigns nothing.

#### Parents with no item stage

A parent with no item stage pairs each engine bind with the entry before it
when exactly one entry is waiting.

- None waiting: the bind is an entry-less call's, and nothing is assigned.
- Several waiting: ambiguous; each ambiguous bind consumes one unknown waiting
  entry.

#### Exactness and fallback

Calls whose events do not overlap another's are exact. Nothing is guessed
beyond the recorded order: an entry belongs to the first call whose prompts
follow it. Which of two calls an entry belongs to cannot be told when an
entry-less call's events fall between that entry and its own prompts.

When the arrival is unavailable, the timeline falls back to the scheduler-queue
basis.

#### ID collisions and other unmatched cases

- A client ID can equal another call's generated prompt ID (clients `batch` and
  `batch-0`), so the two are never mixed.
- A parent whose ID is also some call's prompt ID, which that call used
  directly, cannot tell its engine binds from that call's (ambiguous). "Used
  directly" means an entry with no first-prompt bind, judged per entry: a later
  indexed call reusing the ID does not make the earlier direct one indexed.
  Neither can the parent that owns the colliding prompt: its engine binds cannot
  be counted either, so none of that parent's prompts is assigned.
- A parent used both ways assigns nothing: prompts declared under it, and
  engine binds directly under its ID beyond any prompts of that ID.
- A prompt ID with an engine bind that comes before the prompt declaration it
  would need (the k-th bind before the k-th declaration: a direct call's)
  assigns nothing. The comparison is by time, not by totals, because a
  declaration that belongs to a call whose entry was not recorded, or a bind
  the capture ended before, would make the totals look balanced.
- A call whose engine bind never arrives (for example one rejected before the
  engine) keeps later calls with the same client ID from being matched.
- Of the entries paired with an engine ID that was itself reused, the
  occurrence's must precede its queueing, follow the start of a sequential
  predecessor, and not be possibly a concurrent occurrence's.

### Data quality: withheld and observed-only figures

Every interval is computed inside one clock domain or between calibrated
clocks. Whatever the records cannot carry goes to the timeline's `unavailable`
and the summary's `not_available`; unmatched rows go to `problems`.

A figure that sums rows, or depends on a row's absence, is withheld when any
capture it depends on (the scheduler, the frontend used, the workers of the
engine) has loss, a missing or incomplete end record, or an unhealthy adapter.
The timeline is then `observed_only`:

- that capture is listed under `quality`;
- its totals are reported under `*_observed` names;
- each step keeps every worker observation (`rank_observations`), with the
  shared span only observed.

#### When a step is complete

Only the workers that recorded the current scheduler generation's marker count
for a step. A step is complete only with exactly one row for each expected rank
from healthy captures on one clock domain; a rank recorded twice is ambiguous.

A cross-node block and a decode window list the quality of the producer or
frontend capture they use.
