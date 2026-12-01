# Transport derivation and evidence

The recorder never labels its events with a transport. Instead, each scheduler
and worker recorder records which transports its configuration allows, and the
offline summary can add evidence of what the process actually used. Read this
page when you want to know whether your KV transfers went over TCP or RDMA.

The three kinds of evidence each have their own section below:

- [TENT byte counters](#tent-byte-counters), for Mooncake over TENT.
- [UCX protocol tables](#ucx-protocol-tables), for NIXL's UCX backend.
- [LIBFABRIC rail records](#libfabric-rail-records), for NIXL's LIBFABRIC
  backend.

With enough evidence, a NIXL consumer's READs get a
[process-proven key](#process-proven-read-keys).

## What the configuration allows: transport derivation

A backend's configuration constrains its transport but does not say which one
it selects. So the recorder's events keep `transport` as `unknown`, and each
process derives what its configuration allows instead.

Each scheduler and worker recorder derives, when it opens (after the connector
has bound its transport), one entry per backend. The entry is written to its
context's `transport` and to `profiler.json`:

| Field | Meaning |
| --- | --- |
| `candidates` | The transports its configuration allows (`tcp`, `rdma`). `null` when unconstrained, empty when neither. |
| `source` | The setting and the value it was read from. |
| `reason` | Why it is no more than that. |

Values and reasons are redacted and bounded as the configuration snapshot's
are, so a long setting never keeps a recorder from opening.

### Candidates per backend

| Backend | Read from (`source`) | Candidates |
| --- | --- | --- |
| UCX | Its effective `UCX_TLS` ([how it is resolved](#ucx-how-the-effective-ucx_tls-is-resolved)) | The network transports it lists: `tcp`, or `rdma` for `rc*`, `dc*`, `ud*` and `ib`. Local ones (`self`, shared memory, devices) are ignored. `all`, an exclusion (`^…`) or an unclassified name is unconstrained. |
| LIBFABRIC | `FI_PROVIDER` | A filter: `tcp` and `sockets` give `tcp`, `verbs` gives `rdma`, `udp` gives neither. Any other provider (`psm3`, `efa`, …) leaves it unconstrained, the providers kept by name. Unset or an exclusion is unconstrained. |
| Mooncake over TENT (`MC_USE_TENT` or `MC_USE_TEV1` present, any value) | `MC_TENT_CONF`'s `transports` | Each network transport enabled by the configuration or by TENT's defaults ([how they are read](#mooncake-over-tent-which-transports-are-enabled)). `tcp` and `hp_tcp` are `tcp`. |
| Mooncake, classic engine (either connector) | `MC_FORCE_TCP`, `mooncake_protocol` | `tcp` when `MC_FORCE_TCP` is present; otherwise unconstrained. |
| Any other | none | Unconstrained. |

### UCX: how the effective `UCX_TLS` is resolved

The worker asks UCX itself to resolve `UCX_TLS`, through the process's loaded
`libucp`, in this order:

1. UCX's own configuration: the environment, its `ucx.conf` files with their
   sections, then its default `all`.
2. The UCX backend's NIXL `engine_config` items, applied in order as NIXL
   applies them: split on commas, an item skipped when the environment sets
   that literal `UCX_` name. UCX resolves the names, wildcards included.

The `engine_config` reaches only the derivation, never the recorded context.

UCX selects its transport at runtime, so even `tcp,self` stays a candidate. Its
[protocol tables](#ucx-protocol-tables) show what it selected.

When UCX cannot be asked (not loaded in the process, or the backend's options
unreadable), the environment's value is used and recorded as
`effective: unknown`. No contradiction is claimed against it.

### LIBFABRIC: why some providers stay unconstrained

A fabric provider alone need not be hardware RDMA, so providers other than the
classified ones leave the backend unconstrained. The provider libfabric
actually opened is shown by its log (see
[LIBFABRIC rail records](#libfabric-rail-records)).

### Mooncake over TENT: which transports are enabled

The configuration is read as TENT reads it:

- **`tcp` and `rdma`** are on unless their boolean `enable` is `false`. The
  `enable` is looked up nested, else as the exact flat leaf; a mistyped nested
  value falls back to the flat one, then to the default. `rdma` also needs an
  RDMA NIC.
- **`hp_tcp`** is off unless its object (nested, or under the exact flat key
  `transports/hp_tcp`) enables it. An absent `enable` is off; a present
  non-boolean one (`null` included) is invalid.

An invalid `hp_tcp` (its type recorded), or an unset or unreadable
configuration, is unconstrained.

### Mooncake classic engine

The classic engine discovers its transport whatever its protocol (TCP even
under the default `rdma`), so only `MC_FORCE_TCP` constrains it. It records no
per-transport counters.

## How the summary keys transfers

The summary keys transfers and handshakes by the declared entries, never by
counters. A worker's counters show what it moved over each transport, not
which path a given transfer took. So derived processes are keyed
`<backend>/unknown`, except a consumer's READs when proven (see
[Process-proven READ keys](#process-proven-read-keys)).

Each summary source lists its entries under `transport`.

### Captures from before the derivation

A capture from before the derivation carries a manual label instead. It is kept
and keyed as configured (for example `UCX/tcp (configured)`). A recorder with
neither (a frontend) has no entry.

### Transport in trace export

Trace export adds each process's entries (candidates, reason, source) to every
event's recorded transport, marked `derived`, or the old label, marked
`configured`. With evidence given, the transfer key appears on transfer events
only; the process-scope evidence goes on the process's
`worker transport evidence` instant.

### Evidence inputs at a glance

| Backend | Evidence | Give it to the summary as |
| --- | --- | --- |
| Mooncake over TENT | TENT byte counters, from the L2 collector | The collector's captures, with the recorders' |
| UCX | UCX protocol selection tables, from the server logs | `--ucx-protocols` |
| LIBFABRIC | LIBFABRIC rail records, from the server logs | `--libfabric-providers` |
| Mooncake classic engine | None | — |

The worker's entry gets these fields from any evidence:

| Field | Meaning |
| --- | --- |
| `observed` | The network kinds seen; `null` without attributed evidence. |
| `observation` | The reason, when nothing is observed or confirmed. |
| `transport_observed` | The evidence itself (streams, tables or records). |
| `transport_evidence` | Every input's attribution or reason, diagnostics and coverage gaps. |

A kind outside the worker's candidates is reported as
`transport_outside_configuration`.

## TENT byte counters

### What they show

What a TENT worker moved over each transport, from its own byte counters as
the L2 collector recorded them. This is reported apart from the transfer keys:
the counters are process totals, which show what the worker moved over each
transport, not which path a given transfer took.

### How to capture them

Run the [L2 collector](collector.md) against the worker's TENT metrics
endpoint, and give the collector's captures to the summary with the recorders'.

### How the summary uses them

**Attribution.** A collector target is attributed to one worker when either:

- it names the worker's process (`process_id`) or engine (`engine_id`), both
  agreeing when both are named; or else
- it serves the worker's TENT metrics endpoint: the one its TENT entry
  recorded at open (`metrics_endpoint`).

A rank the target names must be the worker's. An ambiguous, unmatched or
wrong-rank target attributes nothing (a wrong rank is reported as
`transport_evidence_rank_mismatch`). `transport_evidence` lists every target's
attribution or reason.

**Evidence.** Of an attributed target's series, only a positive read or write
byte delta counts. A zero or reset counter shows nothing. Intervals that start
from a counter's first appearance are marked `from_zero` (see the fine print
below).

**Report.** `transport_observed` lists one stream per worker, collector,
target and transport label: its read and write bytes (`null` for a direction
never measured, a measured zero kept) and every interval.

- Two collectors of one worker scrape the same cumulative counters, so their
  streams are never summed.
- The worker's entry gets `observed` (the network kinds seen, `null` without
  attributed evidence) and an `observation` reason when there are none.
- A kind outside its candidates (an empty list included) is reported as
  `transport_outside_configuration`.

**Inputs.** Identical copies of one collector capture fold into one;
conflicting copies of one run and process are refused.

### What they cannot prove

- Which path a given transfer took: the counters are process totals.
- A process-proven READ key: TENT can choose among its enabled transports per
  transfer, so TENT workers keep their keys.
- Anything for LIBFABRIC or the classic engine: they have no such evidence
  here.

### Fine print: matching the metrics endpoint

The `metrics_endpoint` is computed at open as TENT's loader computes it from
the live configuration: its defaults, the environment's overrides as TENT
parses them, then the `MC_TENT_CONF` file's values, 16-bit as TENT stores them.
It is validated as TENT validates it.

A target matches it only on the same boot and, for a loopback endpoint (in any
spelling), in the same network namespace; the collector records both.

Endpoints are compared as parsed addresses, so one address spelled two ways is
one endpoint (two such collector targets are ambiguous):

- an IPv4-mapped address compares as its IPv4 address;
- a wildcard destination (`0.0.0.0`, `::`) compares as the loopback it
  reaches;
- a listener's wildcard bind keeps its own meaning.

### Fine print: listener ownership

Only a worker that recorded owning the listener that serves the endpoint is
credited. TENT keeps running without its endpoint when another process holds
the port, so a configured but unowned endpoint stays a candidate, with the
reason.

Ownership means a listening socket among the worker's own descriptors, chosen
by the kernel's precedence: the exact address, then a v4-mapped one, then the
IPv4 wildcard. Only an IPv6 wildcard, or unreadable socket tables, leave
ownership unknown.

A worker whose TENT serves no metrics (disabled, or a configuration TENT
refuses, such as port 0) or whose configuration cannot be read records none.

### Fine print: which deltas count

A byte delta counts only between consecutive samples of the target (a missed
scrape breaks the series), when:

- both samples are complete;
- both are in one reset generation, without a discontinuity;
- the later sample's baseline is not `unavailable` (an evicted history).

TENT creates a transport's byte counter at its first write. So its first
appearance counts from zero, and the interval is marked `from_zero`, when:

- the target's previous sample was complete and lacked it (the transport's
  series absent from the page, or the field listed as missing; the collector
  marks every row of a failed or capped scrape partial, empty ones included);
- the reading marks the series as new; and
- that counter was never seen before in the reset generation.

## UCX protocol tables

### What they show

UCX's protocol selection for each endpoint configuration and operation. For
each message-size range, a table gives the protocol (for example `short`,
`zero-copy`, or `software emulation` for a remote read over a transport without
one) and the lanes it uses, with the share of the bytes each lane carries.

UCX logs a table the first time it selects protocols for an endpoint
configuration and an operation.

### How to capture them

Set these in the servers' environment:

| Variable | Effect |
| --- | --- |
| `UCX_PROTO_INFO=y` | Log each table as it is selected. |
| `UCX_PROTO_INFO=used` | Log the same tables with per-range selection counts when a worker is destroyed. Parse a log copied after the servers stopped. |
| `UCX_LOG_FILE=stderr` | Set as well: stderr is unbuffered, so each table is written whole as it is selected. On a block-buffered stdout redirected to a file, tables can be cut by other processes' output or lost when a process exits. |

Parse each log:

```console
.venv/bin/python -m vllm.kv_profiling.ucx_protocols server.log \
  [--profiles /profiles] [--run-id RUN] [--output ucx.json] \
  [--from-launch] [--after-stop]
```

| Option | Meaning |
| --- | --- |
| `--profiles` | Joins each PID to the recorder that process ran (role, rank, engine). The log and the profiles must come from the same node. |
| `--run-id` | Restricts the join to one profiler run. |
| `--output` | The output document. |
| `--from-launch` | States that each log holds its process's whole output from launch. |
| `--after-stop` | States that the log was copied after the processes stopped. |

`--from-launch` and `--after-stop` state what the parser cannot see. The
document records them as `coverage`, with the parsed `logs`.

For the summary, parse each node's log with that node's profiles and the run:
`python vllm/kv_profiling/ucx_protocols.py <log> --profiles <node's profiles>
--run-id <run>`. Give those documents to the summary with `--ucx-protocols`.

#### In the e2e harness and the viewer

The e2e harness states both `--from-launch` and `--after-stop` for a server log
redirected at launch and copied after the orderly stop (`after_stop` false when
only the earlier copy could be read). It writes `ucx-protocols/<role>/<node>.json`.

The viewer shows a run's tables when their output is saved under the run
directory's `ucx-protocols/`, and builds its summary with them.

### What the parser reports

The parser groups each table by its log prefix (time, host, PID and UCX thread,
kept as printed, e.g. `a` for UCX's async thread), so several processes can
share one log. It reports the tables per process, UCX context, locality
(`self`, `intra-node` or `inter-node`) and endpoint configuration (`cfg#N`),
the fields UCX prints.

Each range has these fields:

| Field | Meaning |
| --- | --- |
| `start`, `end` | The range in bytes; `null` for unbounded. |
| `description` | The protocol; `estimated` when UCX marks it `(?)`. |
| `config` | The raw configuration. |
| `lanes` | The parsed lanes: `transport`, `device`, `path`, `share_percent`. |
| `lanes_complete` | False when a part of the configuration names no lane or the shares do not cover all the bytes (`50% on tcp/eth0 and 50% on opaque`). |

#### Worker identity

UCX numbers `cfg#N` per UCP worker and does not print the worker, so worker
identity stays unresolved: a grouping may hold several workers' tables.
`worker_collision_detected` marks a grouping where that is visible (one label
with two localities, or one operation selected twice). Its absence does not
mean one worker.

#### Damaged tables and failed joins

- A table is recognized by its frame, whatever its title says. So a damaged
  table is counted and loses only itself: the next one is still parsed.
- A table that does not parse is counted under `unparsed`, with its reason,
  never dropped silently.
- Only worker recorders are candidates: a single-rank engine's worker shares
  its process with the scheduler's recorder.
- A PID that matches more than one worker recorder (a PID reused across runs)
  stays unjoined, with `recorder_candidates` counting the matches.
- Unreadable or malformed recorder metadata is skipped and listed
  (`recorders_skipped`), never fatal.

### How the summary uses them

**Attribution.** A table counts only when:

- its PID was joined on its node to exactly one recorder of this run;
- that recorder is a consumer-capable worker that declares a UCX backend; and
- its UCP context is named after that worker's NIXL agent. UCX names the
  context after the agent, truncated to 31 characters; each worker records its
  agent as `nixl_agent`.

So another process or run reusing the PID, or another UCP context of the
process, never counts: its tables stay in `transport_evidence` as diagnostics,
with the reason.

**Evidence.** Only the `ucp_get*` tables (NIXL's KV read under the pull
connector) of endpoints to other processes count: `intra-node` or
`inter-node`, not `self`, each labelled with its locality. Each lane is
classified:

| Lane class | Lanes |
| --- | --- |
| `tcp` | `tcp` |
| `rdma` | `rc*`, `dc*`, `ud*` |
| `local` | Shared memory, self, devices |
| `unclassified` | Anything else |

Local and unclassified lanes are kept by name apart from the network kinds,
never dropped. An unclassified-only selection says its transport is
unclassified.

Only the applicable ranges count, for every lane class (every range stays in
the raw detail):

- **With selection counts:** the ranges selected at least once. A selected
  local range erases no selected network one.
- **Without:** every range, since the read sizes are not recorded per read. So
  a network kind is known only when every range includes it.

**Report.** `transport_observed` lists each table with its locality, endpoint
configuration, ranges, lanes and kinds (or why it is unresolved). The entry
gets `observed` and `observation` as for TENT, and `unclassified_lanes` when
any. A producer (which issues no read) gets none.

**Inputs.** Identical documents fold into one. The parsed observations always
stay, and gaps are reported in `transport_evidence`, so a lost table is never
read as a worker that issued no read:

- a node's `unavailable` record (no tables in its log, or its parse failed) is
  a coverage gap;
- a document with unparsed tables or skipped recorders is partly covered (with
  the PIDs the parser names).

### What they cannot prove

- **Peers:** UCX names no peer in these tables. Endpoints to peers reached the
  same way share one configuration, so a configuration stands for every such
  peer.
- **Bytes:** the tables reflect what UCX selected, not how many bytes each
  protocol moved.
- **Transfers:** the scope is the worker process. UCX numbers endpoint
  configurations per UCP worker without naming it, and a table names no peer or
  transfer, so a table alone keys no transfer (see
  [Process-proven READ keys](#process-proven-read-keys)).

## LIBFABRIC rail records

### What they show

A LIBFABRIC worker's provider, from the servers' own logs: the rails NIXL's
rail manager set up, the provider its topology chose, and the provider
libfabric actually opened for each fabric.

### How to capture them

Enable the logging in the deployment before NIXL loads:

| Variables | What gets logged |
| --- | --- |
| `NIXL_LOG_LEVEL=INFO` | NIXL's rail manager logs its rails, the provider its topology chose and the agent's self-connection. |
| `FI_LOG_LEVEL=info` with `FI_LOG_PROV=core FI_LOG_SUBSYS=core` | libfabric logs each fabric it opened and the provider that opened it, about 45 lines at startup. |

Parse each node's log on its own, and give the documents to the summary with
`--libfabric-providers`:

```console
python vllm/kv_profiling/libfabric_providers.py <log> --output <file>
```

The e2e harness enables that logging for a profiled LIBFABRIC server (a run's
own setting wins). It writes `libfabric-providers/<role>/<node>.json` from each
server's log copied after the orderly stop: `log.after_stop` is false when only
the earlier copy could be read, and the document is `unavailable` when the log
has no record.

### What a record holds

There is one record per agent, on the thread that created it (abseil's thread
ID, libfabric's process ID: the same for the main thread), within one process
lifetime (from NIXL's version line). Its parts come in this order:

1. Per rail, libfabric's open and its provider (the core's own `core:core` INFO
   records only), taken by NIXL's rail of that fabric before the next open
   begins. There is no open when the core's logging is off for the process.
2. The manager's rail count and provider.
3. The self-connection naming the agent.

Each record keeps the filter libfabric's core itself read
(`effective_filter`): its value, `null` when unset, `unknown` when libfabric
did not log it.

#### Diagnostics and failures

- A sequence out of that order (an open after the manager, an open no rail
  took), with disagreeing counts or fabric names, or with no process start on
  record is a diagnostic with its reason.
- A thread ID with more than one lifetime in one input (a restart, two
  containers' logs merged) keeps none of its records.
- Nothing is paired across inputs.
- A rail failure of LIBFABRIC's startup is reported even at NIXL's default
  level. This covers neither another backend's error nor a transfer's error
  after startup.

### How the summary uses them

**Attribution.** Records are grouped by agent across every input: identical
copies fold, differing ones all stay diagnostics. A record counts for the one
worker whose recorded `nixl_agent` it names, on that worker's main thread (its
thread is the worker's recorded PID). Any other record stays a diagnostic.

**Evidence.** The manager's choice is kept, but only libfabric's opened core
providers confirm a transport, every rail's the manager's:

| Opened provider | Kind |
| --- | --- |
| `tcp`, `sockets` | `tcp` |
| `verbs` | `rdma` |
| A utility provider (`ofi_rxm`, a hook) | Names no wire |
| Any other | Unclassified |

A rail that opened another core provider than the manager chose, classified or
not, is unresolved, both kept, and reported as
`libfabric_provider_disagreement`, whatever another rail's utility provider.

**Report.** The entry gets `provider` (the manager's), `opened_providers`,
`effective_filter`, `observed` and an `observation` when nothing is confirmed.
`transport_observed` lists each record. Producers and consumers both create
rails, so both report; only a consumer's READs can become process-proven (see
[Process-proven READ keys](#process-proven-read-keys)).

**Contradictions** need the effective filter:

- A kind outside its candidates (names compared case-insensitively) is
  `transport_outside_configuration`. Without the effective filter, the derived
  candidates stay and no contradiction is claimed.
- `provider_outside_filter` needs libfabric's effective filter and libfabric's
  own matching: case-insensitive names; a `^` list excludes what it names,
  another list keeps only what it names. A list with a layered or utility name
  is not decided.

**Inputs.** Identical documents fold into one. Unpaired or failed sequences are
reported as partial coverage, and an `unavailable` record as a coverage gap.

### What they cannot prove

- A transport without libfabric's logging: no open on record confirms nothing.
- A wire from a utility provider (`ofi_rxm`, a hook).
- A contradiction without the effective filter, or a `provider_outside_filter`
  for a filter list with a layered or utility name.

## Process-proven READ keys

When a NIXL consumer's own evidence proves one network kind for every path a
READ can take, its READs get a proven key instead of `<backend>/unknown`. Use
this when you want the summary to say which transport the KV reads used, not
just which ones the configuration allowed.

### Who qualifies

A NIXL pull worker in the consumer role (or both roles), with one derived UCX
or LIBFABRIC backend, has its READs keyed `<backend>/<kind> (process-proven)`
when its own evidence, given to the summary, proves one network kind for every
path a READ can take.

| Outcome | What the entry records |
| --- | --- |
| Proven | `read_proof`: kind, basis, documents, and what was checked. |
| That backend's evidence was given but proves nothing | `read_proof_missing`, with the reason; the key stays. |

These never become process-proven:

- **Handshakes** keep the declared key: a handshake includes NIXL's ZeroMQ/TCP
  metadata exchange and remote-agent setup, not only the KV transport. A
  proven key's transfer aggregate therefore has no `handshake_duration_ns`
  samples; the handshakes stay in `aggregates.handshakes` under the declared
  key.
- **Producer-only workers, several backends, TENT and the classic Mooncake
  engine** keep their keys: byte counters are process totals, and TENT can
  choose among its enabled transports per transfer.
- **A worker with any** `transport_outside_configuration`,
  `provider_outside_filter` or `libfabric_provider_disagreement` keeps its key
  unchanged.

These proofs hold only for complete logs: a table or record lost without a
parse or coverage marker would go unseen.

### UCX: what must hold

Every `ucp_get*` table attributed to the worker (as above, `intra-node`
included, `self` excluded) must show, in every applicable range:

- fully decoded lanes (`lanes_complete`);
- exactly one network kind, the same for all ranges;
- no local or unclassified lane.

Its ranges must cover every message size from 0 to unbounded, without gap or
overlap: a lane accounts only for its range's sizes. With `UCX_PROTO_INFO` UCX
prints a configuration's table when it first selects a GET protocol, before the
read runs, so the tables are the configurations the worker's reads used.

#### UCX: coverage must hold too

- **Logging.** The worker recorded UCX's own `UCX_PROTO_INFO` as printing every
  selection (`y`; `used`, printed only as each UCP worker is destroyed, and a
  filter pattern are inconclusive) and `UCX_LOG_FILE=stderr` (unbuffered, never
  rotated).
    - The worker reads both from UCX at attach, with `UCX_TLS`, as `logging`.
    - UCX prints a value into a bounded buffer and cuts it silently. The worker
      measures that bound in-process, records a value reaching it as unknown,
      and records the bound (`print_bound`) with a value printed in full.
- **Its documents.** Every document holding its tables parsed one log, stated
  `from_launch` and `after_stop`, skipped no recorder, and left no unparsed
  table of its PID (more unparsed tables than listed examples counts as one).
- **No other input could cover the worker.** A document is another node's
  only when every host it names (its tables' and its parse errors': the parser
  keeps each error's host) is known and none is the worker's, and it lists
  every error. Every other document counts, whether or not it holds one of the
  worker's tables. Each of these leaves the key unchanged:
    - unavailable;
    - skipping recorders;
    - an unparsed table of its PID (or of no PID) on its host (or an unknown
      one);
    - a table of its PID on its host joined to no single recorder (or to one
      that names no process);
    - a table naming this worker whose run cannot be verified.

    A gap confined to another node's or another PID's tables does not.

#### UCX: which lane carries the bytes

The protocol decides whose lane carries the bytes (UCX 1.22):

- **`zero-copy` and `copy-out`** are RMA reads on the worker's own lane.
- **`software emulation`** sends a request on that lane, and the responder
  sends the bytes back on its own endpoint. Then the worker's capture must
  show no loss (a lost READ could hide a peer), and every peer the worker read
  from must match, through the NIXL agent its completed handshake names,
  exactly one input worker of that engine and rank. That peer's effective
  `UCX_TLS` must be known complete (recorded with a `print_bound` it stays
  under, so a producer recorded before the bound was checked never counts) and
  allow only that kind between processes (`self` aside: no shared memory, no
  `all`, no exclusion).
- **Any other protocol** is inconclusive.

### LIBFABRIC: what must hold

- One rail record of the worker's agent on its main thread.
- libfabric's logging on.
- A positive rail count.
- Every declared rail's fabric opened exactly once.
- Every opening a classified core provider agreeing with the rail manager.
- No input may leave a rail sequence of the worker's thread (or of no thread)
  unpaired or failed, whatever the input order. More failed sequences than
  listed examples count as such.

This is enough because NIXL posts every transfer on the agent's rails, and an
endpoint is bound to the provider it opened with.
