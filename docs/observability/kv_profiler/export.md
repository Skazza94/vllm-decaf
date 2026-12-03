# Perfetto export and the request explorer

This page covers two ways to look at a run after it ends: exporting captures
to Perfetto, and browsing them per request in the request explorer (viewer).

## Export a capture to Perfetto

Export a capture's `events.jsonl` to trace documents you can open in Perfetto:

```console
.venv/bin/python -m vllm.kv_profiling.perfetto \
  /profiles/run/process/events.jsonl --output-dir /profiles/perfetto
```

The format follows the Chrome Trace Event conventions.

### Options

| Option | Meaning |
|---|---|
| `--output-dir` | Required: the directory the Perfetto documents are written to |
| `--calibration` | A saved clock mapping, repeated: the `calibration-N.json` files a consumer's scheduler saves (its `calibration.json` is the peer list naming them). With data parallelism, pass every scheduler's: schedulers of one clock domain form one group |
| `--reference-clock UUID` | Optional: the clock generation (a recorder's `clock_id`) to project onto, a clock of the calibrating schedulers' domain; by default the first calibration's local generation |
| `--ucx-protocols` | UCX protocol table documents, repeated; see [Carry the transport evidence](#carry-the-transport-evidence) |
| `--libfabric-providers` | LIBFABRIC provider documents, repeated |
| `--transport-evidence` | Carry the transport evidence when the only evidence is the collector captures passed among the traces |

### Align clocks across processes

Without calibration, clocks are exported separately. Supply each saved clock
mapping with `--calibration`, and optionally `--reference-clock UUID`.

Aligned processes share **one origin after clock mapping**. Individually
zeroing processes would erase real delays.

### What imports into Perfetto

Every exported span, instant and handoff flow imports into Perfetto, through
these rules:

- **Whole nanoseconds.** Timestamps are whole nanoseconds, each rounded once
  from its exact (projected) value relative to the origin. That applies to
  every record's time, a step's recorded or projected endpoints, and a span's
  end (the time of the record that closed it). A span's duration is the
  difference of its rounded endpoints. Adjacent spans that share a boundary
  therefore meet exactly, even where Perfetto rounds start and duration apart.
- **No negative timestamps.** Perfetto drops an event whose timestamp is
  negative. A span can start at a reading taken before the document's first
  record (a step's host span). The origin then moves back by the least whole
  number of nanoseconds that leaves no event before it, and every event moves
  with it, recorded as `origin_shift_ns` in the metadata.
- **Overlapping spans.** Spans of concurrent operations on one track (several
  READs of one request in flight, a write call overlapping its batch and a
  step) cannot nest there. A span that would partly overlap an open one moves
  to the first overlap lane of its track where it nests: a track of its own
  named `track N, overlap lane K`. Spans that nest stay where they are, and the
  metadata counts the moved ones (`spans_on_overlap_lanes`).
- **Flows forward in time.** Perfetto drops a flow that ends before it starts,
  so a handoff arrow (`kv_handoff` flow) runs from the earlier of its two
  records to the later one. A Mooncake consumer can record its handoff before
  the producer records its own, depending on how requests are routed. Such
  arrows run consumer to producer, and the metadata counts them
  (`flows_time_ordered_reversed`).

### Handoff arrows between processes

A cross-process handoff arrow joins a consumer's read to the producer's
notification only when both are recorded with the same producer, request and
producer rank, one to one (`cross_process_flows: exact_recorded_handoff_ids`).

- A read names the producer rank it reads from, and a notification is recorded
  on its producer rank. With several ranks, each read therefore pairs with its
  own rank's notification.
- A notification names no reader. One that expected several readers draws
  none, even when only one read was recorded (a partial capture).
- A Mooncake handoff joins the two records of one transfer ID.
- Repeated occurrences, or several reads of one request from one rank, draw
  none either (`flows_omitted_ambiguous`).

### Carry the transport evidence

To carry the transport evidence, give the documents with `--ucx-protocols` and
`--libfabric-providers` (repeated), or `--transport-evidence` when the only
evidence is the collector captures passed among the traces. The exporter then
runs the summary over the same inputs. The evidence shows up in three places:

- **Process.** Each process gets one process-scoped instant, `worker transport
  evidence`, at its earliest timestamp in the document. Perfetto keeps its
  arguments, unlike a `process_name` metadata event's. Its
  `transport_evidence` is marked as process scope: what the worker's traffic or
  setup showed, not any one event's path. It holds:
    - per backend, the effective value, what the evidence observed and the
      READ proof or why none holds;
    - each evidence row attributed to the process, as measured: for TENT the
      transport label, collector target and bytes read and written; else the
      document.
- **Transfers.** Only the process's transfer events, and the transfer spans
  they close (a READ, or a push producer's write call and batch), carry
  `transport.transfer`: the operation and the key its transfers are aggregated
  under (`process-proven` or the declared key). Handshakes, steps and every
  other event keep their recorded transport.
- **Status.** Each document's metadata `transport_evidence` says whether
  evidence was requested, what was supplied (collector captures, UCX and
  LIBFABRIC documents) and whether it was applied.

With no evidence input, or no recorder to attribute it to (collector captures
alone), the export goes on as without it and says why it was not applied.

### What the export keeps and what it does not infer

The exporter retains raw ns, generations, calibration samples, uncertainty,
unknown IDs and losses in args/metadata.

- Per-process capture status and exact footer counters remain in metadata even
  when every event was dropped.
- The exporter reconciles the final sequence with the footer's published head.
- Request observations and transfer spans are per-process/rank; a DONE span
  includes polling observation delay.
- It does not infer an automatic notification's send instant or an exact
  socket/QP.
- A capture given twice (a repeated path, a file and its copy) is one
  contribution; conflicting copies of one process are refused.
- A document's `origin_ns` is in whole nanoseconds. When a projected clock
  makes the origin a fraction, `origin_ns_exact` holds the exact value.

### Modeled steps (`import_modeled_steps`)

`import_modeled_steps` converts an already collected step log offline.

- Modeled device/host costs use a separate document and elapsed clock.
- The importer retains the timing-provider record and refuses combined logs
  from restarts; split those generations first.
- This elapsed track sums device costs, not wall clock idle gaps or pipeline
  overlap.

L1 does not enable a synchronous step logger or add per-token records to
manufacture a missing compute track.

## Browse a run in the request explorer (viewer)

The request explorer serves a page over one or more run directories, with
per-request rows, request × time lanes and the transport evidence behind
them.

```console
.venv/bin/python tools/kv-profiler-viewer/viewer.py RUN_DIR [RUN_DIR ...]
  [--port N] [--host H]
```

It serves on `127.0.0.1:8321` by default, with no authentication.

!!! warning
    Binding `--host` to another address exposes the runs' captures to whoever
    can reach it.

### What the page shows

The accepted page (`viewer.html`, beside the server) works over one run
directory's captures:

- per-request rows;
- the request × time lanes;
- the record detail;
- a run switch when several RUN_DIRs are given, each labelled by the last two
  parts of its directory's path.

The **transport** panel lists each worker's entries:

- the declared candidates;
- the effective value its library reported;
- what its own evidence observed;
- the operation (`READ` for the pull connector, `WRITE` for a push producer's
  batches) and key its transfers are aggregated under (`process-proven` or the
  declared key);
- the proof's basis or the reason none holds.

Below it come each worker's observations as measured, at process scope, with
the collector target or document they came from (for TENT, the transport label
and the bytes read and written). Then the evidence that matched no worker, with
the reason. The panel also counts the inputs of each kind the run had.

The **config** panel shows the documents themselves. Without UCX tables it says
UCX protocol selection was not captured.

### How the viewer runs

The server is standard library only and imports no vLLM or torch. The pairing
is the summary's own, loaded by path (as with `ucx_protocols.py`), and
`vllm/__init__.py` never executes.

It is a repository tool, not part of the installed package: it reads the
profiler's modules from the `vllm/kv_profiling` of the same checkout.

### Which inputs it reads

Captures are found by their own metadata row, never by directory names.

- L1 recorder captures and L2 collector captures feed `summarize`, the L2
  ones as transport evidence. The calibration mappings are named from the
  captures' `calibration.json` manifests, never raw manifest files.
- The server also decodes and deduplicates the L2 collector's kinds 25–28 for
  its own panels. The L3 observer's `probe_schema` sidecars are handled
  separately and never mixed into the summary.
- Identical copies of one capture fold; conflicting rows for one process
  generation are named problems.
- A run whose recorder captures cannot be summarized (a malformed row, for
  example) is not served: the viewer exits naming the run and the reason.
  The page treats every value that came from a capture as text.

The viewer builds the run's summary with every transport evidence input found
under the run directory:

- the L2 collector captures;
- the UCX protocol tables in `ucx-protocols/**/*.json`;
- the LIBFABRIC rail records in `libfabric-providers/**/*.json`.

These are the parsers' output, as the e2e harness saves it. Each document is
read once, hashed from those bytes and checked for the shape the summary reads.

#### Unreadable evidence documents

A document that cannot be read (truncated, of the wrong shape, a dangling link)
is reported as a problem and stays an input as an unreadable stand-in. Its
content is unknown, it withholds every READ proof it could cover, and the page
still loads.

### When a saved `summary.json` is reused

The viewer builds a run's summary from its captures when it opens the run. A
`summary.json` in the run directory takes its place only when it carries
`viewer_input_fingerprints` that match the inputs as found then. The summary
command does not write them, so a summary saved with `--output` is rebuilt.
They hold content hashes of:

- each L1 capture and each collector (L2) capture;
- the evidence documents;
- the sidecars: every calibration manifest, its resolved named mapping file,
  and the JSON files beside each L1 capture (its `profiler.json` among them).

The fingerprints served with the summary, at `/api/run`, are those taken when
it was built.

The run is rebuilt from the captures when the saved summary has:

- no fingerprints, or fingerprints that differ;
- recorded sources other than the captures present;
- no timeline `sequences`, or no `producer_handoff_sequence` on the joins.

### Clocks and alignment

Time lanes project onto one reference clock: the consumer scheduler's when
calibrated.

- Same boot, time namespace and clock source are one clock.
- Other clocks project through the manifest-named mappings only.
- A start-only mapping means offset projection with uncertainty and unknown
  drift.
- A clock with no evidence of alignment contributes no lanes: absent, never
  shifted by a guess.

The inventory reports a capture aligned when a projection from its clock
actually succeeds.

#### With data parallelism

With data parallelism each scheduler of an instance calibrates its own clock
against every peer. Schedulers of one clock domain read one clock, so any of
them maps a peer.

- A mapping is considered only when its samples carry its capture's run and
  clock and the peer its manifest names. Otherwise it is reported and unused.
- Per peer, the viewer uses one mapping (complete anchors first, then the
  reference scheduler's own), relabelled to the reference clock, for the
  summary and the page alike. It marks the others as not used.
- Calibrations from different clock domains are refused.

Engine labels carry the recorded DP rank (`P0·dp1`), and thread lanes are
grouped by engine.

### What the metrics mean

Every value the page shows is served from the records or an explicit
unavailable/absent state. The metrics follow what the records measure.

#### Transfers

- A transfer's interval is the connector's own: acceptance to terminal for an
  asynchronous NIXL READ; call entry to return for a synchronous Mooncake
  WRITE, with its terminal status qualifying its bytes.
- Peak concurrency sweeps those intervals, over the run and within each bin
  (two sequential transfers in one bin peak at one).
- Per-pair goodput spreads completed payload bytes uniformly over the measured
  spans, labelled an estimate.
- NIXL's own `xfer_us` is used for per-transfer throughput where the connector
  recorded it.

#### Cumulative rates

Cumulative rates (thread CPU, collector counters) divide the delta between
consecutive readings of the same series by the sampling interval. The interval
runs from reading start to reading start when both are recorded, end to end
otherwise; it is never the time spent reading the source.

- The tick rate comes from the enclosing observation, and both reading
  endpoints are projected.
- A strip draws over the interval its rate covers: from the previous reading's
  end to this reading's end.
- A decrease, the writer's `discontinuity`/`partial` flags or a
  `reset_generation` change start a new generation.
- Rates keep each field's own unit. The registered-buffer gauge is carried as
  its sampled byte value, never differenced into a rate.

NIC IRQ and softirq rates difference each entity per CPU independently (the
writer's parallel `cpus`/`counts` arrays read as recorded). A CPU absent from
the prior reading never credits its earlier count.

#### Threads and sockets

- Thread strips join an L1 process only by boot id, namespaces, pid, process
  start ticks and the thread's own lifetime; a strip rides the connecting
  transport's own worker. Utilization is labelled shared thread activity over
  its sampled interval.
- Socket RTT is a per-five-tuple, per-incarnation series read from the
  writer's `transport.tcp`, never a pair.
- Requests get RTT and retransmit values only through a unique probe-join
  candidate whose samples overlap the transfer's own measured window
  (retransmits counted by their event type), labelled in the table.

#### eBPF events

eBPF events are placed only with a qualified time conversion. Enablement is
read from the writer's own `config.ebpf`, and the run's coverage is reported
disabled, partial or complete (zero events included).

#### Requests and what attaches to them

- Frontend arrival stays separate from the first observed record.
- A logical request is the consumer scheduler's request keyed by its process
  generation, request id and occurrence; two generations reusing one id stay
  two rows.
- Transports attach to their own request's row only: an unrelated request and
  a reused id never share.
- A Mooncake batch attaches once to each member request's row, with that
  member's own share of the batch's measured totals.
- The frontend's recorded parent edges fold its client, composed and engine
  ids into one row.
- Entries attaching to nothing are listed separately with the reason.

### Request timeline columns

The request timeline columns come from the summary's `timelines` (see "Request
timeline and decode stall attribution" in [Summarizing a run](analysis.md)),
never estimated:

- from the decode node's own timeline:
    - KV wait (`stall.waiting_for_kv_ns`);
    - decode admission (`intervals_ns.queued_to_admitted`);
    - the decode window (first token output to the finish);
    - that node's TTFT (its API entry to its first token output, only with an
      `api_arrival` basis);
- the prefill window (`intervals_ns.prefill_window`), measured on the
  producer's own clock, only through the row's one confirmed handoff join
  (`joins`) whose producer identity is not reused:
    - the producer scheduler it names (`producer_sources`, a `producer` or
      `both` scheduler);
    - the producer occurrence whose record sequences contain the outgoing
      handoff (`producer_handoff_sequence`).

#### How a row finds its scheduler occurrence

A row is a connector occurrence. Its scheduler occurrence is the timeline whose
`sequences` contain the row's own incoming handoff: the record sequence the
summary's request entry lists, so no join and no producer capture is needed.
The two numberings can differ, for example when a local run of the same ID
precedes the pull.

A row without a handoff is placed only when the scheduler ran that ID once.

#### The detail lane and the run header

The detail lane draws the decode node's phases:

- waiting for KV: load prepared to KV received, on the scheduler's clock;
- to the first token;
- decode: first token to finish, on the frontend's clock (`api.source`).

Each point is projected onto the reference clock; one that does not project is
not drawn. The plotted window covers the phases and the transfers.

A missing, repeated or ambiguous timeline, join or value leaves that value
unavailable, with its own reason. The run header counts, per field, the
displayed rows that carry it (a measured zero counts), and lists a field no
displayed row carries as unavailable.
