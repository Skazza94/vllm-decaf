# Transport metrics collector (L2)

The L2 collector scrapes a transport's Prometheus counters from outside the
serving processes and records them next to the profiler's own captures. Use it
when you want to know what a worker moved over each transport (TENT's
`/metrics`), or to read NIXL's built-in telemetry.

## Run the collector

```console
python <vllm>/kv_profiling/collector.py --run-id <UUID> --output-dir <dir> --manifest <targets.json>
```

`<vllm>` is the file's path in the source tree or the installed package. The
collector imports nothing outside the standard library, so it runs without
Torch or the rest of vLLM. `python -m vllm.kv_profiling.collector` is not the
supported form, because it imports the whole `vllm` package first.

It scrapes each target's Prometheus endpoint (TENT's `/metrics`) from outside
the serving processes, with the standard library only, and writes:

- `<dir>/<run id>/<process id>/events.jsonl`
- `profiler.json`

### Start, stop and exit status

- The collector takes an initial scrape at start.
- On SIGTERM or a stop file, it takes one final scrape before it exits. So the
  orchestrator must stop it after the workload and before the engine's metrics
  server goes away.
- The terminal record says whether every scrape was complete; the exit status
  is 3 when it was not.
- Its CPU and the target's `/metrics` cost are not zero, and the collector
  does not measure them itself: whoever runs it accounts for them (the e2e
  harness counts its CPU as a helper of its own kind).

On Kubernetes, `deploy/llm-d/l2` in the repository runs it as a sidecar of
each pod, with this ordering kept by a pre-stop hook of the server.

## Targets and endpoints

Endpoints are IP literals. A hostname makes the target unavailable with that
reason, because a name lookup cannot be interrupted and would leave work behind
every scrape.

A target without an explicit endpoint is resolved from its own recorded
configuration as TENT's loader resolves it: its defaults, the environment's
overrides as TENT parses them, then the `MC_TENT_CONF` file's values. It is
validated as TENT validates it, never from the collector's environment. The
same resolution records each worker's own endpoint at open.

These make the target unavailable, with a reason:

- unreadable or ambiguous ownership;
- disabled metrics;
- a configuration TENT refuses.

## What it records

Two record kinds are reserved for collector JSONL. The native recorder kinds,
its ABI and the endpoint-probe kinds 22-24 are unchanged.

| Kind | Name | Contents |
| --- | --- | --- |
| 25 | `transport_metrics` | By `transport`: bytes written and read, write and read request counts, the registered-buffer gauge. |
| 26 | `transport_metrics_failures` | Transport attempts and attempt failures by `transport` and `operation`; task failures by `transport` and `reason`. |

The two kinds are different label partitions of the source:

- Every record carries its own `labels` and typed `fields` with units.
- A field the page did not serve is `null` and listed in `missing`
  (unavailable, never zero).
- No transport-wide value is copied into another partition.

### What one scrape's records share

The two kinds of one scrape share:

- the sample ID;
- the target (engine ID, role, rank, endpoint, process ID and pid where the
  manifest gives them);
- the reset generation;
- the scrape's begin and end.

Every record has its own sequence.

### Failed scrapes and counter resets

A page that fails or parses incompletely gives missing rows for that half
only, with `partial: true` and the reason. A series served twice on one page
is counted (`duplicate_series`) and makes the sample partial: which value is
meant is unknown.

A target whose page is served whole but never holds a series of its source's
families, in any scrape of the capture, was not observed (another service on
the port, or metrics that are off): its status is `no_series_served` and the
capture is not complete. Scrapes that come before its first series are not a
gap, and series under labels this collector does not know count as served
(their fields are unavailable).

A counter that decreases is a discontinuity and starts a new reset generation
(not a claim that the engine restarted). All records of one sample, of both
kinds, carry one reset generation: a discontinuity in any series moves it once,
and each record keeps its own `discontinuity` flag.

### In a trace

In a trace, each target, label set and reset generation is its own counter
track (numeric fields only). The sample's identity and completeness are on an
instant event beside it.

## Bounds

Bounds are fixed and validated:

- response bytes;
- series examined;
- labels and label size;
- targets;
- retained output bytes: records past the cap are dropped and counted as loss;
  the terminal record always lands;
- the counter history kept between scrapes (`max_history` series, least
  recently seen out first): a series seen again after an eviction has
  `baseline: "unavailable"` and the capture says `history_evicted`;
- a total deadline per scrape that covers connecting, the headers and every
  piece of the body (a peer sending a byte at a time cannot extend it);
- the startup budget;
- the shutdown budget: it starts when stop is seen and covers a scrape in
  progress and the final pass together.

## The collector in the e2e harness

In the end-to-end harness (`tools/e2e`), a run's optional `collector` key
starts one collector on each server node. It runs inside the node's container
(TENT's metrics server listens on the node's loopback), with a manifest of the
node's ranks and the repository's `collector.py` copied in as it is.

### When it starts and stops

- It starts after every server and the router answer, and before the
  harness's own first TENT scrape.
- It is stopped (its stop file) after the workload and the harness's last
  scrape, and before any server: its final scrape needs the metrics servers.

### What the harness checks

Its capture is copied to `collector/<node>/` and checked:

- the terminal record and the summary say complete;
- the collector finished on its own;
- every rank has a first and a last sample;
- no counter went backwards;
- each counter's change between them equals the harness's own scrape of the
  same rank (both record kinds).

Any miss is a problem of the run's verdict.

The collector is not a service of the run: the harness's server filters leave
it alone, and its CPU is counted as a helper of its own kind (`collector_s`).

### Mooncake runs

The same harness turns the Mooncake adapter on with the run's `profiler` key
(L1 or L3, any data-parallel size; at L3 each endpoint's observer as under
NIXL, see [L3 endpoint observer](observer.md)). Both servers get one run ID and
nothing else: the clocks are served and advertised as described in
[Connector adapters](connectors.md).

The run is refused before any server starts when the prefill engines would be
more clock peers than the profiler's default `clock_max_peers` (64).

The verdict works from the captures alone:

- Every prefill engine a decode scheduler handed off from (its recorded
  handoffs) calibrates once, `ok`, against that engine's TP0/PP0 worker clock
  (that capture's `clock_id`, served and advertised), with a mapping file of
  the same run and clock pair.
- A calibration of an engine it never handed off from fails too.
- So does a handoff whose peer its capture's dictionary does not resolve.

The servers are stopped as under NIXL (decode first, so the clock servers are
alive for the end calibration) before the profile directories are copied.

#### Comparing batches with TENT counters

With `collector` as well, a producer rank's batches and its TENT counters are
both recorded, so they can be compared:

- the batches' bytes should equal the collector's write bytes;
- TENT's requests (it merges adjacent descriptors of a batch) should be at
  most the batches' descriptors.

No tool makes this comparison; the harness checks the TENT counters against
the bytes it moved.

## NIXL's built-in telemetry (L2 source `nixl`)

A collector target with `source: "nixl"` reads NIXL's own telemetry instead of
TENT's counters. Use it to see per-process NIXL transfer counts, bytes and
times for a NIXL deployment.

### How it reads NIXL's telemetry

It reads through NIXL's multi-process Prometheus exporter (`prometheus_mp`, a
beta exporter in the NIXL release the harness was built against): one
aggregated endpoint a node serves every NIXL agent of that node.

The servers are given these and nothing else:

- `NIXL_TELEMETRY_EXPORTER=prometheus_mp`;
- a private `NIXL_TELEMETRY_MULTIPROC_DIR` (tmpfs);
- a port on the node's loopback.

vLLM's NIXL connector already requests telemetry from every agent (a
discarding sink without an exporter). So the exporter only adds accumulation,
an endpoint and the scrapes.

### What it records

Two further collector-only record kinds; the native recorder and kinds 22-26
are unchanged.

| Kind | Name | Contents |
| --- | --- | --- |
| 27 | `nixl_telemetry` | Per exporting process, cumulative: `tx_bytes`, `rx_bytes`, `tx_requests`, `rx_requests`, `xfer_time_us`, `xfer_post_time_us`, `memory_registered_bytes`, `memory_deregistered_bytes`. |
| 28 | `nixl_telemetry_events` | `events_dropped` at NIXL's producer-side staging queue, and `errors` by `status`. |

- Every record keeps the full series labels (`hostname`, `agent_name`, `pid`,
  `agent_instance`, `local_rank` when exported). `agent_name` is a UUID in vLLM
  and encodes no rank.
- A field the page did not serve is `null`.
- The last-operation gauges, the histogram buckets and the HTTP server's own
  families are not recorded.

### What it cannot show

- NIXL counts only what an initiator completes: a prefill worker reports
  registration and no transfers.
- Nothing is attributed per peer, backend or request.
- `errors` are the errors NIXL reports, not every failure, since some early
  returns bypass its error telemetry.

### Boundary requests

NIXL exports asynchronously (a flush every 100 ms), so a successful scrape does
not show that every completed transfer has reached its counters. The collector
therefore answers **boundary requests**:

1. An orchestrator drops `<id>.json` (`{"name": "baseline"}` or `"final"`) in
   `--boundary-dir`.
2. The collector scrapes a pass that began after it noticed the file.
3. It appends a `boundary` record (never changing an earlier one) naming the
   pass's sample IDs, its begin and end instants and each target's
   completeness.

A request noticed before the final scrape is answered by it. A request file
that does not parse is read again for half a second (a writer that is not
atomic is still writing it) before it is counted invalid; one that parses and
is not a request is counted at once.

### How the harness validates NIXL telemetry

The harness enables it with `collector: {nixl_telemetry: true}`, for any NIXL
backend and data-parallel size (`tent: false` for a backend without TENT). It
uses the boundary requests as follows.

**Inventory.** From the node's process titles, parents and start ticks, it
expects one agent for each (DP rank, TP rank):

- the engine process when TP x DP is 1 (vLLM's uniprocess executor);
- otherwise each `EngineCore_DP<d>` engine's worker children, one per TP rank,
  a worker joining its DP rank through its parent.

Ranks are numbered on the node as DP rank by TP rank, the order of the step
logs. An agent is identified by its whole label set (hostname, `agent_name`,
`pid`, `agent_instance`, `local_rank` when present), and the node's own
hostname is part of the inventory.

**Baseline.** The first boundary sample whose agents equal the inventory
exactly, with:

- every field and every error series served;
- a positive registration (at least the rank's allocated KV bytes);
- values equal to the harness's own scrape taken right after.

It is bounded, and a failure aborts the run.

**Final.** With the servers and the collector alive, after the counters have
been unchanged for 0.5 s over samples that began after the workload, and still
in agreement with the inventory and the step logs: one more boundary sample,
equal to the stable stretch and to the harness's own scrape, with the same
processes (pid and start ticks) as at the baseline. A timeout or a mismatch is
recorded and fails the validation.

**Checks against what moved.** Per decode rank, over the two boundary samples,
with zero tolerance:

- receive requests and bytes equal the step log's transfers;
- the transfer and post times equal the sums of the logged durations, each
  converted back to integer microseconds;
- transmit is zero;
- nothing dropped;
- no served error moved;
- registration unchanged.

A prefill rank's counters do not move.

#### Fine print: boundaries and rechecks

Equal values during quiescence establish a common accounting boundary, not
simultaneous reads. Both reads' instants are kept
(`collector/<node>/boundaries.json`).

A saved run is judged again from the raw capture, never from a stored outcome,
also at the saved-run entry point (`harness recheck`). The recheck requires:

- the request, the pass, the sample and the harness's own read in order;
- the final stretch made of real consecutive complete samples (at least three,
  spanning 0.5 s, begun after the workload's last step in the step logs), with
  unchanged counters equal to the selected final sample's.

`harness recheck` reads TENT's saved evidence only where TENT applies.

## Comparing NIXL telemetry configurations

For a latency comparison of NIXL telemetry configurations, the harness has
`server.nixl_telemetry_arm` (NIXL connector). The exporter arm is
`collector.nixl_telemetry`.

| Arm | Selected by | What it sets |
| --- | --- | --- |
| `default` | `server.nixl_telemetry_arm` | vLLM's own configuration (the collect-only sink). |
| `emissions_disabled` | `server.nixl_telemetry_arm` | Sets `NIXL_TELEMETRY_ENABLED_METRICS` to a token that matches none of NIXL's event names, so no event is emitted or enqueued. The timers, the per-transfer statistics and the idle flush infrastructure remain. |
| The exporter arm | `collector.nixl_telemetry` | The `prometheus_mp` exporter, as above. |

`NIXL_TELEMETRY_ENABLE=0` is not an option: without telemetry the connector's
per-transfer statistics raise, and every completed transfer is handled as a
failure.

Each arm sets what it needs and clears every other `NIXL_TELEMETRY_*`
variable. The run's verdict checks:

- the servers' environment;
- that no endpoint answers;
- that the per-transfer statistics are intact;
- that no server log shows a telemetry failure.

It reports the dropped-event count as unavailable (the collect-only sink
discards that record too): only the exporter arm measures it.

## Latency workload options

Latency comparisons use two workload options of the harness.

| Option | What it does |
| --- | --- |
| `workload.percentiles` | Reports the benchmark's p50/p95/p99 of TTFT, TPOT, ITL and end-to-end latency without `measure`'s per-node CPU samplers, so that nothing extra runs in any arm. |
| `workload.monitor` | Runs a small contamination monitor around the client's whole benchmark command. |

### The contamination monitor

The measured CPUs are those the topology's own containers may run on: the union
of their cgroups' effective CPU sets, read at the start. The monitor is one
stdlib process, on a CPU outside them when the harness is allowed one
(otherwise among them, its own small use counted as foreign). At each interval
it reads the per-CPU lines of `/proc/stat` and the `cpu.stat` of those
containers' cgroups, each reading with its own begin and end instants. It never
scans `/proc` per process.

- Nothing names a CPU or a cgroup layout: a container's cgroup is the one the
  kernel reports for it in the unified (v2) hierarchy, whatever the runtime's
  cgroup driver. A host on cgroup v1 gives *unknown*.
- The interval is one second up to a few tens of measured CPUs and longer
  above. A reading's tick quantization grows with the CPUs, and a sample must
  stay decidable against its threshold.
- The measured CPUs, the sampler's CPU and the interval are saved with the
  judgement (`monitor/judgement.json`, `monitor/sampler.json`).

The *foreign busy* time of an interval is the user, nice and system time of
the measured CPUs minus the owned cgroups' user and system time. Interrupt and
softirq time are reported, never counted: the run's own KV traffic produces it
and the cgroups do not account it.

#### Judgement

The judgement's thresholds are:

- mean foreign busy above 0.20 CPU;
- any one sample above 0.75 CPU;
- a throttled owned cgroup.

The judgement is saved with its raw samples (`monitor/`, `bench-window.json`)
and re-derived from them by readers, never taken from the stored status.

#### Bounds: exceeded, clear or unknown

The two readings are taken at slightly different instants and `/proc/stat` is
quantized in ticks. So every interval carries a bound: the owned capacity times
the reading mismatch at both ends, plus the ticks.

| Result | When |
| --- | --- |
| *exceeded* | The estimate minus the bound is over the threshold. |
| *clear* | The estimate plus the bound is under the threshold. |
| *unknown* | Otherwise. Unknown never makes a run clean. |

These are *unknown* as well:

- accounting that is inconsistent beyond its own bound;
- a reset or missing counter;
- a measured CPU that is absent;
- a gap above three sampling intervals;
- many slow reads;
- samples that do not bracket both ends of the client's benchmark;
- owned cgroups that are not disjoint, that were not found, whose identities
  changed between the two ends, or whose effective CPU sets are empty.

#### Fine print: strict evidence

The evidence is admitted strictly. Nothing is sorted or dropped to repair a
recording. Each of these is *unknown*:

- a record that cannot be parsed or is truncated;
- a missing, duplicate or out-of-order sequence entry;
- invalid or backwards read instants;
- a counter of any single CPU or cgroup that falls between two readings. It is
  checked one counter at a time before anything is summed, so a fall offset by
  another counter's rise is found;
- an ownership snapshot that is invalid on its own (each snapshot is validated
  separately: non-empty, disjoint cgroups that were found, non-empty effective
  CPU sets);
- an ownership snapshot that differs from the other (a changed id, start
  instant, cgroup path or effective CPU assignment).

The sampler's shutdown is evidence too (`monitor/sampler.json`: started, exit
status, whether it had to be killed, whether it was reaped). A non-zero exit, a
forced kill or no record is *unknown*. A sampler whose starter is gone exits by
itself.

The window, both ownership snapshots, the sampler's termination and the
judgement are saved even when the benchmark raises or Docker stops answering.
