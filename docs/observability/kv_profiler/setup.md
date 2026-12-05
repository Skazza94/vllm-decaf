# Setting up the profiler

This page covers what a host and its containers need before the profiler can
record, the configuration options, and how peer clocks are aligned.

## Requirements

- Linux tmpfs and GIL-enabled CPython.
- The native recorder extension, `vllm._kv_profiler`, built into the installed
  `vllm` package (see [Building the native recorder](#building-the-native-recorder)).
- Room in `shared_dir` for one ring per recorder (see
  [Shared memory](#shared-memory)).

## Building the native recorder

The normal vLLM build compiles the `_kv_profiler` extension. It is built on
its own and is not needed to serve: a toolchain that cannot build it (it is
C++20) leaves it out with a warning, and the rest of the build goes on.

A `VLLM_USE_PRECOMPILED=1` install takes the extension from the wheel when the
wheel has it. The upstream wheel has none: build just this standalone target
instead.

An enabled profiler without the extension fails at startup with an error that
prints the build commands for its own interpreter and prefix. To work them out
yourself:

- The extension installs into `<prefix>/vllm`, so the prefix is the directory
  that holds the `vllm` package the service imports: the source tree for an
  editable install, `site-packages` otherwise.
- Run the service's interpreter in the service's environment from the source
  tree. `-P` keeps the current directory off the import path, so the source
  tree's `vllm` is not picked up by mistake.

```console
python="$PWD/.venv/bin/python"  # the service's interpreter, absolute (not resolved)
prefix=$("$python" -P -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')
cmake -S csrc/kv_profiler -B build/kv-profiler \
  -DPython_EXECUTABLE="$python" -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build build/kv-profiler
cmake --install build/kv-profiler
```

## Shared memory

Each recorder (every scheduler, worker and API-server frontend) allocates its
ring in `shared_dir` (`/dev/shm` by default) when the profiler starts: 20.25 MiB
at the default sizes. One process can hold several: with one rank, the
engine-core process holds both the scheduler's and the worker's.

Docker's default `/dev/shm` (64 MB) holds three, fewer than a tensor-parallel
server opens. Give containers a larger one (`docker run --shm-size`) or lower
`ring_records`. Without room, the server fails at startup with an error that
names the directory, its free space and the size each recorder needs.

## Configuration

The profiler reads `kv_connector_extra_config["network_profiler"]` on each
instance. An unknown key or an invalid value is refused when the connector is
built.

| Option | Default | Meaning |
| --- | --- | --- |
| `level` | `off` | `off`, `l1` or `l3`. `off` starts no helper and imports no native recorder |
| `run_id` | none | A UUID shared by every instance of the run; required at `l1` and `l3` |
| `output_dir` | none | Where captures are written, under `<output_dir>/<run id>/<process id>/`; required at `l1` and `l3` |
| `shared_dir` | `/dev/shm` | Absolute directory holding each process's ring |
| `ring_records` | 65536 | Ring capacity in 128-byte records; a power of two from 2 to 2^20 |
| `id_slots` | 65536 | Distinct identities one recorder remembers at a time (see [Sizing for a run](#sizing-for-a-run)); a power of two from 2 to 65536 |
| `handle_slots` | 4096 | Transfer handles open at once; a power of two from 2 to 65536 |
| `id_bytes` | 8 MiB | Identity storage, 1 byte to 64 MiB |
| `batch_records` | 256 | Records the sink reads per batch, 1..4096 |
| `flush` | `background` | `background` drains the ring while the run serves; `end` drains only at close (see [Library internals](internals.md)) |
| `shutdown_timeout_s` | 2 | Each recorder's close deadline, in (0, 10] seconds |
| `step_window_s` | 1.0 | Length of the step rollup windows, [0, 60] seconds; 0 disables the rollups |
| `clock` | true | Whether clock servers start and peers are calibrated |
| `clock_port_offset` | 1000 | NIXL: added to the connector's side-channel port to give the clock server's port, 1..65535 (Mooncake's clock servers take an ephemeral port) |
| `clock_samples` | 7 | Exchanges per calibration, 1..32 |
| `clock_max_peers` | 64 | Bound on the calibrated peer table, 1..256 |
| `clock_end_budget_s` | 2 | Budget for the end calibration at shutdown, in (0, 10] seconds, capped by `shutdown_timeout_s` |
| `clock_discovery_s` | 30 | Mooncake consumer: how long a remote engine's advertised clock endpoint is looked up (with backoff, off the request path) before the peer fails, in (0, 600] seconds |
| `inflight_cap` | none | Mooncake: bound on generations open at once (a write batch is one), 1..`handle_slots`; none is 1024 or `handle_slots`, whichever is smaller |
| `context` | `{}` | Caller metadata copied into each recorder's metadata, at most 1 KiB as JSON (checked at startup in every process; the adapters add their own fields beside it) |
| `probes` | `{}` | L3 endpoint probes; only at `l3` (see [Endpoint observer](observer.md)) |

The native mapping (ring, identity slots, identity storage and handle slots)
rejects a total above 256 MiB.

### Sizing for a run

A recorder writes each request, engine and peer ID to its capture once and
refers to it by number after that. It remembers at most `id_slots` of them at a
time, in `id_bytes` of storage.

| Recorder | Identities per request |
| --- | --- |
| Scheduler, worker | about 2 (the request and the peer's request) |
| Frontend | about 5 (header, base, parent, item and engine IDs) |

When the table or its storage fills, the recorder starts it again empty: no
event is lost, and an identity named after that is written to the capture once
more (the readers treat both definitions as one identity). `id_restarts` in
the capture's closing statistics counts how often that happened. A run of any
length fits; a larger table only saves the repeated definitions.

An event whose own identities do not fit an empty table is dropped
(`drop_ids`): the capture is reported as lost, and the summary adds an
`identity_table_too_small` problem. That needs `id_slots` below 4 or `id_bytes`
below the identities' bytes (up to 3 identities of up to 512 bytes each).

With `flush="end"` a capture also holds at most `ring_records` records per
process, all written when the recorder closes: keep the ring small enough to
drain inside `shutdown_timeout_s`.

## Clocks

Each recording process timestamps with its own monotonic clock. To put the
prefill and decode instances on one timeline, a consumer measures each peer's
clock against its own over a separate TCP exchange.

- `ClockServer` is a separately started helper, and `measure_peer` performs
  bounded exchanges over its own TCP socket. They do not touch a connector
  protocol.
- The connector adapters start the servers and measure the peers (see
  [Connector adapters](connectors.md)); the library itself has no automatic
  discovery or connection hook.
- Use the recorder metadata's `clock_id` as the local generation when starting
  its `ClockServer` and measuring peers.
- Helpers exit when their parent disappears.

### Calibration

- Frames are in network byte order: a 56-byte PROBE and a 104-byte REPLY
  (version 2).
- Seven samples by default retain t1/t2/t3/t4 and both clock generations.
- The sample with the minimum network RTT is selected; the raw RTT is retained
  as the sample's uncertainty.
- Persist `ClockMapping.from_samples(start, end).to_json()`, including all
  samples.
- A missing end calibration means the drift is unknown.
- A generation change is rejected.
- Failed exchanges produce no mapping; they must remain unaligned.

### Listening and failures

A clock server listens on the family its host resolves to (an IPv6 literal
listens on IPv6 only). A wildcard host listens dual-stack where the host
supports it, and on IPv4 otherwise.

A server that cannot listen or start (an occupied port, an address the host
does not have) leaves only the clock unavailable: the recorder runs.
`profiler.json` reports `clock.server` with:

- its `state`;
- its `family` (`ipv4`, `ipv6` or `dual`);
- the `fallback` reason of a wildcard that listens on IPv4 only;
- the error of an unavailable one.

A port past 65535 (a side-channel port plus the offset, for example) is refused
with its value on both ends, never wrapped. Port 0 asks for an ephemeral one.

A reply names its server's engine (a digest of its ID), and a consumer accepts
only the engine it asked for. A peer whose server is unavailable, even when
another server of the run answers on its port, is recorded as failed with the
reason in `calibration.json` (`detail`) and stays unaligned.

### Projection

Projection uses integer differences and rational arithmetic before converting
to trace microseconds. Linear drift interpolation is an estimate, not a bound on
arbitrary mid-run clock changes or network asymmetry.

### Several calibrating schedulers

A run is analyzed on one reference clock: a consumer scheduler's. Each
consumer scheduler calibrates its own clock against the producers it received
from, so a run with data parallelism on the consumer, or with several consumer
instances, has calibrations of several local clocks. The summary, the export
and the request explorer form one clock group from all of them. Clocks of one
clock domain (same boot, time namespace and clock source: processes of one
host) are one clock.

- **Schedulers of the reference's domain.** Any of them maps a peer onto the
  reference. Per peer the best mapping is used: one with an end anchor first,
  then the reference's own, then the lowest clock ID.
- **Schedulers of another domain** (consumer instances on different hosts).
  Their clocks come onto the reference through a clock both sides know:
    - a clock of their host that the reference already maps (a producer
      running beside them): nothing more is needed;
    - else a peer they calibrated against that is on the reference: their own
      mapping of it is read backwards, then the reference's forwards.

    Peers only they calibrated against follow through them.
- **A scheduler with no such clock** shares no calibrated peer with the
  reference, directly or through other schedulers. Its domain stays unaligned
  (never shifted by a guess), and the summary reports a
  `clock_domain_unaligned` problem for it.

A time that crosses several mappings carries the sum of their uncertainties.
Its drift is known only when every mapping has an end anchor, and it is
extrapolated when any of them extrapolates it.
