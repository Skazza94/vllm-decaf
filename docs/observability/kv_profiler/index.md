# KV transfer profiler

The KV transfer profiler records what happens to each request's KV cache
between a prefill and a decode instance: the handoff, the handshake, every
transfer, the notifications and the failures, with clocks aligned across
instances. It is experimental.

The NIXL pull connector, the Mooncake connector and the frontend attach to it.
Without `kv_connector_extra_config["network_profiler"]` the serving processes
start no profiler helpers and record no events.

## Levels

| Level | What it records | How to enable it |
| --- | --- | --- |
| L1 | Connector events: handoffs, handshakes, transfers, notifications, failures, request identities, step timelines, peer clocks | `network_profiler.level: l1` on both instances ([connector adapters](connectors.md)) |
| L2 | Transport counters from TENT's `/metrics` or NIXL's telemetry exporter, scraped from outside the serving processes | The separate [transport metrics collector](collector.md), run beside the serving instances with the same run ID |
| L3 | L1, plus endpoint observations: TCP sockets, network interfaces, RDMA ports and queue pairs, threads, interrupts, optional TCP eBPF events | `network_profiler.level: l3` with a `probes` object, and an external [endpoint observer](observer.md) |

## Quick start

1. Make sure the native recorder is built and the containers have room in
   `/dev/shm` ([setup](setup.md)).
2. Enable the profiler on the prefill and the decode instance with the same run
   ID:

    ```json
    {"kv_connector_extra_config": {"network_profiler": {
      "level": "l1", "run_id": "<UUID shared by P and D>", "output_dir": "/profiles"}}}
    ```

3. Serve the workload, then stop the servers, giving every recorder time to
   close. vLLM's default `--shutdown-timeout 0` kills the processes before they
   do:
    - set `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` above the profiler's close
      deadlines, for the engine-core process's recorders (see
      [Engine shutdown](connectors.md#engine-shutdown));
    - with several API server processes (data parallelism launches one per DP
      rank by default), also start the server with a positive
      `--shutdown-timeout`, for the frontend recorders (see
      [Shutdown with data parallelism](connectors.md#shutdown-with-data-parallelism)).

    Each recorder writes its own capture under
    `<output_dir>/<run id>/<process id>/`.
4. Analyze the captures:
    - `python -m vllm.kv_profiling.summary` for per-request and per-transfer
      tables ([summarizing a run](analysis.md));
    - `python -m vllm.kv_profiling.perfetto` on the captures' `events.jsonl`
      files, with `--output-dir`, for a trace to open in Perfetto, and `tools/kv-profiler-viewer` to explore requests in a browser
      ([Perfetto export and the request explorer](export.md)).

On Kubernetes behind llm-d, `deploy/llm-d/TUTORIAL.md` in the repository walks
the same steps with the manifests of that directory, at L1, L2 and L3.

## Guide

| Page | Read it for |
| --- | --- |
| [Setup](setup.md) | Build requirements, shared memory, configuration options, clocks |
| [Connector adapters (L1)](connectors.md) | What the NIXL and Mooncake adapters record |
| [Transport metrics collector (L2)](collector.md) | Scraping transport counters, NIXL's built-in telemetry |
| [Endpoint observer (L3)](observer.md) | Deploying the observer, what it samples, eBPF events |
| [Summarizing a run](analysis.md) | The offline summary, request timelines, decode stall attribution |
| [Transport derivation](transport.md) | How each transfer's transport is proven, and from what evidence |
| [Perfetto export and the request explorer](export.md) | Traces and the viewer |
| [Library internals](internals.md) | The recorder's API, publication and loss, the sink and shutdown |

## Overhead

Overhead was measured with two-node serving A/Bs of one workload, profiler off
against on: the NIXL pull connector at concurrency one, with a CPU-simulated
model. Each check compares a 95% bound on latency or throughput with a fixed
limit.

- **L1, default `flush="background"`, UCX/TCP:**
    - Within their limits: p99 time to first token, mean time per output token,
      and mean and p99 inter-token latency.
    - Not within them: the bounds for throughput, mean time to first token, and
      mean and p99 end-to-end latency, though all four point estimates favored
      L1. Variation among the profiler-off runs accounted for most of that
      uncertainty.
- **`flush="end"`, UCX/TCP:**
    - L2 was within every limit.
    - L1 (with the request timelines) and L3 were within the throughput and
      mean-latency limits, not the p99 time to first token and p99 end-to-end
      ones.
- **`flush="end"`, UCX/RDMA:** L1, L2 and L3 together were within every limit.
- **eBPF**, L3 in both arms over UCX/TCP, with the earlier address-based event
  selection:
    - Within their limits: throughput, every mean latency and p99 inter-token
      latency.
    - Not within them: p99 time to first token and p99 end-to-end latency.
      Host-wide tracing also exceeded the p99 end-to-end limit.
    - The owned-socket selection that replaced the address lists was not
      measured.

## Limitations

- **Overhead** is measured only for the workload above: not for the Mooncake
  connector, other concurrencies or GPU serving. GPU execution is untested.
- **No per-transfer network attribution:** TCP sockets and RDMA queue pairs are
  never matched exactly to individual transfers; joins with them are candidates.
- **eBPF** covers TCP tracepoints only. There is no per-transfer or per-RDMA-work
  request tracing; RDMA is observed through port counters and queue-pair
  snapshots.
- **No network emulation:** the profiler observes the network, never shapes it.
- **The e2e harness** runs and profiles TCP transports only.

## What the tests cover

The focused core tests use real recorder mappings, native publishers, helper
processes, files and loopback sockets. They cover publication, loss,
contention, wrap, retirement, failure and recovery, and clock and export
semantics.

They do not validate:

- connector attachment, forwarding through vectorcall and ordinary calls, or
  data transfer: the connector and harness tests cover attachment and
  transfers;
- native stats serialization under an observer;
- overhead: only the serving A/B above covers it, for its tested workload.

No connector behavior or pairing is changed by the core library.
