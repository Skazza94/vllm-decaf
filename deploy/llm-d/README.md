# vllm-decaf as llm-d's prefill and decode servers

The two model-server Deployments of a prefill/decode setup behind
[llm-d](https://llm-d.ai) v1.0, with vllm-decaf in place of GPU servers: real
vLLM with simulated compute. No GPU is requested.

```mermaid
flowchart LR
    C["Client"] --> R["llm-d router<br/>Gateway + endpoint picker"]
    R --> S
    subgraph DP["Decode pod"]
        S["llm-d<br/>Disaggregation sidecar"] -->|"2. generate"| D["vllm-decaf<br/>Decode"]
    end
    subgraph PP["Prefill pod"]
        P["vllm-decaf<br/>Prefill"]
    end
    S -->|"1. prompt pass"| P
    P ==>|"Real KV bytes<br/>NIXL over TCP"| D

    classDef serving fill:#f5ede4,stroke:#6f4e37,color:#35271e;
    classDef engine fill:#e7f2ea,stroke:#2d6a4f,color:#183c2c;
    classDef pod fill:none,stroke:#9a8c7c,stroke-dasharray:4 3,color:#6f4e37;
    class R,S serving;
    class P,D engine;
    class DP,PP pod;
```

| Path | Contents |
| :--- | :--- |
| `serving/prefill.yaml` | Prefill pods: vllm-decaf as the KV producer. |
| `serving/decode.yaml` | Decode pods: llm-d's disaggregation sidecar (unmodified) in front of vllm-decaf as the KV consumer. |
| `l1/` | The same pods with the [KV transfer profiler](../../docs/observability/kv_profiler/index.md) at L1: see [Profiling](#profiling). |
| `l2/` | L1 plus the profiler's transport metrics collector (L2) as a pod sidecar: see [Profiling](#profiling). |
| `profiling/` | L1 plus the profiler's endpoint observer (L3) as a pod sidecar: see [Profiling](#profiling). |
| `collector/` | The L2 collector as a kustomize component, which `l2` adds to `l1`. |
| `router/` | An optional in-cluster llm-d router (endpoint picker and Envoy) for clusters without llm-d's gateway: see [Without llm-d's gateway](#without-llm-ds-gateway). |
| `workload/` | A Job that sends a workload through the router with `vllm bench serve`, after a warm-up that is not measured. |
| `recordings/` | A DaemonSet that reaches the profiler's recordings on every node, to copy them out and remove them. |

New here? The [tutorial](TUTORIAL.md) walks a cluster from an empty namespace
to the request explorer's page, without profiling and then at each level.

What is real: vLLM's scheduling, metrics and KV cache on both sides, the
sidecar's two-step request, and the KV bytes that cross the pod network.
What is simulated: the forward pass, timed by AISimulate as an H100 would
run the published model.

## Before you apply

1. **The image.** Build `vllm:cpu-aisim` (see the repository README) and make
   it available to the cluster: load it into the nodes' container runtime, or
   push it to a registry the nodes can pull from and name it under `images:`
   in the `kustomization.yaml` of the directory you apply (`serving`, `l1`,
   `l2` or `profiling`). That one entry sets every vllm-decaf container, the
   profiler's sidecars included.
2. **Internet access from the pods**, or a Hugging Face mirror: each server
   downloads its model's configuration and tokenizer at startup (a few MB,
   never the weights).

## Deploy

```bash
kubectl apply -n <namespace> -k deploy/llm-d/serving
kubectl -n <namespace> rollout status deploy/vllm-decaf-prefill deploy/vllm-decaf-decode
```

Send a request through the router's gateway with model
`Qwen/Qwen3-8B`. The reply has real usage counts and timing; its text is
filler. To see that the request was disaggregated, look at where decode's
prompt tokens came from:

```bash
for pod in $(kubectl -n <namespace> get pods -l llm-d.ai/role=decode -o name); do
  kubectl -n <namespace> exec "$pod" -c vllm-decode -- \
    curl -s localhost:8200/metrics | grep 'by_source_total.*external_kv_transfer'
done
```

`source="external_kv_transfer"` counts the prompt tokens whose KV cache
decode pulled from a prefill pod instead of computing. There are two decode
pods: the one that served the request counts its prompt tokens, the other
stays at 0.

## Make it yours

- **Model and GPU.** Change the model name in both files and `gpu` in
  `--simulation-config` (`a100`, `h100`, `h200`, `b200`). The model must be
  one AISimulate times; see the supported list in the repository README. For
  a quick test without AISimulate, use the `vllm:cpu` image and
  `"timing": "linear"` with `timing_args`.
- **Sizes.** `--kv-cache-memory-bytes` is real host memory per pod: it holds
  the KV buffers. Set it, and the pods' memory, to what your nodes allow.
- **Replicas.** Scale the two Deployments independently.
- **A dedicated KV network.** These manifests move KV over the pod network.
  With a secondary network (Multus, say), point `VLLM_NIXL_SIDE_CHANNEL_HOST`,
  `NIXL_MOONCAKE_IP_ADDR` and the addresses in `MC_TENT_CONF` at the pod's
  address on it.
- **The KV connector.** See below.

## Changing the KV connector

As written, KV moves through vLLM's `NixlConnector` on NIXL's Mooncake
backend (Mooncake's transfer engine over TCP). The other TCP paths are a
few edits to **both** `serving/prefill.yaml` and `serving/decode.yaml`. The
profiling overlays take the server's arguments from those files and add the
profiler to their `--kv-transfer-config`, so nothing is repeated there:

| KV path | `--kv-transfer-config` | Environment | Sidecar |
| :--- | :--- | :--- | :--- |
| **NIXL over Mooncake** (as written) | `"kv_connector": "NixlConnector"`, `"backends": ["Mooncake"]` | as written | `--kv-connector=nixlv2` |
| **NIXL over UCX** | `"backends": ["UCX"], "rank_addresses": ["$(POD_IP)"]` | remove `MC_USE_TENT`, `MC_TENT_CONF`, `NIXL_MOONCAKE_IP_ADDR`; add `UCX_TLS=tcp,self` | unchanged |
| **NIXL over libfabric** | `"backends": ["LIBFABRIC"], "rank_addresses": ["$(POD_IP)"]` | remove the same three; add `FI_PROVIDER=tcp`, `FI_ADDR_FORMAT=FI_SOCKADDR_IN`, `FI_PREFER_SYSCONFIG=0` | unchanged |
| **vLLM's `MooncakeConnector`** | `"kv_connector": "MooncakeConnector"`, `"kv_connector_extra_config": {"mooncake_protocol": "tcp"}` | remove `VLLM_NIXL_SIDE_CHANNEL_HOST`, `NIXL_MOONCAKE_IP_ADDR`; add `VLLM_MOONCAKE_BOOTSTRAP_PORT=8998` | `--kv-connector=mooncake --mooncake-bootstrap-port=8998` |

`kv_role` and `kv_buffer_device` stay as they are. Kubernetes expands
`$(POD_IP)` inside `args` as it does inside `env`, so `rank_addresses` can
name the pod's address directly; UCX and libfabric bind to the interface
that holds it.

## Profiling

Three overlays add the [KV transfer profiler](../../docs/observability/kv_profiler/index.md)
to the same pods, in place of `serving`:

| Overlay | What it records |
| :--- | :--- |
| `l1` | L1: vLLM's own recorders (requests, transfers, peer clocks), nothing beside the servers. |
| `l2` | L2: `l1`, plus a collector beside each server that scrapes the transfer engine's own counters (the transport that carried the bytes, as measured). |
| `profiling` | L3: `l1`, plus an endpoint observer beside each server (its interface, the servers' TCP sockets, the serving threads' CPU, interrupts). |

```bash
kubectl apply -n <namespace> -k deploy/llm-d/profiling   # or l1, or l2
```

**One run per P/D pair.** The prefill and decode pods record one run, so their
recordings join: the `kvp-run` ConfigMap's `run_id`, a UUID set in the
`kustomization.yaml` of `l1` (which `l2` and `profiling` build on).

**A new run.** The ConfigMap's name is a hash of its content, so applying a new
run ID changes both pod templates and would restart prefill and decode
together. Decode must stop first (see *Ending a run*), so:

1. End the run in progress: delete the decode Deployment and wait for its pods
   to be gone.
2. Set the new UUID and apply the overlay again: decode is created on the new
   run and prefill rolls out to it.
3. Wait for both rollouts before sending the next workload.

```bash
kubectl -n <namespace> delete deploy/vllm-decaf-decode --wait
kubectl apply -n <namespace> -k deploy/llm-d/profiling   # with the new run_id
kubectl -n <namespace> rollout status deploy/vllm-decaf-prefill deploy/vllm-decaf-decode
```

**Closing on termination.** At vLLM's default `--shutdown-timeout 0` the
engine-core process, which holds the scheduler and worker recorders, is
force-killed on SIGTERM before they close. The `l1` overlay gives it a cleanup
grace (`VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`, 30 s), and its container exits
only once vLLM's whole process group, the recorders' writers included, has
exited. The pod's `terminationGracePeriodSeconds` covers it: 60 s in `l1` (and
`l2`, whose collector's last scrape comes first, within 15 s), and
120 s in `profiling`, where the observer sidecar is stopped after the server
and has its own 60 s (`stop_grace_s`). Raise them together.

**Ending a run.** Delete the decode Deployment first and the prefill one after
its pods are gone: decode takes its end clock calibration against prefill's
clocks as it closes. Deleted together, the mappings keep their start anchors
only (drift unknown).

**Where it goes.** Each pod keeps its files on its node after the pod is gone,
under `/var/lib/vllm-decaf/kvp/<pod UID>/`:

- `profiles/gen-<start>/<run ID>/` holds the L1 recordings. Each start of the
  vLLM container (a restart included) records into a generation of its own, so
  recordings never mix.
- `collector/start-*/` holds the collector's captures (`l2`), one per start
  of a collector.
- `observer/attempt-*/` holds the observer's captures (`profiling`), one per
  start of its sidecar.

Any volume that outlives the pod can replace the `hostPath`, for example a
PersistentVolumeClaim per replica.

- A `hostPath` volume needs a namespace whose Pod Security level allows it
  (`privileged`; `baseline` and `restricted` refuse the pod).
- Nothing removes or bounds these files: each run and each restart adds a
  directory on the node's disk. Remove them when they have been collected.

**Looking at a run.** Gather the pods' directories of one run, from every
node, into one directory, and open it with the
[request explorer](../../docs/observability/kv_profiler/export.md#browse-a-run-in-the-request-explorer-viewer).
`deploy/llm-d/recordings` reaches the nodes' directories with `kubectl` only;
the [tutorial](TUTORIAL.md#3-record-a-run-at-l1) has the commands. The decode
pods may run on different nodes: their clocks are brought onto one.

### The collector (L2)

`l2` adds the profiler's [transport metrics collector](../../docs/observability/kv_profiler/collector.md)
to each pod as a native sidecar (`kv-collector`), and turns on the transfer
engine's metrics in the server, on the pod's loopback address. The collector
scrapes them from outside the server, every second (`KVC_INTERVAL_S`).

- **Start:** it starts before vLLM without holding it back, waits for the
  engine's metrics, then starts the collector.
- **Readiness:** the pod is Ready, and routed to, once the collector has
  taken its first scrape.
- **Termination:** Kubernetes stops a sidecar after the server, too late for
  the collector, whose last scrape needs the server's metrics. So the server
  container has a pre-stop hook: it asks the collector for its last scrape
  and waits for it (15 s at most) before the server is told to stop. The
  counters then cover what the server moved until that moment: let the
  workload finish before ending a run.
- **Restarts:** a server that Kubernetes restarts goes through the same
  hook: its collector ends, and a new one starts in a directory of its own
  when the metrics answer again. A server that exits by itself runs no hook:
  its collector goes on, and its capture records the scrapes that failed
  meanwhile, and a counter that starts again as a discontinuity.

**What it reads.** TENT's counters, so the KV paths that run TENT: NIXL over
Mooncake (as written) and vLLM's `MooncakeConnector`. With NIXL over UCX or
libfabric, or with Mooncake's classic engine (`"mooncake_engine": "classic"`),
there is no TENT: the collector would wait for metrics that never come and the
pod would not become Ready.

**The targets it expects.** `collector/targets-<side>.json` lists one target
for each rank of the pod, by the port its transfer engine serves its metrics
on: the base port (9100 here) plus the rank's place in the pod, its
data-parallel rank times the tensor-parallel size plus its tensor-parallel
rank. As written there is one rank. When the server's arguments change,
change the targets with them.

**With L3.** The collector is a kustomize component (`collector/`), so it
also fits the `profiling` overlay. Add it to
`deploy/llm-d/profiling/kustomization.yaml`:

```yaml
components:
- ../collector
```

Its container asks for a fraction of a CPU, with requests equal to limits:
the pod keeps its Guaranteed QoS and the collector takes no exclusive CPU.

### The observer (L3)

**The observer** (`profiling`) is a native sidecar (`kv-observer`): an init
container with `restartPolicy: Always`, in the pod's network namespace and, with
`shareProcessNamespace: true`, its PID namespace.

- **Start:** it starts before vLLM without holding it back, finds the vLLM
  start whose frontend, scheduler and worker recorders are running, and starts
  the observer.
- **Readiness:** the pod is Ready, and routed to, only while the observer is.
  If the observer fails or stalls, the sidecar exits nonzero and Kubernetes
  restarts it.
- **Termination:** within `stop_grace_s` (and the pod's
  `terminationGracePeriodSeconds`), the sidecar withdraws readiness at once.
  It waits for vLLM's processes to exit, the serving parent included, and
  their recordings to close. A process whose status it cannot read is never
  taken as exited. It then stops the observer, within the same deadline, and
  records its exit.

Check an attempt with the same image's observer, by path, so it imports neither
vLLM nor Torch (the attempt's `config.json` names its generation):

```bash
python /opt/venv/lib/python3.12/site-packages/vllm/kv_profiling/probe.py \
  --check-capture <attempt> --core-dir <its generation>
```

**The layout it expects.** The observer waits for exactly the recorders named
under `expected` in `observer-<side>.json`, and the pod is not Ready until they
are all running. As written they are those of one API server and one engine of
one rank. When the server's arguments change, change them with it:

| `expected` | Count |
| :--- | :--- |
| `frontend` | API server processes (`--api-server-count`; one per data-parallel rank with `--data-parallel-multi-port-external-lb`). |
| `scheduler` | Engines in the pod: its data-parallel ranks (1 without data parallelism). |
| `worker` | Ranks in the pod: tensor-parallel size times its data-parallel ranks. |

A pod that stays not Ready with a healthy server is usually this: when its
startup timeout passes, the sidecar's log names the recorders it expected and
those it found (`kubectl logs <pod> -c kv-observer`).

Requirements of the observer:

- **CPUs of its own.** The observer refuses to share CPUs with the server it
  measures, so the pods need exclusive CPUs: the kubelet's `static` CPU manager
  policy, and Guaranteed pods with whole CPUs. The overlay sets requests equal
  to limits, integer CPUs, in every container. Without them the observer does
  not start, and the pod never becomes Ready.
- **Interrupts.** The overlay measures the pod's `eth0`, a virtual interface
  (`irq_policy: virtual_not_applicable`). For a physical interface (a dedicated
  KV network), verify its interrupt placement and set `operator_verified`.
- **TCP sockets.** The overlay samples the sockets vLLM's scheduler and
  workers own (`"tcp": {"owned_sockets": true}` in `observer-<side>.json`),
  found at runtime: no address is configured, it needs no privilege, and the
  frontend's HTTP connections are never included (unless the frontend runs in
  the same process as a scheduler or worker, which the records say). Remove
  `tcp` from the probes and from `required` to leave them out.

**How often it samples, and what that costs.** `interval_s` in
`observer-<side>.json` is the time between two samples of the interface, the
threads and the interrupts: a quarter of a second as written. The sockets are
read once per discovery scan, `discovery_interval_s`, a quarter of a second
unless set: an `interval_s` below it gives finer samples of everything but the
sockets, so lower both to see the sockets more often. The
[probe options](../../docs/observability/kv_profiler/observer.md#probe-options)
give the accepted values.

A shorter interval costs two things, both in proportion to it:

- **CPU, on the observer's own CPU.** It samples outside the transfer path and
  shares no CPU with the server, so the cost is the load on that one CPU. Each
  capture says what it was: every sample writes a `probe_resource` row with the
  CPU time the observer has used since it started (`cpu_s`, over `elapsed_ns`)
  and the samples it has skipped because one ran past the next one's time
  (`observation_gaps`). Check them after changing the interval: a CPU share
  that leaves the observer little room, or any gap, means the interval is too
  short for that pod.
- **The size of the capture.** A sample writes its rows whether or not requests
  are running, one of them per owned socket, so the capture grows with the time
  the pod is up, the sampling rate and the number of connections.

**A deployment left running.** A capture holds 256 MiB unless `output_bytes`
says otherwise. When one is full the observer closes it and continues in a new
one, without restarting and with the pod Ready throughout. It never deletes a
capture: the recording is whole from the pod's start. Each attempt directory
then holds several captures, which the capture check and the request explorer
read as one recording.
[Rotation](../../docs/observability/kv_profiler/observer.md#rotation) has the
details.

> **Watch the node's disk.** Nothing limits what a recording takes: it grows
> for as long as the pod runs, and with these manifests it is written to the
> node's own disk (the `hostPath`). When that disk is full the observer cannot
> write and exits: the pod is no longer Ready, its `kv-observer` container
> keeps restarting and failing (its log says the observer exited and how much
> space is left, then `No space left on device`), and a node short of disk
> evicts pods. Before leaving a deployment running, measure how fast its
> captures grow (the size of the one being written over the time it has been
> open), and give the recordings a volume sized for the time you mean to
> record, sample less often (larger `interval_s` and `discovery_interval_s`),
> or collect and remove the closed captures as you go.

### eBPF events (opt-in)

The observer can also record TCP retransmits, resets and state changes with its
eBPF collector. It is off in the overlay; turning it on takes three changes, on
nodes whose kernel has BTF (Linux 5.15 or newer):

1. **The built package.** Build the artifacts with `tools/kv-profiler-ebpf/build.sh`
   (in its tooling image), then make them available on each node, for example at
   `/opt/kv-profiler-ebpf`.
2. **Privileges and the mount** in the `kv-observer` container:
   ```yaml
   securityContext:
     allowPrivilegeEscalation: false
     capabilities:
       add: [BPF, PERFMON]
   volumeMounts:
   - name: kv-profiler-ebpf
     mountPath: /opt/kv-profiler-ebpf
     readOnly: true
   ```
   with a `hostPath` volume `kv-profiler-ebpf` of that directory. Nothing broader
   is needed, never `CAP_SYS_ADMIN`.
3. **The probe settings** in `observer-<side>.json`. Add `"ebpf"` to `required`,
   and:
   ```json
   "ebpf": {"enabled": true, "privileged_opt_in": true,
            "mode": "tcp_tracepoints", "artifacts": "/opt/kv-profiler-ebpf"}
   ```
   It records the events of the sockets vLLM's scheduler and workers own (found
   at runtime, by socket cookie), never by address, so nothing about the pod's
   addresses is configured, with a shared network namespace too.

## Without llm-d's gateway

`deploy/llm-d/router` is an in-cluster llm-d router for a cluster that has no
Gateway implementation serving InferencePools. llm-d's endpoint picker and Envoy
run in one pod, with the configuration of llm-d v1.0's P/D guide, and the picker
finds the pods through an InferencePool. It needs the InferencePool CRD of the
release the picker is built against:

```bash
kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/manifests.yaml
kubectl apply -n <namespace> -k deploy/llm-d/router
```

Send requests to the `llm-d-router` Service on port 80. With llm-d's gateway
installed, point it at the `vllm-decaf` InferencePool instead.
