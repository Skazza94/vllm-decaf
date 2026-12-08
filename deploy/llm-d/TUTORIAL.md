# Tutorial: from an empty namespace to the request explorer

This walks a cluster through the manifests of this directory, one stage after
the other:

| Stage | What runs | What you get |
| :--- | :--- | :--- |
| [Serve](#2-serve-without-profiling) | `serving` | Disaggregated requests, vLLM's metrics. |
| [L1](#3-record-a-run-at-l1) | `l1` | Each request's handoff, transfers and timeline, in the request explorer. |
| [L2](#4-record-a-run-at-l2) | `l2` | L1, plus the transfer engine's own counters: the transport that carried the bytes, as measured. |
| [L3](#5-record-a-run-at-l3) | `profiling` | L1, plus what each pod's endpoint did: threads, interface, TCP connections, interrupts. |

Every command runs from the repository's root, with `kubectl` only. The
[README](README.md) is the reference for what each manifest does and how to
change it.

## What you need

- **A cluster** running Kubernetes 1.29 or newer (the pods use native
  sidecars), and `kubectl` access to it.
- **The image** `vllm:cpu-aisim` on the nodes, and **internet access from the
  pods**: see [Before you apply](README.md#before-you-apply).
- **CPU and memory.** As written there are two prefill and two decode pods of
  4 CPUs and up to 12 GiB each. No GPU.
- **A clone of this repository** where you run `kubectl`, with Python 3.11 or
  newer for the request explorer. It needs nothing installed.
- **For L3 only:** nodes whose kubelet runs the `static` CPU manager policy
  (see [that stage](#5-record-a-run-at-l3)).

## 1. The namespace and the router

```bash
kubectl create namespace decaf
kubectl label namespace decaf pod-security.kubernetes.io/enforce=privileged
```

The label is for the profiling stages, whose pods keep their recordings on
the node (a `hostPath` volume). A cluster that enforces no Pod Security level
does not need it.

The pods need an llm-d router in front. On a cluster without llm-d's gateway,
use the one of this directory:

```bash
kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/manifests.yaml
kubectl apply -n decaf -k deploy/llm-d/router
kubectl -n decaf rollout status deploy/llm-d-router
```

The rest of the tutorial sends requests to its `llm-d-router` Service. With
llm-d's gateway, point it at the `vllm-decaf` InferencePool and use the
gateway's address instead.

## 2. Serve without profiling

```bash
kubectl apply -n decaf -k deploy/llm-d/serving
kubectl -n decaf rollout status deploy/vllm-decaf-prefill deploy/vllm-decaf-decode
```

Send one request through the router, from a pod of the same image:

```bash
kubectl -n decaf run request -q --rm -i --restart=Never --image=vllm:cpu-aisim --command -- \
  curl -s http://llm-d-router/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-8B", "prompt": "Coffee without caffeine is", "max_tokens": 16}'
```

The reply has real usage counts and timing; its text is filler, because the
forward pass is simulated. To see that the request was disaggregated, read
where each decode pod's prompt tokens came from:

```bash
for pod in $(kubectl -n decaf get pods -l llm-d.ai/role=decode -o name); do
  kubectl -n decaf exec "$pod" -c vllm-decode -- \
    curl -s localhost:8200/metrics | grep 'by_source_total.*external_kv_transfer'
done
```

The decode pod that served the request counts its prompt tokens under
`source="external_kv_transfer"`: it pulled their KV cache from a prefill pod
instead of computing it. The other decode pod stays at 0.

### Send a workload

`deploy/llm-d/workload` is a Job that runs `vllm bench serve` against the
router: 64 requests of 256 prompt tokens and 32 output tokens, four at a time,
after a warm-up of 32 requests that is not measured.

```bash
kubectl apply -n decaf -k deploy/llm-d/workload
kubectl -n decaf wait --for=condition=complete job/vllm-decaf-workload --timeout=600s
kubectl -n decaf logs job/vllm-decaf-workload | sed -n '/Serving Benchmark Result/,$p'
kubectl -n decaf delete job/vllm-decaf-workload
```

The log ends with the benchmark's table: throughput, time to first token,
time per output token. They are what an H100 would give for this model, as
AISimulate prices each step, with the KV transfer's real time on your network
inside the time to first token.

A Job runs once, so it is deleted before it is applied again. To change the
workload, edit the arguments in `deploy/llm-d/workload/job.yaml`.

> **Warm-up.** Some costs are paid once and not per request: the first KV
> transfer between a prefill pod and a decode pod sets up their connection, and
> a server's first transfers can wait for the kernel to grow its process's
> file-descriptor table. Each is tens of milliseconds, enough to set the tail
> of 64 requests. The Job's `warm-up` container therefore sends 32 requests
> with prompts of their own before the measured run (its table is in
> `kubectl logs job/vllm-decaf-workload -c warm-up`). With more pods, raise its
> `--num-prompts` so that the router uses every prefill and decode pair. A
> profiled run records the warm-up's transfers too: they are the first ones of
> each recording.

> **Prompt size.** Keep prompts within 448 tokens with these manifests. NIXL's
> Mooncake backend moves at most 1024 pieces in one transfer, a prompt takes up
> to one for each of the model's 36 layers in each of its blocks, and the pods
> use 16-token blocks. A longer prompt can be answered with an error, depending
> on where its blocks lie in the cache. A larger `--block-size`, the same on
> both sides, raises the bound in proportion.

Stop the servers before the next stage:

```bash
kubectl delete -n decaf -k deploy/llm-d/serving
```

## 3. Record a run at L1

At L1 vLLM's own recorders write what the connectors do: each request's
handoff from prefill to decode, its transfers, and the clocks that put both
sides on one timeline. Nothing runs beside the servers.

**Name the run.** The prefill and decode pods record one run, under one ID.
Give each run a new UUID:

```bash
run_id=$(python3 -c 'import uuid; print(uuid.uuid4())')
sed -i.bak "s/run_id=.*/run_id=$run_id/" deploy/llm-d/l1/kustomization.yaml
rm deploy/llm-d/l1/kustomization.yaml.bak
```

**Start the pods and send the workload:**

```bash
kubectl apply -n decaf -k deploy/llm-d/l1
kubectl -n decaf rollout status deploy/vllm-decaf-prefill deploy/vllm-decaf-decode
kubectl apply -n decaf -k deploy/llm-d/workload
kubectl -n decaf wait --for=condition=complete job/vllm-decaf-workload --timeout=600s
kubectl -n decaf delete job/vllm-decaf-workload
```

**End the run**, decode first: as it closes, decode takes its last clock
calibration against prefill, which must still be there.

```bash
kubectl -n decaf delete deploy/vllm-decaf-decode
kubectl -n decaf wait --for=delete pod -l llm-d.ai/role=decode --timeout=180s
kubectl -n decaf delete deploy/vllm-decaf-prefill
kubectl -n decaf wait --for=delete pod -l llm-d.ai/role=prefill --timeout=180s
```

**Collect the recordings.** Each pod left its files on the node it ran on,
under `/var/lib/vllm-decaf/kvp`. `deploy/llm-d/recordings` puts one idle pod
on every node with that directory, to copy them out:

```bash
kubectl apply -n decaf -k deploy/llm-d/recordings
kubectl -n decaf rollout status daemonset/vllm-decaf-recordings
mkdir -p ~/decaf-runs/l1
for pod in $(kubectl -n decaf get pods -l app=vllm-decaf-recordings -o name); do
  kubectl -n decaf exec "$pod" -- tar -C /kvp -cf - . | tar -C ~/decaf-runs/l1 -xmf -
done
```

`~/decaf-runs/l1` now holds one directory for each pod of the run, whatever
node it came from.

**Open the request explorer:**

```bash
python3 tools/kv-profiler-viewer/viewer.py ~/decaf-runs/l1
```

It serves the page on `http://127.0.0.1:8321`, with no authentication. When
`kubectl` runs on another machine than your browser, forward the port
(`ssh -L 8321:localhost:8321 <that machine>`) rather than binding the viewer
to a public address. The page lists the run's requests, each with its
timeline from arrival to first token, the transfers that carried its KV cache
and the pair of pods they went between. Click a request: the panel under the
table says what stands out in it and shows where its time went, phase by
phase, from the prefill pod to the decode pod's first token. [Perfetto export and the request
explorer](../../docs/observability/kv_profiler/export.md) describes every
panel, and [Summarizing a run](../../docs/observability/kv_profiler/analysis.md)
the same data as tables.

**Remove the recordings from the nodes** once they are collected, with no
profiled pod running. Nothing else removes them, and the next run must not
find them:

```bash
for pod in $(kubectl -n decaf get pods -l app=vllm-decaf-recordings -o name); do
  kubectl -n decaf exec "$pod" -- find /kvp -mindepth 1 -delete
done
```

## 4. Record a run at L2

L2 is L1 with a [collector](../../docs/observability/kv_profiler/collector.md)
beside each server, as a sidecar of its pod. Every second it scrapes the
transfer engine's own counters (TENT's metrics, served inside the pod), so the
run also says which transport carried the bytes and how many, as the engine
counted them rather than as it was configured.

**Run it** as at L1, with the `l2` overlay. It builds on `l1`, so the run's
ID is set in the same file:

```bash
run_id=$(python3 -c 'import uuid; print(uuid.uuid4())')
sed -i.bak "s/run_id=.*/run_id=$run_id/" deploy/llm-d/l1/kustomization.yaml
rm deploy/llm-d/l1/kustomization.yaml.bak
kubectl apply -n decaf -k deploy/llm-d/l2
kubectl -n decaf rollout status deploy/vllm-decaf-prefill deploy/vllm-decaf-decode
kubectl apply -n decaf -k deploy/llm-d/workload
kubectl -n decaf wait --for=condition=complete job/vllm-decaf-workload --timeout=600s
kubectl -n decaf delete job/vllm-decaf-workload
```

A pod is Ready once its collector has taken its first scrape.

**End the run and collect it**, as at L1. Before each server is told to stop,
its collector takes a last scrape, so the counters cover the whole run: let
the workload finish first.

```bash
kubectl -n decaf delete deploy/vllm-decaf-decode
kubectl -n decaf wait --for=delete pod -l llm-d.ai/role=decode --timeout=180s
kubectl -n decaf delete deploy/vllm-decaf-prefill
kubectl -n decaf wait --for=delete pod -l llm-d.ai/role=prefill --timeout=180s

mkdir -p ~/decaf-runs/l2
for pod in $(kubectl -n decaf get pods -l app=vllm-decaf-recordings -o name); do
  kubectl -n decaf exec "$pod" -- tar -C /kvp -cf - . | tar -C ~/decaf-runs/l2 -xmf -
done
for pod in $(kubectl -n decaf get pods -l app=vllm-decaf-recordings -o name); do
  kubectl -n decaf exec "$pod" -- find /kvp -mindepth 1 -delete
done
```

**Open it** beside the L1 run. With several run directories the page has a
run switch:

```bash
python3 tools/kv-profiler-viewer/viewer.py ~/decaf-runs/l1 ~/decaf-runs/l2
```

In the L2 run the transport panel shows, for each worker, what its transfer
engine measured: the transport (`hp_tcp` as these manifests are written) and
the bytes it read or wrote.

The collector reads TENT's counters, so it fits the KV paths that run TENT:
NIXL over Mooncake (as written) and vLLM's `MooncakeConnector`. See
[the collector](README.md#the-collector-l2) in the README.

## 5. Record a run at L3

L3 is L1 with an [endpoint observer](../../docs/observability/kv_profiler/observer.md)
beside each server, as a sidecar of its pod. It samples what the server's
endpoint does while requests run: the serving threads' CPU, the pod's
interface, the servers' TCP connections, interrupts.

**Exclusive CPUs.** The observer refuses to share CPUs with the server it
measures. The nodes' kubelet must run the `static`
[CPU manager policy](https://kubernetes.io/docs/tasks/administer-cluster/cpu-management-policies/),
and the overlay does the rest: every container asks for whole CPUs, with
requests equal to limits. As written that is 5 CPUs for each prefill pod and 6
for each decode pod. Without the policy the observer does not start and the
pods never become Ready.

**Run it** as at L1, with the `profiling` overlay. It builds on `l1`, so the
run's ID is set in the same file:

```bash
run_id=$(python3 -c 'import uuid; print(uuid.uuid4())')
sed -i.bak "s/run_id=.*/run_id=$run_id/" deploy/llm-d/l1/kustomization.yaml
rm deploy/llm-d/l1/kustomization.yaml.bak
kubectl apply -n decaf -k deploy/llm-d/profiling
kubectl -n decaf rollout status deploy/vllm-decaf-prefill deploy/vllm-decaf-decode
```

A pod is Ready only while its observer is recording. If one stays not Ready,
its sidecar says why:

```bash
kubectl -n decaf get pods -l app=llm-d-pd
kubectl -n decaf logs <pod> -c kv-observer
```

**Send the workload, end the run and collect it**, as at L1. Ending takes
longer: each observer stops after its server.

```bash
kubectl apply -n decaf -k deploy/llm-d/workload
kubectl -n decaf wait --for=condition=complete job/vllm-decaf-workload --timeout=600s
kubectl -n decaf delete job/vllm-decaf-workload

kubectl -n decaf delete deploy/vllm-decaf-decode
kubectl -n decaf wait --for=delete pod -l llm-d.ai/role=decode --timeout=300s
kubectl -n decaf delete deploy/vllm-decaf-prefill
kubectl -n decaf wait --for=delete pod -l llm-d.ai/role=prefill --timeout=300s

mkdir -p ~/decaf-runs/l3
for pod in $(kubectl -n decaf get pods -l app=vllm-decaf-recordings -o name); do
  kubectl -n decaf exec "$pod" -- tar -C /kvp -cf - . | tar -C ~/decaf-runs/l3 -xmf -
done
for pod in $(kubectl -n decaf get pods -l app=vllm-decaf-recordings -o name); do
  kubectl -n decaf exec "$pod" -- find /kvp -mindepth 1 -delete
done
```

**Open the three runs:**

```bash
python3 tools/kv-profiler-viewer/viewer.py ~/decaf-runs/l1 ~/decaf-runs/l2 ~/decaf-runs/l3
```

The L3 run has what the L1 run has, and the observers' samples on the same
time axis: the CPU of the serving threads, each pod's interface, the TCP
connections between the pods and the interrupts' rates. Click a request: its
panel now also sets its two pods side by side over the samples that overlap
its transfer (the posting thread's CPU, the interface's bytes, the connections
to the other pod with their RTT and retransmissions), and names what stands
out among them. The observer samples four times a second, so for a transfer
shorter than a sample these figures describe the quarter of a second around
it. [The observer](README.md#the-observer-l3) in the README says what that
interval costs and how to change it.

L2 and L3 are independent of each other. To record both in one run, add the
collector to the `profiling` overlay: see
[the collector](README.md#the-collector-l2) in the README.

The observer can also record each TCP retransmission, reset and state change
as an event, with eBPF. That is off in the overlay, since it needs a built
package on every node and two capabilities: see
[eBPF events](README.md#ebpf-events-opt-in).

## 6. Clean up

```bash
kubectl delete namespace decaf
git checkout deploy/llm-d/l1/kustomization.yaml
```

The second command puts the run ID of the repository back.
