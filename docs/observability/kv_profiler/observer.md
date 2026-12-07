# Endpoint observer (L3)

L3 runs an external observer process beside each endpoint (a prefill or decode
server). While L1 records the connectors' transfers, the observer samples the
endpoint's owned TCP sockets, interfaces, RDMA ports, threads and interrupts.
This page covers what L3 adds, how to enable and deploy it, what it records,
how to read its captures, and the opt-in eBPF events.

## What L3 adds over L1

L3 is a superset of L1. Use it when you want the endpoint's network and CPU
state next to the transfers L1 records.

- **L1 included:** L3 includes the L1 connector instrumentation (the NIXL pull
  and Mooncake adapters, see [Connector adapters](connectors.md)) and declares
  an external observer.
- **Off by default.**
- **Out of the transfer path:** sampling, JSON formatting and kernel queries run
  in a separate endpoint process, never in a transfer callback. The native L1
  ring ABI and transfer metrics are unchanged.
- **Observation only:** no intermediate-network observation or packet
  modification occurs.
- **Related sources:** transport metrics come from the separate L2 collector
  (see [Transport metrics collector](collector.md)). eBPF is an opt-in
  collector of this observer, validated live (see
  [Opt-in TCP eBPF events](#opt-in-tcp-ebpf-events)); its overhead is described
  in the [overview](index.md).

## Enabling L3

Set `network_profiler.level: l3`, use the same run UUID as L1, and add a
`probes` object. Interface names and RDMA `{device, port}` entries are explicit
endpoint allowlists. An unknown key is refused.

### Probe options

| Key | Default | Accepted |
| --- | --- | --- |
| `interval_s`, `slow_interval_s` | 1, 5 | seconds, 0.1..3600 |
| `tcp` | `{}` (off) | `owned_sockets: true`, optional `local_ports`, `peer_ports`, `exclude_ports` (each at most 64 ports, 1..65535) |
| `discovery_interval_s` | 0.25 | seconds, 0.05..10; a sample records the owned sockets as the latest scan read them, so they are never sampled more often than this |
| `interfaces` | `[]` | at most eight names of `[A-Za-z0-9_.-]` (not `.` or `..`) |
| `driver_statistics` | false | needs `interfaces` |
| `rdma_ports` | `[]` | at most eight `{device, port}`, port 1..255 |
| `rdma_required_families` | `["counters"]` | a non-empty subset of `counters`, `hw_counters` |
| `qp` | false | needs `rdma_ports` |
| `threads`, `interrupts` | false | booleans |
| `max_threads` | 256 | 1..1024 |
| `max_sockets` | 1024 | 1..1024 (it can only be lowered) |
| `queue_rows` | 4096 | 1..65536; a TCP sample queues one row per owned socket, so keep it above `max_sockets` |
| `output_bytes` | 256 MiB | 4096 bytes..1 GiB; the size of one capture, after which the observer continues in a new one and keeps the full one ([Rotation](#rotation)) |
| `ebpf` | `{}` (off) | see [Opt-in TCP eBPF events](#opt-in-tcp-ebpf-events); disabled, only `enabled: false` |
| `required` | `[]` | enabled sources among `ebpf`, `tcp`, `netdev`, `driver`, `rdma`, `qp`, `threads`, `interrupts` |

### Example

For example, the probe settings for a TCP endpoint might be:

```json
{
  "interval_s": 1,
  "slow_interval_s": 5,
  "tcp": {"owned_sockets": true},
  "interfaces": ["eth0"],
  "required": ["tcp", "netdev"]
}
```

Replace the interface with the actual endpoint's. The owned sockets are all of
the scheduler's and workers': the KV transport, its side channels and, on a
Mooncake prefill engine's TP0 worker, its bootstrap server and clock.

### Required sources

`required` names enabled sources (`ebpf`, `tcp`, `netdev`, `driver`, `rdma`,
`qp`, `threads`, `interrupts`). Declare requirements before a capture:
unsupported optional sources stay visible as unavailable; failures of required
sources invalidate that capture.

- **TCP:** a required TCP source fails only when a full socket lacks
  `TCP_INFO` (see [Request and time-wait sockets](#request-and-time-wait-sockets)).
- **RDMA:** for required RDMA observation, `rdma_required_families` explicitly
  names the required counter directories: `counters` (default), `hw_counters`,
  or both. At least one actual counter must be readable in each required
  family. A `lifespan` value is refresh configuration and cannot satisfy
  counter coverage. Optional vendor families remain reported as unavailable
  without invalidating another family.
- **eBPF:** required-source behavior is `required: [ebpf]` (see
  [Readiness, clean runs and loss](#readiness-clean-runs-and-loss)).

## What the observer samples

This section describes the sources with their own sampling rules: owned TCP
sockets, threads and interrupts. How to read every source, interfaces and RDMA
included, is in [Reading the captures](#reading-the-captures).

### TCP sockets: owned-socket selection

TCP sampling (`tcp: {"owned_sockets": true}`; `tcp: {}` is off) takes the
`TCP_INFO` of the sockets the endpoint's connector processes own, never an
address. There are no address selectors; the optional `local_ports`,
`peer_ports` and `exclude_ports` only narrow it.

A socket is identified by its network namespace and kernel cookie, unique per
boot and never reused. So a frontend reusing a worker's address tuple is
another socket.

#### How ownership is discovered

Every `discovery_interval_s` (whenever TCP sampling or eBPF is enabled) the
observer:

1. reads the fd tables of the inventory's processes that host a scheduler or
   worker, once per process whatever number of recorders it hosts, each
   recorder identity verified on its own against its frozen start ticks and
   namespaces;
2. takes one bounded `sock_diag` dump of the namespace's TCP sockets (with
   `TCP_INFO`, which sampling reads from);
3. reads those fd tables again.

A socket is owned when a process held it in both reads with the same verified
scheduler or worker identity in both.

- **Frontends:** a frontend process owns none, so its HTTP connections are
  never selected, even between the same addresses. A process that hosts a
  frontend as well as a scheduler or worker owns its frontend's sockets too,
  which cannot be told apart (`frontend_colocated` in the record).
- **Other holders:** other processes holding a socket are recorded, read last on
  a best-effort budget. A socket held by more than one process is `shared`.
- **Interfaces:** owned sockets span every interface of the namespace, loopback
  included (`loopback` in each record). The selection is by owner, never by
  interface.

#### Ownership records

Each change is a `socket_ownership` record. An admission never changes once
recorded.

| Record | Meaning |
| --- | --- |
| `admitted` | An admission ID, the socket, its owners' recorder identities and its other holders, as lists that split like any long row |
| `removed` | The socket is gone, its owner unreadable, in other namespaces, or exited |
| `reversioned` | Its verified owner identities (in full) or its holders changed, so a new process generation under the same PID is another owner: a new admission with `supersedes` takes over, and the old record stays as it was for late events |
| `suspended` | The admission is suspended by an incomplete scan (below) |

#### Sampled socket rows

Each sampled socket row is one observation, timed by its dump's own interval.
It carries `selection`: its cookie, admission (whose record names the owners),
owner roles and count. A socket that opens and closes between two scans is never
observed.

#### Request and time-wait sockets

The kernel reports request sockets (`SYN_RECV`, timer 1) and time-wait sockets
(`FIN_WAIT2` or `TIME_WAIT` after close, timer 3) as compact records: inode 0
and no `TCP_INFO` (at most `INET_DIAG_MARK`, for a reader with
`CAP_NET_ADMIN`). With no inode they have no owner, so they are never admitted
or sampled, and the discovery dump does not ask for the `SYN_RECV` and
`TIME_WAIT` states: a namespace holding many of them does not use up a scan.
One the kernel still returns (a time-wait socket in `FIN_WAIT2`) is classified
(`record: time_wait`, `tcp_info_expected: false`) and skipped. A required TCP
source fails only when a full socket lacks `TCP_INFO`.

#### Incomplete scans and owner changes

- A scan whose owner reads, dump or record construction did not finish within
  its bounds admits nothing and suspends every admission until a complete scan
  confirms it again (under a new admission).
- An owner confirmed to have exited (gone, a zombie, or another process under
  its PID), before or during an fd read, is retired, as in an orderly shutdown.
- An owner with its frozen start ticks but other namespaces, for now, holds
  nothing until they match again (it is not retired).
- That owner, an owner that is alive but unreadable, and an incomplete scan fail
  the TCP source.
- Every scan is bounded (/proc entries and processes, fds per process, all fds,
  sockets, and time) and reported (`discovery`). Discovery runs on a fixed
  schedule whose skipped periods are counted.

### Threads

`threads: true` samples every thread of the endpoint's serving processes (each
process in the recorder inventory, and the owner) from `/proc/<pid>/task/*`.
Per thread it reads these cumulative kernel counters (rates are the reader's):

- the thread name and the CPU it last ran on;
- user and system CPU ticks;
- the scheduler's time on CPU and time runnable but waiting for a CPU
  (`schedstat`), and timeslices;
- voluntary and involuntary context switches.

Thread IDs match the `tid` of L1 records, so a transfer can be read beside the
CPU and scheduling of the thread that posted it.

#### Missing and changing threads

- A kernel without schedstats reports those fields as `null`, never zero, and
  names the file under the thread's `unavailable`.
- Each process and thread is read through its own `/proc` directory, so one
  sample never mixes two processes or two threads that reused an ID.
- A serving process that exited (or whose PID now belongs to another process) is
  reported as `exited`, not as a failure. Threads that exit mid-sample are
  counted in `vanished_between_reads`. An empty task listing is confirmed
  through the pinned process: an exit is `exited`.
- Threads that cannot be read (permissions) are counted in `unreadable`, and
  thread files that exist but cannot be read in `unreadable_files`. Both are
  source failures (`coverage_problem`), while the threads that were read are
  kept.
- At most `max_threads` threads per process are read; `truncated` says when more
  exist.

### Interrupts

`interrupts: true` samples, per CPU ID (as the file headers name them, so
offline CPUs do not shift counts):

- the interrupts of the configured interfaces and RDMA devices: their MSI
  interrupts listed in sysfs, read from `/proc/interrupts`, busiest CPU first;
- the host's `NET_RX` and `NET_TX` softirqs (`/proc/softirqs`).

Both files are host-wide, not per namespace.

#### Masked files and missing coverage

Some container runtimes mask `/proc/interrupts` (an empty file). The interrupts
are then read from `/sys/kernel/irq/<irq>/per_cpu_count` (one count per CPU ID)
and `source` says which was read. An empty `/proc/softirqs`, or a masked
`/proc/interrupts` without `/sys/kernel/irq`, is a source failure that says so.

An interface with no MSI list, or an empty one (virtual or not PCI), is listed
as unavailable. Missing coverage is a source failure, beside the counters that
were read:

- a configured device that does not exist (`absent`);
- an interrupt sysfs lists that `/proc/interrupts` lacks (at most 32 in
  `missing`, with the exact `missing_count` and `missing_truncated`);
- an MSI list that exists but cannot be read (`unreadable`);
- a missing network softirq;
- a row that does not match its CPU header.

### Large observations

An observation too large for one probe row (16 KiB) is split into several rows:
the items of its lists, taken as one sequence, are halved as often as needed.
Each row's `slices` gives, per list, the `[start, end, total]` range it carries
(possibly empty); every item is in exactly one row.

## Deploying the observer

The observer runs as its own process beside the server. You can launch it
directly, run it as a sidecar, or let the e2e harness launch it.

### Endpoint requirements

- **Namespaces:** share the endpoint network and PID namespaces.
- **sysfs:** interface counters are read from `/sys/class/net`, which shows the
  network namespace it was mounted in. A sidecar container has its own mount;
  a process that only joined the namespace does not, and an interface whose
  index there is not this namespace's is refused, not read as the endpoint's.
- **CPU isolation:** mandatory for all probe configurations, including
  netdev-only and RDMA-only. The observer's `cpus` must be disjoint from the
  serving CPUs (see the config fields below).
- **IRQs:** check physical IRQ affinities externally; the observer never retunes
  them.

Every live serving process and thread in the inventory is checked by PID
generation and affinity at each sample. Overlap or unverified placement
invalidates the capture independently of optional fd-ownership permissions.
These are placement snapshots; transient activity between polls is not proven.

### Running the observer directly

Locate the installed `vllm/kv_profiling/probe.py` with `importlib.metadata` or
the installation manifest. Run it by absolute file path to avoid importing
vLLM/Torch in the observer:

```console
.venv/bin/python /installed/vllm/kv_profiling/probe.py --config config.json
```

There is one launch form: the launcher names how many recorders of each role
the endpoint has, and the observer finds them and the process to follow itself.
The config (the harness and the sidecar write it as `config.json` in the
observer's directory, which `--check-capture` reads back) has the following
runtime fields in addition to `probes`:

| Field | Meaning |
|---|---|
| `run_id`, `endpoint`, `role` | Shared run UUID, endpoint ID, `prefill` or `decode` |
| `expected` | Recorders per role, `{"frontend": n, "scheduler": n, "worker": n}`: one of each per DP rank and TP rank as the server runs them, at least one frontend |
| `cpus` | Nonempty observer CPU list: within the observer's own affinity, disjoint from the serving CPUs |
| `irq_policy` | `operator_verified` or `virtual_not_applicable` |
| `input_dir`, `output_dir` | Read-only L1 root and separate probe output (not inside the input) |
| `stop_file`, `endpoint_complete_file` | Stop and child-closure paths |
| `owner_exit_grace_s` | Optional: how long after the owner's exit the controller's completion notice is awaited, (0, 600] seconds, default 2 |
| `package_sha256` | Optional: the SHA-256 of the observer package (`observer.pyz`) run; a mismatch refuses to start, and `--check-capture` then checks the package |

A config that supplies `inventory`, `owner_pid` or `owner_start` is refused.

| Exit code | Meaning |
| --- | --- |
| 0 | Complete capture |
| 1 | Error: the launch config was refused |
| 2 | Incomplete capture |

### How the observer finds its endpoint

The observer discovers its endpoint from the L1 recorders' opening metadata in
`input_dir`, without transfer-path I/O:

- the recorders must be exactly the `expected` ones, each carrying a KV role of
  the configured side (`kv_producer` for prefill, `kv_consumer` for decode,
  `kv_both` for either);
- the owner is the single frontend's process, or, with several API servers,
  their one common parent, each read from the observer's own `/proc`.

Before it is ready, it freezes in its capture the inventory, the owner, the
evidence for the owner (each frontend's parent as read) and the digest of the
observer code that ran (`code_sha256`).

- `--check-capture` checks the owner against that evidence and the code against
  its own.
- `--code-digest` prints the digest of the observer code it runs, as captures
  record it.
- `--inventory <profiles-root> --run-id <UUID>` prints what it would find.

#### The capture inventory

The observer freezes the identities of **every** expected frontend, scheduler
and worker capture on that endpoint when it starts, and refuses any other set.
A collector's or another observer's capture recorded in the same directory is
not one of them and is left aside.
The harness expects one frontend per local DP rank, one scheduler per local
engine and one worker per local rank.

- Unknown, extra, missing or identity-mismatched captures cannot close
  successfully.
- Both the native event stream's terminal/loss state and its matching manifest
  are required; a manifest alone is insufficient.
- PID start ticks, namespace identities, engine and rank are validated before
  optional fd ownership reads.
- If the kernel refuses a process's namespace links (it holds capabilities the
  observer lacks, or is not dumpable), the error names the path, the errno and
  both causes.

### Starting and stopping

1. Start the observer before admitting workload and wait for its manifest's
   `ready`.
2. After child/L1 completion, the controller writes the endpoint completion
   file, `{"run_id": "<UUID>", "endpoint": "<ID>", "children_closed": true}`,
   then creates `stop_file`.
3. The observer independently checks the L1 manifests, samples once more and
   flushes.
4. The controller must also collect the observer's exit/timeout status, and kill
   only its own observer after the shutdown deadline. Whatever launched and
   reaped the observer publishes its exit record (see
   [Recording the exit](#recording-the-exit-exitjson)).

These cannot yield a complete capture:

- unconfirmed owner exit;
- signal termination;
- incomplete child captures;
- required-source failures;
- queue loss;
- missed ticks.

#### Shutdown fine print

Owner exit is not proof of worker/helper closure: the observer allows a bounded
controller notification interval (`owner_exit_grace_s`, 2 s by default), then
marks a timeout incomplete. Kernel driver I/O can outlast user-space deadlines.
Observer failure never signals or stops the server.

### Rotation

A capture holds at most `output_bytes`. An observer left running does not end
there: when its capture has no room left for another pass and its closing rows,
it closes that capture and continues in a new one, in the same process and
without leaving readiness.

- **Each capture reads on its own.** A new capture has its own `process_id` and
  clock ID and its own counters (samples, gaps, failures, CPU time). It opens
  with a discovery scan and a sample, so the sockets owned at that moment are
  admitted again under its own admission IDs, and no row of it refers to an
  earlier capture.
- **They follow one another.** The metadata's `rotation` gives the capture's
  `index` among its observer's (0 for the first) and the `previous` capture's
  process ID. A capture closed for a
  rotation ends with `reason: "rotated"` and names the next one (`rotated_to`).
  It is complete when it lost and missed nothing. Only the observer's last
  capture ends with the shutdown described above.
- **Nothing is deleted.** Every capture stays where it was written, so the
  recording is whole from the observer's first sample, and it grows for as
  long as the observer runs: one `output_bytes` per rotation (and, with eBPF
  events, each capture's collector files). The recorders' L1 captures are not
  rotated.
- **Between two captures.** The time a rotation takes lies between the last
  sample of one capture and the first of the next, and is a gap of neither:
  closing one file and opening another. With eBPF events the collector is
  stopped with its capture and a new one is loaded and attached for the next,
  so the TCP events in between are not recorded.

The writer still refuses any row past `output_bytes`: an observer whose single
pass does not fit in half a capture can reach it, and exits with the reason on
its standard error.

!!! warning "Watch the disk"
    The observer never limits what a recording takes: the volume it writes to
    is yours to size and to empty.

    - **How fast it grows.** A sample writes its rows whether or not requests
      are running, one of them per owned socket, so the rate depends on the
      sampling intervals and on the number of connections and threads, not on
      the load. Measure it on your deployment: the size of the capture being
      written (`events.jsonl`) over the time it has been open.
    - **When the volume is full.** The observer cannot write, so it ends with
      an error and its last capture is incomplete; the captures closed before
      it are whole. As a [sidecar](#running-it-as-a-sidecar), the pod leaves
      readiness at once while the server keeps running, the sidecar exits
      nonzero and says on its standard error that the observer exited and how
      much space its volume has left, and each restart of the sidecar fails
      (`No space left on device`) for as long as the volume is full. Whatever
      else writes to that volume fails with it, the recorders' L1 captures
      included, and a volume on a node's own disk (a `hostPath`) puts the node
      under disk pressure, where Kubernetes evicts pods.
    - **What to do.** Size the volume for the time you mean to record, sample
      less often (larger `interval_s` and `discovery_interval_s`), or move
      the closed captures to another volume as you go: gathered again in one
      attempt directory, they check as one recording. A capture still being
      written is the observer's: leave it alone.

### Running it as a sidecar

`--sidecar SETTINGS --run-id <UUID> --endpoint <ID>` runs the launcher itself
beside the server: a container of the server's pod, or any process that shares
its namespaces. `deploy/llm-d/profiling` runs it as a Kubernetes native sidecar.

`SETTINGS` holds:

| Setting | Default | Meaning |
| --- | --- | --- |
| `probes`, `role`, `expected`, `irq_policy` | required | As in the observer config |
| `profiles_dir` | required | Where the serving generations' L1 captures are found |
| `observer_root` | required | Holds one directory per attempt and the `ready` file |
| `cpus` | the sidecar's own affinity | Observer CPU list |
| `startup_timeout_s` | 900 | Startup deadline |
| `stop_grace_s` | 25 | Shutdown budget |

Each start is a fresh attempt in its own directory under `observer_root`, so
markers from an earlier attempt never apply. The sidecar runs in two phases.

1. **Startup, within one deadline (`startup_timeout_s`):**
    - It finds the serving generation whose expected recorders are all running,
      without holding the server back. That is `profiles_dir` itself, or one
      directory per serving start beneath it, earlier ones left as they are.
    - It then starts the observer from the same entry point, and writes
      `observer_root/ready` (the attempt's path) once the observer is ready, for
      a readiness probe.
    - An observer that fails, or is not ready by the deadline, makes the
      sidecar exit nonzero.

    An observer that ends on its own later, while the server runs, takes the
    pod out of readiness the same way as a shutdown, and the sidecar exits
    nonzero with the observer's exit code and the space left on its volume on
    its standard error.
2. **Shutdown, on SIGTERM or the server's exit:**
    - It removes `ready` at once.
    - Then, within `stop_grace_s`, which it also gives the observer as its
      owner-exit wait (`owner_exit_grace_s`), it waits for every frozen serving
      process to exit and its L1 capture to close. The processes include the
      owner (with several API servers, their parent), and a process whose
      status cannot be read is never taken as exited. A quarter of the budget,
      at most 5 s, is kept for stopping the observer.
    - It writes the completion file (`children_closed` only if both held),
      creates the stop file, reaps the observer by the deadline or kills it
      (`timed_out`), and publishes its exit record.
    - Termination during startup cancels the attempt; it is not a timeout.

The attempt directory is then checked with
`--check-capture <attempt> --core-dir <generation>` (its `config.json` names the
generation). The check exits 0 for a complete capture and 2 otherwise.

### Recording the exit (`exit.json`)

Whatever launched the observer and reaped it publishes its exit record,
`exit.json`, in the observer's directory. Use `--record-exit DIRECTORY` with the
fields as JSON on stdin, or the same function from the package. For example:

```console
echo '{"run_id": "<UUID>", "endpoint": "decode0", "process_id": "<capture process ID>",
       "exit_code": 0, "launcher": "my-launcher"}' |
  python observer.pyz --record-exit <observer directory>
```

| Field | Default on stdin | Meaning |
| --- | --- | --- |
| `schema` | may be omitted (it is written) | 1 |
| `run_id`, `endpoint` | | The run and endpoint |
| `process_id` | | The observer capture's own (after rotations, that of the capture it was writing: the highest `rotation` among the manifests), so a record from an earlier attempt never certifies a later one; `null` when no capture exists |
| `exit_code` | | The observer's exit code |
| `signal` | `null` | The terminating signal |
| `killed` | `null` | `null`, `oom` or `signal` |
| `timed_out` | `false` | Whether the launcher timed it out |
| `launcher` | | The launcher's name |
| `problems` | `[]` | What the launcher could not reconcile, each failing the check |
| `evidence` | `{}` | Launcher detail, never checked; `evidence: null` is written as `{}` as well, and the exit checks never read it |

The record holds no timestamp. A mistyped or missing field is refused before
anything is written.

`--check-capture` requires a well-formed record of a clean exit of this
attempt: exit 0, no signal, not killed, not timed out, no problems. It never
reads a container runtime's own records. A capture carries `capture_format: 4`
from its creation; an earlier capture is refused, to be rerun.

### In the e2e harness

The harness's `profiler.level: l3` additionally requires per-node `probes` and
`observer_cpus` mappings. The generic CLI contains all probe logic.

- **Containers:** it launches endpoint-only observer containers with shared
  network/PID namespaces, a read-only profile mount and separate output, then
  collects manifests and logs.
- **Logs:** `observer.stdout.log` and `observer.stderr.log` preserve each Docker
  log stream; `observer.log` labels them without implying an order across
  streams. The launcher's own evidence (the wait result, the inspected
  container, its removal, log collection) goes into the exit record's
  `evidence`.
- **Package:** the harness makes a deterministic, hash-recorded `observer.pyz`
  containing only the stdlib probe package. It mounts that immutable file
  read-only into the endpoint sidecar; it does not rely on inherited source
  mounts or another image build. The generic CLI also runs from this zipapp.
  Its package/config hash and inventory are recorded with the capture.
- **Shutdown order:** the harness acknowledges each endpoint as soon as that
  endpoint's own shutdown completes, before shutting down the next one,
  preserving decode-before-prefill clock shutdown.

#### Docker profile directories

For Docker deployment, the profile directory must have a daemon-exposed backing
path: an existing bind/volume (preferred), or a classic overlay driver's merged
root. Other drivers without an exposed backing path are refused explicitly.
Procfs process-root magic links are not used as Docker bind sources.

The helper uses `docker create` then `docker start`, records the created
container ID and cleans up that ID even if startup fails; it never removes a
name collision.

### Qualification

Current-image availability and real serving shutdown are separate qualification
steps; installing this code does not establish L3 overhead acceptance.

## Reading the captures

This section explains what the observer's records mean and what they cannot
tell you.

### Format and clocks

- Sidecar JSONL uses `schema: 1, probe_schema: 1`; unknown probe versions are
  refused.
- The Python-only endpoint/status/resource kinds are 22–24, outside the native
  ring.
- Sample begin/end times use `CLOCK_MONOTONIC`, with boot and time namespace
  identities for existing clock mapping.
- Socket, interface and port observations occupy separate Perfetto lanes; raw
  values retain their units and meaning.
- Configured backend hints never overwrite observed transport provenance.

### TCP observations

TCP uses socket cookies and five-tuples.

- `TCP_INFO` tail fields absent on an older kernel are unavailable, not zero.
- Queue bytes, retransmission gauges/counters, RTT/variance, cwnd and rate
  sentinels remain distinct.
- A listening socket has no queued bytes: the kernel's two queue words are
  its accept queue's length and limit (`accept_queue`, `accept_queue_limit`),
  and `receive_queue_bytes` and `send_queue_bytes` are null.
- Polling cannot observe every short-lived connection; empty snapshots and
  disappearances are explicit.
- Dump interruption, byte/socket limits and timeouts are not complete empty
  results.
- Counter decreases and identity changes break observed continuity.
  Observation generations cannot prove that no reuse happened between polls.

### Interface, driver and RDMA observations

- Interface and driver statistics describe their whole endpoint link, not a KV
  request. Driver units/types stay unknown unless documented.
- Standard RDMA data counters retain four-octet units and an explicit byte
  conversion. Hardware names are preserved; absent retry/RNR/CNP/WR/CQE fields
  are unavailable, not fabricated.
- Refresh `lifespan` is configuration, never written or counted as traffic.
- Optional QP identities are snapshots: QPN reuse between samples is not
  excluded. They are read from the kernel's RDMA netlink by the device's index
  in its device list; a device the kernel does not list is a source failure.

On real nodes the RDMA port's data counters were checked against the KV bytes
the connectors moved over RDMA, and stayed near zero for KV moved over TCP.

### Matching observations to transfers

`probe_join.candidates` makes offline local engine/rank ownership and interval
matches. It validates run/endpoint/namespace/PID identities and projects
different clock domains before comparing times.

- Unique temporal candidates remain candidates, never exact READ-to-FD/QP
  attribution.
- Shared socket/interface/port counters are never divided among requests.
- TCP bootstrap flows are not RDMA data.

### Bounds, gaps and overhead

The observer bounds sockets (1,024), interfaces/ports (eight each), driver
statistics (4,096), netlink dumps (4 MiB), queued rows (4,096 by default, 16
KiB each), `/proc/interrupts` (64 MiB), the size of one capture (not of the
recording: see [Rotation](#rotation)) and polling rates. Large counter sets
are chunked.

It skips missed ticks rather than catching up, records gaps/loss and never
fabricates completeness. Final manifests retain observer CPU/RSS accounting
separately from serving and L1 helpers.

Off-vs-L3 serving overhead was measured only for the workload described in the
[overview](index.md), with `flush="end"`, where its p99 latency bounds exceeded
their limits.

### Checking a capture offline

Offline validation checks:

- the full core inventory;
- the raw observer event file and terminal records, of every capture of the
  attempt;
- after rotations, that the captures start at the observer's first and follow
  one another without a break (the result's `rotation` counts them);
- the loss/isolation status;
- matching run/endpoint/config identities and the package hash;
- the saved observer container exit/timeout/cleanup status.

Malformed or missing evidence fails the verdict rather than being accepted from
flags. Partial input streams qualify candidate associations as
`partial_coverage`, with reasons; an observed unique candidate never conceals
incomplete coverage.

## Opt-in TCP eBPF events

The observer can also record rare TCP events (retransmissions, resets and state
changes) of the endpoint's owned sockets from kernel tracepoints. It needs BPF
privileges and separately built artifacts, so it is off unless you opt in.

### What it records

Four `tp_btf` hooks emit timestamped rare events:

- `tcp_retransmit_skb`;
- `tcp_send_reset`;
- `tcp_receive_reset`;
- `inet_sock_set_state` (old/new state).

There is no `tcp_probe`, per-segment hook, native NIXL post or provider WR
probe. The events complement the sampled `TCP_INFO` gauges instead of repeating
byte or segment counters. RDMA remains out-of-process hardware/port observation.

Each record has:

- kernel CLOCK_MONOTONIC time (`bpf_ktime_get_ns`);
- network namespace, family, local/peer address and port;
- its cookie and admission;
- CO-RE snapshots of `srtt_us`, `snd_cwnd`, `snd_ssthresh`, `packets_out`,
  `retrans_out`, `lost_out`, `total_retrans`, and `mss_cache`.

#### Field and clock fine print

- Missing fields are unavailable, never zero; failed reads are distinct.
- `srtt_us` retains the kernel's raw usec-shift-3 encoding.
- The fields are concurrent reads, not an atomic snapshot.
- Live time-namespace conversion is explicit; an unknown conversion leaves raw
  time without a join. On a kernel without time namespaces the kernel's
  monotonic clock is the observer's own, so the offset is zero. There is no
  implied cross-host clock alignment.
- The channel tolerates missing optional clock metadata, but the enclosing
  observer still requires its own time-namespace metadata at startup.

### Enabling it

The stdlib observer accepts `probes.ebpf` with:

- `enabled: true`;
- `privileged_opt_in: true`;
- `mode: tcp_tracepoints`;
- an absolute `artifacts` directory (see
  [Building the artifacts](#building-the-artifacts));
- optionally, `local_ports` and `peer_ports` lists (at most 32 unique ports
  each), which narrow the selection.

Without `privileged_opt_in` (or without the effective privilege) the source is
unavailable at runtime (`missing_explicit_effective_privilege`), not a
configuration error.

It records the events of the sockets the endpoint's scheduler and worker
processes own: the same owned sockets TCP sampling selects (discovery, by
kernel cookie), never by address. There are no address lists.

#### When it is off

Off is the default: there is no native child, capability check, BPF syscall or
automatic privileged launch. Off identities and old stdlib captures remain
unchanged. Uprobe `sets` and `kernel_audit` options are removed; old enabled
configurations need an explicit migration.

### Building the artifacts

Build the artifacts separately, inside the eBPF tooling image
(`tools/kv-profiler-ebpf-image`, which provides the SDK under
`/opt/kv-profiler-tools`; `KVP_TOOLS_PREFIX` points elsewhere), from a source
checkout into a new directory that must not exist yet:

```console
bash tools/kv-profiler-ebpf/build.sh <source root> <new artifact directory>
python tools/kv-profiler-ebpf/check-unprivileged.py <artifact directory> <source root>
```

The directory receives:

- the collector;
- the BPF object `observe.bpf.o`;
- its `limits.json` and `manifest.json` (the files' hashes, which the observer
  checks);
- inspection records beside them (`build-inputs.json`,
  `object-inspection.jsonl`, `observe.skel.h`, `sections.txt`,
  `disassembly.txt`).

The unprivileged check (run without BPF privileges, with the `vllm` package
importable) verifies the package, its hooks and maps and instruction bounds,
and that an unprivileged arm is refused before anything loads. Mount the
finished directory read-only.

### Enabling it in the e2e harness

In the e2e harness an endpoint opts in with `probes.ebpf: {enabled: true,
privileged_opt_in: true, mode: tcp_tracepoints, artifacts: <built directory>}`,
both flags literal booleans.

- Its observer container then adds `CAP_BPF` and `CAP_PERFMON` (never
  `CAP_SYS_ADMIN`) and mounts the artifact directory read-only at the same
  absolute path. Without the opt-in the observer adds neither.
- The run is refused before anything starts if that directory is not a complete
  built package: its manifest, collector, BPF object and limits, each matching
  its manifest hash, and an executable collector.
- A package of another schema (an earlier build, whose collector reads another
  plan) is refused with a request to rebuild it with
  `tools/kv-profiler-ebpf/build.sh`; the observer checks the same before
  launching it.

### Which events reach the capture

In the kernel, after the network namespace, protocol, family and ports, each
event's socket cookie (`bpf_get_socket_cookie`, assigned on first use, the
value `sock_diag` reports) is looked up in an `allowed` map of the admissions in
force. Only an owned socket's event reaches the ring, carrying the admission it
matched.

- Only endpoint-network-namespace matches (and optional port matches) reserve
  records. Hooks still execute the early filter on unrelated events globally.
- Null, TIME_WAIT and request sockets are excluded before full-socket reads and
  reported as global unknown exclusions, not endpoint losses.
- Ordinary namespace, protocol, family and port rejections are filter
  exclusions.
- Reservation/read/output losses have separate counters and scope.

### Keeping the kernel's ownership map in sync

The observer reconciles the `allowed` map to discovery's latest decision for
each cookie over the collector's stdin, one command per cookie in flight. The
commands are sequenced, and each is acknowledged with when it was applied:

- `A`dmit a cookie under an admission, replacing any entry;
- `D`elete it only if still under that admission, so a stale delete never
  removes a newer one;
- `R`ead it back.

#### Unacknowledged commands and readbacks

A command is unacknowledged only once the observer has handled every row the
collector wrote before some time past its second. The reader takes the time,
then the pipe's fill, so the stream position holding everything written by then
is known even when every read is a full one. A reply waiting in the queue is
never declared lost.

An unacknowledged command, a failed update or delete, or an entry that could
not be read makes the cookie's kernel state unknown from the command until a
readback establishes it. The readback is followed by the command that still
moves the entry to the decision (a retired cookie's stale entry is deleted
again), within a bound of four attempts.

#### When an event is verified

Discovery's decisions take effect at the time of the scan that made them (an
admission's `admitted_ns`, a removal's or suspension's `ended_ns`). Each update
is atomic per element, and each event is judged on its own cookie.

An event is `verified` when, at its time:

- discovery had decided its admission;
- the kernel held it as acknowledged;
- no change of the cookie was still unresolved;
- its kernel state was not unknown.

A late event of a removed admission, timed within its interval, stays verified;
an event after a cookie's retirement never is.

- A cookie whose entry does not match the decision at readiness fails the eBPF
  source.
- One at the end (a command unsent, unacknowledged or given up) makes the
  collector's run unclean (`ownership_unresolved`).
- A cookie given up is judged by event time, through its unknown intervals, so
  its events from before its retirement stay verified.

### Counting rejected events

Every eligible event the ownership filter rejects is counted once in an exact
total (`excluded_unowned`). It is also counted, best effort, per cookie in an
LRU map whose entry keeps the count and the earliest event time (an atomic
minimum, marked unknown under contention, set before the count). A rejected
event's content is not recoverable.

Each admit, after its update, and each delete that removes the entry, before
it, harvests the cookie's entry (read and deleted at once). The dump at the end
reads each entry until two reads agree (`consistent`, since hooks may still be
running) and is `counters_complete` when the whole map was read.

The per-cookie counts are lower bounds: a hook can finish updating an entry
after it was harvested or evicted, an increment the total keeps and no cookie
shows (unattributed). The per-cookie rejections fall into these classes:

| Class | Meaning |
| --- | --- |
| `before_or_between_admissions` | Rejections a harvest holds that began while the cookie was out of the map (the discovery gap, an event in flight across an admit included) |
| `after_retirement` | What remains at the end, only if the cookie's last harvest was a confirmed delete, the dump's read of it was consistent, and its earliest event began after both that delete began and discovery's latest retirement of the cookie (an admission decided meanwhile, installed or not, was ownership) |
| `unresolved` | Anything the evidence cannot place: kernel state unknown, a failed harvest, an inconsistent read, an earliest time unknown or too early |
| `never_owned` | Cookies never admitted |
| unattributed | The rest (evictions, `rejected_untracked`) |

### How the observer reads the collector

The collector's output is read on a thread of its own, so discovery scans and
sampling never pause it. The thread only reads, queueing complete rows in order
(at most 16 MiB and 65,536 rows per collector) and writing the diagnostics to
`native.stderr`.

The observer's main thread handles the queued rows in order, in batches of
2,048, so its other work still runs under load. Every decision
(acknowledgements, ownership, verification) stays on it.

#### Backpressure

- When the reader's queue is full it stops reading, so the collector's queue and
  the ring absorb a backlog, and what they cannot is counted there as eBPF loss.
- The main thread takes no more rows than its capture writer can accept at that
  moment, leaving a quarter of the writer's queue to the other sources. A burst
  waits in the reader's queue until the writer has written what came before,
  and is never dropped by the writer.
- The sustained event rate the observer keeps up with depends on its own work
  per row on its main thread (decoding the collector's row, annotating it and
  encoding it for the capture), on the rest of its work, and on the capture's
  filesystem. Above it, the backlog fills the reader's queue, then the
  collector's and the ring, and the excess is counted as eBPF loss (the source
  degraded) rather than dropped by the writer, whose drops (`drop_probe_rows`)
  would leave the whole capture incomplete.
- A writer that has failed holds nothing back: its rows are dropped and
  counted, its capture already incomplete.
- The collector keeps room in its output queue for its replies to commands, a
  loss report and its terminal status: events never take it. A storm then
  drops events, counted, while commands are still read and acknowledged.

### Readiness, clean runs and loss

The observer waits, bounded (10 s), for the collector's first answer (ready, or
a status that it is unavailable). It marks its capture `ready` in its manifest,
the signal a controller waits for, after that answer or when the bound expires.
A collector still starting at the bound is `not_ready_within_deadline`: a
failure when eBPF is required, even if it answers later. One that exited
without answering is `exited_before_answering` (what it wrote before exiting,
its refusal, is read first), and an answer that cannot be read leaves eBPF
unavailable with that error; neither stops the observer.

The endpoint capture can close cleanly with partial eBPF coverage. Only owned
sockets' events are captured: an observer whose inventory has no scheduler or
worker owns none, and a discovery gap is a failure of a required eBPF source as
of a TCP one.

Coverage is never provably complete, so a required eBPF source is judged on a
clean run (`clean` in the stop record):

- ready and still available;
- no failure;
- the collector's own unfailed terminal record;
- a normal exit and its final resource accounting.

#### Loss and malformed rows

- **Known event loss** (endpoint ring or read losses, counter wraps, the
  collector's output drops) marks the capture `ebpf_degraded`, with the counts
  in `ebpf_event_loss`: it stands, but its events cannot certify agreement with
  other sources.
- **A malformed row** is no loss but a collector bug: the collector exits with
  an error (status 3), so the run is not clean and a required eBPF source fails;
  the count stays in its terminal record.
- **A row the observer cannot frame or decode** is the same: the rows read
  before it are still handled, and the error stands to the end of the run,
  which is not clean.
- **Not loss:** namespace, protocol, family and port exclusions, ownership
  rejections (counted apart) and global unknown exclusions.

### Joining events to L1 transfers

In the offline join to L1 a verified event is its admission's. The capture's
admission record names the owners, so the event is a candidate of those owners'
READs only (with the usual clock and READ-window checks), with or without TCP
samples, when the event, its selection and the admission's record name one
cookie and one admission. An unverified or inconsistent event is no one's.

- Only events of the schema before owned-socket selection (2) fall back to
  tuple/cookie inventory candidates, which offer possible owners without
  proving ownership at the event.
- Ambiguous or absent evidence stays explicit.
- Aggregate bytes are never apportioned and unique candidates are never causal
  attribution.

### Collector command line and exit codes

The observer runs the collector as `collector --arm <plan> <observe.bpf.o>`
(`collector --inspect <observe.bpf.o>` only lists the object's maps and
programs). The plan file names the observer process, its network namespace and
the port lists.

The ownership commands go over the collector's stdin, one per line:
`A <seq> <cookie> <admission>`, `D <seq> <cookie> <admission>`,
`R <seq> <cookie>`, and `stop`. The collector reads commands only while its
output queue has room for every acknowledgement they can produce. Its periodic
counter report waits until all its rows fit (the counters are cumulative), so a
slow reader of its output holds them back rather than failing one.

| Collector exit | Meaning |
| --- | --- |
| 2 | Two meanings, told apart by the rows: a run that started (a `ready` row) and ended normally, its coverage partial as always, with its `end` row; or a refusal to start (an invalid plan, missing privilege or a dead parent, an object that does not open or load), with a `status` row saying which |
| 3 | An output or collector failure, a malformed row included |
| 126, 127 | The collector never ran (`native_collector_not_executable`): it is not executable here (another architecture, a mount without exec), or it was built dynamically and the loader found no library it needs. `build.sh` links it statically |

The observer itself exits 0 for a complete capture and 2 for an incomplete one
once started; a launch config it refuses ends it with an error (exit 1).

### Kernel compatibility and privileges

One CO-RE BPF object targets BTF kernels from 5.15 upward, consuming positional
argument prefixes and ignoring appended arguments. This is the compatibility
contract, not a claim that an untested kernel has passed validation.

- The tooling image and dependency pins are BUILD reproducibility only. Runtime
  verifies files against their own manifest, never an image, kernel release,
  BTF digest or allocation-audit identity.
- Missing privilege/BTF/hook, kernel verifier/load/attach refusal is unavailable
  with its diagnostic; there is no fallback, automatic capability grant or
  policy change.
- All four hooks must attach for this explicit mode.
- Required-source behavior remains `required: [ebpf]`; optional unavailability
  leaves other observations unchanged.

### Memory and bounds

The ring has fixed 1 MiB data capacity, plus two one-entry ARRAY values: 512
bytes of control (the namespace and port lists) and 256 bytes of loss counters.
That is 1,049,344 bytes of ring/value capacity. Additional to it:

- the ownership map (`allowed`, a hash of at most 65,536 cookies, 8-byte keys
  and values);
- the rejection counters (`rejected`, an LRU hash of at most 4,096 cookies,
  8-byte keys, 24-byte values).

None of this is a physical kernel memory charge. Kernel bookkeeping and JIT
memory are additional. Map fdinfo is diagnostic only; missing or large reported
values are not a gate. No per-host qualification or per-kernel audit is
required.

Four programs/links, 256-byte binary events, 2 KiB native JSON records and a
4,096-row native output queue are bounded. Ring reservation never waits; full
ring/output queues count drops and mark coverage partial. Storms can lose
events; rarity is not guaranteed. The existing common envelope keeps separate
writer limits (16 KiB a row, `queue_rows` rows).

### Shutdown

Shutdown disables emission, detaches, drains the ring and both pipes within the
total deadline, then closes owned FDs. Nothing is pinned. Parent-death cleanup
and owned-child `wait4` resource accounting are retained.

- Abnormal exit, missing failure evidence and incomplete output cannot pass as
  an optional capture.
- Detachment and an empty userspace queue alone do not establish that every
  kernel producer finished: terminal coverage remains partial with
  quiescence/miss visibility unverified.
- Unprivileged fixtures and object inspection do not establish verifier
  acceptance, live kernel cleanup or overhead. Those require separate
  validation; no per-deployment kernel identity gate is introduced.

### Live validation

Live attachment has been validated on Linux 5.15 with Docker's default seccomp
profile.

- With those two capabilities (`CAP_BPF` and `CAP_PERFMON`), all four hooks
  attached.
- Without them, the missing effective privileges were reported before loading
  BPF; kernel load or attach failures carry their diagnostic.
- The final eBPF retransmitted-segment counter matched the final `TCP_INFO`
  sample on each retransmitting socket. `TCP_INFO` was polled intermittently.
- Reset totals agreed between the sending and receiving endpoints.
- L3 polled the current socket state, while eBPF recorded individual
  transitions.
