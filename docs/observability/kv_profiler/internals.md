# Library internals

This page is for people who embed the recorder in their own code or extend it. It
covers the explicit lifecycle API, how events are published and lost, and how the
sink drains and shuts down. If you only profile a vLLM deployment, configure the
connector adapters instead ([Connector adapters (L1)](connectors.md)).

## Explicit library lifecycle

Use the lifecycle API to open a recorder, record events and close it yourself.
For building the native recorder (the `_kv_profiler` extension), see
[Setting up the profiler](setup.md).

### Configure and open a recorder

The connector adapters ([Connector adapters (L1)](connectors.md)) read their
settings from the connector-extra namespace,
`kv_connector_extra_config["network_profiler"]`.

- `NetworkProfilerConfig.from_extra_config` parses it without modifying the
  connector configuration.
- The default `level="off"` starts no helper and imports no native recorder.

```python
from uuid import uuid4
from vllm.kv_profiling.config import NetworkProfilerConfig
from vllm.kv_profiling.core import open_recorder
from vllm.kv_profiling.schema import EventKind

config = NetworkProfilerConfig(
    level="l1",
    run_id=str(uuid4()),  # Supply the same run ID to all participating endpoints.
    output_dir="/profiles",
    context={"role": "producer", "tp_rank": 0},
)
recorder = open_recorder(config)
assert recorder is not None
# Bind this native callable once. All sixteen fields are positional.
record = recorder.record
record(
    EventKind.REQUEST_BIND, 0, "request", None, None, None,
    None, None, None, None, None, None, None, 0, 0, 0,
)
# Detach and stop producers before closing.
result = recorder.close()
print(result.saved, result.complete, result.output_dir)
```

### Record fields

The fields of `record`, in order:

1. Event kind and numeric context.
2. Request, handoff and peer identities (`str`, `bytes`, or `None`).
3. Optional local handle.
4. Seven optional unsigned values: bytes, selected descriptors, merged
   descriptors, two durations in ns, and two event-specific auxiliary values.
5. Transport (unknown/TCP/RDMA/mixed), status and numeric subject (at most
   2³²−1; a wider subject is refused).

`None` is unknown/not supplied; a valid zero remains zero.

### Thread IDs

The recorder adds the recording thread's kernel ID to every event, decoded as
`tid`. Word 8 holds the subject in its low 32 bits and the thread in the high
32 (binary layout version 2). It costs one `gettid` per record and no
allocation.

### Handles and generations

A transfer bind allocates a generation for a local handle.

- Explicit retirement frees the handle-map slot, even if its retirement
  observation is lost to a full ring.
- A later bind of the same handle gets a different generation.
- Losing a bind or retirement to contention invalidates earlier handle
  associations conservatively; new binds can establish fresh generations.
- A conflicting bind invalidates the old association instead of allowing later
  events to reuse it.
- Missing binds remain explicitly unbound.

None of this operates a transport.

### C ABI

The C ABI in `csrc/kv_profiler/recorder.h` accepts the same native event inputs
without Python allocation. It is not an observer or proxy API.

- The mapping and input buffers must remain alive through a call.
- Only the creating process may publish.
- Stop all producers before closing the mapping.

## Publication and loss

This section explains when an event becomes visible to readers, and how the
recorder reports what it could not record. Read it before relying on sequence
numbers or interpreting loss counters.

### How an event is published

Each accepted event reserves space for all first-seen identity fragments and the
event before changing any dictionary. One release-store publishes that whole
group, so a reader cannot observe half a committed dictionary.

### Sequence numbers and drops

- Published sequence numbers are record commit order, not caller-entry order.
- Dropped attempts do not reserve sequence numbers. Exact attempt/drop counters,
  not sequence gaps alone, establish capture loss.
- Timestamps are taken inside the producer section.
- The producer makes one try-acquire attempt and drops instead of waiting when
  contended.

### Identities

- The identity arena and its IDs last until recorder shutdown. They are never
  reclaimed or reused after a drain.
- Input identities are bounded to 512 encoded bytes, comparisons include the
  complete bytes and encoding, and map probing is bounded.
- Full arenas/maps report loss rather than truncate or alias identities.
- The reader preserves dictionary fragments in canonical JSONL; missing or
  conflicting fragments stay unresolved during offline export.

### Memory bounds

- The default ring holds 65,536 records of 128 bytes.
- ID storage, identity slots, handle slots and batch size are independently
  bounded.
- The native mapping rejects total sizes above 256 MiB.
- Startup reserves/prefaults the storage. Memory does not grow with the number
  of recorded transfers.

## Sink and shutdown

The sink is the helper process that drains the ring and writes the capture. This
section covers the flush modes, what the helper writes besides events, and what
survives when a helper or the recording process dies.

### Flush modes

| Mode | Behaviour |
| --- | --- |
| `flush="background"` (the default) | Drains the ring while the run serves, in a separate process, so a capture is not bounded by the ring's size. |
| `flush="end"` | Starts an idle helper and drains only at close. A capture then holds at most `ring_records` records per process, and later ones are counted as `drop_full`. |

### How the consumer drains

- The consumer owns a kernel reader lease, never the producer guard. Its death
  releases that lease.
- Readers copy a bounded batch, write and flush it, and only then acknowledge
  it.
- Every row, including metadata and the footer, uses complete-write handling.

#### Write failures and replays

- A batch's rows go out in one write, then its sync and acknowledgement.
- A failed write leaves an unacknowledged batch available for recovery.
- A failed footer cannot publish successful completion.
- Consumer death can cause identical sequence replays; the exporter deduplicates
  them and rejects conflicting replays.

### Configuration snapshot

Each recorder's metadata (the metadata row and the manifest) also carries
`config`, a configuration snapshot taken once when the recorder opens, for every
enabled role (frontend, scheduler, worker). It holds:

- The profiler's own settings (level, flush, sizes).
- vLLM's parallel, cache and KV-transfer settings.
- The transport environment (variables prefixed `UCX_`, `NIXL_`, `MC_`, `TENT_`,
  `MOONCAKE_`, `FI_`, `VLLM_NIXL_`, `VLLM_MOONCAKE_`).
- TENT's `MC_TENT_CONF` settings as TENT reads them (file or inline, with its
  source).
- Library versions.
- For a NIXL worker, the agent's initialized backends with the options NIXL
  reports beside what was requested.

Credentials are redacted at any depth:

- the value of a secret-named key (`token`, `secret`, `password`, `pwd`,
  `passphrase`, `credential`, `auth`, `cookie`, `session`, and API, access,
  private, master, SSL, TLS, encryption, signing, client or server keys). Other
  keys are kept: a partition key or a key size is a setting;
- a URL's user information and secret-named query parameters;
- what precedes the `@` of an endpoint written without a scheme
  (`user:password@host:port`);
- a whole value whose boundaries are ambiguous: several URLs that are not a
  comma-separated list, or a URL with an `@` past its authority (a password
  written with `/`, `?` or `#` in it).

The snapshot is at most 4 KiB: its largest entries are dropped first and named
under `dropped`. If the metadata row would still exceed the reader's line limit,
`config` is an explicit `unavailable` entry.

### Thread names

Thread names are best effort and read off the recording path: the helper reads
`/proc/<pid>/task/*/comm` of the recording process every second and at the end.

- Before the end record it writes the inventory of every `tid` it decoded as
  `threads` rows (`{"type": "threads", "threads": {tid: name}}`, each under
  6 KiB so any number of threads stays readable).
- A thread that exited before the helper ever saw it has a `null` name.
- The end record gives the count (`thread_count`) and the manifest the whole map
  (`threads`).
- A helper restarted after a crash seeds its inventory from the rows already
  written.

The offline summary reports each transfer's posting thread (`thread`,
`thread_name`), from its post record, and `null` for a transfer never posted.

### Helper processes

Helpers launch their own lightweight module; they do not re-import the serving
entry point or import Torch through distributed-package initializers.

- The writer helper is started by module name with the server's own `vllm`
  package (`-P`, and that package first on `PYTHONPATH`). It pays the package's
  baseline initialization cost, which can include Torch imports.
- The clock helper runs its file as a script and imports the standard library
  alone, so it is ready well inside its five-second start deadline.
- Both ignore `SIGINT` and `SIGTERM`. Ctrl-C on a foreground server, or a
  `SIGTERM` to its process group, reaches them too; they end with their ring or
  their parent, so the capture is drained and end calibrations are served
  during the server's own shutdown.

All potentially blocking output belongs to the helper. There is no
serving-process JSON writer thread and no recording-path formatting, I/O,
resizing or descriptor traversal.

### Closing and recovery

Close signals the ring, waits for the writer up to `shutdown_timeout_s`, and
kills a writer still running then (one more bounded wait reaps it).

- When possible an initially incomplete manifest remains after a
  stopped/dead/failed helper.
- The returned `CloseResult` reports saving and completeness separately; loss is
  not success.
- Failed captures retain their fixed-size shared-memory directory (`kvprof-*`
  in `shared_dir`) for recovery. It holds its space until then: a recorder that
  finds such rings of exited processes at startup logs a warning.
- `python -m vllm.kv_profiling.recover [--shared-dir /dev/shm]` writes each
  ring whose recording process has exited to its capture's own output directory
  and removes it; `--list` only lists them. A capture in progress is never
  touched.
- When the recording process dies, its helper saves what the ring holds and, once
  saved, removes the ring's directory itself.

A hard kill can still lose uncommitted records. Do not infer zero loss from a
missing end record.

### Tests

Native allocation tests cover cached and first-seen IDs; the adapters' hooks are
covered by their own tests.
