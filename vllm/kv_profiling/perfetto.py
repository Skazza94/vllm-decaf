# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline loss-aware export. No transport summaries or live capture."""

import json
import math
from pathlib import Path

from .clock import ClockGroup, clock_group
from .schema import (
    COLLECTOR_KIND_NAMES,
    PHASE_VALUE_NAMES,
    STEP_VALUE_NAMES,
    VALUE_NAMES,
    DictionaryDecoder,
    Failure,
    RequestPhase,
    StepSubject,
    Subject,
)

_COLLECTOR_KINDS = frozenset(COLLECTOR_KIND_NAMES.values())


def _rows(path: Path) -> tuple[list, bool]:
    """A capture's rows, and whether its last line was cut: a line without its
    newline that does not parse (the writer died mid-row, the disk filled, the
    file was copied while live) is dropped, never fatal. Any other line that
    does not parse is an error."""
    text = path.read_text()
    lines = text.splitlines()
    rows = []
    for index, line in enumerate(lines):
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            if index == len(lines) - 1 and not text.endswith("\n"):
                return rows, True
            raise
    return rows, False


_EVENT_INTEGERS = frozenset(
    {"context", "request_ref", "handoff_ref", "transfer", "peer_ref", "subject"}
    | {"status", "tid", "post_pass"}
    | set(VALUE_NAMES)
    | set(PHASE_VALUE_NAMES)
    | {name for names in STEP_VALUE_NAMES.values() for name in names if name}
)


def _check_row(row) -> None:
    """A capture is someone's file: a recorder row's fixed fields have the
    types the writer gives them (`decode_record`), or the capture is refused by
    row and field, never read on."""
    if not isinstance(row, dict):
        raise ValueError(f"a row is not an object: {str(row)[:40]!r}")
    kind = row.get("type")
    if kind not in ("event", "dictionary_fragment", "threads"):
        return
    sequence = row.get("sequence")

    def refuse(field):
        raise ValueError(
            f"malformed {kind} row (sequence {str(sequence)[:24]!r}): {field} is "
            f"{type(row.get(field)).__name__}"
        )

    if kind == "threads":
        threads = row.get("threads")
        if not isinstance(threads, dict) or not all(
            name is None or isinstance(name, str) for name in threads.values()
        ):
            refuse("threads")
        return
    if type(sequence) is not int:
        refuse("sequence")
    if kind == "dictionary_fragment":
        return  # its own fields are checked by the decoder
    if type(row.get("time_ns")) is not int:
        refuse("time_ns")
    if not isinstance(row.get("kind"), str):
        refuse("kind")
    if not isinstance(row.get("transport", {}), dict):
        refuse("transport")
    for field in _EVENT_INTEGERS & row.keys():
        if row[field] is not None and type(row[field]) is not int:
            refuse(field)


_REFERENCES = ("request_ref", "handoff_ref", "peer_ref")


def _load(path: Path, with_cut: bool = False):
    """A capture's metadata, events, dictionary, rows and whether sequences
    are missing; with ``with_cut``, also whether its last row was cut."""
    rows, cut = _rows(path)
    if not rows or not isinstance(rows[0], dict) or rows[0].get("type") != "metadata":
        raise ValueError("trace metadata missing")
    meta, decoder = rows[0], DictionaryDecoder()
    if "probe_schema" in meta:
        from .endpoint_probes.records import validate

        for row in rows:
            validate(row)
    elif any(isinstance(row, dict) and "probe_schema" in row for row in rows):
        raise ValueError("probe schema missing from metadata")
    elif (meta.get("context") or {}).get("role") != "collector":
        # a recorder's rows; a collector's have their own shape and reader
        for row in rows:
            _check_row(row)
    seen = {}
    events = []
    for row in rows:
        if row.get("schema") != 1:
            raise ValueError("unknown JSONL schema version")
        if row.get("type") not in ("dictionary_fragment", "event"):
            continue
        seq = row["sequence"]
        if seq in seen:
            if seen[seq] != row:
                raise ValueError("conflicting replay of a sequence")
            continue
        seen[seq] = row
        if row["type"] == "dictionary_fragment":
            decoder.feed(row)
        else:
            events.append(row)
    sequences = sorted(seen)
    missing = bool(sequences) and (
        sequences[0] != 1 or any(b != a + 1 for a, b in zip(sequences, sequences[1:]))
    )
    last_sequence = sequences[-1] if sequences else 0
    for row in rows:
        if row.get("type") == "end":
            stats = row.get("stats", {})
            if "head" in stats and stats["head"] != last_sequence:
                missing = True
            if row.get("complete") and stats.get("tail") != stats.get("head"):
                missing = True
    # Resolve only after checking every fragment, including conflicting ones.
    # An identity defined again is read under its first ID, so that rows naming it
    # group together whichever definition they refer to.
    if aliases := decoder.aliases():
        events = [
            {**row, **changed}
            if (
                changed := {
                    key: aliases[row[key]]
                    for key in _REFERENCES
                    if row.get(key) in aliases
                }
            )
            else row
            for row in events
        ]
    if with_cut:
        return meta, events, decoder, rows, missing, cut
    return meta, events, decoder, rows, missing


def _domain(meta):
    return meta.get("boot_id"), meta.get("time_namespace"), meta.get("clock_source")


def _clock_aliases(metas, group):
    """Clocks of one domain (boot, time namespace, source) are one clock.

    A process that is neither the group's reference nor calibrated takes the
    projection of a loaded clock of its own domain that the group can project.
    """
    if group is None:
        return {}
    known = {
        meta["clock_id"]: _domain(meta)
        for meta in metas
        if meta["clock_id"] == group.reference or meta["clock_id"] in group.mappings
    }
    alias = {}
    for meta in metas:
        clock = meta["clock_id"]
        if clock in known:
            continue
        for other, domain in known.items():
            if domain == _domain(meta):
                alias[clock] = other
                break
    return alias


_EVIDENCE_KEYS = ("backend", "effective", "observed", "observation", "provider",
                  "opened_providers", "effective_filter", "read_proof",
                  "read_proof_missing")  # fmt: skip
_TRANSFER_KINDS = frozenset(("transfer_bind", "prepared", "post_begin", "post_return",
                             "complete_observed", "transfer_retire"))  # fmt: skip


def process_evidence(summary) -> dict:
    """Each recorder process's transport as a summary resolved it from the
    evidence given to it, by process ID: per backend entry its observations
    and READ proof, and each evidence row attributed to it as measured (for
    TENT the transport label, collector target and bytes read and written;
    else the document), all at process scope; and the operation and key its
    transfers are aggregated under."""
    from .summary import observation_text

    keys = {source: key
            for key, bucket in summary["aggregates"]["transfers"].items()
            for source in bucket["sources"]}  # fmt: skip
    observed = summary.get("transport_observed") or []
    return {
        source["process_id"]: {
            "scope": "worker process, not any one event's path",
            "operation": source.get("transfer_operation")
            if source["source"] in keys else None,
            "transfer_key": keys.get(source["source"]),
            "backends": [{key: entry[key] for key in _EVIDENCE_KEYS if key in entry}
                         for entry in source["transport"] or []],
            "observations": [
                {"text": observation_text(row),
                 **{k: v for k, v in row.items() if k not in ("intervals", "ranges")}}
                for row in observed if row.get("source") == source["source"]],
        }  # fmt: skip
        for source in summary["sources"]
    }


def _transfer_tag(evidence, row):
    """The key a process's transfers are aggregated under, with their
    operation (READ, or a push producer's WRITE), on that process's transfer
    events only (and so on the spans they close); None on any other event."""
    kind = row.get("kind")
    # a completion or failure is a transfer's only when it names one (a
    # Mooncake receive completion names none)
    if kind in ("complete_observed", "failed"):
        transfer = bool(row.get("transfer"))
    else:
        transfer = kind in _TRANSFER_KINDS
    if transfer and evidence.get("transfer_key"):
        return {"operation": evidence["operation"], "key": evidence["transfer_key"]}
    return None


def _tagged_transport(transport, meta, evidence=None, row=None):
    """The event's recorded transport, with the process's per-backend
    derivation (candidates, reason, source), or, for a capture from before
    the derivation, its manual label as configured; never as observed. With
    ``evidence`` (``process_evidence`` of this process), a transfer event
    also carries its transfer key (``_transfer_tag``); the process-scope
    evidence itself is the process's "worker transport evidence" instant."""
    if "probe_schema" in meta:
        return transport
    context = meta.get("context") or {}
    derived = context.get("transport")
    if isinstance(derived, list):
        return {
            **transport,
            "backends": [
                {key: entry.get(key) for key in (
                    "backend", "candidates", "reason", "source")}
                for entry in derived
            ],
            "provenance": "derived",
            **({"transfer": tag}
               if evidence is not None
               and (tag := _transfer_tag(evidence, row or {})) else {}),
        }  # fmt: skip
    backend = context.get("backend")
    if not backend:
        return transport
    return {
        **transport,
        "backend": backend[0] if len(backend) == 1 else "mixed",
        "provenance": "configured",
    }


def _signed64(value):
    return value - (1 << 64) if value >= 1 << 63 else value


def _is_mooncake(meta):
    return (meta.get("context") or {}).get("connector") == "mooncake"


def _failure_name(status):
    try:
        return Failure(status).name.lower()
    except ValueError:
        return None


def _semantics(row, meta=None):
    """Name the event-specific words; units stay as recorded."""
    if "probe_schema" in row:
        return {
            "endpoint_observation": {
                key: row[key]
                for key in (
                    "scope",
                    "entity",
                    "sample_begin_ns",
                    "sample_end_ns",
                    "observation",
                )
            }
        }
    kind, subject = row["kind"], row["subject"]
    if kind in ("request_phase", "step_span"):
        return {}  # their value words carry their own names (_TIMELINE_FIELDS)
    aux0, aux1 = row["aux0"], row["aux1"]
    if meta is not None and _is_mooncake(meta):
        return _mooncake_semantics(row)
    if kind == "complete_observed" and subject == 1:
        return {"nixl_post_duration_us": aux0, "nixl_xfer_duration_us": aux1}
    if kind == "handshake_end" and subject == 65535:
        return {"nixl_offset_ns": None if aux0 is None else _signed64(aux0)}
    if kind == "handshake_end":
        return {"remote_pp_rank": aux0}
    if kind == "transfer_bind":
        # The pass is the post group's key; it is never a byte count.
        return {
            "leg": {0: "single", 1: "device", 2: "dram"}.get(aux0),
            "notif": aux1,
            "post_pass": row.get("post_pass"),
        }
    if kind == "handoff":
        return {"registration_generation": aux0, "handoff_blocks": aux1}
    if kind == "notify_observed":
        return {"notifications": aux0, "expected": aux1}
    return {}


def _mooncake_semantics(row):
    """Mooncake's words, under Mooncake's names: its write is synchronous, so its
    durations are the connector's own timer around the call and never ``nixl_*``."""
    kind, subject, status = row["kind"], row["subject"], row["status"]
    aux0, aux1 = row["aux0"], row["aux1"]
    if kind == "complete_observed" and subject == 1 and row["transfer"]:
        return {
            "mooncake_write_duration_ns": row["duration0_ns"],
            "no_data_movement": status == 2,
        }
    if kind == "complete_observed" and subject == 2:
        return {"scheduler_aggregation": True, "failed_receive_reported": status == 1}
    if kind == "complete_observed":
        return {"rank_local_receive_completed": True}
    if kind == "transfer_bind":
        return {"batch_members": aux0, "consumer_tp_rank": subject}
    if kind == "post_begin":
        return {
            "posted_bytes": row["bytes"],
            "posted_descriptors": row["selected_descriptors"],
        }
    if kind == "request_bind" and subject == int(Subject.BATCH_MEMBER):
        # The member's share of the batch as built (posted if the write succeeded,
        # planned if it failed); absent when the build had not finished.
        return {
            "batch_member": True,
            "member_ok": status == 0,
            "member_bytes": row["bytes"],
            "member_descriptors": row["selected_descriptors"],
        }
    if kind == "request_bind" and subject == int(Subject.HANDOFF_IDENTITY):
        return {"handoff_identity": True}
    if kind == "handoff":
        return {"handoff_blocks": aux1, "direction": "out" if subject == 1 else "in"}
    if kind == "failed":
        name = _failure_name(status)
        return {
            "failure": name,
            "failure_class": (
                "observation_interrupted"
                if status == int(Failure.INTERRUPTED)
                else "connector_reported"
            ),
            "failure_scope": "transfer" if subject == 1 else "request",
            "engine_return_code": (
                aux0 if status == int(Failure.TRANSFER_FAILED) else None
            ),
            "cancelled": bool(aux0) if status == int(Failure.SEND_EXCEPTION) else None,
        }
    return {}


# The renamed value words of the request phase and step span kinds.
_TIMELINE_FIELDS = (
    *PHASE_VALUE_NAMES,
    "scope",
    "begin_ns",
    "end_ns",
    "steps",
    "marked_steps",
    "window_begin_ns",
    "window_end_ns",
    "busy_ns",
    "max_ns",
    "empty_steps",
    "max_requests",
)


def _step_events(events, pid, tid, ts, row, origin):
    """A marked step as a slice from the hook's own begin/end readings, and a rollup
    window as counters; the same for every connector. With a calibration both recorded
    endpoints are projected, so the displayed duration includes the clock drift;
    without one the readings are shifted from the row's timestamp inside the
    process's own clock. The simulated device clock is a separate track."""
    subject = row["subject"]
    if subject == int(StepSubject.STEP):
        begin, end = row["begin_ns"], row["end_ns"]
        if begin is not None and end is not None and end >= begin:
            # each endpoint rounded once, from its exact value relative to the
            # origin, so a step ending where the next begins meets it exactly
            ends = row.get("_projected_ends")
            if ends is not None and None not in ends:
                start_ns = round(ends[0].time_ns - origin)
                end_ns = round(ends[1].time_ns - origin)
            else:
                row_ns = _ns(ts)  # the row's own time, in the process's clock
                start_ns = row_ns + (begin - row["time_ns"])
                end_ns = row_ns + (end - row["time_ns"])
            events.append(
                {
                    "ph": "X",
                    "pid": pid,
                    "tid": tid,
                    "ts": start_ns / 1000,
                    "dur": (end_ns - start_ns) / 1000,
                    "name": "step host span (shared batch)",
                    "args": {"step": row["step"], "scope": str(row["scope"])},
                    "_ns": (start_ns, end_ns),
                }
            )
    elif subject in (int(StepSubject.WORKER_WINDOW), int(StepSubject.SCHEDULER_WINDOW)):
        begin, end = row["window_begin_ns"], row["window_end_ns"]
        counters = {"steps": row["steps"], "empty_steps": row["empty_steps"]}
        worker = subject == int(StepSubject.WORKER_WINDOW)
        if worker and end and begin is not None and end > begin:
            counters["busy_fraction"] = (row["busy_ns"] or 0) / (end - begin)
        events.append(
            {
                "ph": "C",
                "pid": pid,
                "tid": tid,
                "ts": ts,
                "name": "step window",
                "args": {k: v for k, v in counters.items() if v is not None},
            }
        )


def _ns(value):
    """A trace timestamp or duration (microseconds) in whole nanoseconds."""
    return round(value * 1000)


def _whole_ns(events):
    """Every timestamp at a whole nanosecond, and each span's start and end
    rounded once (its duration their difference): Perfetto rounds a span's
    start and duration to nanoseconds independently, so adjacent spans whose
    boundary fell between two nanoseconds could otherwise overlap by one. A
    span's end is taken from its exact endpoints (``_ns``, a step's) or the
    timestamp of the row that closed it (``_end_ts``), never rebuilt as start
    plus duration; neither helper key is emitted."""
    for event in events:
        ts = event.get("ts")
        if not isinstance(ts, (int, float)):
            continue
        exact = event.pop("_ns", None)  # a span's exact integer endpoints
        start = exact[0] if exact else _ns(ts)
        if event.get("ph") == "X":
            # a span closed by a row ends at that row's own timestamp, so it
            # rounds as anything starting at that row does
            end = exact[1] if exact else _ns(event.pop("_end_ts", ts + event["dur"]))
            event["dur"] = (end - start) / 1000
        event["ts"] = start / 1000


def _shift_to_non_negative(events, origin):
    """The origin moved back, and every event with it, by the least whole
    number of nanoseconds that leaves no timestamp negative (a span can start
    at a reading taken before the document's first record, and Perfetto
    drops an event whose timestamp is negative). Returns the new origin and
    the shift in ns (0 when nothing started before it)."""
    earliest = min((e["ts"] for e in events
                    if isinstance(e.get("ts"), (int, float))), default=0)  # fmt: skip
    if origin is None or earliest >= 0:
        return origin, 0
    shift_ns = math.ceil(-earliest * 1000 - 1e-6)  # whole ns after _whole_ns
    for event in events:
        if isinstance(event.get("ts"), (int, float)):
            event["ts"] = (_ns(event["ts"]) + shift_ns) / 1000
    return origin - shift_ns, shift_ns


def _overlap_lanes(events):
    """Spans (``X``) that partly overlap another span on their track, which
    Perfetto cannot nest, each moved to the first extra lane of that track
    where it nests: a track of its own (a new tid), named after the original
    one. Spans that nest stay where they are. Returns how many moved."""
    tracks = {}
    for event in events:
        if event.get("ph") == "X":
            tracks.setdefault((event["pid"], event["tid"]), []).append(event)
    taken = [e["tid"] for e in events if isinstance(e.get("tid"), int)]
    next_tid = max(taken, default=0) + 1
    moved = 0
    for (pid, tid), spans in sorted(tracks.items(), key=lambda kv: str(kv[0])):
        # in whole ns, as Perfetto reads them: start and duration each rounded
        spans.sort(key=lambda e: (_ns(e["ts"]), -_ns(e["dur"])))
        lanes = []  # per lane: the stack of open span ends, and its tid
        for span in spans:
            start = _ns(span["ts"])
            end = start + _ns(span["dur"])
            for lane in lanes:
                stack = lane["open"]
                while stack and stack[-1] <= start:
                    stack.pop()
                if not stack or end <= stack[-1]:
                    break
            else:
                lane = {"open": [], "tid": tid if not lanes else next_tid}
                if lanes:
                    events.append({
                        "ph": "M", "pid": pid, "tid": next_tid, "name": "thread_name",
                        "args": {"name": f"track {tid}, overlap lane {len(lanes)}"},
                    })  # fmt: skip
                    next_tid += 1
                lanes.append(lane)
            lane["open"].append(end)
            if lane["tid"] != tid:
                span["tid"] = lane["tid"]
                moved += 1
    return moved


def _event_name(row, meta=None):
    if row["kind"] == "request_phase":
        try:
            return f"request_phase:{RequestPhase(row['subject']).name.lower()}"
        except ValueError:
            return "request_phase"
    if row["kind"] == "step_span":
        try:
            return f"step_span:{StepSubject(row['subject']).name.lower()}"
        except ValueError:
            return "step_span"
    if meta is not None and _is_mooncake(meta):
        kind, subject = row["kind"], row["subject"]
        if kind == "complete_observed":
            if subject == 2:
                return "recv_finished_all"
            return "write_complete" if row["transfer"] else "recv_complete"
        if kind == "request_bind" and subject == int(Subject.BATCH_MEMBER):
            return "batch_member"
        if kind == "request_bind" and subject == int(Subject.HANDOFF_IDENTITY):
            return "handoff_identity"
        if kind == "failed" and row["status"] == int(Failure.INTERRUPTED):
            return "observation_interrupted"
        if kind == "release_requested":
            return "release_requested_all"
        return kind
    if row["kind"] in ("complete_observed", "senders_done", "release_requested"):
        scope = {1: "worker", 2: "scheduler"}.get(row["subject"])
        if scope and row["kind"] == "complete_observed":
            return "complete_observed" if scope == "worker" else "recv_finished_all"
        if scope and row["kind"] == "release_requested":
            return "release_requested_all"
    return row["kind"]


def _load_summary(path):
    """The capture's ``profiler.json`` (its adapter report), or None."""
    try:
        value = json.loads((Path(path).parent / "profiler.json").read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _collector_events(row, pid, ts, loss):
    """A collector record as counter samples plus one descriptive instant.

    One counter track per target, label set and reset generation: two endpoints with
    the same labels never share a track, and a counter reset starts a new track
    rather than drawing a drop. The counter's values are only the numeric fields;
    the sample's identity, completeness and discontinuity go on the instant event at
    the same time, never as counter values.
    """
    fields = row.get("fields") or {}
    target = row.get("target") or {}
    who = (
        target.get("id"),
        target.get("engine_id"),
        json.dumps(target.get("rank") or {}, sort_keys=True),
        target.get("endpoint"),
        target.get("process_id"),
        target.get("pid"),
    )
    track = (
        f"{row['kind']} {json.dumps(who)} "
        f"{json.dumps(row.get('labels') or {}, sort_keys=True)} "
        f"reset {row.get('reset_generation')}"
    )
    values = {
        k: v
        for k, v in fields.items()
        if isinstance(v, int | float) and not isinstance(v, bool)
    }
    events = []
    if values:
        events.append(
            {"ph": "C", "pid": pid, "tid": 0, "ts": float(ts), "name": track,
             "args": values}
        )  # fmt: skip
    events.append(
        {
            "ph": "i",
            "s": "p",
            "pid": pid,
            "tid": 0,
            "ts": float(ts),
            "name": f"sample {track}",
            "args": {
                "sample_id": row.get("sample_id"),
                "target": target,
                "labels": row.get("labels"),
                "partial": row.get("partial"),
                "missing": row.get("missing"),
                "missing_reason": row.get("missing_reason"),
                "discontinuity": row.get("discontinuity"),
                "baseline": row.get("baseline"),
                "reset_generation": row.get("reset_generation"),
                "loss": loss,
            },
        }
    )
    return events


def _mooncake_intervals(
    events, batches, pid, tid, ts, row, args, decoder, starts, ends
):
    """Mooncake's write batch: queue (bind to executor entry), the synchronous call
    (POST_BEGIN to POST_RETURN) and bind to terminal, separately named; a batch with
    no POST_BEGIN has no call interval, and an exceptional or interrupted one no
    successful return. Handoffs pair across processes by the shared transfer ID."""
    kind, transfer = row["kind"], row["transfer"]
    key = pid, transfer

    def span(name, start):
        if ts >= start:
            events.append(
                {
                    "ph": "X",
                    "pid": pid,
                    "tid": tid,
                    "ts": start,
                    "dur": ts - start,
                    "name": name,
                    "args": args,
                    "_end_ts": ts,
                }
            )

    if kind == "handoff":
        transfer_id = decoder.resolve(row["handoff_ref"])
        if isinstance(transfer_id, str):
            side = starts if row["subject"] == 1 else ends
            side.setdefault(("mooncake", transfer_id), []).append((pid, tid, ts))
        return
    if not transfer:
        return
    if kind == "transfer_bind":
        batches[key] = {"bind": ts}
        return
    marks = batches.get(key)
    if marks is None:
        return
    if kind == "prepared":
        marks["prepared"] = ts
        span("queue until executor entry", marks["bind"])
    elif kind == "post_begin":
        marks["post_begin"] = ts
    elif kind == "post_return" and "post_begin" in marks:
        span("write call", marks.pop("post_begin"))
    elif kind in ("complete_observed", "failed"):
        status = row["status"]
        if kind == "failed" and status == int(Failure.INTERRUPTED):
            name = "write batch interrupted (observation stopped)"
        elif kind == "failed":
            name = "write batch failed"
        elif status == 2:
            name = "write batch with no data movement"
        else:
            name = "prepared to completed (write batch)"
        span(name, marks["bind"])
    elif kind == "transfer_retire":
        batches.pop(key, None)


def export_traces(paths, output_dir: str, group: ClockGroup | None = None,
                  evidence: dict | None = None,
                  evidence_status: dict | None = None):  # fmt: skip
    """Use one origin per aligned group; export unaligned clocks separately.

    Modeled time is kept in a different document even when its numbers happen
    to match wall time. No request/connection relationship is inferred.
    ``evidence`` (``process_evidence``, by process ID) goes once per process
    as a process-scoped instant, and its transfer key on its transfer events
    (``transport.transfer``); ``evidence_status`` says in each document's
    metadata what was requested and supplied.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    streams = []
    captures = {}
    run_id = None
    calibrations = {}
    # One contribution per recorded process generation: identical copies (a
    # repeated path, a file and its copy) fold, conflicting ones are refused,
    # as the summary does.
    loaded = []
    seen: dict[tuple, tuple] = {}
    for path in paths:
        item = (*_load(Path(path)), _load_summary(path))
        identity = (item[0].get("run_id"), item[0].get("process_id"))
        content = json.dumps(item[3], sort_keys=True)
        if identity in seen:
            if seen[identity][0] != content:
                raise ValueError(
                    "conflicting duplicate captures for process "
                    f"{identity[1]} of run {identity[0]}: {path} vs "
                    f"{seen[identity][1]}"
                )
            continue
        seen[identity] = (content, path)
        loaded.append(item)
    alias = _clock_aliases([item[0] for item in loaded], group)
    for meta, rows, decoder, raw, missing, summary in loaded:
        if run_id is not None and run_id != meta["run_id"]:
            raise ValueError("cannot merge different runs")
        run_id = meta["run_id"]
        if group and group.run_id is not None and group.run_id != run_id:
            raise ValueError("calibration belongs to another run")
        known = alias.get(meta["clock_id"], meta["clock_id"])
        if group and known in group.mappings:
            calibrations[known] = group.mappings[known].to_json()
        loss = any(
            row.get("type") == "end" and not row.get("complete", False) for row in raw
        ) or not any(row.get("type") == "end" for row in raw)
        ends = [row for row in raw if row.get("type") == "end"]
        counter_loss = any(
            value > 0
            for end in ends
            for key, value in end.get("stats", {}).items()
            if key.startswith("drop_") or key == "unknown_handles"
        )
        # An adapter that stopped observing (a generation interrupted at close, an
        # overflow) says so in its report even when no record was dropped.
        incomplete = (
            summary is not None and summary.get("observation_complete") is False
        )
        loss = (
            loss
            or counter_loss
            or missing
            or incomplete
            or any(
                row.get(key) and decoder.resolve(row[key]) is None
                for row in rows
                for key in ("request_ref", "handoff_ref", "peer_ref")
            )
        )
        buckets = set()
        for row in rows:
            modeled = row["kind"] == "model_step"
            projection = (
                group.project(
                    alias.get(meta["clock_id"], meta["clock_id"]), row["time_ns"]
                )
                if group is not None and not modeled
                else None
            )
            bucket = (
                ("modeled", meta["clock_id"])
                if modeled
                else ("wall", "aligned")
                if projection is not None
                else ("wall", meta["clock_id"])
            )
            buckets.add(bucket)
            if (
                group is not None
                and row["kind"] == "step_span"
                and row["subject"] == int(StepSubject.STEP)
            ):
                # A slice is drawn between its own two projected endpoints, so a
                # calibration's drift shows in its duration.
                clock = alias.get(meta["clock_id"], meta["clock_id"])
                row["_projected_ends"] = (
                    group.project(clock, row["begin_ns"]),
                    group.project(clock, row["end_ns"]),
                )
            streams.append((bucket, meta, row, decoder, projection, loss))
        if not buckets:
            aligned = group is not None and (
                meta["clock_id"] == group.reference
                or meta["clock_id"] in group.mappings
                or meta["clock_id"] in alias
            )
            buckets.add(
                ("modeled", meta["clock_id"])
                if meta.get("time_domain") == "modeled"
                else ("wall", "aligned" if aligned else meta["clock_id"])
            )
        sequences = [row["sequence"] for row in raw if "sequence" in row]
        for bucket in buckets:
            captures.setdefault(bucket, []).append(
                {
                    **meta,
                    "end_present": bool(ends),
                    "end_records": ends,
                    "counters": ends[-1].get("stats", {}) if ends else None,
                    "final_sequence": max(sequences, default=0),
                    "missing_sequences": missing,
                    "loss": loss,
                    "observation": None
                    if summary is None
                    else {
                        key: summary.get(key)
                        for key in (
                            "observation_complete",
                            "interrupted_generations",
                            "inflight_overflow",
                            "late_hooks",
                            "hook_errors",
                        )
                    },
                }
            )
    documents = {}
    for bucket in sorted(captures):
        subset = [item for item in streams if item[0] == bucket]
        origin = min(
            (
                item[4].time_ns if item[4] is not None else item[2]["time_ns"]
                for item in subset
            ),
            default=None,
        )
        events = []
        processes = {
            p: i + 1
            for i, p in enumerate(sorted({c["process_id"] for c in captures[bucket]}))
        }
        pending = {}
        requests = {}
        flow_starts = {}
        flow_ends = {}
        for capture in captures[bucket]:
            pid = processes[capture["process_id"]]
            if pid in requests:
                continue
            requests[pid] = {}
            events.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": 0,
                    "name": "process_name",
                    "args": {"name": str(capture.get("context", {}))},
                }
            )
        batches = {}
        for _, meta, row, decoder, projected, loss in sorted(
            subset, key=lambda x: (x[1]["process_id"], x[2]["sequence"])
        ):
            pid = processes[meta["process_id"]]
            if row["kind"] in _COLLECTOR_KINDS:
                timestamp = projected.time_ns if projected else row["time_ns"]
                events.extend(
                    _collector_events(row, pid, round(timestamp - origin) / 1000, loss)
                )
                continue
            mooncake = _is_mooncake(meta)
            request_ref = row["request_ref"]
            lanes = requests[pid]
            lane = (
                (row["scope"], row["entity"]) if "probe_schema" in row else request_ref
            )
            if lane not in lanes:
                lanes[lane] = len(lanes) + 1
            tid = lanes[lane]
            timestamp = projected.time_ns if projected else row["time_ns"]
            # rounded to a whole ns from the exact (projected) time, as a
            # step's endpoints are, so records and spans sharing an instant meet
            ts = round(timestamp - origin) / 1000
            request = decoder.resolve(request_ref)
            args = {
                "sequence": str(row["sequence"]),
                "raw_ns": str(row["time_ns"]),
                "clock_generation": meta["clock_id"],
                "request": request,
                "request_resolution": (
                    "known"
                    if request is not None
                    else "missing"
                    if request_ref
                    else "not_supplied"
                ),
                "handoff": decoder.resolve(row["handoff_ref"]),
                "peer": decoder.resolve(row["peer_ref"]),
                "transfer": str(row["transfer"]),
                "context": row["context"],
                "subject": str(row["subject"]),
                "status": row["status"],
                "unbound_handle": row["unbound_handle"],
                **{name: row.get(name) for name in VALUE_NAMES},
                **{name: row[name] for name in _TIMELINE_FIELDS if name in row},
                **_semantics(row, meta),
                "transport": _tagged_transport(
                    row["transport"], meta,
                    None if evidence is None
                    else evidence.get(meta["process_id"]), row),
                "loss": loss,
                "uncertainty_ns": projected.uncertainty_ns if projected else None,
                "drift_known": projected.drift_known if projected else False,
                "extrapolated": projected.extrapolated if projected else False,
                "clock_alias": alias.get(meta["clock_id"]),
                "thread": row.get("tid"),
                "clock_model": (
                    "modeled_elapsed"
                    if bucket[0] == "modeled"
                    else "linear_estimate_not_a_bound"
                    if projected
                    else "unaligned_local"
                ),
            }
            events.append(
                {
                    "ph": "i",
                    "s": "t",
                    "pid": pid,
                    "tid": tid,
                    "ts": ts,
                    "name": _event_name(row, meta),
                    "args": args,
                }
            )
            if "probe_schema" in row:
                data = (
                    row["transport"].get(row["transport"]["kind"])
                    or row["observation"]
                    or {}
                )
                fields = data.get("fields", {})
                values = (
                    fields.items()
                    if isinstance(fields, dict)
                    else ((field["name"], field) for field in fields)
                )
                for name, field in values:
                    if field.get("value") is not None and field.get("sentinel") is None:
                        events.append(
                            {
                                "ph": "C",
                                "pid": pid,
                                "tid": tid,
                                "ts": ts,
                                "name": (
                                    f"{row['entity']}:{name} "
                                    f"[{field.get('unit', 'unknown')}]"
                                ),
                                "args": {
                                    field.get("meaning", "unknown"): field["value"]
                                },
                            }
                        )
            if row["kind"] == "step_span":
                _step_events(events, pid, tid, ts, row, origin)
                continue
            if mooncake:
                _mooncake_intervals(
                    events,
                    batches,
                    pid,
                    tid,
                    ts,
                    row,
                    args,
                    decoder,
                    flow_starts,
                    flow_ends,
                )
                continue
            if row["kind"] == "model_step" and row["duration0_ns"] is not None:
                events.append(
                    {
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": ts,
                        "dur": row["duration0_ns"] / 1000,
                        "name": "modeled device step",
                        "args": args,
                    }
                )
            if row["kind"] == "notify_observed" and request_ref:
                # the producer rank this notification reached (the rank the
                # worker records with every row): one consumer READ per
                # producer rank, keyed by the rank it read from
                producer = (meta.get("context") or {}).get("engine_id")
                if isinstance(request, str) and isinstance(producer, str):
                    # with the readers the producer rank expected: a
                    # notification names no reader, so with several expected
                    # it cannot tell which READ it reports
                    flow_ends.setdefault(
                        (producer, request, row["context"]), []
                    ).append((pid, tid, ts, row["aux1"]))
            handshake = (pid, "handshake", row["peer_ref"])
            if row["kind"] == "handshake_begin":
                pending[handshake] = ts
            elif (
                row["kind"] == "handshake_end"
                and not request_ref
                and handshake in pending
            ):
                start = pending.pop(handshake)
                if ts >= start:
                    events.append(
                        {
                            "ph": "X",
                            "pid": pid,
                            "tid": tid,
                            "ts": start,
                            "dur": ts - start,
                            "name": "handshake",
                            "args": args,
                            "_end_ts": ts,
                        }
                    )
            key = pid, row["transfer"]
            if row["transfer"] and row["kind"] == "transfer_bind":
                pending[key] = ts, row["kind"]
                producer = decoder.resolve(row["peer_ref"])
                handoff = decoder.resolve(row["handoff_ref"])
                if isinstance(handoff, str) and isinstance(producer, str):
                    # the READ's remote (producer) rank is its subject
                    flow_starts.setdefault(
                        (producer, handoff, row["subject"]), []
                    ).append((pid, tid, ts))
            if row["transfer"] and row["kind"] in ("post_begin", "post_return"):
                if row["kind"] == "post_return" and key in pending:
                    start, name = pending.pop(key)
                    if name in ("post_begin", "transfer_bind"):
                        events.append(
                            {
                                "ph": "X",
                                "pid": pid,
                                "tid": tid,
                                "ts": start,
                                "dur": ts - start,
                                "name": (
                                    "post call"
                                    if name == "post_begin"
                                    else "prepared to posted"
                                ),
                                "args": args,
                                "_end_ts": ts,
                            }
                        )
                pending[key] = ts, row["kind"]
            elif row["kind"] == "complete_observed" and key in pending:
                start, phase = pending.pop(key)
                if phase != "post_return":
                    continue
                events.append(
                    {
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": start,
                        "dur": ts - start,
                        "name": "READ until observed DONE",
                        "args": args,
                        "_end_ts": ts,
                    }
                )
        flows = 0
        omitted = 0
        reversed_flows = 0
        for name, starts in flow_starts.items():
            ends = flow_ends.get(name, [])
            if not ends:
                continue
            readers = ends[0][3] if len(ends[0]) > 3 else None
            if len(starts) != 1 or len(ends) != 1 or starts[0][0] == ends[0][0] or (
                isinstance(readers, int) and readers > 1
            ):
                # Several reads or notifications of one (producer, request,
                # rank) are repeated occurrences or an unresolved fan-in, and a
                # notification expecting several readers cannot name the one
                # it reports even when only one READ was recorded: no arrow
                # rather than a guess.
                omitted += 1
                continue
            start, end = starts[0][:3], ends[0][:3]
            if end[2] < start[2]:
                # The arrow joins the two records of one handoff in time order
                # (Perfetto drops a flow whose end precedes its start). Which
                # record comes first depends on the deployment: a Mooncake
                # consumer can take its handoff before the producer's.
                start, end = end, start
                reversed_flows += 1
            flows += 1
            for phase, (fpid, ftid, fts) in (("s", start), ("f", end)):
                events.append(
                    {
                        "ph": phase,
                        "bp": "e",
                        "cat": "kv_handoff",
                        "name": "handoff",
                        "id": flows,
                        "pid": fpid,
                        "tid": ftid,
                        "ts": fts,
                    }
                )
        _whole_ns(events)
        origin, shift_ns = _shift_to_non_negative(events, origin)
        moved = _overlap_lanes(events)
        if evidence:
            # Each process's evidence once, as a process-scoped instant (an
            # event Perfetto's importer keeps with its arguments, which a
            # process_name metadata event's are not), at that process's
            # earliest timestamp in this document (none negative).
            first = {}
            for event in events:
                ts = event.get("ts")
                if isinstance(ts, (int, float)) and ts >= 0:
                    first[event["pid"]] = min(first.get(event["pid"], ts), ts)
            emitted = set()  # once per process, even when a capture is given twice
            for capture in captures[bucket]:
                found = evidence.get(capture["process_id"])
                pid = processes[capture["process_id"]]
                if found is None or pid not in first or pid in emitted:
                    continue
                emitted.add(pid)
                events.append({
                    "ph": "i", "s": "p", "pid": pid, "tid": 0, "ts": first[pid],
                    "name": "worker transport evidence",
                    "args": {"transport_evidence": found},
                })  # fmt: skip
        document = {
            "traceEvents": events,
            "displayTimeUnit": "ms",
            "metadata": {
                "clock_group": bucket,
                # whole nanoseconds (a projected clock's origin can be a
                # fraction: its exact value is kept beside it)
                "origin_ns": str(math.floor(origin)) if origin is not None else None,
                **(
                    {"origin_ns_exact": str(origin)}
                    if origin is not None and origin != math.floor(origin)
                    else {}
                ),
                "captures": captures[bucket],
                "calibrations": calibrations if bucket[0] == "wall" else {},
                "cross_process_flows": (
                    "exact_recorded_handoff_ids" if flows else "none_matched"
                ),
                "flows_omitted_ambiguous": omitted,
                # flows drawn from the record of the side named as their end
                # (the consumer's, for a Mooncake handoff it took first)
                "flows_time_ordered_reversed": reversed_flows,
                # how far the origin moved back so that no event starts
                # before it, and how many spans moved to an overlap lane
                "origin_shift_ns": shift_ns,
                "spans_on_overlap_lanes": moved,
                "transport_evidence": evidence_status or (
                    {"requested": True, "applied": "yes"} if evidence is not None
                    else {"requested": False}),
            },
        }
        name = f"{bucket[0]}-{len(documents)}.perfetto.json"
        path = output / name
        path.write_text(json.dumps(document))
        documents[bucket] = path
    return documents


def import_modeled_steps(step_log, output_path, *, run_id: str):
    """Convert an existing step log offline; never enable a live step logger."""
    import math
    from uuid import uuid4

    from .schema import dump_line

    metadata = {
        "type": "metadata",
        "schema": 1,
        "run_id": run_id,
        "process_id": str(uuid4()),
        "clock_id": str(uuid4()),
        "context": {"role": "modeled", "source": str(step_log)},
        "time_domain": "modeled",
    }
    elapsed = 0
    sequence = 0
    with Path(step_log).open() as source, Path(output_path).open("wb") as out:
        for line in source:
            record = json.loads(line)
            if "timing" in record:
                if sequence or "timing" in metadata:
                    raise ValueError("split restarted timing logs before import")
                metadata["timing"] = record["timing"]
                continue
            if "step" not in record or "cost" not in record:
                continue
            device = record["cost"].get("device_s")
            host = record["cost"].get("host_s", 0)
            if not all(
                type(v) in (float, int) and math.isfinite(v) and v >= 0
                for v in (device, host)
            ):
                raise ValueError("invalid modeled cost")
            if not sequence:
                out.write(dump_line(metadata))
            sequence += 1
            duration = round(device * 1_000_000_000)
            out.write(
                dump_line(
                    {
                        "schema": 1,
                        "type": "event",
                        "kind": "model_step",
                        "time_ns": elapsed,
                        "sequence": sequence,
                        "context": 0,
                        "request_ref": 0,
                        "handoff_ref": 0,
                        "peer_ref": 0,
                        "transfer": 0,
                        "subject": sequence,
                        "status": 0,
                        "unbound_handle": False,
                        "transport": {"kind": "unknown", "backend": None},
                        **dict.fromkeys(VALUE_NAMES),
                        "duration0_ns": duration,
                        "duration1_ns": round(host * 1_000_000_000),
                    }
                )
            )
            elapsed += duration
        if not sequence:
            out.write(dump_line(metadata))
        out.write(dump_line({"schema": 1, "type": "end", "complete": True}))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-clock")
    parser.add_argument("--calibration", action="append", default=[])
    parser.add_argument(
        "--ucx-protocols", action="append", default=[],
        help="a ucx_protocols document: the UCX workers' evidence is attached "
        "to their events",
    )
    parser.add_argument(
        "--libfabric-providers", action="append", default=[],
        help="a libfabric_providers document: the LIBFABRIC workers' evidence "
        "is attached to their events",
    )
    parser.add_argument(
        "--transport-evidence", action="store_true",
        help="attach the summary's transport resolution even without "
        "documents (collector captures among the traces are evidence)",
    )
    args = parser.parse_args()
    domains = {}
    if args.calibration:
        for path in args.traces:
            # a capture's clock and its domain, from its metadata row
            with open(path) as stream:
                meta = json.loads(stream.readline())
            if isinstance(meta, dict) and meta.get("clock_id"):
                domains[meta["clock_id"]] = _domain(meta)
    group = clock_group(
        [json.loads(Path(p).read_text()) for p in args.calibration],
        domains,
        args.reference_clock,
    )
    reference = group.reference if group is not None else None
    evidence, status = None, {"requested": False}
    if args.ucx_protocols or args.libfabric_providers or args.transport_evidence:
        from .summary import _is_collector, summarize

        supplied = {
            "collectors": sum(1 for path in args.traces if _is_collector(Path(path))),
            "ucx_protocols": len(args.ucx_protocols),
            "libfabric_providers": len(args.libfabric_providers),
        }
        status = {"requested": True, "supplied": supplied}
        if not any(supplied.values()):
            status["applied"] = "no: no evidence input was supplied"
        else:
            try:
                evidence = process_evidence(summarize(
                    args.traces, args.calibration or None, reference,
                    args.ucx_protocols or None, args.libfabric_providers or None))
                status["applied"] = "yes"
            except ValueError as error:  # no recorder, or a malformed document
                status["applied"] = f"no: the summary could not use it: {error}"
    export_traces(args.traces, args.output_dir, group, evidence, status)


if __name__ == "__main__":
    main()
