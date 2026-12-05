# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline per-transfer and per-request analysis summary of profiler captures.

Reads the JSONL files the sink writes (the same loader contract as the
Perfetto exporter) and reports phase timings from the recorded control
points. Durations are computed only inside one process's recorded clock;
cross-process spans require saved clock calibrations and reuse the
exporter's projection rules, uncertainty included.

Nothing here touches serving, the connector or the transports: this is an
offline report, and every field comes from the records. A metric the
records do not carry is reported in ``not_available``, never invented.
"""

import argparse
import json
import math
from pathlib import Path

from . import timeline
from .clock import clock_group
from .perfetto import _clock_aliases, _domain, _load
from .schema import Failure, Subject
from .transport import combined, ucx_lane_class

# The loader yields kind names as lower-case strings (the JSONL rows); these
# sets are checked against schema.EventKind in the tests.
_PREPARED = frozenset(("transfer_bind", "prepared"))
_POST_BEGIN = frozenset(("post_begin",))
_POST_RETURN = frozenset(("post_return",))
_COMPLETE = frozenset(("complete_observed",))
_RETIRE = "transfer_retire"
_FAILED = "failed"
_BEGIN = "handshake_begin"
_END = "handshake_end"
# Request-scoped rows, keyed by a resolved request id.
_REQUEST_KINDS = frozenset(
    (
        "request_bind",
        "handoff",
        "notify_requested",
        "notify_send_return",
        "notify_observed",
        "senders_done",
        "release_requested",
        "blocks_released",
    )
)
_DURATION_KEYS = (
    "handshake_duration_ns",
    "prepared_to_posted_ns",
    "posted_to_completed_ns",
)
# Failure types that report on finished work (a notification, a release).
# Any other code, including unknown ones, is required work that failed.
_CLEANUP_CODES = frozenset(
    (
        Failure.NOTIFICATION_FAILED.name,
        Failure.LATE_NOTIFICATION.name,
        Failure.TRANSFER_RELEASE_FAILED.name,
    )
)


def _is_member(row):
    """A Mooncake write-batch member row: an association of a request with a batch,
    never a request occurrence of its own."""
    return row["kind"] == "request_bind" and row["subject"] == Subject.BATCH_MEMBER


def _percentiles(samples):
    """Nearest-rank p50/p95/max with the contributing sample count."""
    ordered = sorted(samples)

    def pick(percent):
        index = max(0, math.ceil(percent * len(ordered) / 100) - 1)
        return ordered[index]

    if not ordered:
        return {"samples": 0, "p50": None, "p95": None, "max": None}
    return {
        "samples": len(ordered),
        "p50": pick(50),
        "p95": pick(95),
        "max": ordered[-1],
    }


def _backend(meta):
    backends = (meta.get("context") or {}).get("backend") or []
    if len(backends) > 1:
        return "mixed"
    return backends[0] if backends else "unknown"


def _recorded_kind(rows):
    for row in rows:
        kind = row["transport"]["kind"]
        if kind != "unknown":
            return kind
    return "unknown"


_TENT_KINDS = {"rdma": "rdma", "tcp": "tcp", "hp_tcp": "tcp"}
# How transport evidence is read into keys and proofs: raised whenever that
# reading changes, so a summary saved under an older one is rebuilt rather
# than served (the viewer checks it).
TRANSPORT_INTERPRETATION = 4
_RANK_KEYS = {"dp": "dp_rank", "tp": "tp_rank", "pp": "pp_rank", "pcp": "pcp_rank"}


def _declared_transport(context, events):
    """The recorder's per-backend transport entries, unresolved. A capture
    from before the derivation carries one manual label for the process
    (the context's string, stamped on its events): kept, as configured."""
    declared = context.get("transport")
    backends = context.get("backend") or context.get("backends") or ["unknown"]
    if isinstance(declared, list):
        return [
            {**entry, "kind": "unknown", "provenance": "derived"}
            for entry in declared
        ]
    label = declared if isinstance(declared, str) else _recorded_kind(events)
    if declared is None and label == "unknown":
        return []  # no backend's transport recorded (e.g. a frontend)
    return [
        {"backend": backend, "kind": label, "provenance": "configured"}
        for backend in backends
    ]


def _transport_key(entries):
    kind = combined(entries)
    if entries and all(e.get("provenance") == "configured" for e in entries):
        return f"{kind} (configured)"
    return kind


def load_collector(path: Path):
    """One L2 collector capture: its metadata, its transport_metrics rows and
    how many lines did not parse (skipped, reported as a problem)."""
    rows = []
    damaged = 0
    with open(path, errors="replace") as file:
        for line in file:
            if line.rstrip("\r\n"):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    damaged += 1
    meta = rows[0] if rows and rows[0].get("type") == "metadata" else None
    if meta is None:
        raise ValueError(f"{path}: no metadata")
    return {
        "path": path,
        "meta": meta,
        "rows": [
            row for row in rows
            if row.get("type") == "event" and row.get("kind") == "transport_metrics"
        ],
        "damaged_lines": damaged,
    }


def _header(path: Path):
    """(metadata, None) from the input's first record, read whole by the
    capture readers' own rule (only an empty line is skipped), or (None, why)
    when it is missing, not UTF-8, not JSON, not a metadata record, or lacks
    the capture's identity (``run_id``, ``process_id``)."""
    with open(path, "rb") as file:
        for raw in file:
            if raw.rstrip(b"\r\n"):
                break
        else:
            return None, "it has no metadata header"
    try:
        meta = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return None, "its metadata header does not decode as UTF-8"
    except ValueError:
        return None, "its metadata header does not parse"
    if not isinstance(meta, dict) or meta.get("type") != "metadata":
        return None, "its first record is not a metadata header"
    if not all(isinstance(meta.get(key), str) and meta[key]
               for key in ("run_id", "process_id")):  # fmt: skip
        return None, "its metadata header lacks the capture identity"
    return meta, None


def _first_meta(path: Path) -> dict | None:
    return _header(path)[0]


def _is_collector(path: Path) -> bool:
    return ((_first_meta(path) or {}).get("context") or {}).get("role") == "collector"


def _is_endpoint_observer(path: Path) -> bool:
    """An L3 endpoint observer's capture (probe metadata): not a recorder's."""
    return "probe_schema" in (_first_meta(path) or {})


def _recorded_endpoint(source):
    for entry in source.transport_entries:
        endpoint = entry.get("metrics_endpoint")
        if entry.get("engine") == "tent" and isinstance(endpoint, dict) and (
            endpoint.get("host") and endpoint.get("port")
        ):
            return endpoint
    return None


def _metrics_endpoint(source):
    """The TENT metrics endpoint the worker recorded at open (its TENT entry's
    ``metrics_endpoint``), or None when it recorded none or could not resolve
    one."""
    endpoint = _recorded_endpoint(source)
    return (endpoint["host"], endpoint["port"]) if endpoint else None


def _owns_listener(source) -> bool:
    """Whether the worker recorded, at open, owning the endpoint's listener."""
    return (_recorded_endpoint(source) or {}).get("listener") == "owned"


def _loopback(host):
    from .collector import is_loopback

    return is_loopback(host)


def _same_endpoint(first, second) -> bool:
    """Two (host, port) scrape destinations compared by parsed address, a
    wildcard as the loopback it reaches, so one address spelled two ways is
    one endpoint."""
    from .collector import canonical_destination

    return first is not None and second is not None and first[1] == second[1] and (
        canonical_destination(first[0]) == canonical_destination(second[0]))


def _attribute(collector, target, workers):
    """The worker source a collector target's counters belong to, or (None,
    reason). The target must name the worker's process, or its engine, or
    serve its metrics endpoint on the same host (and, for a loopback endpoint,
    in the same network namespace); a rank it names must be the worker's."""
    meta = collector["meta"]
    if target.get("process_id") or target.get("engine_id"):
        found = [
            w for w in workers
            if target.get("process_id") in (None, w.meta.get("process_id"))
            and target.get("engine_id") in (None, w.engine_id)
        ]  # fmt: skip
        basis = " and ".join(
            key for key in ("process_id", "engine_id") if target.get(key))
        if not found and target.get("process_id") and target.get("engine_id"):
            return None, "the process_id and engine_id name no single worker"
    else:
        basis = "metrics endpoint"
        try:
            from .collector import _endpoint

            endpoint = _endpoint(target.get("endpoint") or "")
        except ValueError:
            return None, "the target records no endpoint"
        if _loopback(endpoint[0]) and not meta.get("net_namespace"):
            return None, "the collector records no network namespace"
        if not meta.get("boot_id"):
            return None, "the collector records no boot ID"
        claimed = [
            w for w in workers
            if _same_endpoint(_metrics_endpoint(w), endpoint)
            and w.meta.get("boot_id") == meta.get("boot_id")
            and (not _loopback(endpoint[0])
                 or w.meta.get("net_namespace") == meta.get("net_namespace"))
        ]  # fmt: skip
        owners = [w for w in claimed if _owns_listener(w)]
        if len(owners) > 1:
            return None, (f"ambiguous: {len(owners)} workers own a listener on "
                          "the metrics endpoint")  # fmt: skip
        if claimed and not owners:
            # configured, but its listener not owned (TENT runs on, without
            # its endpoint, when another process holds the port): a candidate
            return None, (f"{len(claimed)} worker(s) configured the metrics "
                          "endpoint, none recorded owning its listener")  # fmt: skip
        found = owners
    rank = target.get("rank") or {}
    matched = [
        w for w in found
        if all(
            w.context.get(_RANK_KEYS[key]) == value
            for key, value in rank.items() if key in _RANK_KEYS
        )
    ]  # fmt: skip
    if len(matched) == 1:
        return matched[0], basis
    if found and not matched:
        return None, f"rank {rank} is not the {basis}'s worker's"
    if len(matched) > 1:
        return None, f"ambiguous: {len(matched)} workers match the {basis}"
    return None, f"no worker matches the {basis}"


def _sample_number(row):
    try:
        return int(str(row.get("sample_id")).rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return None


def _byte_intervals(rows, collector=None, target=None):
    """Positive read/write byte deltas between consecutive readings of one
    transport's series: the target's consecutive samples (no scrape missed),
    both complete, in one reset generation and without a discontinuity, the
    later's baseline not ``unavailable`` (an evicted history).

    TENT creates a transport's byte counter at its first increment, so a
    counter's first appearance counts from zero when the target's previous
    sample was complete and lacked it: that transport's series absent from the
    whole page, or the field listed as missing from its row, the later reading
    marking the series as new (``baseline: first``). Such a delta is marked
    ``from_zero``."""
    samples = {}
    for row in rows:
        number = _sample_number(row)
        if number is None:
            continue
        sample = samples.setdefault(number, {
            "complete": True, "end_ns": None, "generation": row.get("reset_generation"),
            "labels": set()})  # fmt: skip
        sample["complete"] = sample["complete"] and not row.get("partial")
        sample["end_ns"] = (row.get("scrape") or {}).get("end_ns")
        label = (row.get("labels") or {}).get("transport")
        if label is not None:
            sample["labels"].add(label)
    series = {}
    for row in rows:
        label = (row.get("labels") or {}).get("transport")
        if label is not None:
            series.setdefault(label, []).append(row)
    intervals = []
    for label, items in sorted(series.items()):
        items.sort(key=lambda r: (r.get("scrape") or {}).get("end_ns") or 0)
        seen = {}  # reset generation -> counters seen with a value
        for index, item in enumerate(items):
            known = set(seen.get(item.get("reset_generation"), set()))
            seen.setdefault(item.get("reset_generation"), set()).update(
                name for name, value in (item.get("fields") or {}).items()
                if isinstance(value, (int, float)))  # fmt: skip
            number = _sample_number(item)
            if number is None or item.get("partial") or item.get("discontinuity") or (
                item.get("baseline") == "unavailable"
            ):
                continue
            prior = items[index - 1] if index else None
            previous = samples.get(number - 1)
            if prior is not None and _sample_number(prior) == number - 1:
                if prior.get("partial") or prior.get("reset_generation") != item.get(
                    "reset_generation"
                ):
                    continue
                begin_ns = (prior.get("scrape") or {}).get("end_ns")
                prior_fields, prior_missing = prior.get("fields") or {}, set(
                    prior.get("missing") or [])
            elif (
                previous is not None and previous["complete"]
                and label not in previous["labels"]
                and previous["generation"] == item.get("reset_generation")
                and item.get("baseline") == "first"
            ):
                # the series is new: the whole previous page lacked it
                begin_ns = previous["end_ns"]
                prior_fields, prior_missing = {}, {"read_bytes", "write_bytes"}
            else:
                continue
            deltas, from_zero = {}, []
            for name in ("read_bytes", "write_bytes"):
                before = prior_fields.get(name)
                after = (item.get("fields") or {}).get(name)
                if not isinstance(after, (int, float)):
                    deltas[name] = None
                elif isinstance(before, (int, float)):
                    deltas[name] = after - before
                elif (name in prior_missing and item.get("baseline") == "first"
                      and name not in known):  # fmt: skip
                    deltas[name] = after
                    from_zero.append(name)
                else:
                    deltas[name] = None
            if any(value is not None and value > 0 for value in deltas.values()):
                intervals.append({
                    "collector": collector,
                    "target": target,
                    "transport": label,
                    "begin_ns": begin_ns,
                    "end_ns": (item.get("scrape") or {}).get("end_ns"),
                    "reset_generation": item.get("reset_generation"),
                    **deltas,
                    **({"from_zero": from_zero} if from_zero else {}),
                })  # fmt: skip
    return intervals


# NIXL's UCX backend reads KV with ucp_get (the pull connector, the only one
# profiled); a process's own endpoint (``self``) moves no KV between engines.
_UCX_KV_API = "ucp_get*"


# The fields of an evidence document the summary reads, and their types: a
# field may be absent, but one present must have its type (a list's items
# too), so a malformed document is refused by name, never half-read.
_OPTIONAL_STR, _OPTIONAL_INT = (str, type(None)), (int, type(None))
_UCX_LANE = {"transport": str, "device": _OPTIONAL_STR, "path": _OPTIONAL_INT,
             "share_percent": _OPTIONAL_INT}  # fmt: skip
_UCX_RANGE = {"start": int, "end": _OPTIONAL_INT, "selections": _OPTIONAL_INT,
              "description": _OPTIONAL_STR, "lanes_complete": bool,
              "lanes": [_UCX_LANE]}  # fmt: skip
_UCX_OPERATION = {"api": _OPTIONAL_STR, "operation": _OPTIONAL_STR,
                  "selection_counts": bool, "ranges": [_UCX_RANGE]}  # fmt: skip
_UCX_RECORDER = {"run_id": _OPTIONAL_STR, "process_id": _OPTIONAL_STR,
                 "role": _OPTIONAL_STR, "rank": _OPTIONAL_INT,
                 "engine_id": _OPTIONAL_STR}  # fmt: skip
_UCX_ENDPOINT = {"host": _OPTIONAL_STR, "pid": _OPTIONAL_INT,
                 "recorder": (_UCX_RECORDER, type(None)), "recorder_candidates": int,
                 "context": _OPTIONAL_STR, "ep_config": _OPTIONAL_INT,
                 "locality": _OPTIONAL_STR, "worker_collision_detected": bool,
                 "operations": [_UCX_OPERATION]}  # fmt: skip
_UCX_DOCUMENT = {"run_id": _OPTIONAL_STR, "unparsed": int,
                 "recorders_skipped": int, "logs": [str],
                 "coverage": {"from_launch": bool, "after_stop": bool},
                 "endpoint_configurations": [_UCX_ENDPOINT],
                 "unparsed_examples": [{"pid": _OPTIONAL_INT,
                                        "host": _OPTIONAL_STR}]}  # fmt: skip
_FI_RECORD = {"agent": _OPTIONAL_STR, "tid": _OPTIONAL_INT,
              "manager_provider": _OPTIONAL_STR, "rails": _OPTIONAL_INT,
              "rail_fabrics": [str], "libfabric_logging": bool,
              "effective_filter": _OPTIONAL_STR, "log": _OPTIONAL_STR,
              "opened": [{"fabric": _OPTIONAL_STR, "provider": _OPTIONAL_STR,
                          "version": _OPTIONAL_STR}]}  # fmt: skip
_FI_DOCUMENT = {"records": [_FI_RECORD], "unparsed": int, "conflicts": [str],
                "unparsed_examples": [{"tid": _OPTIONAL_INT}]}  # fmt: skip


def _check_fields(value, spec, where, path):
    """``value`` against ``spec`` (a type or tuple of types, a dict of field
    specs, a one-item list of an item spec, or a (dict spec, NoneType) pair
    for an object that may be null), or a ValueError naming the first field
    that fails."""
    if isinstance(spec, tuple) and any(isinstance(item, dict) for item in spec):
        if value is None and type(None) in spec:
            return
        (spec,) = [item for item in spec if isinstance(item, dict)]
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{path}: {where} is not an object")
        for field, inner in spec.items():
            if field in value:
                _check_fields(value[field], inner, f"{where}.{field}", path)
    elif isinstance(spec, list):
        if not isinstance(value, list):
            raise ValueError(f"{path}: {where} is not a list")
        for index, item in enumerate(value):
            _check_fields(item, spec[0], f"{where}[{index}]", path)
    else:
        types = spec if isinstance(spec, tuple) else (spec,)
        # a JSON boolean is no count, and a count no boolean
        if (isinstance(value, bool) and bool not in types) or not isinstance(
            value, types
        ):
            expected = " or ".join(t.__name__ for t in types)
            raise ValueError(f"{path}: {where} is {type(value).__name__}, "
                             f"not {expected}")  # fmt: skip


def unreadable_document(source, path, error) -> dict:
    """The stand-in for an evidence document that could not be read: its
    content is unknown, so it may be any node's (see the READ proofs)."""
    return {"path": str(path), "document": {
        "schema": 1, "source": source, "unreadable": True,
        "unavailable": f"unreadable: {type(error).__name__}: {error}"}}  # fmt: skip


def ucx_protocols_document(document, path) -> dict:
    """A parsed ``ucx_protocols`` document checked for the shape the summary
    reads, or a ValueError."""
    if not isinstance(document, dict) or (
        document.get("source") != "UCX_PROTO_INFO" and "unavailable" not in document
    ):
        raise ValueError(f"{path}: not a UCX protocol-table document")
    _check_fields(document, _UCX_DOCUMENT, "document", path)
    return {"path": str(path), "document": document}


def load_ucx_protocols(path):
    """One ``ucx_protocols`` document (a node's parsed UCX_PROTO_INFO tables,
    joined by PID to its recorders), or that node's ``unavailable`` record."""
    return ucx_protocols_document(json.loads(Path(path).read_text()), path)


def _ucx_range(item):
    """A range's lanes by class: the network kinds, and the local and
    unclassified lanes kept apart (never dropped, never taken as network)."""
    classes = {"network": set(), "local": [], "unclassified": []}
    for lane in item.get("lanes") or []:
        name = lane.get("transport") or ""
        kind = ucx_lane_class(name)
        if kind in ("tcp", "rdma"):
            classes["network"].add(kind)
        else:
            classes[kind].append(f"{name}/{lane.get('device')}")
    return {
        "start": item.get("start"), "end": item.get("end"),
        "selections": item.get("selections"), "description": item.get("description"),
        "lanes": item.get("lanes"),
        "lanes_complete": item.get("lanes_complete") is True,
        "network": sorted(classes["network"]),
        "local": classes["local"], "unclassified": classes["unclassified"],
    }  # fmt: skip


def _ucx_selection(operation):
    """The lanes an operation's table shows selected, from its applicable
    ranges: with UCX_PROTO_INFO=used counts, those selected at least once;
    without, every range (the read sizes are not recorded per read), so only
    the network kinds every range includes are known. Returns every range
    (raw), the known network kinds, the applicable local and unclassified
    lanes, and why nothing is known when nothing is."""
    ranges = [_ucx_range(item) for item in operation.get("ranges") or []]
    counted = bool(operation.get("selection_counts"))
    applicable = (
        [r for r in ranges if (r["selections"] or 0) > 0] if counted else ranges
    )
    local = sorted({lane for r in applicable for lane in r["local"]})
    unclassified = sorted({lane for r in applicable for lane in r["unclassified"]})
    if not applicable:
        reason = ("no range of this operation was selected" if counted
                  else "the table has no range")  # fmt: skip
        return ranges, [], local, unclassified, reason
    if counted:
        kinds = sorted({k for r in applicable for k in r["network"]})
    else:
        kinds = sorted(set.intersection(*(set(r["network"]) for r in applicable)))
    if kinds:
        return ranges, kinds, local, unclassified, None
    if not counted and any(r["network"] for r in applicable):
        reason = ("ranges select different lanes and message sizes are not "
                  "recorded per read")  # fmt: skip
    elif unclassified:
        reason = "its selected transport is unclassified"
    else:
        reason = "its selected ranges use no network lane"
    return ranges, kinds, local, unclassified, reason


def _ucx_names_agent(context, agent):
    """UCX names a UCP context after NIXL's agent, truncated to 31 characters."""
    return bool(context and agent) and context == agent[: len(context)] and (
        len(context) >= min(len(agent), 31))  # fmt: skip


def _ucx_observations(sources, documents, run_id, problems):
    """Each UCX worker's KV reads as its own UCX_PROTO_INFO tables show them:
    a ``ucp_get*`` table of a process whose PID was joined to one recorder of
    this run, on a consumer-capable worker, in the UCP context named after
    that worker's NIXL agent (so another process or run reusing the PID, or
    another UCP context, never counts). Process scope only: UCX numbers
    endpoint configurations per UCP worker without naming it, and a table
    names no peer or transfer. Unmatched tables stay as diagnostics."""
    by_process = {s.meta["process_id"]: s for s in sources}
    attributions, rows = [], []
    seen = set()
    for item in documents:
        document = item["document"]
        content = json.dumps(document, sort_keys=True)
        if content in seen:
            continue
        seen.add(content)
        if "unavailable" in document:
            attributions.append({
                "evidence": "ucx_protocol_tables", "document": item["path"],
                "source": None, "basis": None,
                "reason": f"node not covered: {document['unavailable']}",
            })  # fmt: skip
            continue
        unparsed = document.get("unparsed") or 0
        skipped = document.get("recorders_skipped") or 0
        if unparsed or skipped:
            # a lost table and a worker that issued no GET look alike: say so
            attributions.append({
                "evidence": "ucx_protocol_tables", "document": item["path"],
                "source": None, "basis": None,
                "reason": f"node partly covered: {unparsed} table(s) unparsed, "
                f"{skipped} recorder(s) skipped",
                "unparsed_pids": sorted({
                    e.get("pid") for e in document.get("unparsed_examples") or []
                    if e.get("pid") is not None}),
                "unparsed_examples": document.get("unparsed_examples") or [],
                "recorders_skipped_examples":
                    document.get("recorders_skipped_examples") or [],
            })  # fmt: skip
        for endpoint in document.get("endpoint_configurations") or []:
            locality = endpoint.get("locality")
            kv = [o for o in endpoint.get("operations") or []
                  if o.get("api") == _UCX_KV_API]  # fmt: skip
            if locality == "self" or not kv:
                continue
            recorder = endpoint.get("recorder")
            identity = (recorder or {}).get("process_id")
            source = by_process.get(identity)
            reason = None
            if document.get("run_id") != run_id:
                reason = "the document is not restricted to this run"
            elif recorder is not None and not identity:
                # joined to a recorder it does not name: unresolved
                reason = "its recorder names no process"
            elif recorder is None:
                reason = (f"its PID matches {endpoint.get('recorder_candidates')} "
                          "recorders")  # fmt: skip
            elif source is None or recorder.get("run_id") != run_id:
                reason = "its recorder is not among this run's inputs"
            elif source.role != "worker" or source.context.get("kv_role") not in (
                "kv_consumer", "kv_both"
            ):
                reason = "its recorder is not a consumer-capable worker"
            elif not any(e.get("backend") == "UCX" for e in source.transport_entries):
                reason = "its worker declares no UCX backend"
            elif not _ucx_names_agent(endpoint.get("context"),
                                      source.context.get("nixl_agent")):  # fmt: skip
                reason = "its UCP context is not this worker's NIXL agent"
            tables = []
            for operation in kv:
                ranges, kinds, local, unclassified, unresolved = _ucx_selection(
                    operation)
                tables.append({
                    "operation": operation.get("operation"),
                    "selection_counts": operation.get("selection_counts"),
                    "ranges": ranges, "kinds": kinds, "unresolved": unresolved,
                    "local": local, "unclassified": unclassified,
                })  # fmt: skip
            attributions.append({
                "evidence": "ucx_protocol_tables",
                "document": item["path"],
                "pid": endpoint.get("pid"),
                "context": endpoint.get("context"),
                "ep_config": endpoint.get("ep_config"),
                "locality": locality,
                "source": None if reason else source.index,
                "basis": None if reason else "pid and NIXL agent",
                "reason": reason,
                # an unmatched table stays a diagnostic of its process
                **({"tables": tables} if reason else {}),
            })  # fmt: skip
            if reason:
                continue
            for table in tables:
                rows.append({
                    "basis": "ucx_protocol_tables",
                    "source": source.index,
                    "process_id": source.meta["process_id"],
                    "backend": "UCX",
                    "document": item["path"],
                    "pid": endpoint.get("pid"),
                    "host": endpoint.get("host"),
                    "locality": locality,
                    "ep_config": endpoint.get("ep_config"),
                    "worker_collision_detected": endpoint.get(
                        "worker_collision_detected"),
                    **table,
                })  # fmt: skip
    if not documents:
        return attributions, rows
    for source in sources:
        for entry in source.transport_entries:
            if entry.get("backend") != "UCX" or source.role != "worker":
                continue
            mine = [r for r in rows if r["source"] == source.index]
            observed = sorted({k for r in mine for k in r["kinds"]})
            entry["observed"] = observed if mine else None
            if not mine:
                producer = source.context.get("kv_role") == "kv_producer"
                entry["observation"] = "no ucp_get* table attributed to this worker" + (
                    " (a producer issues none under the pull connector)"
                    if producer else "")  # fmt: skip
            elif not observed:
                entry["observation"] = next(
                    r["unresolved"] for r in mine if r["unresolved"])
            unclassified = sorted({lane for r in mine for lane in r["unclassified"]})
            if unclassified:
                entry["unclassified_lanes"] = unclassified
            candidates = entry.get("candidates")
            # a contradiction only against UCX's effective UCX_TLS, when known
            known = "value" in (entry.get("effective") or {})
            outside = sorted(set(observed) - set(candidates or [])) if (
                entry.get("provenance") == "derived" and candidates is not None
                and known
            ) else []  # fmt: skip
            if outside:
                problems.append({
                    "source": source.index,
                    "process_id": source.meta["process_id"],
                    "kind": "transport_outside_configuration",
                    "detail": f"UCX selected {outside} for its KV reads, not "
                    f"among its candidates {candidates}",
                })  # fmt: skip
    return attributions, rows


# libfabric core providers by wire transport (certain cases only); a utility
# provider (ofi_rxm, a hook, lnx) layers over a core and alone names no wire.
_FI_WIRE = {"tcp": "tcp", "sockets": "tcp", "verbs": "rdma"}


def _fi_utility(provider: str) -> bool:
    return provider.startswith(("ofi_", "hook")) or provider in ("lnx", "rxm", "rxd")


def libfabric_providers_document(document, path) -> dict:
    """A parsed ``libfabric_providers`` document checked for the shape the
    summary reads, or a ValueError."""
    if not isinstance(document, dict) or (
        document.get("source") != "NIXL_LIBFABRIC_LOG" and "unavailable" not in document
    ):
        raise ValueError(f"{path}: not a LIBFABRIC provider document")
    _check_fields(document, _FI_DOCUMENT, "document", path)
    return {"path": str(path), "document": document}


def load_libfabric_providers(path):
    """One ``libfabric_providers`` document (the agents' rail records of a
    node's logs), or that node's ``unavailable`` record."""
    return libfabric_providers_document(json.loads(Path(path).read_text()), path)


def _filter_excludes(value, provider):
    """Whether libfabric's effective FI_PROVIDER ``value`` (as libfabric read
    it) provably excludes the opened core ``provider``, by libfabric's own
    rules: names compared case-insensitively, a ``^`` list excludes the names
    it lists, any other list keeps only them. A list with a layered or utility
    name is not decided here (a utility opens its core under it)."""
    if not isinstance(value, str) or not value.strip():
        return False
    negated = value.startswith("^")
    names = [name.strip().lower() for name in value.lstrip("^").split(",")
             if name.strip()]  # fmt: skip
    if not names or any(";" in name or _fi_utility(name) for name in names):
        return False
    listed = provider.lower() in names
    return listed if negated else not listed


def _libfabric_resolution(record):
    """The kinds a rail record proves, or why it proves none: libfabric's
    opened core provider on every rail, each the rail manager's choice and
    classified."""
    opened = [o.get("provider") or "" for o in record.get("opened") or []]
    cores = [name for name in opened if not _fi_utility(name)]
    if not opened:
        return [], ("no libfabric open record for its rails (FI_LOG_LEVEL=info "
                    "off for the process)")  # fmt: skip
    manager = (record.get("manager_provider") or "").split(";")[0].lower()
    # every known core first: a utility rail never hides another's disagreement
    differing = sorted({name for name in cores if name.lower() != manager})
    if differing:
        return [], (f"the rail manager chose {manager} but libfabric opened "
                    f"{differing} on a rail")  # fmt: skip
    if len(cores) != len(opened):
        return [], "a utility provider alone on a rail: its wire type is unknown"
    unclassified = sorted({name for name in cores if name.lower() not in _FI_WIRE})
    if unclassified:
        return [], f"the opened provider {unclassified} is unclassified"
    return sorted({_FI_WIRE[name.lower()] for name in cores}), None


def _record_key(record):
    return json.dumps({k: v for k, v in record.items() if k not in ("log", "lines")},
                      sort_keys=True)  # fmt: skip


def _libfabric_observations(sources, documents, problems):
    """Each LIBFABRIC worker's opened provider, from the rail record naming
    its NIXL agent on the worker's main thread (an agent UUID is one process
    instance). Records are grouped by agent across every input first:
    identical copies fold, differing ones all stay diagnostics. Process
    scope; records matching no worker stay as diagnostics."""
    from .transport import libfabric as derive_libfabric

    workers = {}
    for source in sources:
        agent = source.context.get("nixl_agent")
        if source.role == "worker" and agent and any(
            e.get("backend") == "LIBFABRIC" for e in source.transport_entries
        ):
            workers.setdefault(agent, []).append(source)
    attributions, rows, by_worker, seen = [], [], {}, set()
    by_agent: dict[str, dict[str, tuple]] = {}
    for item in documents:
        document = item["document"]
        content = json.dumps(document, sort_keys=True)
        if content in seen:
            continue
        seen.add(content)
        if "unavailable" in document:
            attributions.append({
                "evidence": "libfabric_open_log", "document": item["path"],
                "source": None, "basis": None,
                "reason": f"node not covered: {document['unavailable']}",
            })  # fmt: skip
            continue
        if document.get("unparsed"):
            attributions.append({
                "evidence": "libfabric_open_log", "document": item["path"],
                "source": None, "basis": None,
                "reason": f"node partly covered: {document['unparsed']} rail "
                "sequence(s) not paired or failed",
                "unparsed_examples": document.get("unparsed_examples") or [],
            })  # fmt: skip
        for record in document.get("records") or []:
            by_agent.setdefault(record.get("agent"), {}).setdefault(
                _record_key(record), (item["path"], record))
    for agent, distinct in sorted(by_agent.items(), key=lambda kv: str(kv[0])):
        matched = workers.get(agent, [])
        for path, record in distinct.values():
            reason = None
            if len(distinct) > 1:
                reason = "differing rail records name the agent across the inputs"
            elif len(matched) != 1:
                reason = ("its NIXL agent is no LIBFABRIC worker of this run"
                          if not matched else "its NIXL agent names several "
                          "recorders")  # fmt: skip
            elif record.get("tid") != matched[0].meta.get("pid"):
                pid = matched[0].meta.get("pid")
                reason = (f"its thread {record.get('tid')} is not the worker's "
                          f"main thread (PID {pid})")  # fmt: skip
            attributions.append({
                "evidence": "libfabric_open_log", "document": path,
                "agent": agent, "tid": record.get("tid"),
                "source": None if reason else matched[0].index,
                "basis": None if reason else "NIXL agent, worker's main thread",
                "reason": reason,
                **({"record": record} if reason else {}),
            })  # fmt: skip
            if reason:
                continue
            kinds, unresolved = _libfabric_resolution(record)
            source = matched[0]
            row = {
                "basis": "libfabric_open_log", "source": source.index,
                "process_id": source.meta["process_id"], "backend": "LIBFABRIC",
                "document": path, "agent": agent,
                **{key: record.get(key) for key in (
                    "log", "tid", "manager_provider", "rails", "rail_fabrics",
                    "opened", "effective_filter", "libfabric_logging")},
                "kinds": kinds, "unresolved": unresolved,
            }  # fmt: skip
            rows.append(row)
            by_worker.setdefault(source.index, []).append(row)
    if not documents:
        return attributions, rows
    for source in sources:
        for entry in source.transport_entries:
            if entry.get("backend") != "LIBFABRIC" or source.role != "worker":
                continue
            mine = by_worker.get(source.index, [])
            if not mine:
                entry["observed"] = None
                entry["observation"] = "no rail record names this worker's NIXL agent"
                continue
            (row,) = mine
            entry["observed"] = row["kinds"]
            entry["provider"] = row["manager_provider"]
            entry["opened_providers"] = [o.get("provider") for o in row["opened"]]
            entry["effective_filter"] = row["effective_filter"]
            if row["unresolved"]:
                entry["observation"] = row["unresolved"]
                if row["unresolved"].startswith("the rail manager"):
                    problems.append({
                        "source": source.index,
                        "process_id": source.meta["process_id"],
                        "kind": "libfabric_provider_disagreement",
                        "detail": row["unresolved"],
                    })  # fmt: skip
            effective = row["effective_filter"]
            if entry.get("provenance") != "derived" or effective == "unknown":
                # the environment is not the effective filter: no contradiction
                # is claimed against it (its candidates stay as derived)
                continue
            candidates = derive_libfabric(
                {"FI_PROVIDER": effective} if effective else {})["candidates"]
            outside = sorted(set(row["kinds"]) - set(candidates or [])) if (
                candidates is not None) else []  # fmt: skip
            if outside:
                problems.append({
                    "source": source.index, "process_id": source.meta["process_id"],
                    "kind": "transport_outside_configuration",
                    "detail": f"LIBFABRIC opened {outside}, not among the "
                    f"candidates {candidates} of its effective filter {effective!r}",
                })  # fmt: skip
            against = sorted({
                o for o in entry["opened_providers"]
                if o and not _fi_utility(o) and _filter_excludes(effective, o)
            })  # fmt: skip
            if against:
                problems.append({
                    "source": source.index, "process_id": source.meta["process_id"],
                    "kind": "provider_outside_filter",
                    "detail": f"libfabric opened {against} although its effective "
                    f"FI_PROVIDER is {effective!r}",
                })  # fmt: skip
    return attributions, rows


# UCX's GET protocols (v1.22 rma/get_offload.c, get_am.c): an RMA read on the
# reader's own lane, or a request answered by the responder on its endpoint.
_UCX_GET_DIRECT = ("zero-copy", "copy-out")
_UCX_GET_EMULATED = "software emulation"
_UCX_PRINT_ALL = ("y", "yes", "on", "1")  # UCX_PROTO_INFO as UCX reads a bool
_CONTRADICTIONS = ("transport_outside_configuration", "provider_outside_filter",
                   "libfabric_provider_disagreement")  # fmt: skip


def _agent_name(value):
    """A NIXL agent name as recorded: text, or bytes (NIXL hands remote agent
    names over as bytes) decoded when they are UTF-8; else as recorded."""
    if isinstance(value, dict) and "bytes_hex" in value:
        try:
            return bytes.fromhex(value["bytes_hex"]).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return value["bytes_hex"]
    return value


def _ucx_interprocess(value):
    """The network kinds a UCX_TLS value lets one process reach another with,
    None when it allows more than network transports (a local inter-process
    transport, all, an exclusion or an unclassified name)."""
    if not isinstance(value, str) or value.strip() in ("", "all") or (
        value.startswith("^")
    ):
        return None
    kinds = set()
    for token in filter(None, (t.strip() for t in value.split(","))):
        name = token.split(":")[0]
        if name == "self":  # within the process only
            continue
        kind = ucx_lane_class(name)
        if kind not in ("tcp", "rdma"):
            return None
        kinds.add(kind)
    return kinds


def _recorder_identity(endpoint):
    """The recorder process an endpoint configuration was joined to, or None
    when the join is missing or names no process (unresolved)."""
    return (endpoint.get("recorder") or {}).get("process_id") or None


def _ucx_documents_cover(source, rows, documents):
    """Why UCX's tables may not cover every KV read of the worker, None when
    they do. Every input that could hold this worker's tables counts, whether
    or not it contributed one: a document is another node's only when every
    host it names (its tables' and its parse errors') is known and none is a
    host of the worker's tables, and every error is listed. None of the others
    may be unavailable, skip recorders, leave a table of the worker's PID
    unparsed (on its host, or on an unknown one), or hold a table of its PID
    on its host joined to no single recorder; and each document holding its
    tables parsed one log, stated held from launch through the stop."""
    pid = rows[0]["pid"]
    hosts = {row["host"] for row in rows}
    used = {row["document"] for row in rows}
    for item in documents:
        document, path = item["document"], item["path"]
        endpoints = document.get("endpoint_configurations") or []
        examples = document.get("unparsed_examples") or []
        named = [e.get("host") for e in endpoints] + [x.get("host") for x in examples]
        listed = (document.get("unparsed") or 0) <= len(examples)
        if named and listed and None not in named and not hosts & set(named):
            continue  # another node's document: its gaps are not this worker's
        if "unavailable" in document:
            return f"{path} could cover this worker but is unavailable"
        if document.get("recorders_skipped"):
            return f"{path} skipped recorders that could be this worker's"
        if not listed or any(
            example.get("pid") in (pid, None)
            and example.get("host") in (*hosts, None)
            for example in examples
        ):
            return f"{path} has unparsed tables that could be this worker's"
        if any(e.get("pid") == pid and e.get("host") in hosts
               and not _recorder_identity(e) for e in endpoints):  # fmt: skip
            return f"{path} has a table of PID {pid} joined to no single recorder"
        # a table naming this worker whose run cannot be verified (the
        # attribution leaves it out; it may still be this worker's)
        if any(e.get("pid") == pid and e.get("host") in hosts
               and _recorder_identity(e) == source.meta["process_id"]
               and (e["recorder"].get("run_id") != source.meta["run_id"]
                    or document.get("run_id") != source.meta["run_id"])
               for e in endpoints):  # fmt: skip
            return (f"{path} has a table naming this worker whose run cannot "
                    "be verified")  # fmt: skip
        if path not in used:
            continue
        coverage = document.get("coverage") or {}
        if len(document.get("logs") or []) != 1:
            return f"{path} merges {len(document.get('logs') or [])} logs"
        if not (coverage.get("from_launch") and coverage.get("after_stop")):
            return (f"{path} is not stated to hold its log from launch through "
                    "the stop")  # fmt: skip
    return None


def _covers_every_size(ranges):
    """Whether a table's ranges cover every message size, 0 to unbounded, with
    no gap or overlap: a lane accounts only for the sizes of its range."""
    ordered = sorted(ranges, key=lambda item: item["start"] or 0)
    expected = 0
    for item in ordered:
        if item["start"] != expected or expected is None:
            return False
        expected = None if item["end"] is None else item["end"] + 1
    return bool(ordered) and expected is None


def _ucx_read_proof(source, entry, rows, documents, sources):
    """The one network kind every KV read of a UCX worker takes, from its own
    GET tables (and, for software-emulated GETs, its producers' UCX_TLS), or
    why none is proven."""
    if "logging" not in entry:
        return None, "the worker recorded no UCX logging settings"
    logging = entry["logging"]
    mode = str(logging.get("proto_info") or "").lower()
    if "unknown" in logging:
        return None, f"UCX's logging is unknown: {logging['unknown']}"
    if mode == "used":
        return None, ("UCX_PROTO_INFO=used prints a table only as each UCP "
                      "worker is destroyed, which the log does not show for "
                      "every worker")  # fmt: skip
    if mode not in _UCX_PRINT_ALL:
        return None, (f"UCX_PROTO_INFO={logging.get('proto_info')!r} does not "
                      "print every protocol selection")  # fmt: skip
    if logging.get("log_file") != "stderr":
        return None, (f"UCX logs to {logging.get('log_file')!r}, a buffered or "
                      "rotated stream, not stderr")  # fmt: skip
    if not rows:
        return None, "no ucp_get* table attributed to this worker"
    reason = _ucx_documents_cover(source, rows, documents)
    if reason:
        return None, reason
    kinds, emulated = set(), False
    for row in rows:
        if row.get("selection_counts"):
            return None, "a counted table under UCX_PROTO_INFO=y"
        if not _covers_every_size(row["ranges"]):
            return None, (f"{row['operation']}: its ranges do not cover every "
                          "GET size")  # fmt: skip
        for item in row["ranges"]:
            span = f"{row['operation']} {item['start']}..{item['end']}"
            if not item["lanes_complete"]:
                return None, f"{span}: its lanes are not fully decoded"
            if item["local"] or item["unclassified"] or len(item["network"]) != 1:
                return None, f"{span}: not exactly one network lane kind"
            if item["description"] == _UCX_GET_EMULATED:
                emulated = True
            elif item["description"] not in _UCX_GET_DIRECT:
                return None, f"{span}: protocol {item['description']!r} unclassified"
            kinds.update(item["network"])
    if len(kinds) != 1:
        return None, f"its GET tables select {sorted(kinds)}"
    (kind,) = kinds
    proof = {"kind": kind, "basis": ["ucx_protocol_tables"],
             "documents": sorted({row["document"] for row in rows}),
             "tables": len(rows), "logging": logging, "coverage": "stated from "
             "launch through the stop, every table of the process parsed"}  # fmt: skip
    if not emulated:
        return proof, None
    # The responder sends an emulated GET's bytes on its own endpoint: every
    # producer read from must be one input worker allowing only that kind,
    # and only a capture without loss shows every producer it read from.
    if source.capture["loss"]:
        return None, ("an emulated GET needs every producer read from, and the "
                      "capture shows loss")  # fmt: skip
    peers = {(t["peer"], t["source_rank"]) for t in source.transfers}
    if not peers or any(peer is None for peer, _ in peers):
        return None, "a READ names no peer"
    producers = []
    for peer, rank in sorted(peers, key=str):
        agents = {end.get("agent") for h in source.handshakes
                  if h["peer"] == peer and h["state"] == "completed"
                  for end in h["ends"] if end["subject"] == rank}  # fmt: skip
        if len(agents) != 1 or None in agents:
            return None, f"peer {peer} rank {rank}: no single NIXL agent handshaken"
        (agent,) = agents
        matched = [s for s in sources if s.role == "worker"
                   and s.context.get("nixl_agent") == agent]  # fmt: skip
        if len(matched) != 1 or matched[0].engine_id != peer or (
            matched[0].context.get("rank") != rank
        ):
            return None, f"peer {peer} rank {rank}: not one input worker"
        (other,) = [e for e in matched[0].transport_entries
                    if e.get("backend") == "UCX"] or [None]  # fmt: skip
        effective = (other or {}).get("effective") or {}
        bound = effective.get("print_bound")
        value = effective.get("value")
        if not (isinstance(bound, int) and isinstance(value, str)
                and len(value) < bound):  # fmt: skip
            return None, (f"peer {peer} rank {rank}: its effective UCX_TLS is not "
                          "known to be complete (no print bound recorded, or "
                          "reaching it)")  # fmt: skip
        if _ucx_interprocess(effective.get("value")) != {kind}:
            return None, (f"peer {peer} rank {rank}: its UCX_TLS "
                          f"{effective.get('value', 'unknown')!r} does not allow "
                          f"only {kind} between processes")  # fmt: skip
        producers.append(matched[0].meta["process_id"])
    proof["basis"].append("producers' effective UCX_TLS")
    proof["producers"] = producers
    return proof, None


def _libfabric_read_proof(entry, rows, documents):
    """The one network kind every rail of a LIBFABRIC worker opened, or why
    none is proven: one record, libfabric's logging on, every declared rail
    opened once on its fabric by the rail manager's core provider, and no
    input (in any order) leaving a sequence of its thread (or of no thread)
    unpaired or failed."""
    if len(rows) != 1:
        return None, "no single rail record names this worker's NIXL agent"
    (row,) = rows
    for item in documents:
        document = item["document"]
        if document.get("unreadable"):
            return None, f"{item['path']} could not be read and could be this worker's"
        examples = document.get("unparsed_examples") or []
        if (document.get("unparsed") or 0) > len(examples) or any(
            example.get("tid") in (row["tid"], None) for example in examples
        ):
            return None, (f"{item['path']} has rail sequences not paired or "
                          "failed that could be this worker's")  # fmt: skip
    if row.get("libfabric_logging") is not True:
        return None, "libfabric's own logging was off"
    rails, fabrics = row.get("rails"), row.get("rail_fabrics") or []
    opened = row.get("opened") or []
    if not isinstance(rails, int) or rails < 1 or len(fabrics) != rails:
        return None, "no positive rail count matching its rail fabrics"
    if sorted(o.get("fabric") or "" for o in opened) != sorted(fabrics):
        return None, f"{len(opened)} opening(s) for {rails} declared rail(s)"
    if row["unresolved"] or len(row["kinds"]) != 1:
        return None, row["unresolved"] or f"its rails open {row['kinds']}"
    return {"kind": row["kinds"][0], "basis": ["libfabric_open_log"],
            "documents": [row["document"]], "rails": rails,
            "provider": row["manager_provider"]}, None  # fmt: skip


def _proven_reads(sources, documents, ucx_rows, fi_documents, fi_rows,
                  problems):  # fmt: skip
    """Key a NIXL pull worker's KV READs by the one transport its own evidence
    proves for every path they can take (``<kind> (process-proven)``); its
    handshakes keep the declared key. Only a consumer-capable worker with one
    derived UCX or LIBFABRIC backend qualifies, only with that backend's
    evidence given, and never against a contradiction; otherwise the entry
    records why (``read_proof_missing``) and the key stays."""
    for source in sources:
        if source.role != "worker" or source.context.get("connector") != "nixl" or (
            source.context.get("kv_role") not in ("kv_consumer", "kv_both")
        ) or len(source.transport_entries) != 1:
            continue
        (entry,) = source.transport_entries
        backend = entry.get("backend")
        if entry.get("provenance") != "derived" or backend not in ("UCX", "LIBFABRIC"):
            continue
        given = documents if backend == "UCX" else fi_documents
        if not given:
            continue  # no evidence given: nothing to prove or to explain
        contradiction = next((p["kind"] for p in problems
                              if p.get("source") == source.index
                              and p.get("kind") in _CONTRADICTIONS), None)  # fmt: skip
        if contradiction:
            proof, reason = None, f"its evidence contradicts it: {contradiction}"
        elif backend == "UCX":
            proof, reason = _ucx_read_proof(
                source, entry, [r for r in ucx_rows if r["source"] == source.index],
                documents, sources)  # fmt: skip
        else:
            proof, reason = _libfabric_read_proof(
                entry, [r for r in fi_rows if r["source"] == source.index],
                fi_documents)  # fmt: skip
        if proof is None:
            entry["read_proof_missing"] = reason
            continue
        entry["read_proof"] = proof
        source.read_transport = f"{proof['kind']} (process-proven)"


def _measured_sum(intervals, name):
    """The direction's measured total, None when no interval measured it."""
    values = [i[name] for i in intervals if i[name] is not None]
    return sum(values) if values else None


def _resolve_transports(sources, collectors, problems):
    """Resolve each worker's TENT entries from its attributed byte counters;
    every other entry stays as declared (UCX, LIBFABRIC and the classic
    Mooncake engine record no evidence here)."""
    workers = [s for s in sources if s.role == "worker"]
    evidence = {}
    attributions = []
    for collector in collectors:
        if collector["damaged_lines"]:
            problems.append({
                "source": None,
                "process_id": collector["meta"].get("process_id"),
                "kind": "collector_damaged_rows",
                "detail": f"{collector['damaged_lines']} line(s) of the collector "
                f"capture {collector['path']} did not parse and were skipped",
            })  # fmt: skip
        by_target = {}
        for row in collector["rows"]:
            target = row.get("target") or {}
            by_target.setdefault(target.get("id"), (target, []))[1].append(row)
        for target_id, (target, rows) in sorted(
            by_target.items(), key=lambda item: str(item[0])
        ):
            worker, basis = _attribute(collector, target, workers)
            attributions.append({
                "evidence": "tent_metrics",
                "collector": collector["meta"].get("process_id"),
                "target": target_id,
                "source": worker.index if worker else None,
                "basis": basis if worker else None,
                "reason": None if worker else basis,
            })  # fmt: skip
            if worker is None:
                if basis.startswith("rank "):
                    problems.append({
                        "source": None,
                        "process_id": collector["meta"].get("process_id"),
                        "kind": "transport_evidence_rank_mismatch",
                        "detail": f"target {target_id}: {basis}",
                    })  # fmt: skip
                continue
            evidence.setdefault(worker.index, []).extend(_byte_intervals(
                rows, collector["meta"].get("process_id"), target_id))
    observed_rows = []
    for source in sources:
        for entry in source.transport_entries:
            if entry.get("provenance") != "derived" or entry.get("engine") != "tent":
                continue
            entry["observed"] = None
            if source.role != "worker":
                entry["observation"] = "not a worker: TENT's counters are the workers'"
                continue
            if source.index not in evidence:
                entry["observation"] = "no collector target attributed to this worker"
                continue
            # one stream per collector, target and label: two collectors of
            # one worker scrape the same cumulative counters, never summed
            streams = {}
            for interval in evidence[source.index]:
                key = (str(interval["collector"]), str(interval["target"]),
                       interval["transport"])  # fmt: skip
                streams.setdefault(key, []).append(interval)
            for (_, _, label), intervals in sorted(streams.items()):
                observed_rows.append({
                    "basis": "tent_byte_deltas",
                    "source": source.index,
                    "process_id": source.meta["process_id"],
                    "backend": entry["backend"],
                    "collector": intervals[0]["collector"],
                    "target": intervals[0]["target"],
                    "transport": label,
                    "kind": _TENT_KINDS.get(label),
                    **{name: _measured_sum(intervals, name)
                       for name in ("read_bytes", "write_bytes")},
                    "intervals": intervals,
                })  # fmt: skip
            observed = sorted({
                _TENT_KINDS[label] for _, _, label in streams
                if label in _TENT_KINDS
            })  # fmt: skip
            entry["observed"] = observed
            if not observed:
                entry["observation"] = "no positive byte delta on a network transport"
            candidates = entry.get("candidates")
            outside = sorted(set(observed) - set(candidates or [])) if (
                candidates is not None) else []  # fmt: skip
            if outside:
                problems.append({
                    "source": source.index,
                    "process_id": source.meta["process_id"],
                    "kind": "transport_outside_configuration",
                    "detail": f"{entry['backend']} moved bytes over {outside}, "
                    f"not among its candidates {candidates}",
                })  # fmt: skip
    return attributions, observed_rows


def load_capture(path: Path):
    """Load one JSONL file with the exporter's rules, plus loss accounting."""
    meta, events, decoder, rows, missing, cut = _load(path, with_cut=True)
    ends = [row for row in rows if row.get("type") == "end"]
    stats = ends[-1].get("stats", {}) if ends else {}
    drops = {
        key: value
        for key, value in stats.items()
        if key.startswith("drop_") or key == "unknown_handles"
    }
    unresolved = sum(
        1
        for row in events
        for key in ("request_ref", "handoff_ref", "peer_ref")
        if row[key] and decoder.resolve(row[key]) is None
    )
    loss_detail = {
        "end_present": bool(ends),
        "end_complete": bool(ends and ends[-1].get("complete", False)),
        # the file ends in a cut row, which was dropped
        "truncated": cut,
        "missing_sequences": missing,
        "dropped": drops,
        "unresolved_identities": unresolved,
    }
    loss = (
        not loss_detail["end_present"]
        or not loss_detail["end_complete"]
        or cut
        or missing
        or any(drops.values())
        or unresolved > 0
    )
    return {
        "path": path,
        "meta": meta,
        "events": events,
        # The writer's map of recording threads, kernel ID -> name (or None),
        # from its bounded "threads" rows.
        "threads": {
            tid: name
            for row in rows
            if row.get("type") == "threads"
            for tid, name in row["threads"].items()
        },
        "capture_rows": rows,
        "decoder": decoder,
        "loss": loss,
        "loss_detail": loss_detail,
    }


class _Source:
    """One process capture, classified into transfers, requests, handshakes."""

    def __init__(self, index, capture, problems):
        self.index = index
        self.capture = capture
        self.meta = capture["meta"]
        self.events = capture["events"]
        self.decoder = capture["decoder"]
        self.problems = problems
        self.context = self.meta.get("context") or {}
        self.role = self.context.get("role")
        self.engine_id = self.context.get("engine_id")
        self.transport_entries = _declared_transport(self.context, self.events)
        self.transport = _transport_key(self.transport_entries)
        self.read_transport = self.transport  # READ aggregates; see _proven_reads
        self.unclassified = 0
        self.classified = set()
        self.transfers = []
        self.requests = []
        self.handshakes = []
        self.members = {}
        self.write_batches = []
        self.post_groups = []
        self.view_unavailable = []
        self.mooncake = self.context.get("connector") == "mooncake"
        self.health = self._adapter_health()
        # the transfers by request and by handle, built once they are all known
        self._transfers_by_request = None
        self._transfers_by_handle = None
        self._classify()

    def _classify(self):
        buckets = self._transfer_rows()
        for transfer, rows in sorted(buckets.items()):
            self.transfers.append(self._build_transfer(transfer, rows))
        self._collect_members()
        self._classify_handshakes()
        self._assign_request_occurrences()
        self._classify_requests()
        self._attach_handshakes_to_transfers()
        self._build_write_batches()
        self._build_post_groups()
        for row in self.events:
            if id(row) not in self.classified and row["kind"] not in (
                "model_step",
                "request_phase",
                "step_span",
            ):
                self.unclassified += 1

    def _adapter_health(self):
        """Why the adapter's observation cannot be taken as complete: the capture's
        ``profiler.json`` (a hook error disables recording without any ring drop, so
        the sink's own end record cannot show it). Empty means healthy; a missing or
        unreadable file is unknown, which is not healthy."""
        path = Path(self.capture["path"]).parent / "profiler.json"
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            return ["adapter health unknown: profiler.json missing or unreadable"]
        reasons = []
        if doc.get("hook_errors"):
            reasons.append(
                f"{doc['hook_errors']} hook error(s) disabled recording "
                f"({doc.get('first_error')})"
            )
        if doc.get("shutdown_failures"):
            reasons.append(f"shutdown failures: {doc['shutdown_failures']}")
        if doc.get("saved") is not True or doc.get("complete") is not True:
            reasons.append("the recorder did not report a saved, complete capture")
        if doc.get("observation_complete") is False:
            reasons.append("the adapter reports an incomplete observation")
        for key in (
            "interrupted_generations",
            "inflight_overflow",
            "unbound_batches",
            "late_hooks",
            # requests past the tracked-request cap got no timeline rows
            "timeline_tracked_overflow",
        ):
            if doc.get(key):
                reasons.append(f"{key} = {doc[key]}")
        return reasons

    def _collect_members(self):
        """Members of each write batch by batch generation, in recorded order."""
        for row in sorted(self.events, key=lambda row: row["sequence"]):
            if _is_member(row):
                self.members.setdefault(row["transfer"], []).append(row)

    def _assign_request_occurrences(self):
        """Give every transfer its request occurrence, from recorded order.

        Occurrences are split by the request's own bind rows; a transfer
        belongs to the occurrence its bind follows. A process without binds
        for the id has one occurrence by construction.
        """
        binds = {}
        for row in self.events:
            if (
                row["kind"] == "request_bind"
                and row["request_ref"]
                and not _is_member(row)
            ):
                binds.setdefault(row["request_ref"], []).append(row)
        self.occurrence_counts = {
            raw: len(rows) for raw, rows in binds.items()
        }
        for item in self.transfers:
            item["request_occurrence"] = 0
            raw = item.get("request_raw")
            rows = binds.get(raw, ())
            if not rows:
                continue
            before = sum(
                1 for row in rows if row["sequence"] < item[
                    "prepared_sequence"
                ]
            )
            item["request_occurrence"] = max(before - 1, 0)

    def _name(self, ref):
        return self.decoder.resolve(ref)

    def _problem(self, kind, detail):
        self.problems.append(
            {
                "source": self.index,
                "process_id": self.meta["process_id"],
                "kind": kind,
                "detail": detail,
            }
        )

    def _is_receive_completion(self, row) -> bool:
        """A Mooncake consumer worker's receive completion: the producer owns
        the write's generation, so the consumer's per-request completion names
        the request and its transfer ID and gives no handle. A request event of
        that rank, not a transfer event. A completion that gave a handle the
        recorder never bound (``unbound_handle``) is an orphan, never this."""
        return (
            self.mooncake
            and row["kind"] in _COMPLETE
            and row["subject"] == Subject.WORKER
            and not row["transfer"]
            and not row["unbound_handle"]  # a handle given, never bound: orphan
            and bool(row["request_ref"])
            and self._capabilities().get("receive_completion") is True
        )

    def _capabilities(self) -> dict:
        """The capture's declared capabilities: the metadata's, else the
        context's."""
        return self.meta.get("capabilities") or self.context.get("capabilities") or {}

    def _transfer_rows(self):
        prepared_transfers = {
            row["transfer"] for row in self.events if row["kind"] in _PREPARED
        }
        buckets = {}
        for row in self.events:
            transfer = row["transfer"]
            if row["kind"] in _PREPARED and transfer:
                buckets.setdefault(transfer, []).append(row)
                self.classified.add(id(row))
                continue
            if self._is_receive_completion(row):
                continue
            is_transfer_event = (
                row["kind"] in _POST_BEGIN
                or row["kind"] in _POST_RETURN
                or row["kind"] == _RETIRE
                or (row["kind"] in _COMPLETE
                    and row["subject"] == Subject.WORKER)
                or (row["kind"] == _FAILED
                    and row["subject"] == Subject.TRANSFER)
            )
            if not is_transfer_event:
                continue
            self.classified.add(id(row))
            if not transfer:
                self._problem(
                    "orphan_transfer_event",
                    f"{row['kind']} has no handle generation",
                )
            elif transfer not in prepared_transfers:
                # A scheduler's COMPLETE_OBSERVED aggregates a request and is
                # never an orphan; a generation without a bind is.
                self._problem(
                    "transfer_event_without_bind",
                    f"{row['kind']} of handle generation {transfer} has no "
                    "bind in this process; the transfer's identity is "
                    "unknown and it is not summarized",
                )
            else:
                buckets.setdefault(transfer, []).append(row)
        return buckets

    def _build_transfer(self, transfer, rows):
        prepared = post_begin = pickup = post_return = None
        complete = failed = retire = None
        for row in rows:
            kind = row["kind"]
            if kind == "prepared":
                # Mooncake: the executor thread picked the batch up (queue time), not a
                # second bind.
                if pickup is None:
                    pickup = row
            elif kind in _POST_BEGIN:
                if post_begin is None:
                    post_begin = row
            elif kind in _PREPARED:
                if prepared is None:
                    prepared = row
                else:
                    self._problem(
                        "repeated_bind", f"transfer {transfer} bound again"
                    )
            elif kind in _POST_RETURN:
                if post_return is None:
                    post_return = row
                else:
                    self._problem(
                        "repeated_event", f"transfer {transfer}: repeated post"
                    )
            elif kind in _COMPLETE:
                if complete is None:
                    complete = row
                else:
                    self._problem(
                        "repeated_event",
                        f"transfer {transfer}: repeated completion",
                    )
            elif kind == _FAILED and failed is None:
                failed = row
            elif kind == _RETIRE and retire is None:
                retire = row
        state = "incomplete"
        if prepared is not None and complete is not None:
            if complete["time_ns"] >= prepared["time_ns"]:
                state = "completed"
            else:
                self._problem(
                    "ordering_violation",
                    f"transfer {transfer}: completion before its bind",
                )
        elif failed is not None:
            state = "failed"
        leg = None if self.mooncake or not prepared else prepared["aux0"]
        # The thread that issued the post, as observed by its post records; an
        # unposted transfer has no posting thread.
        poster = post_begin or post_return
        tid = poster.get("tid") if poster else None
        entry = {
            "source": self.index,
            "process_id": self.meta["process_id"],
            "transfer": transfer,
            "state": state,
            "thread": tid,
            "thread_name": self.capture["threads"].get(str(tid)) if tid else None,
            "leg": {0: "single", 1: "device", 2: "dram"}.get(leg, leg),
            "request": self._name(prepared["request_ref"])
            if prepared
            else None,
            "request_raw": prepared["request_ref"] if prepared else None,
            "request_occurrence": None,
            "handoff": self._name(prepared["handoff_ref"])
            if prepared
            else None,
            "peer": self._name(prepared["peer_ref"]) if prepared else None,
            "source_rank": prepared["subject"] if prepared else None,
            "selected_descriptors": (
                prepared["selected_descriptors"] if prepared else None
            ),
            "merged_descriptors": None if complete is None
            else complete["merged_descriptors"],
            "bytes": None if complete is None else complete["bytes"],
            "nixl_post_us": None if complete is None else complete["aux0"],
            "nixl_xfer_us": None if complete is None else complete["aux1"],
            "prepared_time_ns": prepared["time_ns"] if prepared else None,
            "prepared_sequence": prepared["sequence"] if prepared else None,
            "post_pass": prepared.get("post_pass") if prepared else None,
            "declared_members": (
                prepared["aux0"] if prepared and self.mooncake else None
            ),
            "executor_pickup_time_ns": pickup["time_ns"] if pickup else None,
            "post_begin_time_ns": post_begin["time_ns"] if post_begin else None,
            "posted_bytes": post_begin["bytes"] if post_begin else None,
            "posted_descriptors": (
                post_begin["selected_descriptors"] if post_begin else None
            ),
            "complete_status": complete["status"] if complete else None,
            "complete_bytes_word": complete["bytes"] if complete else None,
            "complete_descriptors_word": (
                complete["selected_descriptors"] if complete else None
            ),
            "posted_time_ns": post_return["time_ns"] if post_return else None,
            "completed_time_ns": complete["time_ns"] if complete else None,
            "failed_time_ns": failed["time_ns"] if failed else None,
            "failure_code": None,
            "retired_time_ns": retire["time_ns"] if retire else None,
        }
        for key in _DURATION_KEYS:
            entry[key] = None
        entry["throughput_bytes_per_s"] = None
        # The interval the bytes move in. A NIXL READ is asynchronous: accepted
        # at its post's return, done at the completion the worker observed.
        # A Mooncake WRITE is one synchronous call: it moves between the
        # call's entry and its return (the completion is recorded right
        # after the return, so return-to-completion is bookkeeping).
        if self.mooncake:
            posted, done = post_begin, post_return
            entry["transfer_interval"] = "post_begin_to_post_return"
        else:
            posted, done = post_return, complete
            entry["transfer_interval"] = "post_return_to_complete_observed"
        if prepared is not None and posted is not None:
            entry["prepared_to_posted_ns"] = posted["time_ns"] - prepared["time_ns"]
        if state == "completed" and posted is not None and done is not None:
            span = done["time_ns"] - posted["time_ns"]
            entry["posted_to_completed_ns"] = span
            if entry["bytes"] is not None and span > 0:
                entry["throughput_bytes_per_s"] = (
                    entry["bytes"] * 1_000_000_000 / span
                )
        if failed is not None:
            try:
                entry["failure_code"] = Failure(failed["status"]).name
            except ValueError:
                entry["failure_code"] = f"status_{failed['status']}"
        return entry

    def _classify_handshakes(self):
        """Per-attempt handshake records; a peer end joins the latest begin.

        Order matters: each begin opens an attempt for its peer, and every
        peer end attaches to the peer's latest open attempt. Several peer
        ends (ranks) of one attempt are retained and the attempt counts
        once. An unmatched peer end is a served reply only in the process
        that serves handshakes (a scheduler); elsewhere it is a missing
        begin and its duration stays unavailable.
        """
        rank_note = "remote rank for a local begin; served reply rank else"
        attempts = []
        open_attempt = {}
        unmatched = []
        for row in self.events:
            if row["kind"] == _BEGIN:
                self.classified.add(id(row))
                attempt = {
                    "peer_ref": row["peer_ref"],
                    "begin": row,
                    "ends": [],
                }
                attempts.append(attempt)
                open_attempt[row["peer_ref"]] = attempt
            elif row["kind"] == _END:
                self.classified.add(id(row))
                if row["subject"] == Subject.OFFSET_SAMPLE:
                    # NIXL's own estimate: a cross-check, never a duration.
                    continue
                if row["request_ref"]:
                    # A waiter end: an observation of the request, not the
                    # end of a peer attempt.
                    continue
                attempt = open_attempt.get(row["peer_ref"])
                if attempt is None:
                    unmatched.append(row)
                else:
                    attempt["ends"].append(row)
        for attempt in attempts:
            peer = self._name(attempt["peer_ref"])
            begin = attempt["begin"]
            ends = sorted(attempt["ends"], key=lambda row: row["sequence"])
            entry = {
                "source": self.index,
                "process_id": self.meta["process_id"],
                "peer": peer,
                "state": "completed" if ends else "unclosed",
                "begin_time_ns": begin["time_ns"],
                "duration_ns": (
                    ends[0]["time_ns"] - begin["time_ns"] if ends else None
                ),
                "ends": [
                    {"subject": row["subject"], "pp_rank": row["aux0"],
                     "time_ns": row["time_ns"],
                     "agent": _agent_name(self._name(row["handoff_ref"]))}
                    for row in ends
                ],
                "subject_note": rank_note,
            }
            self.handshakes.append(entry)
            if not ends:
                self._problem(
                    "unclosed_handshake",
                    f"handshake_begin for peer {peer!r} has no peer end",
                )
        for row in unmatched:
            peer = self._name(row["peer_ref"])
            if self.role == "scheduler":
                # A served reply has no local begin: no duration, no orphan.
                self.handshakes.append(
                    {
                        "source": self.index,
                        "process_id": self.meta["process_id"],
                        "peer": peer,
                        "state": "served_reply",
                        "begin_time_ns": None,
                        "duration_ns": None,
                        "ends": [
                            {"subject": row["subject"],
                             "pp_rank": row["aux0"],
                             "time_ns": row["time_ns"]}
                        ],
                        "subject_note": rank_note,
                    }
                )
            else:
                self._problem(
                    "missing_handshake_begin",
                    f"peer end for {peer!r} with no begin in this "
                    f"{self.role or 'process'}; its duration is unavailable",
                )

    def _attach_handshakes_to_transfers(self):
        for item in self.transfers:
            if not item["peer"]:
                continue
            candidates = [
                handshake for handshake in self.handshakes
                if handshake["peer"] == item["peer"]
                and handshake["state"] == "completed"
            ]
            if not candidates:
                # The handshake ran in another process; without calibration
                # its duration is unavailable here.
                continue
            rank = item["source_rank"]
            ends = [
                (handshake, end)
                for handshake in candidates
                for end in handshake["ends"]
            ]
            if rank is not None:
                matches = [pair for pair in ends if pair[1]["subject"] == rank]
            else:
                matches = ends
            if len(matches) == 1:
                handshake, end = matches[0]
                item["handshake_duration_ns"] = (
                    end["time_ns"] - handshake["begin_time_ns"]
                )
            # Zero or several matches by rank: the match is ambiguous and
            # stays unavailable rather than guessed.

    def _classify_requests(self):
        grouped = {}
        for row in self.events:
            is_request_row = (
                row["kind"] in _REQUEST_KINDS
                or (row["kind"] == _FAILED
                    and row["subject"] == Subject.REQUEST)
                or (row["kind"] in _COMPLETE
                    and row["subject"] == Subject.SCHEDULER)
                or self._is_receive_completion(row)
                or (row["kind"] == _END
                    and row["request_ref"])
            )
            if not is_request_row or not row["request_ref"]:
                continue
            key = row["request_ref"]
            if key and self._name(key) is None:
                self._problem(
                    "unresolved_identity",
                    f"request id {key} never resolved",
                )
                self.classified.add(id(row))
                continue
            grouped.setdefault(key, []).append(row)
            self.classified.add(id(row))
        for key, rows in sorted(grouped.items()):
            self._build_request(self._name(key), key, rows)

    def _build_request(self, request, raw, rows):
        binds = [
            row for row in rows
            if row["kind"] == "request_bind" and not _is_member(row)
        ]
        occurrences = [rows]
        if len(binds) > 1:
            # Repeated ids stay separate occurrences, split by their binds.
            ordered = sorted(rows, key=lambda row: row["sequence"])
            occurrences = []
            current = []
            seen_binds = 0
            for row in ordered:
                is_bind = row["kind"] == "request_bind" and not _is_member(row)
                if is_bind and seen_binds:
                    occurrences.append(current)
                    current = []
                current.append(row)
                if is_bind:
                    seen_binds += 1
            occurrences.append(current)
        for index, occurrence in enumerate(occurrences):
            self._build_request_occurrence(
                request, raw, index, len(occurrences), occurrence,
                len(occurrences) > 1,
            )

    def _batch_write(self, batch):
        """How a write batch ended: written, no_data, failed, interrupted (the
        profiler closed while it was live) or incomplete."""
        if batch is None:
            return None
        if batch["state"] == "completed":
            return "no_data" if batch["complete_status"] == 2 else "written"
        if batch["state"] != "failed":
            return "incomplete"
        # the observation stopped while the write was live: its result is unknown
        return "interrupted" if batch["failure_code"] == "INTERRUPTED" else "failed"

    def _membership(self, rows):
        """A request's write-batch memberships (Mooncake).

        Associations, never request occurrences; the posted totals (members of
        batches whose write succeeded) are kept apart from the planned-but-
        unconfirmed ones (a failed or unfinished write) and from members whose
        share is unknown.
        """
        if not rows:
            return {}
        if self._transfers_by_handle is None:
            self._transfers_by_handle = {
                item["transfer"]: item for item in self.transfers
            }
        by_handle = self._transfers_by_handle
        batches = []
        posted_bytes = posted_descriptors = 0
        planned_bytes = planned_descriptors = 0
        unknown = 0
        for row in rows:
            batch = by_handle.get(row["transfer"])
            write = self._batch_write(batch)
            known = row["bytes"] is not None and row["selected_descriptors"] is not None
            basis = (
                "unknown"
                if not known
                else "posted"
                if write in ("written", "no_data")
                else "planned"
            )
            batches.append(
                {
                    "batch": row["transfer"],
                    "ok": row["status"] == 0,
                    "write": write,
                    "bytes": row["bytes"],
                    "descriptors": row["selected_descriptors"],
                    "basis": basis,
                }
            )
            if basis == "posted" and row["status"] == 0:
                posted_bytes += row["bytes"]
                posted_descriptors += row["selected_descriptors"]
            elif basis in ("planned", "posted"):
                planned_bytes += row["bytes"]
                planned_descriptors += row["selected_descriptors"]
            else:
                unknown += 1
        return {
            "write_batches": batches,
            "write_bytes_posted": posted_bytes,
            "write_descriptors_posted": posted_descriptors,
            "write_bytes_planned_unconfirmed": planned_bytes,
            "write_descriptors_planned_unconfirmed": planned_descriptors,
            "write_shares_unknown": unknown,
        }

    def _build_write_batches(self):
        """The ``write_batch`` view (Mooncake): one entry per batch, with its
        members and whether their shares partition the batch's measured totals
        exactly.
        """
        if not self.mooncake:
            return
        loss = bool(self.capture["loss"])
        for item in self.transfers:
            rows = self.members.get(item["transfer"], [])
            members = []
            for row in rows:
                members.append(
                    {
                        "request": self._name(row["request_ref"]),
                        "transfer_id": self._name(row["handoff_ref"]),
                        "ok": row["status"] == 0,
                        "bytes": row["bytes"],
                        "descriptors": row["selected_descriptors"],
                    }
                )
            identities = [m["request"] for m in members]
            totals = None
            if item["posted_bytes"] is not None:
                totals = (item["posted_bytes"], item["posted_descriptors"])
            elif item["complete_status"] == 2:
                totals = (
                    item["complete_bytes_word"],
                    item["complete_descriptors_word"],
                )
            reasons = []
            if item["declared_members"] is None:
                reasons.append("no declared member count")
            elif item["declared_members"] != len(identities):
                reasons.append(
                    f"{item['declared_members']} members declared, "
                    f"{len(identities)} recorded"
                )
            if len(set(identities)) != len(identities):
                reasons.append("a request is recorded twice as a member")
            known = all(
                m["bytes"] is not None and m["descriptors"] is not None for m in members
            )
            bytes_sum = sum(m["bytes"] for m in members if m["bytes"] is not None)
            descriptors_sum = sum(
                m["descriptors"] for m in members if m["descriptors"] is not None
            )
            if reasons:
                status = "member_mismatch"
            elif not members or not known:
                status = "shares_unavailable"
            elif totals is None:
                status = "not_posted"
            elif (bytes_sum, descriptors_sum) != totals:
                status = "mismatch"
                reasons.append(
                    f"members sum to {bytes_sum} bytes and {descriptors_sum} "
                    f"descriptors, the batch to {totals[0]} and {totals[1]}"
                )
            elif loss or self.health:
                status = "observed_only"
                reasons.append("capture loss: a member row may be missing")
                reasons.extend(f"adapter: {r}" for r in self.health)
            else:
                status = "exact"
            confirmed = item["complete_bytes_word"]
            if (
                totals is not None
                and item["posted_bytes"] is not None
                and item["state"] == "completed"
                and (confirmed, item["complete_descriptors_word"]) != totals
            ):
                reasons.append("the completion's totals differ from the posted totals")
                status = "mismatch"
            self.write_batches.append(
                {
                    "source": self.index,
                    "process_id": self.meta["process_id"],
                    "view": "write_batch",
                    "batch": item["transfer"],
                    "state": item["state"],
                    "write": self._batch_write(item),
                    "times": {
                        "bound_ns": item.get("prepared_time_ns"),
                        "executor_pickup_ns": item.get("executor_pickup_time_ns"),
                        "write_begin_ns": item.get("post_begin_time_ns"),
                        "write_returned_ns": item.get("posted_time_ns"),
                        "completed_ns": item.get("completed_time_ns"),
                        "failed_ns": item.get("failed_time_ns"),
                    },
                    "engine_id": self.engine_id,
                    "consumer": item["peer"],
                    "consumer_tp_rank": item["source_rank"],
                    "members_declared": item["declared_members"],
                    "members_recorded": len(identities),
                    "members": members,
                    "bytes": None if totals is None else totals[0],
                    "descriptors": None if totals is None else totals[1],
                    "partition": {
                        "status": status,
                        "members_bytes": bytes_sum if known else None,
                        "members_descriptors": descriptors_sum if known else None,
                        "reasons": reasons,
                    },
                }
            )

    def _posting_ended(self, members):
        """Whether the worker is known to have left the pass that posted ``members``.

        A later pass's bind proves it for an earlier pass. For the last pass only a
        worker ``complete_observed`` recorded after its last bind does: completions
        are polled by the main thread after the step's ``start_load_kv`` returned, so
        a pass counter alone, or a clean recorder end, does not prove it.
        """
        last_bind = max(m["prepared_sequence"] for m in members)
        return any(
            row["kind"] == "complete_observed"
            and row["subject"] == Subject.WORKER
            and row["sequence"] > last_bind
            for row in self.events
        )

    def _build_post_groups(self):
        """The ``post_group`` view (NIXL): the independent reads one worker pass posted
        together, keyed by this process capture and the recorded pass. Reads stay
        first-class rows; a group is a derived view. Never a transport call and never an
        additive duration: reads overlap."""
        if self.mooncake or self.role != "worker":
            return
        reads = [
            item for item in self.transfers if item["prepared_sequence"] is not None
        ]
        if not reads:
            return
        caps = self._capabilities()
        if not caps.get("post_pass") or all(
            item["post_pass"] is None for item in reads
        ):
            self.view_unavailable.append(
                {
                    "scope": f"source {self.index} (worker)",
                    "reason": "post_group unavailable: no post pass recorded "
                    "(a capture made before the pass field, or a profiler without it)",
                }
            )
            return
        detail = self.capture["loss_detail"]
        structural = bool(
            detail["missing_sequences"]
            or any(detail["dropped"].values())
            or detail["unresolved_identities"]
        )
        end_complete = detail["end_complete"]
        passes = sorted(
            {item["post_pass"] for item in reads if item["post_pass"] is not None}
        )
        last = passes[-1] if passes else None
        ungrouped = [item for item in reads if item["post_pass"] is None]
        if ungrouped:
            self.view_unavailable.append(
                {
                    "scope": f"source {self.index} (worker)",
                    "reason": f"{len(ungrouped)} read(s) carry no post pass and "
                    "are in no group",
                }
            )
        for number in passes:
            members = sorted(
                (item for item in reads if item["post_pass"] == number),
                key=lambda item: item["prepared_sequence"],
            )
            accepted = [m for m in members if m["posted_time_ns"] is not None]
            unresolved = [
                m
                for m in members
                if m["state"] == "incomplete" and m["posted_time_ns"] is None
            ]
            completed = [m for m in members if m["state"] == "completed"]
            failed = [m for m in members if m["state"] == "failed"]
            reasons = []
            if structural:
                reasons.append("capture loss: a member may be missing")
            reasons.extend(f"adapter: {r}" for r in self.health)
            if number == last and not self._posting_ended(members):
                reasons.append(
                    "no later worker record shows that posting ended: the last "
                    "pass may have been unfinished"
                )
            if number == last and not end_complete:
                reasons.append(
                    "the capture has no complete end: the last pass may not "
                    "have finished"
                )
            if unresolved:
                reasons.append(
                    f"{len(unresolved)} prepared read(s) never posted nor failed"
                )
            if any(
                m["state"] == "incomplete" and m["posted_time_ns"] is not None
                for m in members
            ):
                reasons.append("a posted read has no observed completion")
            totals_known = bool(members) and all(
                m["state"] == "completed" and m["bytes"] is not None for m in members
            )
            posting_known = bool(accepted) and not unresolved
            completion_known = bool(accepted) and all(
                m["state"] == "completed" for m in accepted
            )
            exact = not reasons
            first_prepared = min(m["prepared_time_ns"] for m in members)
            first_post = min((m["posted_time_ns"] for m in accepted), default=None)
            self.post_groups.append(
                {
                    "source": self.index,
                    "process_id": self.meta["process_id"],
                    "view": "post_group",
                    "post_pass": number,
                    "reads": len(members),
                    "requests": sorted({m["request"] for m in members if m["request"]}),
                    "source_ranks": sorted(
                        {
                            m["source_rank"]
                            for m in members
                            if m["source_rank"] is not None
                        }
                    ),
                    "members": [
                        {
                            "transfer": m["transfer"],
                            "request": m["request"],
                            "source_rank": m["source_rank"],
                            "leg": m["leg"],
                            "state": m["state"],
                            "failure": m["failure_code"],
                            "posted": m["posted_time_ns"] is not None,
                            "selected_descriptors": m["selected_descriptors"],
                            "merged_descriptors": m["merged_descriptors"],
                            "bytes": m["bytes"],
                        }
                        for m in members
                    ],
                    "outcomes": {
                        "completed": len(completed),
                        "failed": len(failed),
                        # never accepted: a leg released unused because an earlier leg
                        # failed, versus a post that raised for this leg itself
                        "unused": sum(
                            1 for m in failed
                            if m["failure_code"] == "TRANSFER_NOT_POSTED"
                        ),
                        "submission_failed": sum(
                            1 for m in failed
                            if m["posted_time_ns"] is None
                            and m["failure_code"] != "TRANSFER_NOT_POSTED"
                        ),
                        "incomplete": len(unresolved)
                        + sum(
                            1
                            for m in members
                            if m["state"] == "incomplete"
                            and m["posted_time_ns"] is not None
                        ),
                        "not_posted": sum(
                            1 for m in failed if m["posted_time_ns"] is None
                        ),
                    },
                    # Whole-pass totals and spans are claimed only for an exact
                    # group; an observed-only one reports what was seen, under
                    # the *_observed names.
                    "selected_descriptors": (
                        sum(m["selected_descriptors"] or 0 for m in members)
                        if exact
                        else None
                    ),
                    "selected_descriptors_observed": sum(
                        m["selected_descriptors"] or 0 for m in members
                    ),
                    "merged_descriptors": (
                        sum(m["merged_descriptors"] for m in members)
                        if exact
                        and totals_known
                        and all(m["merged_descriptors"] is not None for m in members)
                        else None
                    ),
                    "bytes": sum(m["bytes"] for m in members)
                    if exact and totals_known
                    else None,
                    "bytes_observed": sum(
                        m["bytes"] for m in members if m["bytes"] is not None
                    ),
                    "bytes_observed_reads": sum(
                        1 for m in members if m["bytes"] is not None
                    ),
                    "first_prepared_time_ns": first_prepared,
                    "first_post_time_ns": first_post,
                    "last_post_time_ns": max(
                        (m["posted_time_ns"] for m in accepted), default=None
                    ),
                    "last_completion_time_ns": max(
                        (m["completed_time_ns"] for m in completed), default=None
                    ),
                    "posting_span_ns": (
                        max(m["posted_time_ns"] for m in accepted) - first_prepared
                        if exact and posting_known
                        else None
                    ),
                    # first accepted post to last observed completion
                    "completion_span_ns": (
                        max(m["completed_time_ns"] for m in accepted) - first_post
                        if exact and completion_known
                        else None
                    ),
                    # sums of independent reads' own measurements, never a group
                    # transport time
                    "read_xfer_us_sum": (
                        sum(m["nixl_xfer_us"] for m in completed)
                        if exact
                        and completed
                        and all(m["nixl_xfer_us"] is not None for m in completed)
                        else None
                    ),
                    "read_post_us_sum": (
                        sum(m["nixl_post_us"] for m in completed)
                        if exact
                        and completed
                        and all(m["nixl_post_us"] is not None for m in completed)
                        else None
                    ),
                    "completeness": "observed_only" if reasons else "exact",
                    "reasons": reasons,
                }
            )

    def _transfers_of(self, request, raw, index, total):
        """The transfers of one request occurrence, never another's.

        A process without the id's own binds has a single occurrence and
        every transfer of the id; otherwise the recorded order of the binds
        decides.
        """
        if self._transfers_by_request is None:
            # once: every transfer is built and has its occurrence by now
            self._transfers_by_request = {}
            for item in self.transfers:
                self._transfers_by_request.setdefault(
                    item.get("request_raw"), []
                ).append(item)
        mine = self._transfers_by_request.get(raw, [])
        if self.occurrence_counts.get(raw, 0) <= 1:
            return list(mine)
        return [item for item in mine if item["request_occurrence"] == index]

    def _build_request_occurrence(
        self, request, raw, index, total, rows, repeated
    ):
        ordered = sorted(rows, key=lambda row: row["sequence"])
        failures = [
            row for row in ordered
            if row["kind"] == _FAILED
            and row["subject"] == Subject.REQUEST
        ]
        completed = [
            row for row in ordered
            if row["kind"] == "complete_observed"
            and row["subject"] == Subject.SCHEDULER
        ]
        receipts = [
            {"transfer_id": self._name(row["handoff_ref"]), "time_ns": row["time_ns"]}
            for row in ordered
            if self._is_receive_completion(row)
        ]
        handoffs = []
        for row in ordered:
            if row["kind"] != "handoff":
                continue
            if row["subject"] == 1:
                handoffs.append(
                    {
                        "direction": "outgoing",
                        "time_ns": row["time_ns"],
                        "sequence": row["sequence"],
                        "generation": row["aux0"],
                        "blocks": row["aux1"],
                        "engine": self._name(row["peer_ref"]),
                        # Mooncake's outgoing handoff names the shared transfer
                        # ID, which is what a consumer's handoff names too.
                        "transfer_id": (
                            self._name(row["handoff_ref"]) if self.mooncake else None
                        ),
                    }
                )
            else:
                handoffs.append(
                    {
                        "direction": "incoming",
                        "time_ns": row["time_ns"],
                        "sequence": row["sequence"],
                        "producer_engine": self._name(row["peer_ref"]),
                        # NIXL's incoming handoff carries the producer's request;
                        # Mooncake's carries the shared transfer ID (the
                        # producer's request is then found through it).
                        "producer_request": (
                            None if self.mooncake else self._name(row["handoff_ref"])
                        ),
                        "transfer_id": (
                            self._name(row["handoff_ref"]) if self.mooncake else None
                        ),
                    }
                )
        release = [
            row for row in ordered if row["kind"] == "release_requested"
        ]
        blocks_released = [
            row for row in ordered if row["kind"] == "blocks_released"
        ]
        notified = [
            row for row in ordered if row["kind"] == "notify_observed"
        ]
        sent = [
            row for row in ordered if row["kind"] == "notify_send_return"
        ]
        done = [row for row in ordered if row["kind"] == "senders_done"]
        waits = [
            {"ok": row["status"] == 0, "time_ns": row["time_ns"]}
            for row in ordered
            if row["kind"] == _END and row["request_ref"]
        ]
        transfers = self._transfers_of(request, raw, index, total)
        byte_samples = [
            item["bytes"] for item in transfers
            if item["bytes"] is not None
        ]
        spans = []
        for item in transfers:
            start = item["prepared_time_ns"]
            end = item["completed_time_ns"]
            if end is None:
                end = item["failed_time_ns"]
            if start is not None and end is not None:
                spans.append(end - start)
        # Completion requires proof: every transfer of this occurrence
        # completed, and no known failure before that boundary. A single
        # finished READ is not the boundary, and the aggregate
        # receive-finished signal is a terminal notification that also fires
        # for failed requests: it is recorded with its time, but never
        # overrides a known failure nor establishes success by itself.
        all_completed = bool(transfers) and all(
            item["state"] == "completed" for item in transfers
        )
        failed_transfers = [
            item for item in transfers if item["state"] == "failed"
        ]
        boundary = None
        if all_completed:
            boundary = max(
                (
                    item["completed_time_ns"] for item in transfers
                    if item["completed_time_ns"] is not None
                ),
                default=None,
            )
        elif not transfers and receipts:
            # A Mooncake consumer rank moves no transfer of its own: its
            # receive completion (every peer answered, none failed) is the
            # movement's proof, under the same failure rules.
            all_completed = True
            boundary = max(item["time_ns"] for item in receipts)
        failure_items = []
        for row in failures:
            try:
                code = Failure(row["status"]).name
            except ValueError:
                code = f"status_{row['status']}"
            failure_items.append({"code": code, "time_ns": row["time_ns"]})
        if all_completed:
            # Success survives only an identified cleanup or notification
            # failure at or after the proven movement boundary. A setup or
            # transfer failure, an unknown error type, or anything before
            # the boundary is required work that never succeeded, even when
            # another READ finished first.
            cleanup = [
                item for item in failure_items
                if item["code"] in _CLEANUP_CODES
                and boundary is not None and item["time_ns"] >= boundary
            ]
            required = [item for item in failure_items
                        if item not in cleanup]
            state = (
                "failed"
                if failed_transfers or required
                else "completed"
            )
            if state == "failed":
                boundary = None
        elif failed_transfers or failures:
            state = "failed"
            boundary = None
        else:
            state = "incomplete"
            boundary = None
        membership = self._membership([row for row in ordered if _is_member(row)])
        entry = {
            "source": self.index,
            "process_id": self.meta["process_id"],
            "role": self.role,
            "request": request,
            "state": state,
            **membership,
            "request_occurrence": index,
            "request_occurrences": total,
            "repeated_id": repeated,
            "handoffs": handoffs,
            "handshake_waits": waits,
            "transfers": len(transfers),
            "bytes": sum(byte_samples) if byte_samples else None,
            "bytes_samples": len(byte_samples),
            # Sum of the request's per-transfer terminal intervals; overlapped
            # transfers overlap, so this is a duration sum, not a latency.
            "duration_sum_ns": sum(spans) if spans else None,
            "duration_sum_samples": len(spans),
            "first_posted_time_ns": min(
                (
                    item["posted_time_ns"] for item in transfers
                    if item["posted_time_ns"] is not None
                ),
                default=None,
            ),
            # The scheduler's permission to free blocks; not the pool return.
            "release_requested_time_ns":
                release[-1]["time_ns"] if release else None,
            "blocks_released_time_ns": (
                blocks_released[-1]["time_ns"] if blocks_released else None
            ),
            "notified": notified[-1]["aux0"] if notified else None,
            "notified_expected": notified[-1]["aux1"] if notified else None,
            "notify_sent_time_ns": sent[-1]["time_ns"] if sent else None,
            "senders_done_time_ns": done[-1]["time_ns"] if done else None,
            "recv_finished_time_ns":
                completed[-1]["time_ns"] if completed else None,
            # Mooncake consumer worker: each receive of this rank that
            # completed (every producer peer answered, none failed), with its
            # transfer ID; the single values only when there is one.
            "receive_completions": receipts,
            "receive_completed_time_ns":
                receipts[0]["time_ns"] if len(receipts) == 1 else None,
            "receive_transfer_id":
                receipts[0]["transfer_id"] if len(receipts) == 1 else None,
            "failures": failure_items,
            # Post-completion cleanup/notification issues only exist once the
            # relevant data movement has completed.
            "post_completion_failures": [
                item for item in failure_items
                if boundary is not None and item["time_ns"] >= boundary
            ],
        }
        self.requests.append(entry)


def _key(value):
    """A recorded identity as a dictionary key: its text, or its bytes (the
    decoder gives those as a one-entry mapping)."""
    return tuple(sorted(value.items())) if isinstance(value, dict) else value


def _join_producers(sources):
    """Join consumer handoffs to producers by exact recorded identities.

    The consumer's incoming handoff carries (producer engine id, producer
    request id); the producer's outgoing handoff carries its own engine id
    and request id. A join is equality of these recorded fields, never of
    request text alone. Occurrence ordinals are local to each process and
    are not correlation evidence: if several outgoing handoffs or several
    consumer requests carry the same recorded identity, the join stays
    ambiguous until recorded generation/correlation information can
    disambiguate it.
    """
    incoming = [
        (source, entry, handoff)
        for source in sources
        for entry in source.requests
        for handoff in entry["handoffs"]
        if handoff["direction"] == "incoming"
    ]
    outgoing = [
        (source, entry, handoff)
        for source in sources
        for entry in source.requests
        for handoff in entry["handoffs"]
        if handoff["direction"] == "outgoing"
    ]
    producer_engines = {
        source.engine_id for source in sources if source.engine_id
    }
    # the outgoing handoffs by what an incoming one is joined on, in order
    outgoing_by = {}
    for item in outgoing:
        producer_source, producer_entry, producer_handoff = item
        outgoing_by.setdefault(
            (
                producer_source.engine_id,
                producer_source.mooncake,
                _key(
                    producer_handoff.get("transfer_id")
                    if producer_source.mooncake
                    else producer_entry["request"]
                ),
            ),
            [],
        ).append(item)
    joins = []
    unavailable = []
    for consumer_source, entry, handoff in incoming:
        peer = handoff.get("producer_engine")
        by_transfer = consumer_source.mooncake
        # NIXL joins on (producer engine, producer request); Mooncake, whose handoff
        # carries the shared transfer ID instead, on (producer engine, transfer ID).
        remote = handoff.get("transfer_id" if by_transfer else "producer_request")
        scope = (
            f"source {consumer_source.index} request {entry['request']!r} "
            f"occurrence {entry['request_occurrence']}"
        )
        if peer is None or remote is None:
            unavailable.append(
                {
                    "scope": scope,
                    "reason": "incoming handoff with unresolved producer "
                    "identity",
                }
            )
            continue
        if peer not in producer_engines:
            unavailable.append(
                {
                    "scope": scope,
                    "reason": f"producer engine {peer!r} is not in the input",
                }
            )
            continue
        all_matches = outgoing_by.get((peer, by_transfer, _key(remote)), [])
        # Occurrence ordinals are local; they are not correlation evidence
        # across processes. If several outgoing handoffs carry the same
        # recorded identity, the join stays ambiguous until recorded
        # generation/correlation information can disambiguate them.
        matches = all_matches
        producer_request = (
            matches[0][1]["request"] if by_transfer and len(matches) == 1 else remote
        )
        joins.append(
            {
                "consumer_source": consumer_source.index,
                "consumer_process_id": consumer_source.meta["process_id"],
                "consumer_request": entry["request"],
                "consumer_occurrence": entry["request_occurrence"],
                "consumer_handoff_sequence": handoff["sequence"],
                "producer_request": None if by_transfer and not matches else (
                    producer_request
                ),
                "transfer_id": remote if by_transfer else None,
                "join_key": "transfer_id" if by_transfer else "request",
                "producer_engine": peer,
                "producer_sources": sorted(
                    {producer.index for producer, _, _ in matches}
                ),
                "producer_handoff_time_ns": (
                    matches[0][2]["time_ns"] if len(matches) == 1 else None
                ),
                # The outgoing handoff's record sequence in its producer capture,
                # which places it in one producer timeline's ``sequences``.
                "producer_handoff_sequence": (
                    matches[0][2].get("sequence") if len(matches) == 1 else None
                ),
                "matches": len(matches),
                "ambiguous": len(matches) > 1,
                "joined": len(matches) == 1,
            }
        )
        if len(matches) > 1:
            unavailable.append(
                {
                    "scope": scope,
                    "reason": f"{len(matches)} outgoing handoffs match "
                    f"({peer!r}, {remote!r}); the join is ambiguous",
                }
            )
    reused = {}
    for join in joins:
        reused.setdefault(
            (
                join["producer_engine"],
                join["transfer_id"]
                if join["join_key"] == "transfer_id"
                else join["producer_request"],
            ),
            [],
        ).append(join)
    for (peer, remote), shared in reused.items():
        if len(shared) > 1:
            for join in shared:
                join["identity_reused"] = True
    return joins, unavailable


def _cross_process_spans(sources, joins, group, alias, not_available):
    """Handoff to first READ posted spans, only over aligned clocks.

    The READ lives in the consumer's worker, not in the process that
    recorded the incoming handoff. A candidate must match the consumer
    engine and request as well as the transfer's own recorded (peer,
    producer request) identity, and the earliest post is chosen after
    projecting every candidate onto the reference clock, never by raw
    clock values.
    """
    joined = [join for join in joins if join["joined"] and not join.get(
        "identity_reused"
    )]
    reused = [join for join in joins if join.get("identity_reused")]
    if reused:
        not_available.append(
            {
                "scope": f"{len(reused)} joined request occurrence(s)",
                "reason": "the (producer engine, producer request) identity "
                "is reused across occurrences in this input, so the READ "
                "posts cannot be ascribed to one occurrence; spans omitted",
            }
        )
    if group is None:
        if joined:
            not_available.append(
                {
                    "scope": f"{len(joined)} joined request occurrence(s)",
                    "reason": "handoff-to-first-post spans need "
                    "--calibration; clocks stay unaligned",
                }
            )
        return []
    # every posted transfer by the identities a join names, in input order
    posted = {}
    for source in sources:
        for item in source.transfers:
            if item["posted_time_ns"] is not None:
                posted.setdefault(
                    (_key(item["handoff"]), _key(item["peer"]), _key(item["request"])),
                    [],
                ).append((item, source))
    spans = []
    for join in joined:
        consumer_engine = sources[join["consumer_source"]].engine_id
        if consumer_engine is None:
            not_available.append(
                {
                    "scope": f"join of {join['consumer_request']!r} "
                    f"occurrence {join['consumer_occurrence']}",
                    "reason": "the consumer engine identity is not recorded "
                    "for this join, so its READs cannot be told from any "
                    "other consumer's; no span",
                }
            )
            continue
        producer = sources[join["producer_sources"][0]]
        posts = [
            (item, sources[item["source"]])
            for item, source in posted.get(
                (
                    _key(join["producer_request"]),
                    _key(join["producer_engine"]),
                    _key(join["consumer_request"]),
                ),
                (),
            )
            if consumer_engine is None or source.engine_id == consumer_engine
        ]
        if not posts or join["producer_handoff_time_ns"] is None:
            not_available.append(
                {
                    "scope": f"join of {join['consumer_request']!r} "
                    f"occurrence {join['consumer_occurrence']}",
                    "reason": "no READ post of this join's consumer and "
                    "transfer identity in the input, or no producer "
                    "handoff time",
                }
            )
            continue
        # One worker process carrying several request occurrences of the
        # same recorded identity cannot ascribe its READs to this join:
        # local ordinals are not cross-process correlation evidence.
        ambiguous_workers = [
            source.index
            for source in {worker for _, worker in posts}
            if len(
                {
                    item["request_occurrence"]
                    for item, item_source in posts
                    if item_source is source
                }
            )
            > 1
        ]
        if ambiguous_workers:
            not_available.append(
                {
                    "scope": f"join of {join['consumer_request']!r} "
                    f"occurrence {join['consumer_occurrence']}",
                    "reason": f"worker source(s) {sorted(ambiguous_workers)} "
                    "record more than one request occurrence with the same "
                    "consumer and transfer identity; the recorded rows "
                    "cannot select one, so no span",
                }
            )
            continue
        producer_clock = alias.get(
            producer.meta["clock_id"], producer.meta["clock_id"]
        )
        start = group.project(producer_clock, join["producer_handoff_time_ns"])
        if start is None:
            continue
        # Choose the earliest post only after projecting every candidate;
        # raw clock values of different generations do not order events.
        projected = []
        unprojected = 0
        for transfer, worker in posts:
            projection = group.project(
                alias.get(worker.meta["clock_id"], worker.meta["clock_id"]),
                transfer["posted_time_ns"],
            )
            if projection is None:
                unprojected += 1
            else:
                projected.append((projection, transfer, worker))
        if unprojected:
            not_available.append(
                {
                    "scope": f"join of {join['consumer_request']!r} "
                    f"occurrence {join['consumer_occurrence']}",
                    "reason": f"{unprojected} candidate READ(s) could not "
                    "be projected onto the reference clock; the earliest "
                    "is chosen among the projected ones only",
                }
            )
        if not projected:
            continue
        projection, transfer, worker = min(
            projected, key=lambda item: item[0].time_ns
        )
        spans.append(
            {
                "kind": "handoff_to_first_read_posted",
                "consumer_source": join["consumer_source"],
                "post_source": worker.index,
                "producer_source": join["producer_sources"][0],
                "consumer_request": join["consumer_request"],
                "producer_request": join["producer_request"],
                "consumer_occurrence": join["consumer_occurrence"],
                "duration_ns": round(
                    projection.time_ns - start.time_ns
                ),
                "uncertainty_ns": (
                    start.uncertainty_ns + projection.uncertainty_ns
                ),
                "drift_known": (
                    start.drift_known and projection.drift_known
                ),
                "extrapolated": (
                    start.extrapolated or projection.extrapolated
                ),
                "model": "linear_estimate_not_a_bound",
            }
        )
    if len(spans) < len(joined):
        not_available.append(
            {
                "scope": f"{len(joined) - len(spans)} joined request "
                "occurrence(s)",
                "reason": "clock projection unavailable (missing calibration "
                "generation or no READ post of the transfer identity in the "
                "input)",
            }
        )
    return spans


def _aggregates(sources, transfers):
    buckets = {}
    for item in transfers:
        source = sources[item["source"]]
        key = f"{_backend(source.meta)}/{source.read_transport}"
        bucket = buckets.setdefault(
            key,
            {
                "key": key,
                "sources": [],
                "count": 0,
                "completed": 0,
                "failed": 0,
                "interrupted": 0,
                "unused": 0,
                "incomplete": 0,
                "bytes_sum": 0,
                "bytes_samples": 0,
                "handshake_duration_ns": [],
                "prepared_to_posted_ns": [],
                "posted_to_completed_ns": [],
                "throughput_bytes_per_s": [],
            },
        )
        if source.index not in bucket["sources"]:
            bucket["sources"].append(source.index)
        bucket["count"] += 1
        # `failed` is what the transport reported: an observation the profiler
        # stopped while live, and a leg released without a post, are neither.
        outcome = item["state"]
        if outcome == "failed":
            outcome = {
                "INTERRUPTED": "interrupted",
                "TRANSFER_NOT_POSTED": "unused",
            }.get(item["failure_code"], "failed")
        bucket[outcome] += 1
        if item["bytes"] is not None:
            bucket["bytes_sum"] += item["bytes"]
            bucket["bytes_samples"] += 1
        for metric in _DURATION_KEYS + ("throughput_bytes_per_s",):
            # a handshake keeps the declared key (it is not only the KV
            # transport): never aggregated under a process-proven READ key
            if metric == "handshake_duration_ns" and (
                source.read_transport != source.transport
            ):
                continue
            if item[metric] is not None:
                bucket[metric].append(item[metric])
    transfer_buckets = {}
    for key, bucket in buckets.items():
        entry = {
            key_: bucket[key_]
            for key_ in (
                "key", "sources", "count", "completed", "failed",
                "interrupted", "unused", "incomplete",
            )
        }
        entry["bytes"] = {
            "sum": bucket["bytes_sum"], "samples": bucket["bytes_samples"]
        }
        for metric in _DURATION_KEYS + ("throughput_bytes_per_s",):
            entry[metric] = _percentiles(bucket[metric])
        transfer_buckets[key] = entry
    handshake_buckets = {}
    for source in sources:
        for handshake in source.handshakes:
            if handshake["state"] != "completed":
                continue
            key = f"{_backend(source.meta)}/{source.transport}"
            bucket = handshake_buckets.setdefault(
                key, {"key": key, "count": 0, "duration_samples": []}
            )
            bucket["count"] += 1
            bucket["duration_samples"].append(handshake["duration_ns"])
    for bucket in handshake_buckets.values():
        bucket["duration_ns"] = _percentiles(bucket.pop("duration_samples"))
    return {"transfers": transfer_buckets, "handshakes": handshake_buckets}


_NOT_AVAILABLE = [
    {
        "scope": "per transfer",
        "reason": "completed_to_notified_ns is not computed: notification "
        "observation is recorded under the producer's request id, its count "
        "never identifies individual transfers, and it can precede the "
        "consumer's DONE poll, so any gap would be signed",
    },
    {
        "scope": "per request",
        "reason": "the block-pool return (BLOCKS_RELEASED) is recorded by no "
        "adapter; release_requested_time_ns is the scheduler's permission "
        "only, and blocks_released_time_ns would need records that do not "
        "exist yet",
    },
    {
        "scope": "all",
        "reason": "socket and queue-pair identities are not recorded",
    },
    {
        "scope": "timelines",
        "reason": "the scheduler-side first-token instant, a step's device "
        "completion (a step ends at the runner's finish_forward, the host-side "
        "end of the forward), queueing before the serving layer's entry (HTTP "
        "accept and parse), and the times of unmarked decode steps are not "
        "recorded; the first token is the frontend's first non-empty output",
    },
]


def summarize(
    paths, calibration=None, reference_clock=None, ucx_protocols=None,
    libfabric_providers=None,
) -> dict:  # fmt: skip
    """Summarize profiler JSONL files or directories of them.

    Args:
        paths: JSONL files or directories searched for ``events.jsonl``.
        calibration: Paths of saved ``ClockMapping`` JSON files. Required
            for cross-process spans.
        reference_clock: The reference clock generation; defaults to the
            first calibration's local generation.
        ucx_protocols: Paths of ``ucx_protocols`` documents of this run
            (``--profiles`` and ``--run-id``); each UCX worker's KV read
            lanes are reported from its own tables.
        libfabric_providers: Paths of ``libfabric_providers`` documents;
            each LIBFABRIC worker's opened provider is reported from the rail
            record naming its NIXL agent.

    Returns:
        The summary document: sources with loss flags, transfers, requests,
        handshakes, identity joins, calibrated cross-process spans,
        aggregates per backend/transport, problems and ``not_available``.

    Raises:
        ValueError: A file has no metadata, the inputs mix run ids, or two
            inputs record the same process generation with different rows.
    """
    files = []
    seen_files = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found = sorted(path.rglob("events.jsonl"))
            if not found:
                raise ValueError(f"no events.jsonl under {path}")
            candidates = found
        else:
            candidates = [path]
        for candidate in candidates:
            real = candidate.resolve()
            if real not in seen_files:
                seen_files.add(real)
                files.append(candidate)
    if not files:
        raise ValueError("no events.jsonl inputs")
    skipped_inputs = []
    for path in list(files):
        meta, unreadable = _header(path)
        if meta is None:
            files.remove(path)
            skipped_inputs.append({"path": str(path), "reason": unreadable})
        elif "probe_schema" in meta:
            files.remove(path)
            skipped_inputs.append({"path": str(path), "reason": "an L3 endpoint "
                                   "observer's capture, not a recorder's"})  # fmt: skip
    collectors = []
    seen_collectors = {}
    for path in [f for f in files if _is_collector(f)]:
        files.remove(path)
        collector = load_collector(path)
        meta = collector["meta"]
        identity = (meta.get("run_id"), meta.get("process_id"))
        content = Path(path).read_bytes()
        if identity in seen_collectors:
            if seen_collectors[identity][0] != content:
                raise ValueError(
                    "conflicting duplicate collector captures for process "
                    f"{identity[1]} of run {identity[0]}: {path} vs "
                    f"{seen_collectors[identity][1]}"
                )
            continue
        seen_collectors[identity] = (content, path)
        collectors.append(collector)
    if not files:
        skipped = "".join(f"; {x['path']}: {x['reason']}" for x in skipped_inputs)
        raise ValueError(
            f"no recorder captures among the inputs ({len(collectors)} collector "
            f"capture(s), {len(skipped_inputs)} skipped{skipped})")
    # One logical contribution per recorded process generation: identical
    # copies (a repeated path, overlapping directory and file inputs) fold
    # into one source, conflicting copies are rejected, never both counted.
    captures = []
    duplicates = {}
    by_process = {}
    for path in files:
        capture = load_capture(path)
        identity = (
            capture["meta"]["run_id"],
            capture["meta"]["process_id"],
        )
        content = json.dumps(capture["capture_rows"], sort_keys=True)
        if identity in by_process:
            if by_process[identity][0] != content:
                raise ValueError(
                    "conflicting duplicate captures for process "
                    f"{identity[1]} of run {identity[0]}: {path} vs "
                    f"{by_process[identity][1]}"
                )
            duplicates.setdefault(identity[1], []).append(str(path))
            continue
        by_process[identity] = (content, path)
        captures.append(capture)
    for capture in captures:
        capture["duplicates"] = duplicates
    run_ids = {capture["meta"]["run_id"] for capture in captures} | {
        collector["meta"].get("run_id") for collector in collectors
    }
    if len(run_ids) > 1:
        raise ValueError(f"cannot summarize different runs: {sorted(run_ids)}")
    problems = []
    sources = []
    for index, capture in enumerate(captures):
        source = _Source(index, capture, problems)
        if capture["loss"]:
            problems.append(
                {
                    "source": index,
                    "process_id": capture["meta"]["process_id"],
                    "kind": "capture_loss",
                    "detail": json.dumps(
                        capture["loss_detail"], sort_keys=True
                    ),
                }
            )
            dropped = capture["loss_detail"]["dropped"].get("drop_ids")
            if dropped:
                # its own problem: the cause and the remedy are specific
                problems.append(
                    {
                        "source": index,
                        "process_id": capture["meta"]["process_id"],
                        "kind": "identity_table_too_small",
                        "detail": f"{dropped} event(s) were dropped: the "
                        "identities one event names did not fit the recorder's "
                        "empty identity table (id_slots) or storage (id_bytes). "
                        "Raise them: an event names up to 3 identities of up "
                        "to 512 bytes each",
                    }
                )
        if source.health:
            problems.append(
                {
                    "source": index,
                    "process_id": capture["meta"]["process_id"],
                    "kind": "adapter_unhealthy",
                    "detail": "; ".join(source.health),
                }
            )
        if source.unclassified:
            problems.append(
                {
                    "source": index,
                    "process_id": capture["meta"]["process_id"],
                    "kind": "unclassified_events",
                    "detail": f"{source.unclassified} row(s) of kinds this "
                    "summary does not model",
                }
            )
        sources.append(source)
    not_available = [dict(item) for item in _NOT_AVAILABLE]
    for source in sources:
        not_available.extend(source.view_unavailable)
    for source in sources:
        if source.role in ("worker", "scheduler") and not source.capture[
            "loss_detail"
        ]["end_present"]:
            not_available.append(
                {
                    "scope": f"source {source.index} ({source.role})",
                    "reason": "no end record: capture completeness unknown. "
                    "Rows flushed before the stop are summarized above; rows "
                    "still in the open ring are lost and cannot appear "
                    "(typically a recorder that was never closed)",
                }
            )
    group = None
    if calibration:
        group = clock_group(
            [json.loads(Path(path).read_text()) for path in calibration],
            {c["meta"]["clock_id"]: _domain(c["meta"]) for c in captures},
            reference_clock,
        )
        if group.run_id is not None and group.run_id != next(iter(run_ids)):
            # The exporter refuses a foreign calibration for the same reason.
            raise ValueError(
                f"calibration belongs to run {group.run_id}, not the "
                f"captured run {next(iter(run_ids))}"
            )
        for source in sources:
            if source.meta["clock_id"] in group.unaligned:
                problems.append(
                    {
                        "source": source.index,
                        "process_id": source.meta["process_id"],
                        "kind": "clock_domain_unaligned",
                        "detail": "this scheduler shares no calibrated peer with "
                        "the reference clock's, so no calibration connects its "
                        "clock domain to the reference: its domain's records "
                        "stay unaligned",
                    }
                )
    attributions, observed = _resolve_transports(sources, collectors, problems)
    # each a path, or a document already loaded ({"path", "document"})
    documents = [item if isinstance(item, dict) else load_ucx_protocols(item)
                 for item in ucx_protocols or []]  # fmt: skip
    ucx_attributions, ucx_rows = _ucx_observations(
        sources, documents, next(iter(run_ids), None), problems)
    attributions += ucx_attributions
    observed += ucx_rows
    fi_documents = [item if isinstance(item, dict) else load_libfabric_providers(item)
                    for item in libfabric_providers or []]  # fmt: skip
    fi_attributions, fi_rows = _libfabric_observations(
        sources, fi_documents, problems)
    attributions += fi_attributions
    observed += fi_rows
    _proven_reads(sources, documents, ucx_rows, fi_documents, fi_rows, problems)
    alias = _clock_aliases(
        [source.meta for source in sources], group
    )
    joins, join_unavailable = _join_producers(sources)
    not_available.extend(join_unavailable)
    spans = _cross_process_spans(sources, joins, group, alias, not_available)
    timelines = timeline.build(sources, joins, group, alias, problems, not_available)
    transferred = [
        {
            key: value
            for key, value in item.items()
            if key != "request_raw" and key != "prepared_sequence"
        }
        for source in sources
        for item in source.transfers
    ]
    duplicate_inputs = {
        process_id: paths
        for capture in captures
        for process_id, paths in capture["duplicates"].items()
    }
    return {
        "schema": 1,
        "tool": "vllm.kv_profiling.summary",
        "transport_interpretation": TRANSPORT_INTERPRETATION,
        "run_id": next(iter(run_ids), None),
        "duplicate_inputs": duplicate_inputs,
        "skipped_inputs": skipped_inputs,
        "sources": [
            {
                "source": source.index,
                "path": str(source.capture["path"]),
                "process_id": source.meta["process_id"],
                "role": source.role,
                "kv_role": source.context.get("kv_role"),
                "engine_id": source.engine_id,
                "backends": source.context.get("backend")
                or source.context.get("backends"),
                # what its transfers are: the pull connector's READs, the
                # Mooncake connector's producer WRITE batches
                "transfer_operation": "WRITE" if source.mooncake else "READ",
                "transport": source.transport_entries,
                "clock_id": source.meta["clock_id"],
                "events": len(source.events),
                "loss": source.capture["loss"],
                "loss_detail": source.capture["loss_detail"],
                "adapter_health": source.health,
            }
            for source in sources
        ],
        "transport_evidence": attributions,
        "transport_observed": observed,
        "transfers": transferred,
        "write_batches": [item for source in sources for item in source.write_batches],
        "post_groups": [item for source in sources for item in source.post_groups],
        "requests": [
            item for source in sources for item in source.requests
        ],
        "handshakes": [
            item for source in sources for item in source.handshakes
        ],
        "joins": joins,
        "timelines": timelines["timelines"],
        "kv_writes": timelines["kv_writes"],
        "cross_process_spans": spans,
        "aggregates": _aggregates(sources, [
            item for source in sources for item in source.transfers
        ]),
        "problems": problems,
        "not_available": not_available,
    }


def _fmt(value):
    return f"{value:,.0f}" if isinstance(value, (int, float)) else "-"


def _columns(headers, rows):
    """Rows as text columns sized to their widest cell: the first and the last
    column left-aligned, the others right-aligned, two spaces apart."""
    cells = [[str(cell) for cell in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    last = len(headers) - 1

    def line(row):
        out = []
        for i, cell in enumerate(row):
            if i == last:
                out.append(cell)
            elif i == 0:
                out.append(cell.ljust(widths[i]))
            else:
                out.append(cell.rjust(widths[i]))
        return "  ".join(out).rstrip()

    return [line(row) for row in cells]


def _list(values):
    return ",".join(values) if values else "-"


def _transfer_keys(summary):
    """The key each source's transfers are aggregated under."""
    return {source: key
            for key, bucket in summary["aggregates"]["transfers"].items()
            for source in bucket["sources"]}  # fmt: skip


def _transport_rows(summary):
    """One row per worker: its declared candidates, the effective value its
    library reported, what its own evidence observed, and the key its
    transfers (READs, or a push producer's WRITE batches) are aggregated
    under, with why nothing is proven."""
    keys = _transfer_keys(summary)
    rows = []
    for source in summary["sources"]:
        if source["role"] != "worker":
            continue
        for entry in source["transport"] or []:
            effective = entry.get("effective") or {}
            if "value" in effective:
                value = effective["value"]
            elif effective:
                value = "unknown"
            else:
                value = entry.get("effective_filter") or "-"
            candidates = entry.get("candidates")
            observed = entry.get("observed")
            note = (entry.get("read_proof_missing") or entry.get("observation")
                    or ("proven: " + "+".join(entry["read_proof"]["basis"])
                        if entry.get("read_proof") else ""))  # fmt: skip
            key = keys.get(source["source"])
            rows.append([
                source["source"], source.get("kv_role") or "-",
                (source.get("engine_id") or "-")[:8], entry.get("backend") or "-",
                "any" if candidates is None else _list(candidates), value,
                "-" if observed is None else _list(observed),
                source.get("transfer_operation", "-") if key else "-", key or "-",
                note,
            ])  # fmt: skip
    return rows


def _number(value):
    return "-" if value is None else f"{value:,.0f}"


def observation_text(row) -> str:
    """One evidence row a worker was attributed, as text that names what was
    measured and where it came from (the collector's target, or the
    document)."""
    basis = row.get("basis")
    if basis == "tent_byte_deltas":
        return (f"{row.get('transport')} on target {row.get('target')}: read "
                f"{_number(row.get('read_bytes'))} B, written "
                f"{_number(row.get('write_bytes'))} B (collector "
                f"{str(row.get('collector'))[:8]})")  # fmt: skip
    if basis == "ucx_protocol_tables":
        return (f"{row.get('locality')} cfg#{row.get('ep_config')} "
                f"{row.get('operation')}: {_list(row.get('kinds'))} "
                f"({row.get('document')})")  # fmt: skip
    if basis == "libfabric_open_log":
        opened = [o.get("provider") for o in row.get("opened") or []]
        return (f"manager {row.get('manager_provider')}, {row.get('rails')} "
                f"rail(s) opened {_list(opened)} ({row.get('document')})")  # fmt: skip
    return f"{basis}: {_list(row.get('kinds'))}"


def _table(summary) -> str:
    lines = []
    transfers = summary["aggregates"]["transfers"]
    if transfers:
        lines += _columns(
            ["backend/transport", "count", "done", "fail", "bytes",
             "p50 post->done ns", "p95 ns"],
            [[key, item["count"], item["completed"], item["failed"],
              item["bytes"]["sum"], _fmt(item["posted_to_completed_ns"]["p50"]),
              _fmt(item["posted_to_completed_ns"]["p95"])]
             for key, item in sorted(transfers.items())])  # fmt: skip
    handshakes = summary["aggregates"]["handshakes"]
    if handshakes:
        lines += _columns(
            ["handshakes", "count", "p50 ns", "p95 ns"],
            [[key, item["count"], _fmt(item["duration_ns"]["p50"]),
              _fmt(item["duration_ns"]["p95"])]
             for key, item in sorted(handshakes.items())])  # fmt: skip
    workers = _transport_rows(summary)
    if workers:
        lines += _columns(
            ["transport (worker)", "kv_role", "engine", "backend", "candidates",
             "effective", "observed", "op", "transfer key", "note"],
            workers)  # fmt: skip
        for row in summary.get("transport_observed") or []:
            lines.append(f"  worker {row.get('source')} observed "
                         f"{observation_text(row)}")  # fmt: skip
    evidence = summary.get("transport_evidence") or []
    if evidence:
        unmatched = [item for item in evidence if item.get("reason")]
        lines.append(f"transport evidence: {len(evidence) - len(unmatched)} "
                     f"attributed, {len(unmatched)} diagnostic(s) "
                     "(transport_evidence)")  # fmt: skip
    if summary["problems"]:
        lines.append(f"problems: {len(summary['problems'])}")
    if summary["not_available"]:
        lines.append(f"not_available: {len(summary['not_available'])}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", help="events.jsonl files or directories of them"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--calibration", action="append", default=[],
        help="saved ClockMapping JSON; enables cross-process spans",
    )
    parser.add_argument("--reference-clock")
    parser.add_argument(
        "--ucx-protocols", action="append", default=[],
        help="a ucx_protocols document (run with --profiles and --run-id); "
        "reports the UCX workers' KV read lanes",
    )
    parser.add_argument(
        "--libfabric-providers", action="append", default=[],
        help="a libfabric_providers document; reports the LIBFABRIC workers' "
        "opened providers",
    )
    args = parser.parse_args(argv)
    summary = summarize(args.inputs, args.calibration, args.reference_clock,
                        args.ucx_protocols, args.libfabric_providers)  # fmt: skip
    output = Path(args.output)
    if output.parent != Path(""):
        output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(_table(summary))


if __name__ == "__main__":
    main()
