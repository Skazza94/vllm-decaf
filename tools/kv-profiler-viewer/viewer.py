#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV request explorer server: the accepted viewer page over real data.

``python tools/kv-profiler-viewer/viewer.py RUN_DIR [RUN_DIR ...] [--port N]
[--host H]``

Standard library only (no vLLM or torch import: ``vllm/__init__.py`` is never
executed — the profiler core's ``summary``/``clock``/``perfetto``/``schema``
modules are loaded by path under a synthetic package). Captures are found by
their own metadata row, never by directory name: L1 recorder captures feed the
summary's own pairing; L2 collector and L3 observer rows are decoded here, by
schema. Absent sources are reported as absent, never as zero; a metric the
records do not carry is ``unavailable``, never estimated.

Rates always divide a cumulative delta by the elapsed time between
consecutive valid readings of the same series (end to end), never by the
time spent reading the source. Transfer intervals are the connector's own:
acceptance-to-terminal for an asynchronous NIXL READ, call-entry-to-return
for a synchronous Mooncake WRITE, its terminal status qualifying its bytes.
"""

import argparse
import bisect
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BIN_MS = 100
# Thread strips the page gets of one sampled process: its busiest, and
# every thread that posted a transfer.
MAX_THREAD_STRIPS = 12
# The request panel's rules for what stands out in a request.
SATURATED_CPU = 0.85  # a thread at this share of one CPU is at its limit
CPU_WAIT_SHARE = 0.10  # a posting thread waiting for a CPU this share of a sample
QUIET_CPU = 0.01  # a thread under this share of a CPU is not listed
DOMINANT_SHARE = 0.5  # the KV wait from this share of the time to first token
SLOWER_THAN = 2.0  # a transfer or a pair this many times below its reference
CONTEXT_SAMPLES = 8  # samples shown before and after a request's transfers
GAUGE_FIELD = "registered_buffer_bytes"

_PAGE = Path(__file__).resolve().parent / "viewer.html"
# The profiler's own offline modules (summary, clocks, timelines, probe joins),
# loaded by path from the repository this tool lives in.
_CORE = Path(__file__).resolve().parents[2] / "vllm" / "kv_profiling"

# ---------------------------------------------------------------------------
# by-path loading of the profiler core (vllm/__init__.py never executes)
# ---------------------------------------------------------------------------

_PACKAGE = "_kv_profiling_viewer"


def load_core_modules(root=None):
    """Load summary/clock/perfetto/schema by file path under one package."""
    import importlib.util

    root = Path(root or _CORE)
    if _PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            _PACKAGE,
            root / "__init__.py",
            submodule_search_locations=[str(root)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[_PACKAGE] = module
        spec.loader.exec_module(module)

    def load(name):
        full = f"{_PACKAGE}.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                full, root / f"{name}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        return sys.modules[full]

    return load("summary"), load("clock"), load("perfetto"), load("schema")


SUMMARY, CLOCK, PERFETTO, SCHEMA = load_core_modules()


# ---------------------------------------------------------------------------
# capture discovery
# ---------------------------------------------------------------------------


class ViewerError(Exception):
    """A run cannot be viewed; the message is served as a JSON 500."""


def classify_capture(meta):
    """The layer, by the metadata row only."""
    if meta.get("type") != "metadata":
        raise ViewerError("first row is not a metadata row")
    if meta.get("probe_schema") == 1:
        role = (meta.get("context") or {}).get("role")
        if role != "endpoint_observer":
            raise ViewerError(f"probe metadata with role {role!r}")
        return "l3"
    role = (meta.get("context") or {}).get("role")
    if role == "collector":
        return "l2"
    if "probe_schema" in meta:
        raise ViewerError("probe schema without probe metadata")
    if role not in ("frontend", "scheduler", "worker"):
        raise ViewerError(f"recorder metadata with role {role!r}")
    return "l1"


def _fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Capture:
    layer: str
    path: Path
    meta: dict
    fingerprint: str
    run_id: str
    process_id: str
    lines: int = 0
    folded: list = field(default_factory=list)
    problems: list = field(default_factory=list)

    @property
    def context(self):
        return self.meta.get("context") or {}


def discover(run_dir):
    """Every events.jsonl under the run, folded by metadata identity.

    Same process generation with identical bytes folds into one capture
    (all copies listed); conflicting rows for one process generation is a
    named problem for that capture and excludes it.
    """
    captures = {}
    for path in sorted(Path(run_dir).rglob("events.jsonl")):
        try:
            with path.open() as stream:
                meta = json.loads(stream.readline(1 << 20))
            layer = classify_capture(meta)
        except (OSError, ValueError, ViewerError) as error:
            captures.setdefault(("?", "?", "?"), []).append(
                {
                    "path": str(path),
                    "problem": f"unreadable or unclassifiable: {error}",
                }
            )
            continue
        key = (layer, meta.get("run_id"), meta.get("process_id"))
        data = Capture(layer, path, meta, _fingerprint(path),
                       meta.get("run_id"), meta.get("process_id"))
        prior = captures.setdefault(key, [])
        same = [
            c for c in prior
            if isinstance(c, Capture) and c.fingerprint == data.fingerprint
        ]
        if same:
            same[0].folded.append(str(path))
        elif prior and isinstance(prior[0], Capture):
            prior[0].problems.append(
                f"conflicting rows for this process generation: {path}"
            )
        else:
            prior.append(data)
    folded, skipped = [], []
    for value in captures.values():
        for item in value:
            if isinstance(item, Capture):
                folded.append(item)
            else:
                skipped.append(item)
    return folded, skipped


# ---------------------------------------------------------------------------
# the run view
# ---------------------------------------------------------------------------

_CLOCK = {  # short UI labels derived from recorded roles only
    "kv_producer": "P",
    "kv_consumer": "D",
    "kv_both": "B",
    None: "?",
}


_COLLECTOR_KIND = {  # a collector series' source, as the page names it
    "transport_metrics": "TENT",
    "transport_metrics_failures": "TENT attempts",
    "nixl_telemetry": "NIXL",
    "nixl_telemetry_events": "NIXL events",
}


def _label_of(engine_id, registry):
    entry = registry.get(engine_id)
    if entry:
        return entry["label"]
    return f"engine-{str(engine_id or '?')[:8]}"


def engine_registry(captures):
    """engine_id -> label, from recorded contexts only (role letter + rank)."""
    registry = {}
    for capture in captures:
        if capture.layer != "l1":
            continue
        ctx = capture.context
        engine = ctx.get("engine_id")
        if not engine:
            continue
        letter = _CLOCK.get(ctx.get("kv_role"), "P" if ctx.get("role") ==
                            "scheduler" else "?")
        label = f"{letter}{ctx.get('rank', ctx.get('tp_rank', '?'))}"
        if ctx.get("dp_rank") is not None:
            # data parallelism: each DP rank is its own engine
            label += f"·dp{ctx['dp_rank']}"
        registry.setdefault(engine, {
            "label": label, "engine_id": engine,
            "kv_role": ctx.get("kv_role"), "role": ctx.get("role"),
            "process_ids": [],
        })["process_ids"].append(capture.process_id)
    return registry


def _identity_key(value):
    """A resolved identity as a dictionary key: its text, or its bytes (the
    decoder gives those as a one-entry mapping); None when unresolved."""
    if isinstance(value, dict):
        return tuple(sorted(value.items()))
    return value


def _clock_identity(meta):
    return (meta.get("boot_id"), meta.get("time_namespace"),
            meta.get("clock_source"))


class Run:
    """One RUN_DIR: discovery, the L1 summary, clocks and the view payload."""

    def __init__(self, run_dir, run_index=0):
        self.dir = Path(run_dir)
        self.index = run_index
        self._arrivals = {}
        self.problems = []
        self.build()

    # ------------------------------------------------------------- plumbing
    def _problem(self, kind, detail):
        self.problems.append({"kind": kind, "detail": detail})

    def project(self, clock_id, ts):
        """(projected ns or None, uncertainty ns, drift known)."""
        clock = self.aliases.get(clock_id, clock_id)
        if clock == self.reference_clock:
            return ts, 0, True
        projection = (
            self.group.project(clock, ts)
            if self.group is not None and clock != self.reference_clock
            else None
        )
        if projection is None:
            return None, None, None
        return int(projection.time_ns), projection.uncertainty_ns, (
            projection.drift_known
        )

    @staticmethod
    def _mapping_mismatch(capture, manifest, peer, payload):
        """Why a mapping is not the capture's own of this peer, or None."""
        clock = capture.meta.get("clock_id")
        if manifest.get("local_generation") != clock:
            return (f"manifest local generation {manifest.get('local_generation')}"
                    f" is not its capture's clock {clock}")
        if manifest.get("run_id") not in (None, capture.meta.get("run_id")):
            return f"manifest of run {manifest.get('run_id')}"
        for anchor in ("start", "end"):
            for sample in payload.get(anchor) or []:
                if (sample.get("run_id") != capture.meta.get("run_id")
                        or sample.get("local_generation") != clock
                        or sample.get("remote_generation")
                        != peer.get("remote_generation")):
                    return (f"{anchor} sample of run {sample.get('run_id')}, "
                            f"{sample.get('local_generation')} -> "
                            f"{sample.get('remote_generation')}: not this "
                            f"capture's mapping of its peer")
        return None

    def _load_calibrations(self, l1_captures):
        """Mapping files named by ok peers of each capture's manifest."""
        raw = []
        self.calibration_files = []
        self.calibration_status = []
        for capture in l1_captures:
            manifest_path = capture.path.parent / "calibration.json"
            if not manifest_path.exists():
                continue
            try:
                manifest = json.loads(manifest_path.read_text())
            except (OSError, ValueError) as error:
                self._problem("calibration_manifest",
                              f"{manifest_path}: {error}")
                continue
            for peer in manifest.get("peers", []):
                entry = {
                    "process_id": capture.process_id,
                    "local_generation": manifest.get("local_generation"),
                    "remote_generation": peer.get("remote_generation"),
                    "status": peer.get("status"),
                }
                if peer.get("status") != "ok":
                    entry["aligned"] = False
                    self.calibration_status.append(entry)
                    continue
                mapping_file = peer.get("calibration_file")
                path = (manifest_path.parent / mapping_file
                        if mapping_file else None)
                if path is None or not path.exists():
                    entry.update(aligned=False,
                                 reason="named mapping file missing")
                    self.calibration_status.append(entry)
                    continue
                try:
                    payload = dict(json.loads(path.read_text()))
                    # A start-only mapping (no end anchor) is valid: offset
                    # projection with uncertainty, drift unknown.
                    payload.setdefault("end", [])
                    mapping = CLOCK.ClockMapping.from_json(payload)
                    import tempfile

                    # The summary's own loader requires the key; hand it the
                    # normalized copy.
                    normalized = Path(tempfile.mkdtemp(prefix="kv-viewer-")) \
                        / "mapping.json"
                    normalized.write_text(json.dumps(payload))
                except (OSError, ValueError, KeyError) as error:
                    entry.update(aligned=False, reason=f"unreadable: {error}")
                    self.calibration_status.append(entry)
                    continue
                # Its samples must be this capture's clock and run against
                # the peer the manifest names, before the mapping is ranked
                # or relabelled: another clock's mapping would shift the peer.
                mismatch = self._mapping_mismatch(capture, manifest, peer,
                                                  payload)
                if mismatch:
                    entry.update(aligned=False, reason=mismatch)
                    self._problem("calibration_identity",
                                  f"{path}: {mismatch}")
                    self.calibration_status.append(entry)
                    continue
                entry.update(aligned=True, mapping=mapping,
                             drift_known=mapping.end is not None)
                self.calibration_status.append(entry)
                raw.append((entry, mapping, normalized, payload))
        if not raw:
            return None
        local = {e["local_generation"] for e, _, _, _ in raw}
        if None in local:
            raise ViewerError("a calibration names no local generation")
        reference = next(iter(local))
        domains = {}
        if len(local) > 1:
            # Several calibrating schedulers (data parallelism, several
            # consumer instances): the summary's own clock group decides which
            # mappings bring each clock onto the reference, a consumer's.
            meta = {c.meta.get("clock_id"): c for c in l1_captures}
            if any(g not in meta for g in local):
                raise ViewerError(
                    f"calibration local generations without a capture: {local}"
                )
            domains = {clock: _clock_identity(c.meta) for clock, c in meta.items()}
            consumers = sorted(g for g in local
                               if meta[g].context.get("kv_role") == "kv_consumer")
            reference = (consumers or sorted(local))[0]
        try:
            group = CLOCK.clock_group([payload for _, _, _, payload in raw],
                                      domains, reference)
        except ValueError as error:
            raise ViewerError(f"calibrations: {error}") from None
        self.reference_clock = reference
        for entry, _, _, _ in raw:
            pair = (entry["local_generation"], entry["remote_generation"])
            if pair in group.used:
                if entry["local_generation"] == reference:
                    continue
                if domains[entry["local_generation"]] == domains[reference]:
                    entry["relabelled_to"] = reference
                else:
                    entry["through_another_clock"] = True
                continue
            entry["used"] = False
            if entry["local_generation"] in group.unaligned:
                entry["reason"] = ("no calibration connects its clock domain "
                                   "to the reference clock")
            elif domains[entry["local_generation"]] == domains[reference]:
                entry["reason"] = ("another scheduler of the same clock "
                                   "domain maps this peer")
            else:
                entry["reason"] = "its peer is already on the reference clock"
        unknown = [e for e, _, _, _ in raw
                   if e.get("used", True) and not e["drift_known"]]
        if unknown:
            self._problem(
                "start_only_calibration",
                f"{len(unknown)} mapping(s) without an end anchor: offset "
                "projection with uncertainty, drift unknown",
            )
        self.calibration_files = [path for _, _, path, _ in raw]
        return group

    # ------------------------------------------------------------ summary
    def build(self):
        captures, skipped = discover(self.dir)
        self.problems.extend({"kind": "unreadable_input", **item}
                             for item in skipped)
        captures = [c for c in captures if c.layer != "?"]
        if not captures:
            raise ViewerError(f"no profiler captures under {self.dir}")
        # A capture with conflicting copies cannot serve: exclude it from
        # every metric rather than silently keeping the first copy.
        conflicted = [c for c in captures if c.problems]
        for capture in conflicted:
            self._problem("capture_excluded", {
                "process_id": capture.process_id,
                "reasons": capture.problems,
            })
        captures = [c for c in captures if not c.problems]
        l1 = [c for c in captures if c.layer == "l1"]
        if not l1:
            raise ViewerError("no L1 recorder capture in the run")
        self.run_id = l1[0].run_id
        for capture in list(captures):
            if capture.layer == "l1":
                continue
            if capture.run_id != self.run_id:
                self._problem("foreign_capture", {
                    "layer": capture.layer, "run_id": capture.run_id,
                    "process_id": capture.process_id,
                })
                captures.remove(capture)
        self.captures = captures
        self._excluded = conflicted
        domains = {_clock_identity(c.meta) for c in captures}
        self.cross_node = len(domains) > 1
        # Reference clock: with calibrations, their common local generation;
        # else the consumer scheduler's clock, else any scheduler's.
        self.group = None
        self.aliases = {}
        self.reference_clock = None
        self.group = self._load_calibrations(l1)
        if self.group is None:
            sched = [c for c in l1 if c.context.get("role") == "scheduler"]
            consumers = [c for c in sched
                         if c.context.get("kv_role") == "kv_consumer"]
            pick = (consumers or sched or l1)[0]
            self.reference_clock = pick.meta["clock_id"]
            self.group = CLOCK.ClockGroup(self.reference_clock)
        # Every layer's clock takes part in domain resolution: collector and
        # observer clocks of one domain ride that domain's L1 clock.
        self.aliases = PERFETTO._clock_aliases(
            [c.meta for c in captures], self.group
        )
        # The summary gets the L1 files, the L2 collector captures, the
        # transport evidence documents and the named mapping files.
        self._discover_evidence()
        l2 = [c for c in captures if c.layer == "l2"]
        mapping_paths = self.calibration_files
        try:
            self.summary = SUMMARY.summarize(
                [c.path for c in l1 + l2],
                calibration=mapping_paths or None,
                reference_clock=self.reference_clock,
                ucx_protocols=self.ucx_docs or None,
                libfabric_providers=self.fi_docs or None,
            )
        except (ValueError, KeyError, TypeError) as error:
            raise ViewerError(f"the run cannot be summarized: {error}") from error
        self._index_timelines()
        self._collect_layer_rows()
        self._assemble()

    # ------------------------------------------------- request timelines
    def _index_timelines(self):
        """The summary's per-request timelines (phase 4), by scheduler source and
        request ID. A ``both`` scheduler is a consumer and a producer."""
        self.timelines = self.summary.get("timelines") or []
        self.consumer_timelines, self.producer_timelines = {}, {}
        for entry in self.timelines:
            key = (entry.get("source"), entry.get("request"))
            role = entry.get("node_role")
            if role in ("consumer", "both"):
                self.consumer_timelines.setdefault(key, []).append(entry)
            if role in ("producer", "both"):
                self.producer_timelines.setdefault(key, []).append(entry)
        self.process_clock = {
            capture.meta.get("process_id"): capture.meta.get("clock_id")
            for capture in self.captures
            if capture.layer == "l1"
        }

    @staticmethod
    def _owns(entry, sequence):
        """Whether a timeline's scheduler occurrence owns a record sequence."""
        span = entry.get("sequences") or {}
        if sequence is None or span.get("first") is None:
            return False
        return span["first"] <= sequence and (
            span.get("end") is None or sequence < span["end"]
        )

    @staticmethod
    def _ns_ms(value):
        return None if value is None else round(value / 1e6, 3)

    def _source_clock(self, index):
        sources = self.summary.get("sources") or []
        if isinstance(index, int) and 0 <= index < len(sources):
            return sources[index].get("clock_id")
        return None

    def _joins_for(self, process_id, request, occurrence):
        return [
            j for j in self.summary.get("joins") or []
            if (j.get("consumer_process_id"), j.get("consumer_request"),
                j.get("consumer_occurrence")) == (process_id, request, occurrence)
        ]  # fmt: skip

    def _incoming_handoffs(self, process_id, request, occurrence):
        """The record sequences of the connector occurrence's own incoming
        handoffs, as the summary's request entry lists them (no join needed:
        the producer's capture may be absent)."""
        return [
            handoff.get("sequence")
            for entry in self.summary.get("requests") or []
            if (entry.get("process_id"), entry.get("request"),
                entry.get("request_occurrence")) == (process_id, request, occurrence)
            for handoff in entry.get("handoffs") or []
            if handoff.get("direction") == "incoming"
            and handoff.get("sequence") is not None
        ]  # fmt: skip

    def _consumer_timeline(self, process_id, request, occurrence):
        """(the scheduler occurrence's timeline, None) or (None, reason).

        A row is a connector occurrence; its scheduler occurrence is the one
        whose record sequences contain the row's own incoming handoff (the two
        numberings can differ: a local run of the same ID before the pull is
        a scheduler occurrence of its own). Without a handoff, only an ID that
        the scheduler ran once is unambiguous."""
        listed = self.summary.get("sources") or []
        sources = {i for i, source in enumerate(listed)
                   if source.get("process_id") == process_id}  # fmt: skip
        named = [timeline for index in sources
                 for timeline in self.consumer_timelines.get((index, request), [])]
        if not named:
            return None, "no timeline for this scheduler request"
        incoming = self._incoming_handoffs(process_id, request, occurrence)
        if len(incoming) > 1:
            return None, "several incoming handoffs for this occurrence"
        if incoming:
            owners = [t for t in named if self._owns(t, incoming[0])]
            if len(owners) == 1:
                return owners[0], None
            reason = (
                "no scheduler occurrence contains the incoming handoff" if not owners
                else "several scheduler occurrences contain the handoff"
            )  # fmt: skip
            return None, reason
        if len(named) == 1:
            return named[0], None
        return None, ("several scheduler occurrences and no incoming handoff "
                      "to place this row")  # fmt: skip

    def _producer_timeline(self, joins):
        """(the producer timeline, None) through the occurrence's one confirmed
        handoff join, or (None, reason): the producer scheduler it names and the
        producer occurrence that owns the outgoing handoff's record sequence."""
        if not joins:
            return None, "no handoff join for this occurrence"
        if len(joins) > 1:
            return None, "several handoff joins for this occurrence"
        join = joins[0]
        if not join.get("joined") or join.get("ambiguous"):
            return None, "the handoff join is not confirmed"
        if join.get("identity_reused"):
            return None, ("the producer's identity is reused: several consumers "
                          "claim one outgoing handoff")  # fmt: skip
        producers = join.get("producer_sources") or []
        if len(producers) != 1:
            return None, "the handoff names no single producer scheduler"
        sequence = join.get("producer_handoff_sequence")
        if sequence is None:
            return None, "the outgoing handoff's record sequence is unknown"
        key = (producers[0], join.get("producer_request"))
        named = self.producer_timelines.get(key, [])
        owners = [t for t in named if self._owns(t, sequence)]
        if len(owners) != 1:
            reason = (
                "no producer occurrence owns the outgoing handoff" if not owners
                else "several producer occurrences own the outgoing handoff"
            )  # fmt: skip
            return None, reason
        return owners[0], None

    def _timeline_for(self, process_id, request, occurrence):
        """A request row's compute timeline, read from the summary's own
        timelines and never estimated: each value with its basis, or with its
        own reason when it is unavailable (``reasons``)."""
        if not self.timelines:
            reason = "the run's captures record no request timeline"
            return {"available": False, "reason": reason}
        joins = self._joins_for(process_id, request, occurrence)
        entry, why = self._consumer_timeline(process_id, request, occurrence)
        if entry is None:
            return {"available": False, "reason": why}
        api = entry.get("api") or {}
        stall = entry.get("stall") or {}
        intervals = entry.get("intervals_ns") or {}
        window = entry.get("decode_window") or {}
        reasons = {}
        result = {
            "available": True,
            "node_role": entry.get("node_role"),
            "state": entry.get("state"),
            "quality": entry.get("quality"),
            "kv_wait_ms": self._ns_ms(stall.get("waiting_for_kv_ns")),
            "admission_ms": self._ns_ms(intervals.get("queued_to_admitted")),
            "decode_window_ms": None,
            "time_per_token_ms": self._ns_ms(
                window.get("mean_time_per_token_after_first_ns")
            ),
            "ttft_ms": None,
            "ttft_basis": None,
            "prefill_ms": None,
            "prefill_basis": None,
            "stall": stall,
            "reasons": reasons,
        }
        if result["kv_wait_ms"] is None:
            reasons["kv_wait_ms"] = "the timeline's stall has no KV wait"
        if result["admission_ms"] is None:
            reasons["admission_ms"] = "no admission after the queue entry"
        if (window.get("first_token_output_ns") is not None
                and window.get("output_finished_ns") is not None):  # fmt: skip
            result["decode_window_ms"] = self._ns_ms(
                window["output_finished_ns"] - window["first_token_output_ns"]
            )
        else:
            reasons["decode_window_ms"] = "no first token output or finish recorded"
        if stall.get("basis") != "api_arrival":
            reasons["ttft_ms"] = (f"the stall basis is {stall.get('basis')!r}, "
                                  "not the API arrival")  # fmt: skip
        elif api.get("arrival_ns") is None or api.get("first_token_output_ns") is None:
            reasons["ttft_ms"] = "no API arrival or first token output recorded"
        else:
            result["ttft_ms"] = self._ns_ms(
                api["first_token_output_ns"] - api["arrival_ns"]
            )
            result["ttft_basis"] = "this node's API entry to its first token output"
        producer, why = self._producer_timeline(joins)
        if producer is not None:
            value = (producer.get("intervals_ns") or {}).get("prefill_window")
            result["prefill_ms"] = self._ns_ms(value)
            result["prefill_basis"] = "the producer's scheduler, its own clock"
            if value is None:
                reasons["prefill_ms"] = "the producer timeline has no prefill window"
        else:
            result["prefill_basis"] = why
            reasons["prefill_ms"] = why
        return result

    # ------------------------------------------------- layer rows (L2 / L3)
    def _collect_layer_rows(self):
        """L2/L3 rows with their real file and line, deduplicated by schema.

        L1 rows are read separately (real line numbers via ``raw_l1``), the
        summary owns their pairing.
        """
        self.rows = {"l2": [], "l3": []}
        self.l1_rows = {}  # process_id -> (rows, {sequence: line}, meta, decoder)
        for capture in self.captures:
            if capture.layer == "l1":
                self._read_l1(capture)

                continue
            path = capture.path
            rows = []
            with path.open() as stream:
                for line_no, line in enumerate(stream, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError as error:
                        capture.problems.append(f"line {line_no}: {error}")
                        continue
                    rows.append((line_no, row))
            capture.rows = rows
            self.rows[capture.layer].append(capture)

    def _discover_evidence(self):
        """The run's transport evidence documents: ``ucx-protocols/`` (UCX
        protocol tables) and ``libfabric-providers/`` (LIBFABRIC rail
        records), each read once and checked by the summary's own shape
        check. One that cannot be read or checked is a
        problem and stays an input as an unreadable stand-in (its content
        unknown, so it withholds every proof it could cover), never fatal."""
        self.ucx_docs, self.fi_docs = [], []
        for pattern, check, source, target, kind in (
            ("ucx-protocols/**/*.json", SUMMARY.ucx_protocols_document,
             "UCX_PROTO_INFO", self.ucx_docs, "ucx_document"),
            ("libfabric-providers/**/*.json", SUMMARY.libfabric_providers_document,
             "NIXL_LIBFABRIC_LOG", self.fi_docs, "libfabric_document"),
        ):  # fmt: skip
            for doc_path in sorted(self.dir.rglob(pattern)):
                try:
                    data = doc_path.read_bytes()
                except OSError as error:
                    self._problem(kind, f"{doc_path}: {error}")
                    target.append(SUMMARY.unreadable_document(source, doc_path, error))
                    continue
                try:
                    target.append(check(json.loads(data), str(doc_path)))
                except (ValueError, TypeError) as error:
                    # the shape check names the file and the failing field
                    detail = str(error)
                    if not detail.startswith(str(doc_path)):
                        detail = f"{doc_path}: {detail}"
                    self._problem(kind, detail)
                    target.append(SUMMARY.unreadable_document(source, doc_path, error))

    def _read_l1(self, capture):
        meta, events, decoder, raw_rows, missing = PERFETTO._load(capture.path)
        lines = {}
        with capture.path.open() as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("type") == "event" and "sequence" in row:
                    lines[row["sequence"]] = line_no
        capture.rows = [(lines.get(r.get("sequence")), r) for r in events]
        self.l1_rows[capture.process_id] = {
            "rows": raw_rows,
            "lines": lines,
            "meta": meta,
            "decoder": decoder,
            "events": events,
            "capture": capture,
        }

    # ------------------------------------------------------------- assemble
    def _assemble(self):
        sources = self.summary.get("sources", [])
        self.sources = {s["source"]: s for s in sources}
        self.registry = engine_registry(self.captures)
        # Two engines can share a role letter and rank; disambiguate labels
        # with the engine id so pairs and lanes stay distinct.
        by_label = {}
        for engine, entry in self.registry.items():
            by_label.setdefault(entry["label"], []).append(engine)
        for label, engines in by_label.items():
            if len(engines) > 1:
                # the shortest engine-id prefix that tells them apart
                width = next((n for n in range(6, max(map(len, engines)) + 1)
                              if len({e[:n] for e in engines}) == len(engines)),
                             None)  # fmt: skip
                for engine in engines:
                    self.registry[engine]["label"] = (
                        label + "·" + (engine[:width] if width else engine)
                    )
        self._build_transports()
        self._build_requests()
        self._build_lanes()
        self._build_probe_candidates()
        self._build_runkv()

    def _source_of(self, index):
        return self.sources.get(index, {})

    def _is_mooncake(self, source_index):
        meta = self._l1_meta(source_index)
        return (meta.get("context") or {}).get("connector") == "mooncake"

    def _l1_meta(self, source_index):
        source = self._source_of(source_index)
        for capture in self.captures:
            if capture.process_id == source.get("process_id"):
                return capture.meta
        return {}

    def _capture_by_process(self, process_id):
        for capture in self.captures:
            if capture.process_id == process_id:
                return capture
        return None

    # transports: one entry per physical transfer call, counted once
    def _build_transports(self):
        # Mooncake batch member shares, keyed (source index, handle): the
        # build's own per-request shares of the batch's measured totals,
        # with the summary's confirmed/planned batch fate.
        shares = {}
        for batch in self.summary.get("write_batches", []):
            shares[(batch.get("source"), batch.get("batch"))] = {
                "members": {
                    member.get("request"): (member.get("bytes"),
                                            member.get("descriptors"),
                                            member.get("ok"))
                    for member in batch.get("members", [])
                },
                # the batch's own terminal fate: written / no_data / failed
                # / incomplete — planned shares are never confirmed bytes
                "write": batch.get("write"),
                "status": batch.get("state"),
                # whether the members' shares partition the batch's measured
                # totals exactly (the summary's check): only then is a share
                # a confirmed part of what was written
                "partition": (batch.get("partition") or {}).get("status"),
                "partition_reasons": (batch.get("partition") or {}).get(
                    "reasons") or [],
            }
        out = []
        for entry in self.summary.get("transfers", []):
            source_index = entry.get("source")
            source = self._source_of(source_index)
            mooncake = self._is_mooncake(source_index)
            # Interval: the connector's own recorded call scope. An async
            # NIXL READ sweeps acceptance to terminal; a synchronous
            # Mooncake WRITE sweeps call entry to return, its terminal
            # status qualifying the bytes.
            if mooncake:
                begin = (entry.get("post_begin_time_ns")
                         or entry.get("posted_time_ns"))
                end = entry.get("posted_time_ns") or entry.get(
                    "completed_time_ns") or entry.get("failed_time_ns")
                success = entry.get("state") == "completed" and entry.get(
                    "complete_status") in (0, 2)
            else:
                begin = entry.get("posted_time_ns")
                end = (entry.get("completed_time_ns")
                       or entry.get("failed_time_ns"))
                success = entry.get("state") == "completed"
            duration_ns = (
                end - begin
                if begin is not None and end is not None and end >= begin
                else None
            )
            bytes_value = entry.get("bytes") if success else None
            # NIXL's own integer-microsecond transfer time, when the
            # connector recorded it: the honest throughput basis (the
            # post->terminal span is the poll that saw DONE, an observation
            # interval).
            nixl_xfer_us = entry.get("nixl_xfer_us")
            throughput = None
            basis = None
            if bytes_value is not None:
                if nixl_xfer_us:
                    throughput = bytes_value / (nixl_xfer_us * 1e-6)
                    basis = "nixl_xfer_us"
                elif duration_ns:
                    throughput = bytes_value * 1_000_000_000 / duration_ns
                    basis = "measured interval"
            p0 = self.project(source.get("clock_id"), begin)[0] \
                if begin is not None else None
            p1 = self.project(source.get("clock_id"), end)[0] \
                if end is not None else None
            if p0 is None or p1 is None:
                duration_ns = None
            producer = source.get("engine_id")
            if mooncake:
                # The producer worker posts the batch; the consumer side is
                # its members' requests, resolved when the batch attaches to
                # their consumer-scheduler spines.
                batch_info = shares.get(
                    (source_index, entry.get("transfer")),
                    {"members": {}, "write": None, "status": None,
                     "partition": None, "partition_reasons": []},
                )
                member_shares = batch_info["members"]
                # the batch's member rows on the worker carry each member's
                # shared handoff identity: (request id, handoff id)
                member_rows = []
                data = self.l1_rows.get(source.get("process_id"))
                if data:
                    handle = entry.get("transfer")
                    for event in data["events"]:
                        if not SUMMARY._is_member(event):
                            continue
                        if str(event.get("transfer")) != str(handle):
                            continue
                        member_rows.append(event)
                member_pairs = []
                for row in member_rows:
                    request_name = data["decoder"].resolve(
                        row.get("request_ref") or 0
                    )
                    shared = data["decoder"].resolve(
                        row.get("handoff_ref") or 0
                    )
                    if isinstance(request_name, str) \
                            and isinstance(shared, str):
                        member_pairs.append((request_name, shared))
                pair = None
                consumer = None
            else:
                consumer = source.get("engine_id")
                peer = entry.get("peer")
                pair = f"{peer}→{consumer}" if peer and consumer else None
                member_shares = {}
                member_pairs = []
            out.append({
                "key": f"{source_index}:{entry.get('transfer')}",
                "source_index": source_index,
                "process_id": source.get("process_id"),
                "role": source.get("role"),
                "mooncake": mooncake,
                "state": entry.get("state"),
                "request": entry.get("request"),
                "request_occurrence": entry.get("request_occurrence"),
                "producer": producer,
                "consumer": consumer,
                "member_pairs": member_pairs,
                "member_shares": member_shares,
                "batch_write": batch_info.get("write") if mooncake else None,
                "partition": batch_info.get("partition") if mooncake else None,
                "partition_reasons": (batch_info.get("partition_reasons")
                                      if mooncake else []),
                "pair": pair,
                "t0": p0,
                "t1": p1,
                "prep_to_post_ns": entry.get("prepared_to_posted_ns"),
                "duration_ns": duration_ns,
                "bytes": bytes_value,
                "descriptors": (
                    entry.get("merged_descriptors")
                    if entry.get("merged_descriptors") is not None
                    else entry.get("selected_descriptors")
                ),
                "throughput": throughput,
                "throughput_basis": basis,
                "nixl_xfer_us": nixl_xfer_us,
                "thread": entry.get("thread"),
                "thread_name": entry.get("thread_name"),
                "prepared_ns": entry.get("prepared_time_ns"),
                # confirmed vs planned: a batch that did not write carries
                # planned shares only
                "confirmed": (
                    batch_info.get("write") in ("written", "no_data")
                    if mooncake else (entry.get("state") == "completed")
                ),
                "planned_basis": (
                    None if mooncake and batch_info.get("write")
                    in ("written", "no_data")
                    else "planned (batch write %s)"
                    % (batch_info.get("write") or "did not complete")
                ) if mooncake else None,
                "thread_cpu_scope": "shared thread activity during the "
                "sampled interval",
            })
        self.transports = out



    # logical requests
    def _frontend_parent_edges(self):
        """Child request id -> parent request id, per frontend capture.

        The frontend records each id's parent as the request_bind's
        ``handoff_ref`` (client id, engine-composed ids, item ids); the edges
        are exact recorded identities, never string parsing.
        """
        edges = {}
        self.frontend_edges = edges
        for capture in self.captures:
            if capture.layer != "l1" or capture.context.get("role") != (
                "frontend"
            ):
                continue
            data = self.l1_rows.get(capture.process_id)
            if not data:
                continue
            per_source = edges.setdefault(capture.process_id, {})
            for event in data["events"]:
                if event.get("kind") != "request_bind" \
                        or SUMMARY._is_member(event):
                    continue
                child = data["decoder"].resolve(event.get("request_ref") or 0)
                parent = data["decoder"].resolve(event.get("handoff_ref") or 0)
                if isinstance(child, str) and isinstance(parent, str) \
                        and child != parent:
                    per_source[child] = parent

    @staticmethod
    def _ancestors(edges, request):
        """The request and its recorded parent chain (cycle-safe)."""
        chain = [request]
        seen = {request}
        current = request
        while True:
            parent = edges.get(current)
            if not parent or parent in seen:
                break
            chain.append(parent)
            seen.add(parent)
            current = parent
        return chain

    def _build_requests(self):
        """Logical requests: distinct consumer-scheduler requests, keyed by
        (scheduler process generation, id, occurrence; engine scoped).

        Attachments ride recorded identities only — the producer scheduler's
        handoff (engine + request id), the worker's transfers (engine,
        occurrence), and the frontend's own recorded parent edges. Anything
        that attaches to no scheduler request is listed separately in
        ``observations``, never folded by guesswork."""
        self._frontend_parent_edges()
        spine = {}
        spine_ids = {}
        for entry in self.summary.get("requests", []):
            source = self._source_of(entry.get("source"))
            if source.get("role") == "scheduler" and source.get(
                "kv_role"
            ) in ("kv_consumer", "kv_both"):
                tag = (source.get("process_id"), entry.get("request"),
                       entry.get("request_occurrence") or 0)
                spine[tag] = {
                    "spine": entry, "source": source, "producer": [],
                    "transports": [], "frontends": [], "others": [],
                    "transport_keys": set(),
                }
                spine_ids.setdefault(source.get("engine_id"), set()).add(
                    (entry.get("request"), entry.get("request_occurrence")
                     or 0)
                )
        producer_ids = {}
        # The spine rows by what their records name, each list in spine
        # order (a row once): the scans below take the first row that
        # matches, as a walk over the whole spine would.
        by_incoming, by_request, order = {}, {}, {}
        for position, (tag, row) in enumerate(spine.items()):
            order[tag] = position
            by_request.setdefault(
                _identity_key(row["spine"].get("request")), []
            ).append(tag)
            for h in row["spine"].get("handoffs", []):
                if h.get("direction") != "incoming":
                    continue
                rows = by_incoming.setdefault(
                    _identity_key(h.get("producer_request")), []
                )
                if not rows or rows[-1] is not row:
                    rows.append(row)
        # producer schedulers attach by the spine's incoming handoff identity
        for entry in self.summary.get("requests", []):
            source = self._source_of(entry.get("source"))
            if source.get("role") != "scheduler" or source.get(
                "kv_role"
            ) not in ("kv_producer", "kv_both"):
                continue
            for row in by_incoming.get(
                _identity_key(entry.get("request")), ()
            ):
                incoming = [
                    h for h in row["spine"].get("handoffs", [])
                    if h.get("direction") == "incoming"
                    and h.get("producer_request") == entry.get("request")
                    and self._engine_matches(
                        h.get("producer_engine"), source.get("engine_id")
                    )
                ]
                if incoming:
                    row["producer"].append({"entry": entry,
                                            "source": source})
                    break
            else:
                producer_ids[(source.get("process_id"),
                              entry.get("request"),
                              entry.get("request_occurrence") or 0)] = (
                    entry, source
                )
        # worker request observations attach through their transport's
        # ownership (the same rule the click uses): a worker entry joins
        # the spine rows whose transport keys carry its request and
        # occurrence, decided after the transports attach — an entry with
        # no owned transport stays an observation
        self._pending_worker_entries = []
        for entry in self.summary.get("requests", []):
            source = self._source_of(entry.get("source"))
            if source.get("role") != "worker":
                continue
            self._pending_worker_entries.append((entry, source))
        # frontends attach through their own recorded parent edges (the
        # frontend process records no engine id, so the chain is the join):
        # an entry folds into a scheduler request when either side's
        # recorded ancestor chain contains the other's id
        all_edges = {}
        for edges in self.frontend_edges.values():
            all_edges.update(edges)
        # the spine rows whose ancestor chain holds an id, in spine order
        in_chain = {}
        for tag, row in spine.items():
            for member in set(self._ancestors(all_edges,
                                              row["spine"].get("request"))):
                in_chain.setdefault(_identity_key(member), []).append(tag)
        for entry in self.summary.get("requests", []):
            source = self._source_of(entry.get("source"))
            if source.get("role") != "frontend":
                continue
            chain = set(self._ancestors(all_edges, entry.get("request")))
            # the first spine row whose request is in this entry's chain, or
            # whose own chain holds this entry's request
            found = [
                tags[0]
                for tags in (
                    *(by_request.get(_identity_key(c)) for c in chain),
                    in_chain.get(_identity_key(entry.get("request"))),
                )
                if tags
            ]
            if found:
                spine[min(found, key=order.__getitem__)]["frontends"].append(
                    {"entry": entry, "source": source}
                )
            else:
                producer_ids[(source.get("process_id"),
                              entry.get("request"),
                              entry.get("request_occurrence") or 0)] = (
                    entry, source
                )
        # transports attach to their own request's spine row by exact
        # recorded identities (see _attach_transports)
        self._attach_transports(spine, spine_ids)
        # anything that attached to nothing stays an explicit observation
        observations = []
        # worker observations ride their transport's ownership: the entry
        # joins the spine rows that own a transport with the entry's
        # request and occurrence (exact identity; no owner ⇒ it stays an
        # observation)
        owning = {}
        for row in spine.values():
            for transport in row.get("transports", []):
                rows = owning.setdefault(
                    (_identity_key(transport.get("request")),
                     transport.get("request_occurrence") or 0), []
                )
                if not rows or rows[-1] is not row:
                    rows.append(row)
        for entry, source in self._pending_worker_entries:
            request = entry.get("request")
            occurrence = entry.get("request_occurrence") or 0
            owners = owning.get((_identity_key(request), occurrence), [])
            if owners:
                for row in owners:
                    row["others"].append(
                        {"entry": entry, "source": source,
                         "role": "worker"}
                    )
            else:
                observations.append({
                    "role": "worker",
                    "process_id": source.get("process_id"),
                    "request": request,
                    "occurrence": occurrence,
                    "state": entry.get("state"),
                })
        for (proc, request, occurrence), (entry, source) in producer_ids.\
                items():
            observations.append({
                "role": source.get("role"),
                "process_id": proc,
                "request": request,
                "occurrence": occurrence,
                "state": entry.get("state"),
            })
        self.spine = spine
        self.observations = observations

    @staticmethod
    def _spine_transfer_ids(spine_row, l1_rows, occurrence=None):
        """The shared transfer identity ids the spine's own records carry
        for one request occurrence: its scheduler handoff rows'
        `handoff_ref` (exact recorded ids), split by the request's own
        bind rows the way the summary splits occurrences."""
        capture = l1_rows.get(spine_row["source"].get("process_id"))
        if not capture:
            return set()
        by_request = capture.get("_transfer_ids")
        if by_request is None:
            # every request's ids in one pass over the capture, kept with it
            by_request = capture["_transfer_ids"] = {}
            ordered = sorted(capture["events"], key=lambda e: e["sequence"])
            bind_counts = {}  # resolved request id -> binds seen (occurrence+1)
            names = {}

            def name(ref):
                if ref not in names:
                    names[ref] = capture["decoder"].resolve(ref)
                return names[ref]

            for event in ordered:
                if SUMMARY._is_member(event):
                    continue
                resolved = _identity_key(name(event.get("request_ref") or 0))
                if event.get("kind") == "request_bind":
                    bind_counts[resolved] = bind_counts.get(resolved, 0) + 1
                    continue
                if event.get("kind") != "handoff":
                    continue
                shared = name(event.get("handoff_ref") or 0)
                if isinstance(shared, str):
                    # the handoff belongs to the occurrence its request's
                    # bind opened: the n-th bind (1-based) is occurrence n-1
                    handoff_occurrence = bind_counts.get(resolved, 1) - 1
                    by_request.setdefault(resolved, {}).setdefault(
                        handoff_occurrence, set()
                    ).add(shared)
        ids = by_request.get(
            _identity_key(spine_row["spine"].get("request")), {}
        )
        if occurrence is None:
            return set().union(*ids.values()) if ids else set()
        return ids.get(occurrence, set())

    def _attach_mooncake_batch(self, transport, by_request):
        """One Mooncake write batch, resolved once per recorded member.

        Each member row carries (member request id, shared handoff id); a
        spine candidate is the request's occurrence whose own recorded
        handoff rows contain that shared id and whose incoming handoff came
        from this batch's producer engine. Ownership resolves per member:
        exactly one candidate occurrence takes the share (confirmed only
        when the batch's write completed); several candidates are ambiguous
        and that member stays unassigned while independently matched
        members keep their shares.
        """
        member_pairs = transport.get("member_pairs") or []
        engines = set()
        unassigned = []
        for member, shared in member_pairs:
            candidates = []
            for tag, row in by_request.get(_identity_key(member), ()):
                occurrence = row["spine"].get("request_occurrence") or 0
                ids = self._spine_transfer_ids(
                    row, self.l1_rows, occurrence
                )
                if shared not in ids:
                    continue
                # the summary pairs both fields on each incoming row: the
                # producer engine AND the transfer id must sit on the SAME
                # incoming handoff row (a (P, X) row never matches a member
                # that names (P, A), and a genuine (P, A) survives a second
                # (P, X) row beside it). Duplicate identical rows dedupe.
                # A Mooncake consumer's handoff names the shared transfer id
                # (``transfer_id``), never the producer's request.
                incoming = {
                    (h.get("producer_engine"), h.get("transfer_id"))
                    for h in row["spine"].get("handoffs", [])
                    if h.get("direction") == "incoming"
                    and self._engine_matches(
                        transport.get("producer"),
                        h.get("producer_engine"),
                    )
                }
                matching = [
                    pair for pair in incoming
                    if pair[1] == shared
                ]
                if len(matching) != 1:
                    continue
                candidates.append((tag, row))
            if len(candidates) == 1:
                tag, row = candidates[0]
                row["transports"].append(transport)
                row["transport_keys"].add(transport["key"])
                engines.add(row["source"].get("engine_id"))
            else:
                unassigned.append({
                    "member": member,
                    "reason": (
                        f"{len(candidates)} occurrences record the shared "
                        "handoff identity; ambiguous"
                        if candidates else
                        "no occurrence records the shared handoff identity"
                    ),
                })
        if unassigned:
            self._problem("transport_unassigned", {
                "key": transport["key"],
                "reason": unassigned,
            })
        else:
            engines.add(transport.get("consumer") or "")
        engines.discard("")
        if len(engines) == 1:
            consumer = next(iter(engines))
            transport["consumer"] = consumer
            transport["pair"] = f"{transport['producer']}→{consumer}"

    def _attach_transports(self, spine, _spine_ids):
        """Exact recorded identities only; ambiguous transfers (several
        spine rows match, or a Mooncake member whose shared handoff
        identity no unique incoming producer handoff records) stay
        unassigned — visible on the lanes, attributed to no request."""
        named, by_request = {}, {}
        for tag, row in spine.items():
            named.setdefault(
                (_identity_key(row["spine"].get("request")),
                 row["spine"].get("request_occurrence") or 0), []
            ).append(row)
            by_request.setdefault(
                _identity_key(row["spine"].get("request")), []
            ).append((tag, row))
        for transport in self.transports:
            if transport["mooncake"]:
                self._attach_mooncake_batch(transport, by_request)
                continue
            request = transport.get("request")
            if not request:
                continue
            occurrence = transport.get("request_occurrence") or 0
            engine = self._engine_of_transport(transport)
            matches = [
                row
                for row in named.get((_identity_key(request), occurrence), ())
                if self._engine_matches(engine,
                                        row["source"].get("engine_id"))
            ]
            if not matches:
                continue
            if len(matches) > 1:
                self._problem("transport_unassigned", {
                    "key": transport["key"],
                    "reason": f"{len(matches)} scheduler generations "
                    "record the same request and occurrence",
                })
                continue
            matches[0]["transports"].append(transport)
            matches[0]["transport_keys"].add(transport["key"])
            transport["attached"] = True

    def _engine_of_transport(self, transport):
        source = self._source_of(transport.get("source_index"))
        return source.get("engine_id")

    @staticmethod
    def _source_engine(source):
        return source.get("engine_id")

    def _engine_matches(self, producer_engine, engine_id):
        if not producer_engine or not engine_id:
            return False
        if producer_engine == engine_id:
            return True
        entry = self.registry.get(producer_engine) or {}
        return engine_id in (entry.get("process_ids") or [])


    # ---------------------------------------------------------------- lanes
    def _build_lanes(self):
        placed = [
            t for t in self.transports
            if t["t0"] is not None and t["t1"] is not None
        ]
        times = [t["t0"] for t in placed] + [t["t1"] for t in placed]
        # every request's own records widen the window too: a frontend bind
        # or a producer handoff legitimately precedes the transport's post
        for entry in self.summary.get("requests", []):
            source = self._source_of(entry.get("source"))
            clock = source.get("clock_id")
            values = [v for k, v in entry.items()
                      if k.endswith("_time_ns") and isinstance(v, int)]
            for handoff in entry.get("handoffs", []):
                if isinstance(handoff.get("time_ns"), int):
                    values.append(handoff["time_ns"])
            for value in values:
                projected = self.project(clock, value)[0]
                if projected is not None:
                    times.append(projected)
        # frontend arrival binds are not summary entry times: scan the
        # frontend captures' own request_bind rows
        for capture in self.captures:
            if capture.layer != "l1" or capture.context.get("role") != (
                "frontend"
            ):
                continue
            data = self.l1_rows.get(capture.process_id)
            if not data:
                continue
            for event in data["events"]:
                if event.get("kind") != "request_bind" \
                        or SUMMARY._is_member(event):
                    continue
                projected = self.project(capture.meta.get("clock_id"),
                                         event.get("time_ns"))[0]
                if projected is not None:
                    times.append(projected)
        for records in self.rows["l3"]:
            for _, row in records.rows:
                begin = row.get("sample_begin_ns")
                end = row.get("sample_end_ns") or row.get("time_ns")
                if begin is None or end is None:
                    continue
                one = self.project(records.meta.get("clock_id"), begin)[0]
                two = self.project(records.meta.get("clock_id"), end)[0]
                if one is not None and two is not None:
                    times += [one, two]
        self.window = [min(times), max(times)] if times else [0, 0]
        self._build_endpoints()
        self._lane_concurrency()
        self._lane_threads()
        self._lane_netdev()
        self._lane_rtt()
        self._lane_interrupts()
        self._lane_ebpf()
        self._lane_collector()

    @staticmethod
    def _sweep(intervals):
        """Peak simultaneously open intervals; events swept in order."""
        events = []
        for begin, end in intervals:
            events.append((begin, 1))
            events.append((end, -1))
        peak = current = 0
        for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
            current += delta
            peak = max(peak, current)
        return peak

    def _peak_at(self, intervals, begin, end):
        count = 0
        for one, two in intervals:
            if one < end and two > begin:
                count += 1
        return count

    def _lane_concurrency(self):
        by_pair = {}
        for transport in self.transports:
            if transport["t0"] is None or transport["t1"] is None:
                continue
            by_pair.setdefault(transport["pair"] or "?", []).append(
                (transport["t0"], transport["t1"], transport["bytes"])
            )
        inflight = {}
        gbs = {}
        peaks = {}
        for pair, items in sorted(by_pair.items(), key=lambda kv: kv[0] or ""):
            intervals = [(a, b) for a, b, _ in items]
            peaks[pair] = self._sweep(intervals)
            # in-flight lane: the maximum number of intervals simultaneously
            # open anywhere inside each bin — swept within the bin, so two
            # sequential transfers in one bin never read two
            span = self.window
            nbins = int((span[1] - span[0]) / (BIN_MS * 1_000_000)) + 1
            lane = [0] * nbins
            # the intervals that can touch each bin (a bin of slack on both
            # sides; the exact test stays below), in their order
            width = BIN_MS * 1_000_000
            near = [[] for _ in range(nbins)]
            for interval in intervals:
                first = max(0, int((interval[0] - span[0]) // width) - 1)
                last = min(nbins - 1, int((interval[1] - span[0]) // width) + 1)
                for b in range(first, last + 1):
                    near[b].append(interval)
            for b in range(nbins):
                lo = span[0] + b * BIN_MS * 1_000_000
                hi = lo + BIN_MS * 1_000_000
                events = []
                for begin, end in near[b]:
                    clipped_begin = max(begin, lo)
                    clipped_end = min(end, hi)
                    if clipped_begin >= clipped_end:
                        # overlapping the bin's edges still counts: an
                        # interval open across the whole bin is open
                        # somewhere inside it
                        if begin < hi and end > lo:
                            events.append((max(begin, lo), 1))
                            events.append((min(end, hi), -1))
                        continue
                    events.append((clipped_begin, 1))
                    events.append((clipped_end, -1))
                events.sort(key=lambda item: (item[0], item[1]))
                current = max_open = 0
                for _, delta in events:
                    current += delta
                    max_open = max(max_open, current)
                lane[b] = max_open
            inflight[pair] = lane
            # goodput: completed payload bytes spread uniformly over the
            # measured span (an estimate; stated as such in the payload)
            series = [0.0] * nbins
            width_s = BIN_MS / 1000.0
            for begin, end, value in items:
                if value is None:
                    continue
                total = end - begin
                if total <= 0:
                    continue
                b0 = max(0, int((begin - span[0]) / (BIN_MS * 1_000_000)))
                b1 = min(nbins - 1, int((end - span[0]) / (BIN_MS * 1_000_000)))
                for b in range(b0, b1 + 1):
                    lo = max(begin, span[0] + b * BIN_MS * 1_000_000)
                    hi = min(end, span[0] + (b + 1) * BIN_MS * 1_000_000)
                    if hi <= lo:
                        continue
                    series[b] += value * (hi - lo) / total
            gbs[pair] = [
                [span[0] + b * BIN_MS * 1_000_000, round(v / width_s / 1e9, 4)]
                if v else [span[0] + b * BIN_MS * 1_000_000, None]
                for b, v in enumerate(series)
            ]
        self.lane_inflight = inflight
        self.lane_gbs = gbs
        self.lane_peaks = peaks

    def _build_endpoints(self):
        """The run's endpoints: one per network namespace of a boot (a pod, a
        container, a host). An endpoint's engines are those its recorders
        name; its name and role are its observer's, when it has one."""
        found = {}
        for capture in self.captures:
            key = (capture.meta.get("boot_id"),
                   capture.meta.get("net_namespace"))
            if None in key:
                continue
            entry = found.setdefault(
                key, {"engines": [], "name": None, "role": None,
                      "observed": False})
            context = capture.context
            engine = context.get("engine_id")
            if capture.layer == "l1" and engine:
                if engine not in entry["engines"]:
                    entry["engines"].append(engine)
            elif context.get("role") == "endpoint_observer":
                entry["name"] = context.get("endpoint")
                entry["role"] = context.get("endpoint_role")
                entry["observed"] = True
        order = {"kv_producer": 0, "kv_both": 1, "kv_consumer": 2}
        entries = []
        for key, entry in found.items():
            entry["engines"].sort()
            labels = [_label_of(engine, self.registry)
                      for engine in entry["engines"]]
            entry["label"] = (" + ".join(sorted(labels)) or entry["name"]
                              or entry["role"] or "endpoint")
            rank = min((order.get(self.registry[e].get("kv_role"), 3)
                        for e in entry["engines"] if e in self.registry),
                       default=3)
            entries.append((rank, entry["label"], str(key), key, entry))
        self.endpoints = []
        self._endpoint_ids = {}
        for index, (_rank, _label, _text, key, entry) in enumerate(
            sorted(entries, key=lambda item: item[:3])
        ):
            self._endpoint_ids[key] = index
            self.endpoints.append({
                "id": index, "boot_id": key[0], "net_namespace": key[1],
                **entry,
            })

    def _endpoint_of(self, meta):
        """The endpoint a capture belongs to (its index), or None."""
        return self._endpoint_ids.get(
            (meta.get("boot_id"), meta.get("net_namespace")))

    def _lane_netdev(self):
        """Each observed interface's rates: the delta of its cumulative
        counters between two consecutive readings over the time between them.
        A reading the observer marked as a reset or an identity change, and a
        counter that fell, start again without a rate."""
        lanes = []
        for capture in self.rows["l3"]:
            readings = {}
            for _line_no, row in capture.rows:
                if (row.get("kind") != "endpoint_metrics"
                        or row.get("scope") != "netdev"):
                    continue
                readings.setdefault(row.get("entity"), []).append(row)
            clock = capture.meta.get("clock_id")
            for interface, rows in sorted(readings.items(), key=str):
                rows.sort(key=lambda row: row.get("sample_end_ns") or 0)
                points = []
                prior = None
                for row in rows:
                    observation = row.get("observation") or {}
                    values = {
                        name: field.get("value")
                        for name, field in (
                            observation.get("fields") or {}).items()
                        if isinstance(field, dict)
                        and isinstance(field.get("value"), (int, float))
                    }
                    end = row.get("sample_end_ns") or row.get("time_ns")
                    restart = bool(observation.get(
                        "counter_reset_or_identity_change"))
                    if prior is not None and not restart and end and (
                        end > prior[1]
                    ):
                        seconds = (end - prior[1]) / 1e9
                        deltas = {
                            name: value - prior[0][name]
                            for name, value in values.items()
                            if name in prior[0]
                        }
                        if deltas and min(deltas.values()) >= 0:
                            point = {
                                "t0": self.project(clock, prior[1])[0],
                                "t1": self.project(clock, end)[0],
                            }
                            for name in ("rx_bytes", "tx_bytes",
                                         "rx_packets", "tx_packets"):
                                if name in deltas:
                                    point[name + "_per_s"] = round(
                                        deltas[name] / seconds, 1)
                            for name in ("errors", "dropped"):
                                parts = [deltas[side + name]
                                         for side in ("rx_", "tx_")
                                         if side + name in deltas]
                                if parts:
                                    point[name] = sum(parts)
                            if None not in (point["t0"], point["t1"]):
                                points.append(point)
                    prior = (values, end)
                lanes.append({
                    "endpoint": self._endpoint_of(capture.meta),
                    "interface": interface,
                    "points": points,
                })
        # an endpoint's interface is one series whatever number of captures
        # its observer wrote (a rotation, a restart): no rate spans two
        self.netdev_series = self._one_series(
            lanes, lambda lane: (lane["endpoint"], lane["interface"]))

    @staticmethod
    def _one_series(series, identity):
        """The series that share an identity as one, their points in time
        order; each keeps what its first capture said of it."""
        merged = {}
        for entry in series:
            kept = merged.setdefault(identity(entry), entry)
            if kept is not entry:
                kept["points"] = sorted(
                    kept["points"] + entry["points"],
                    key=lambda point: point["t0"] or 0)
                for name in ("busy_s",):
                    if name in entry:
                        kept[name] = round(kept[name] + entry[name], 6)
                if "start_ticks_unverified" in entry:
                    kept["start_ticks_unverified"] = (
                        kept["start_ticks_unverified"]
                        or entry["start_ticks_unverified"])
        return list(merged.values())

    def _lane_threads(self):
        """Per-thread CPU over each sample's measured interval; identity join.

        A series maps to an L1 process only with matching boot id, network
        and PID namespaces, pid (and the recorder's start ticks when the
        observation carries them); rates divide the delta between
        consecutive readings by the end-to-end elapsed time between them.
        """
        strips = []
        l1_by_identity = {}
        for capture in self.captures:
            if capture.layer != "l1":
                continue
            meta = capture.meta
            l1_by_identity[(meta.get("boot_id"), meta.get("net_namespace"),
                            meta.get("pid_namespace"), meta.get("pid"))] = meta
        sampled = {}
        roles = {}
        for capture in self.rows["l3"]:
            series = {}
            leaders = {}
            endpoint = self._endpoint_of(capture.meta)
            for _line_no, row in capture.rows:
                if (row.get("kind") != "endpoint_metrics"
                        or row.get("scope") != "threads"):
                    continue
                observation = row.get("observation") or {}
                boot = capture.meta.get("boot_id")
                pkey = (boot, capture.meta.get("net_namespace"),
                        capture.meta.get("pid_namespace"),
                        observation.get("pid"))
                # the join requires the process generation: same pid with a
                # different (or unrecorded) start ticks is a different or
                # unverifiable process and never attributes. A process
                # started when its leader thread (tid == pid) did; a reading
                # split over several rows lists the leader in one of them.
                for thread in observation.get("threads", []):
                    if (thread.get("tid") == observation.get("pid")
                            and thread.get("start_ticks") is not None):
                        leaders[pkey] = thread["start_ticks"]
                observed_start = leaders.get(pkey)
                joined = (
                    pkey in l1_by_identity
                    and observed_start is not None
                    and l1_by_identity[pkey].get("start_ticks")
                    == observed_start
                )
                start_ok = joined
                hz = observation.get("clock_ticks_per_s")
                threads = observation.get("threads", [])
                if threads:
                    sampled[pkey] = max(sampled.get(pkey, 0), len(threads))
                    roles[pkey] = observation.get("role")
                for thread in threads:
                    key = (pkey, thread.get("tid"),
                           thread.get("start_ticks"))
                    series.setdefault(key, []).append(
                        (thread, row.get("sample_begin_ns"),
                         row.get("sample_end_ns"), joined, start_ok, hz)
                    )
            for key, samples in sorted(
                series.items(), key=lambda kv: str(kv[0])
            ):
                samples.sort(key=lambda item: item[2] or 0)
                points = []
                pending = []
                busy = 0.0
                prior = None
                for sample in samples:
                    thread, begin, end, joined, start_ok, hz = sample
                    if prior is None:
                        prior = sample
                        continue
                    ticks = (thread["utime_ticks"] + thread["stime_ticks"]) \
                        - (prior[0]["utime_ticks"] + prior[0]["stime_ticks"])
                    # the sampling interval: start-of-reading to
                    # start-of-reading when both are recorded (never the
                    # time spent reading procfs); end-to-end otherwise
                    begin_delta = (
                        (begin or 0) - (prior[1] or 0)
                        if begin is not None and prior[1] else None
                    )
                    elapsed_ns = (
                        begin_delta if begin_delta and begin_delta > 0
                        else (end or 0) - (prior[2] or 0)
                    )
                    hz_value = hz or prior[5] or 100
                    cpu = (
                        ticks / hz_value / (elapsed_ns / 1e9)
                        if elapsed_ns > 0 and ticks >= 0 else None
                    )
                    run_ns = thread.get("run_ns")
                    wait_ns = thread.get("wait_ns")
                    prior_run = prior[0].get("run_ns")
                    run_share = (
                        (run_ns - prior_run) / elapsed_ns
                        if run_ns is not None and prior_run is not None
                        and elapsed_ns > 0 else None
                    )
                    wait_share = (
                        (wait_ns - prior[0].get("wait_ns")) / elapsed_ns
                        if wait_ns is not None
                        and prior[0].get("wait_ns") is not None
                        and elapsed_ns > 0 else None
                    )
                    if cpu is not None:
                        busy += max(0.0, cpu) * elapsed_ns / 1e9
                    # the strip draws over the interval the rate covers:
                    # from the previous reading's projected end to this
                    # reading's projected end
                    begin_projected = self.project(
                        capture.meta.get("clock_id"), begin or 0
                    )[0]
                    end_projected = self.project(
                        capture.meta.get("clock_id"), end or 0
                    )[0]
                    prior_end_projected = self.project(
                        capture.meta.get("clock_id"), prior[2] or 0
                    )[0]
                    pending.append((
                        prior_end_projected
                        if prior_end_projected is not None
                        else begin_projected,
                        end_projected, thread.get("tid"),
                        cpu, run_share, wait_share, joined, start_ok,
                    ))
                    prior = sample
                for _index, (t0, e0, _tid, cpu, run_share, wait_share,
                             joined, start_ok) in enumerate(pending):
                    points.append({
                        "t": e0, "t0": t0, "t1": e0,
                        "cpu": None if cpu is None else round(cpu, 4),
                        "run_share": None if run_share is None
                        else round(run_share, 4),
                        "wait_share": None if wait_share is None
                        else round(wait_share, 4),
                        "joined_process": joined, "start_ticks_unverified":
                        not start_ok,
                    })
                if not points:
                    continue
                tid = key[1]
                # the recorder's name of its own thread, else the kernel's
                # name of it as the observer read it
                name = self._thread_name(key[0], tid) or next(
                    (sample[0].get("comm") for sample in reversed(samples)
                     if sample[0].get("comm")), None)
                strips.append({
                    "key": "|".join(str(part) for part in (*key[0], tid, key[2])),
                    "identity": {
                        "boot_id": key[0][0], "net_namespace": key[0][1],
                        "pid_namespace": key[0][2], "pid": key[0][3],
                        "tid": tid, "thread_start_ticks": key[2],
                    },
                    "endpoint": endpoint,
                    "process_role": roles.get(key[0]),
                    "label": f"{name or '?'} ({tid})",
                    "name": name,
                    "joined_process": points[0]["joined_process"],
                    "start_ticks_unverified": any(
                        p["start_ticks_unverified"] for p in points
                    ),
                    "points": points,
                    "busy_s": round(busy, 6),
                })
        # a thread is one strip whatever number of captures its endpoint's
        # observer wrote: its key is the thread's own identity
        strips = self._one_series(strips, lambda strip: strip["key"])
        strips.sort(key=lambda s: -s["busy_s"])
        # all of them answer "which thread posted this transfer"; the page
        # gets each process's busiest and the posting ones
        self.all_thread_strips = strips
        self.threads_sampled = sampled
        self.posting_strip_keys = set()
        self._serve_strips()

    @staticmethod
    def _strip_process(strip):
        identity = strip["identity"]
        return (identity["boot_id"], identity["net_namespace"],
                identity["pid_namespace"], identity["pid"])

    def _serve_strips(self):
        served = []
        count = {}
        for strip in self.all_thread_strips:
            process = self._strip_process(strip)
            if (strip.get("key") in self.posting_strip_keys
                    or count.get(process, 0) < MAX_THREAD_STRIPS):
                count[process] = count.get(process, 0) + 1
                served.append(strip)
        self.thread_strips = served
        self.thread_strips_truncated = len(served) < len(
            self.all_thread_strips)

    def _thread_name(self, process_key, tid):
        for capture in self.captures:
            if capture.layer != "l1":
                continue
            meta = capture.meta
            if (meta.get("boot_id"), meta.get("net_namespace"),
                    meta.get("pid_namespace"), meta.get("pid")) != process_key:
                continue
            for row in self.l1_rows.get(capture.process_id, {}).get(
                "rows", []
            ):
                if row.get("type") == "threads":
                    return row.get("threads", {}).get(str(tid))
        return None


    @staticmethod
    def _socket_entity(entity):
        try:
            value = json.loads(entity) if isinstance(entity, str) else entity
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    def _lane_rtt(self):
        """One series per five-tuple and socket incarnation, from the writer's
        own ``transport.tcp`` observation; never a pair."""
        series = {}
        by_entity = {}
        counter = {}
        taken = {}
        owners = {}
        for capture in self.rows["l3"]:
            for _line_no, row in capture.rows:
                if (row.get("kind") != "endpoint_metrics"
                        or row.get("scope") != "socket"):
                    continue
                entity = row.get("entity")
                flow = (row.get("transport") or {}).get("tcp") or {}
                info = (row.get("observation") or {}) .get("tcp") or flow
                fields = (flow.get("fields")
                          or (row.get("observation") or {}).get("fields")
                          or {})
                rtt = fields.get("rtt_us") or {}
                value = rtt.get("value") if rtt.get(
                    "available", True
                ) else None
                cookie = tuple(flow.get("cookie")
                               or info.get("cookie") or ())
                identity = (
                    capture.meta.get("net_namespace"),
                    flow.get("local_ip") or info.get("local_ip"),
                    flow.get("local_port") or info.get("local_port"),
                    flow.get("peer_ip") or info.get("peer_ip"),
                    flow.get("peer_port") or info.get("peer_port"),
                )
                # one number per socket of the five-tuple (its cookie), and a
                # new one after a counter reset: each taken from the tuple's
                # own count, so a reset never lands on another socket's
                incarnation = counter.setdefault(identity, {})
                issued = taken.setdefault(identity, [0])
                reset = (row.get("observation") or {}).get("continuity") == \
                    "counter_reset"
                if cookie not in incarnation or reset:
                    incarnation[cookie] = issued[0]
                    issued[0] += 1
                number = incarnation[cookie]
                key = identity + (number,)
                owners[key] = self._endpoint_of(capture.meta)
                end = row.get("sample_end_ns") or row.get("time_ns")
                begin = row.get("sample_begin_ns")
                projected = self.project(capture.meta.get("clock_id"), end)[0]
                projected_begin = self.project(
                    capture.meta.get("clock_id"), begin or 0
                )[0]
                def reading(name, fields=fields):
                    field = fields.get(name) or {}
                    return (field.get("value")
                            if field.get("available", True) else None)

                series.setdefault(key, []).append({
                    "t": projected, "t0": projected_begin, "t1": projected,
                    "rtt_us": value, "incarnation": number,
                    "cwnd_segments": reading("cwnd_segments"),
                    "unacked_segments": reading("unacked_segments"),
                    "lost_segments": reading("lost_segments"),
                    "notsent_bytes": reading("notsent_bytes"),
                    "retrans_total": reading("total_retrans_segments"),
                    "sent_total": reading("bytes_sent"),
                    "received_total": reading("bytes_received"),
                })
                by_entity.setdefault(entity, []).append(key)
        self.rtt_by_entity = by_entity
        # what each socket did between two of its samples, and the endpoint
        # at its other end (the one that sampled the mirrored five-tuple)
        ends = {(k[1], k[2], k[3], k[4]): owners.get(k) for k in series}
        for points in series.values():
            points.sort(key=lambda p: p["t"] or 0)
            prior = None
            for point in points:
                totals = {name: point.pop(name) for name in (
                    "retrans_total", "sent_total", "received_total")}
                seconds = ((point["t"] - prior[0]) / 1e9
                           if prior and point["t"] and prior[0] else 0)
                for name, out, rate in (
                    ("retrans_total", "retransmits", False),
                    ("sent_total", "sent_bytes_per_s", True),
                    ("received_total", "received_bytes_per_s", True),
                ):
                    before = prior[1][name] if prior else None
                    if (seconds > 0 and totals[name] is not None
                            and before is not None
                            and totals[name] >= before):
                        delta = totals[name] - before
                        point[out] = (round(delta / seconds, 1) if rate
                                      else delta)
                    else:
                        point[out] = None
                point["since"] = prior[0] if prior else None
                prior = (point["t"], totals)
        self._pair_tcp_series = {}
        self.rtt_series = [
            {
                "identity": {
                    "net_namespace": k[0], "local_ip": k[1],
                    "local_port": k[2], "peer_ip": k[3], "peer_port": k[4],
                    "incarnation": k[5],
                },
                "label": (
                    f"{k[1]}:{k[2]} <-> {k[3]}:{k[4]} · incarnation {k[5]}"
                ),
                "endpoint": owners.get(k),
                "peer_endpoint": ends.get((k[3], k[4], k[1], k[2])),
                "listening": not k[4],
                "points": points,
            }
            for k, points in sorted(series.items(), key=lambda kv: str(kv[0]))
        ]

    def _pair_tcp(self, pair, transports):
        """What the sampled TCP connections between a pair's two endpoints
        showed while these transfers ran: the largest RTT and the segments
        retransmitted, over the samples whose interval since the previous
        sample of the same socket overlaps a transfer. The connections carry
        every concurrent request of the pair, so neither is one request's."""
        engines = set(pair.split("→", 1)) if pair and "→" in pair else set()
        ends = frozenset(
            entry["id"] for entry in self.endpoints
            if engines & set(entry["engines"]))
        windows = [(t["t0"], t["t1"]) for t in transports
                   if t.get("t0") is not None and t.get("t1") is not None]
        if not ends or not windows:
            return None, None
        if ends not in self._pair_tcp_series:
            self._pair_tcp_series[ends] = [
                series for series in self.rtt_series
                if frozenset((series["endpoint"],
                              series["peer_endpoint"])) == ends
            ]
        rtt = retransmits = None
        for series in self._pair_tcp_series[ends]:
            for point in series["points"]:
                if point["since"] is None or point["t"] is None or not any(
                    point["since"] < end and point["t"] > begin
                    for begin, end in windows
                ):
                    continue
                if point["rtt_us"] is not None:
                    rtt = max(rtt or 0, point["rtt_us"])
                if point["retransmits"] is not None:
                    retransmits = (retransmits or 0) + point["retransmits"]
        return rtt, retransmits

    def _lane_interrupts(self):
        """NIC IRQ and softirq rates.

        Two shapes, two rules:
        - NIC IRQ polls may be split across fragment rows; the observer
          records the split ranges per list at `observation.slices.irqs`
          (one flat `[first, end, total]` triple per fragment row). Rows
          are grouped by capture, entity and `sample_begin_ns`. A poll is
          complete only when its ranges form a disjoint exact cover of the
          recorded list (no gaps, no overlaps); a fragment reporting
          `irqs_truncated` (the source's own cap) or a NIC
          `coverage_problem` (a listed vector missing from the reading)
          makes the poll incomplete as well. Totals, reset flags and
          slices are read from the same data block as the IRQ list (the
          untyped `observation` form, or the typed `transport.tcp` form
          for schema-valid tcp-typed rows). Rates publish only against a
          common complete baseline: every IRQ of the poll carries the
          baseline of one previous complete poll, and the IRQ sets match.
          An incomplete poll clears the baseline entirely (its
          readings are never a baseline — even when it also carries a
          reset or identity-change flag), leaving a gap until the next
          complete poll establishes a new one — the transition interval
          stays unavailable rather than showing a partial or averaged
          whole-NIC rate. A zero-interval poll (two readings with the same
          end) re-baselines to the later reading without publishing.
          A complete poll marked with a reset or identity change establishes
          the baseline for the following interval.
        - Softirq readings are per (entity, CPU) counters: each keeps its
          own previous reading and its own timestamp, so an intervening
          reading of another CPU (or of NET_TX) never becomes CPU 0's
          denominator, and a counter that decreases is rebaselined: the
          reset interval stays unavailable, the decreased value is the
          baseline for the next reading, and measured zeros are kept.
        """
        lane = []
        for capture in self.rows["l3"]:
            # ---- NIC polls: group fragment rows per poll ----------------
            polls = {}  # (begin_ns) -> poll accumulator
            for _line_no, row in capture.rows:
                if (row.get("kind") != "endpoint_metrics"
                        or row.get("scope") != "interrupts"
                        or row.get("entity") != "nic"):
                    continue
                data = row.get("observation") or {}
                if not isinstance(data.get("irqs"), list):
                    data = (row.get("transport") or {}).get("tcp") or {}
                irqs_list = data.get("irqs")
                if not isinstance(irqs_list, list):
                    continue
                begin = row.get("sample_begin_ns")
                end = row.get("sample_end_ns") or row.get("time_ns")
                if begin not in polls:
                    polls[begin] = {
                        "end": end, "totals": {}, "ranges": [],
                        "rebaseline": False, "list_total": None,
                        "complete": True,
                    }
                poll = polls[begin]
                poll["end"] = max(poll["end"] or 0, end or 0)
                # the source's own cap omits whole IRQ vectors (the
                # recorded `slices` list shrinks to the slots that were
                # read): the recorded per-IRQ totals no longer cover every
                # listed vector — the whole-NIC total must be withheld, as
                # when a listed vector is missing or unreadable (a NIC
                # `coverage_problem`). The per-IRQ `per_cpu_truncated`
                # flag (a top-32 map) does NOT invalidate the poll: the
                # recorded `total` remains authoritative.
                if data.get("irqs_truncated") is True \
                        or data.get("coverage_problem"):
                    poll["complete"] = False
                if data.get("counter_reset_or_identity_change") or any(
                    item.get("counter_reset_or_identity_change")
                    for item in irqs_list
                ):
                    poll["rebaseline"] = True
                # the poll fragment ranges: the observer records
                # `slices.irqs` = [first, end, total] (a flat triple per
                # fragment row)
                group_slices = data.get("slices", {}).get("irqs") \
                    if isinstance(data.get("slices"), dict) else None
                if isinstance(group_slices, list):
                    pieces = group_slices
                    if (len(pieces) == 3 and all(
                        isinstance(v, (int, float)) for v in pieces
                    )):
                        pieces = [list(pieces)]
                    for piece in pieces:
                        if isinstance(piece, dict):
                            rng = (int(piece.get("first") or 0),
                                   int(piece.get("end") or 0),
                                   int(piece.get("total") or 0))
                        elif isinstance(piece, (list, tuple)):
                            values = list(piece) + [0, 0, 0]
                            rng = (int(values[0] or 0),
                                   int(values[1] or 0),
                                   int(values[2] or 0))
                        else:
                            rng = (int(piece), int(piece), int(piece))
                        if rng not in poll["ranges"]:
                            poll["ranges"].append(rng)
                for item in irqs_list:
                    total = item.get("total")
                    if isinstance(total, (int, float)):
                        poll["totals"][str(item.get("irq"))] = int(total)
                for piece in poll["ranges"]:
                    if piece[2]:
                        poll["list_total"] = piece[2]
                        break
            # ---- publish one rate per usable complete poll --------------
            def _rng(piece):
                if isinstance(piece, dict):
                    return (piece.get("first", 0), piece.get("end", 0),
                            piece.get("total", 0))
                values = list(piece) if isinstance(
                    piece, (list, tuple)
                ) else [piece]
                first = values[0] if values else 0
                last = values[1] if len(values) > 1 else first
                whole = values[2] if len(values) > 2 else last
                return (int(first or 0), int(last or 0), int(whole or 0))
            baseline = None  # (per-IRQ values, poll end) or None
            for poll_begin in sorted(polls, key=lambda k: (
                polls[k]["end"] or 0, k,
            )):
                poll = polls[poll_begin]
                ranges = sorted(poll["ranges"])
                # complete: an unsplit poll is complete by definition; a
                # split one must disjointly cover the recorded list
                if ranges and poll["list_total"] is not None:
                    covered = 0
                    expected_end = 0
                    ok = True
                    for beg, last, _whole in ranges:
                        if beg != expected_end:
                            ok = False
                            break
                        covered += last - beg
                        expected_end = last
                    if covered != poll["list_total"]:
                        ok = False
                    if not ok:
                        # incomplete poll: never a baseline; the gap stays
                        # until the next complete poll
                        baseline = None
                        continue
                if not poll.get("complete", True):
                    # the collector omitted IRQ vectors (irqs_truncated) or
                    # a listed vector was missing/unreadable
                    # (coverage_problem): the fragment readings cannot
                    # cover the whole list — the whole-NIC baseline clears
                    # entirely and the interval stays absent (never a
                    # partial or zero whole-NIC rate). This gate wins over
                    # a reset flag on the same poll: partial counters must
                    # never become the baseline.
                    baseline = None
                    continue
                flagged = poll.get("rebaseline", False)
                if flagged:
                    # a complete flagged poll (explicit reset or identity
                    # change) is the new baseline: its own interval is
                    # unavailable (nothing publishes for it) and the next
                    # usable interval measures against the flagged reading
                    # — patch #26 preserved that 5/s interval
                    baseline = (dict(poll["totals"]), poll["end"])
                    continue
                if baseline is None:
                    # a first poll establishes the baseline without a rate
                    baseline = (dict(poll["totals"]), poll["end"])
                    continue
                # common baseline: the IRQ sets must match — a changed set
                # re-baselines without publishing
                if set(poll["totals"]) != set(baseline[0]):
                    baseline = (dict(poll["totals"]), poll["end"])
                    continue
                rates = {}
                if poll["end"] > baseline[1]:
                    # a zero interval (two readings with the same end) can
                    # never publish; the later reading just re-baselines
                    for irq, value in sorted(poll["totals"].items()):
                        before = baseline[0][irq]
                        delta = value - before
                        if delta < 0:
                            # a decrease without a flag: no rate; the new
                            # value is the baseline for the next reading
                            rates = {}
                            break
                        rates[irq] = delta / (
                            (poll["end"] - baseline[1]) / 1e9
                        )
                if rates and poll["end"] > baseline[1]:
                    projected = self.project(
                        capture.meta.get("clock_id"), poll["end"]
                    )[0]
                    lane.append({
                        "t": projected,
                        "endpoint": capture.context.get("endpoint"),
                        "endpoint_id": self._endpoint_of(capture.meta),
                        "irq_total_per_s": round(sum(rates.values()), 1),
                        "entities": {
                            k: round(v, 1) for k, v in sorted(rates.items())
                        },
                    })
                baseline = (dict(poll["totals"]), poll["end"])
            # ---- softirqs: per (entity, CPU) counters -------------------
            soft = {}  # (name, cpu) -> (value, stamp)
            for _line_no, row in capture.rows:
                if (row.get("kind") != "endpoint_metrics"
                        or row.get("scope") != "interrupts"
                        or row.get("entity") != "softirqs"):
                    continue
                data = row.get("observation") or {}
                if not isinstance(data.get("softirqs"), list):
                    data = (row.get("transport") or {}).get("tcp") or {}
                items = data.get("softirqs")
                if not isinstance(items, list):
                    continue
                end = row.get("sample_end_ns") or row.get("time_ns")
                entry = None
                if data.get("counter_reset_or_identity_change"):
                    soft.clear()
                for item in items:
                    name = item.get("name")
                    rates = {}
                    # the softirq's rate is the sum over its CPUs: published
                    # only when every one of them has a rate (a CPU without
                    # a baseline, or whose counter fell, leaves it out)
                    whole = True
                    for cpu, count in self._irq_cpus("softirqs", item):
                        key = (name, cpu)
                        before, stamp = soft.get(key, (None, None))
                        soft[key] = (count, end)
                        if (stamp is None or before is None or not end
                                or end <= stamp or count < before):
                            whole = False
                            continue
                        rates[key] = (count - before) / ((end - stamp) / 1e9)
                    if rates and whole:
                        projected = self.project(
                            capture.meta.get("clock_id"), end
                        )[0]
                        entry = entry or {
                            "t": projected,
                            "endpoint": capture.context.get("endpoint"),
                            "endpoint_id": self._endpoint_of(capture.meta),
                        }
                        if name == "NET_RX":
                            entry["net_rx_per_s"] = round(
                                sum(rates.values()), 1
                            )
                        elif name == "NET_TX":
                            entry["net_tx_per_s"] = round(
                                sum(rates.values()), 1
                            )
                if entry:
                    lane.append(entry)
        # time-ordered within each endpoint
        lane.sort(key=lambda point: (
            point.get("endpoint") or "", point.get("t") or 0))
        self.irq_lane = lane

    @staticmethod
    def _irq_cpus(source, item):
        """(cpu, count) pairs as the writer recorded them: `per_cpu` maps for
        IRQ rows, parallel `cpus`/`counts` arrays for the softirq rows."""
        if source == "irqs":
            for cpu, value in (item.get("per_cpu") or {}).items():
                yield str(cpu), value
            return
        cpus = item.get("cpus") or []
        counts = item.get("counts") or []
        for cpu, value in zip(cpus, counts):
            yield str(cpu), value

    def _lane_ebpf(self):
        """Wrapped events with qualified placement; coverage is computed
        per enabled observer and then combined: a disabled observer says
        nothing, and one partial observer keeps the run partial."""
        events = []
        enabled = False
        scoped_rows = 0
        observer_states = []
        for capture in self.rows["l3"]:
            # the writer's own enablement record: `config.ebpf` (with the
            # nested `config.probes.ebpf` as the older spelling)
            config = capture.meta.get("config") or {}
            probes = config.get("probes") or config
            capture_ebpf = bool(
                (probes.get("ebpf") or {}).get("enabled")
            )
            enabled = enabled or capture_ebpf
            has_ebpf_rows = False
            capture_failures = 0
            saw_footer = False
            for _line_no, row in capture.rows:
                if row.get("kind") != "endpoint_metrics":
                    continue
                if row.get("scope") != "ebpf":
                    continue
                scoped_rows += 1
                has_ebpf_rows = True
                enabled = True
                # the writer puts tcp-scoped payloads under `transport.tcp`;
                # `observation` carries only non-transport-scoped data
                data = (row.get("transport") or {}).get("tcp") \
                    or (row.get("observation") or {})
                if data.get("type") == "tcp_event":
                    qualified = bool(data.get("time_conversion_qualified"))
                    when = (data.get("endpoint_time_ns")
                            if qualified else data.get("timestamp_ns"))
                    projected = self.project(
                        capture.meta.get("clock_id"), when or 0
                    )[0] if qualified else None
                    events.append({
                        "t": projected,
                        "raw_kernel_ns": data.get("timestamp_ns"),
                        "placement": (
                            "qualified" if qualified
                            else "unplaced (kernel time, no qualified "
                            "conversion)"
                        ),
                        "event": data.get("event"),
                        "local_ip": data.get("local_ip"),
                        "local_port": data.get("local_port"),
                        "peer_ip": data.get("peer_ip"),
                        "peer_port": data.get("peer_port"),
                        "snapshot": data.get("snapshot"),
                    })
            stats_end = [
                r for _, r in capture.rows if r.get("type") == "end"
            ]
            if stats_end:
                saw_footer = True
                end_stats = stats_end[-1].get("stats") or {}
                capture_failures += end_stats.get("ebpf_failures", 0)
                # honor the terminal status and the loss counters: a
                # non-complete footer, or any dropped probe row, leaves the
                # channel partial
                if stats_end[-1].get("complete") is False:
                    capture_failures += 1
                if end_stats.get("drop_probe_rows"):
                    capture_failures += 1
            if not (capture_ebpf or has_ebpf_rows):
                # a disabled observer says nothing about eBPF coverage
                continue
            observer_states.append(
                "partial"
                if not (has_ebpf_rows and saw_footer
                        and capture_failures == 0)
                else "complete"
            )
        if not enabled:
            coverage = "disabled"
        elif scoped_rows == 0 or any(
            state == "partial" for state in observer_states
        ):
            coverage = "partial"
        else:
            coverage = "complete"
        self.ebpf = {
            "coverage": coverage,
            "events": sorted(
                events,
                key=lambda e: e["t"] if e["t"] is not None else 0
            ),
            "observers": observer_states,
        }

    def _lane_collector(self):
        """TENT (25/26) and NIXL telemetry (27/28): rates per target/agent.

        Cumulative deltas divided by the end-to-end elapsed time between
        consecutive valid readings of the same series — only inside one
        reset generation, only across readings the writer marked complete
        and undiscontinuous. Units are preserved (bytes stay bytes/s,
        counts stay counts/s).
        """
        lanes = []
        for capture in self.rows["l2"]:
            samples = {}
            for _line_no, row in capture.rows:
                kind = row.get("kind")
                if kind not in (
                    "transport_metrics", "transport_metrics_failures",
                    "nixl_telemetry", "nixl_telemetry_events",
                ):
                    continue
                target = row.get("target") or {}
                identity = (
                    target.get("id"), json.dumps(
                        row.get("labels") or {}, sort_keys=True
                    ), kind,
                )
                scrape = row.get("scrape") or {}
                samples.setdefault(identity, []).append({
                    "generation": int(row.get("reset_generation") or 0),
                    "partial": bool(row.get("partial")),
                    "discontinuity": bool(row.get("discontinuity")),
                    "end": scrape.get("end_ns") or row.get("time_ns"),
                    "begin": scrape.get("begin_ns"),
                    "row": row,
                })
            for identity, items in sorted(
                samples.items(), key=lambda kv: str(kv[0])
            ):
                items.sort(key=lambda item: item["end"] or 0)
                points = []
                prior = None
                for item in items:
                    units = item["row"].get("units") or {}
                    fields = item["row"].get("fields") or {}
                    rates = {}
                    gauges = {}
                    comparable = (
                        prior is not None
                        and prior["generation"] == item["generation"]
                        and not item["partial"]
                        and not prior["partial"]
                        and not item["discontinuity"]
                        and not prior["discontinuity"]
                    )
                    if comparable:
                        elapsed = (item["end"] or 0) - (prior["end"] or 0)
                        if elapsed <= 0:
                            comparable = False
                    if comparable:
                        prior_fields = prior["row"].get("fields") or {}
                        for name, value in fields.items():
                            if not isinstance(value, (int, float)):
                                continue
                            if name == GAUGE_FIELD:
                                # a gauge never becomes a rate: its sampled
                                # byte value is carried as recorded
                                gauges[name] = {
                                    "value": value,
                                    "unit": units.get(name),
                                }
                                continue
                            before = prior_fields.get(name)
                            if not isinstance(before, (int, float)):
                                continue
                            rates[name] = {
                                "rate": round(
                                    (value - before) / (elapsed / 1e9), 6
                                ),
                                "unit": units.get(name),
                            }
                    else:
                        # even an uncompared reading still carries its
                        # gauge values (a steady gauge must not read zero)
                        for name, value in fields.items():
                            if isinstance(value, (int, float)) and \
                                    name == GAUGE_FIELD:
                                gauges[name] = {
                                    "value": value,
                                    "unit": units.get(name),
                                }
                    if fields or not comparable:
                        projected = self.project(
                            capture.meta.get("clock_id"),
                            item["end"] or 0,
                        )[0]
                        points.append({
                            "t": projected,
                            "interval_ns": (
                                elapsed if comparable else None
                            ),
                            "rates": rates,
                            "gauges": gauges,
                            "reset_generation": item["generation"],
                            "partial": item["partial"],
                            "discontinuity": item["discontinuity"],
                            "scrape_begin_ns": item["begin"],
                            "scrape_end_ns": item["end"],
                        })
                    prior = item
                target, labels, kind = identity
                lanes.append({
                    "capture": capture.process_id,
                    "endpoint": self._endpoint_of(capture.meta),
                    "target": target,
                    "labels": json.loads(labels),
                    "kind": kind,
                    "label": " · ".join([
                        str(target or "?"), _COLLECTOR_KIND.get(kind, kind),
                        *(str(value) for _name, value in sorted(
                            json.loads(labels).items())),
                    ]),
                    "points": points,
                })
        self.collector_series = lanes

    def _entry_times(self, entry, clock_id):
        """A summary entry's recorded times, projected from its own source."""
        times = []
        for name, value in entry.items():
            if name.endswith("_time_ns") and isinstance(value, int):
                projected = self.project(clock_id, value)[0]
                if projected is not None:
                    times.append(projected)
        for handoff in entry.get("handoffs", []):
            if isinstance(handoff.get("time_ns"), int):
                projected = self.project(clock_id, handoff["time_ns"])[0]
                if projected is not None:
                    times.append(projected)
        return times

    def _request_first_time(self, row):
        """Earliest projected time among the logical request's paired
        records; every source projects from its own clock first."""
        times = []
        times += self._entry_times(row["spine"],
                                   row["source"].get("clock_id"))
        for producer in row.get("producer", []):
            times += self._entry_times(
                producer["entry"], producer["source"].get("clock_id")
            )
        for frontend in row.get("frontends", []):
            times += self._entry_times(
                frontend["entry"], frontend["source"].get("clock_id")
            )
        for part in row.get("others", []):
            times += self._entry_times(
                part["entry"], part["source"].get("clock_id")
            )
        for transport in row.get("transports", []):
            if transport.get("t0") is not None:
                times.append(transport["t0"])
        return min(times) if times else None

    def _request_row(self, tag, row):
        """One logical scheduler request; all values from its records.

        Durations are milliseconds, throughput GB/s — converted once, here.
        Mooncake member requests surface their batch's own share of the
        bytes; the physical batch counts once in the pair lanes.
        """
        source = row["source"]
        entry = row["spine"]
        request, occurrence = tag[1], tag[2]
        transports = row.get("transports", [])
        pair = None
        read_ms, gpss = [], []
        prep_ms = []
        # Each value is a sum only when every contribution is known: a
        # missing share or transfer leaves it unavailable, a recorded zero
        # stays zero. A Mooncake share is confirmed only when its batch
        # wrote AND the members partition the batch's measured totals.
        byte_parts, desc_parts = [], []
        tids = set()
        mooncake_member = False
        planned = False
        unconfirmed = []  # why the row's bytes are not confirmed
        for transport in transports:
            pair = pair or transport.get("pair")
            if transport.get("duration_ns"):
                read_ms.append(transport["duration_ns"] / 1e6)
            if transport.get("throughput"):
                gpss.append(transport["throughput"] / 1e9)
            if transport.get("prep_to_post_ns") is not None:
                prep_ms.append(transport["prep_to_post_ns"] / 1e6)
            if transport.get("mooncake") and request in transport.get(
                "member_shares", {}
            ):
                mooncake_member = True
                share_bytes, share_desc, _ = transport["member_shares"][
                    request
                ]
                byte_parts.append(share_bytes)
                desc_parts.append(share_desc)
                if not transport.get("confirmed"):
                    # planned, never confirmed: the batch's write did not
                    # complete
                    planned = True
                    write = transport.get("batch_write") or "did not complete"
                    unconfirmed.append(f"batch write {write}")
                elif transport.get("partition") != "exact":
                    reasons = "; ".join(transport.get("partition_reasons") or [])
                    status = transport.get("partition") or "unknown"
                    unconfirmed.append(f"batch partition {status}"
                                       + (f": {reasons}" if reasons else ""))
            else:
                byte_parts.append(transport.get("bytes"))
                desc_parts.append(transport.get("descriptors"))
                if transport.get("state") != "completed":
                    unconfirmed.append(f"transfer {transport.get('state')}")
            if transport.get("thread") is not None:
                tids.add(transport["thread"])
            if transport.get("planned_basis"):
                planned = True
        bytes_total = (sum(byte_parts) if byte_parts
                       and all(v is not None for v in byte_parts) else None)
        if transports and bytes_total is None:
            # a completed transfer whose byte count was not recorded cannot
            # confirm an amount (a recorded zero can)
            missing = sum(1 for v in byte_parts if v is None)
            unconfirmed.append(f"byte count not recorded ({missing} of "
                               f"{len(byte_parts)} transfer(s))")
        desc_total = (sum(desc_parts) if desc_parts
                      and all(v is not None for v in desc_parts) else None)
        bases = sorted({
            transport.get("throughput_basis") for transport in transports
            if transport.get("throughput_basis")
        })
        intervals = [
            (transport["t0"], transport["t1"]) for transport in transports
            if transport.get("t0") is not None
            and transport.get("t1") is not None
        ]
        peak = self._sweep(intervals) if intervals else None
        states = [entry.get("state")]
        for part in row.get("producer", []):
            states.append(part["entry"].get("state"))
        for part in row.get("others", []):
            states.append(part["entry"].get("state"))
        failures = entry.get("failures") or []
        if transports:
            if all(t["state"] == "completed" for t in transports) \
                    and not failures:
                merged = "completed"
            elif any(t["state"] == "failed" for t in transports) or failures:
                merged = "failed"
            else:
                merged = "incomplete"
        else:
            merged = ("completed" if "completed" in states
                      else "failed" if "failed" in states else "incomplete")
        arrival = None
        for frontend in row.get("frontends", []):
            arrival = self._min_ns(arrival, self._frontend_arrival(
                frontend["source"].get("process_id"),
                frontend["entry"].get("request"),
            ))
        # posting-thread utilization: the strip is chosen by the worker
        # generation, TID and interval overlap with the transport (never
        # busiest-first), over the samples' projected intervals
        post_cpu = None
        posting = set()
        for transport in transports:
            if transport.get("t0") is None or transport.get("t1") is None:
                continue
            interval = (transport["t0"], transport["t1"])
            for strip in self._posting_strips(
                transport.get("process_id"), transport.get("thread"),
                interval,
            ):
                if strip.get("key"):
                    posting.add(strip["key"])
                for point in strip["points"]:
                    if point["t0"] is None or point["t1"] is None:
                        continue
                    if (point["t0"] < transport["t1"]
                            and point["t1"] > transport["t0"]
                            and point["cpu"] is not None):
                        post_cpu = max(post_cpu or 0, point["cpu"])
        candidates = self._transfer_candidates(transports)
        pair_rtt, pair_retransmits = self._pair_tcp(pair, transports)
        roles = ["scheduler"]
        roles += ["producer"] if row.get("producer") else []
        roles += ["frontend"] if row.get("frontends") else []
        roles += list({part["role"] for part in row.get("others", [])})
        return {
            "key": {
                "run": self.index,
                "scheduler_process_id": source.get("process_id"),
                "request": request,
                "occurrence": occurrence,
            },
            "display": request + (f"#{occurrence + 1}"
                                  if entry.get("request_occurrences", 1) > 1
                                  else ""),
            "state": merged,
            "state_basis": ("merged from attached occurrences" if transports
                            else "spine occurrence"),
            "roles": roles,
            "pair": pair,
            "pair_display": self._pair_display(pair),
            "read_threads": sorted(tids),
            "transports": len(transports),
            "transport_keys": sorted(row.get("transport_keys", ())),
            "first_record": self._request_first_time(row),
            "arrive": arrival,
            "timeline": self._timeline_for(
                source.get("process_id"), request, occurrence
            ),
            "prep_ms": prep_ms,
            "read_ms": read_ms,
            "gbs": gpss,
            "gbs_basis": bases,
            "peak_concurrency": peak,
            "mib": (round(bytes_total / 2 ** 20, 3)
                    if bytes_total is not None else None),
            "descriptors": desc_total,
            "posting_thread_cpu": post_cpu,
            "posting_strips": sorted(posting),
            "rtt_max_us_pair": pair_rtt,
            "retx_pair": pair_retransmits,
            "bytes_basis": (
                ("batch member share" if mooncake_member else "transfer payload")
                + (f" (not confirmed: {', '.join(sorted(set(unconfirmed)))})"
                   if unconfirmed else " (confirmed)" if mooncake_member
                   else " (completed)")
                if transports else "no transfer attached"),
            "bytes_confirmed": bool(transports) and not unconfirmed,
            "planned_symbol": planned,
            "failures": entry.get("failures"),
            "not_recorded": ["prefill_window", "kv_wait", "decode_window",
                             "ttft"],
            **candidates,
        }

    def _pair_display(self, pair):
        """Engine-identity pair key -> a readable, distinct label."""
        if not pair or "→" not in pair:
            return pair or "?"
        producer, consumer = pair.split("→", 1)
        # an engine without a capture keeps its whole id: a prefix can be
        # shared by data-parallel engines (``<id>_dp0``, ``<id>_dp1``)
        left = self.registry.get(producer, {}).get("label") or (
            f"engine-{producer}" if producer != "?" else "?"
        )
        right = self.registry.get(consumer, {}).get("label") or (
            f"engine-{consumer}" if consumer != "?" else "?"
        )
        return f"{left}→{right}"

    def _transfer_candidates(self, transports):
        """RTT / retransmits through the probe join's unique candidates.

        Values reach the row only when the association is a unique temporal
        candidate; ambiguous or absent associations stay explicit.
        """
        rtt_max = retx = None
        reasons = set()
        counted = set()
        for transport in transports:
            if transport.get("t0") is None:
                continue
            found = self.probe_candidates.get(
                (transport.get("process_id"), transport["key"].rsplit(
                    ":", 1)[-1]
                )
            )
            if found is None:
                reasons.add("no probe-join association")
                continue
            association, entries, events = found
            if association != "unique_temporal_candidate":
                reasons.add(f"association {association}")
                continue
            for entry in entries:
                for point in entry.get("points", []):
                    value = point.get("rtt_us")
                    if value is None:
                        continue
                    # the sample's own interval must overlap the transfer's
                    # measured window: both endpoints count (a sample that
                    # straddles the READ end by nanoseconds is a genuine
                    # observation of the READ)
                    if point.get("t1") is None or point.get("t0") is None:
                        continue
                    if (point["t0"] <= transport["t1"]
                            and point["t1"] >= transport["t0"]):
                        rtt_max = max(rtt_max or 0, value)
            # retransmits are counted by their event type only; state
            # changes and resets are not retransmissions
            for tcp_event in events:
                if tcp_event.get("event") != "tcp_retransmit_skb":
                    continue
                # one retransmission, once: it may be a candidate of several
                # of this request's transfers
                which = json.dumps(tcp_event, sort_keys=True, default=str)
                if which not in counted:
                    counted.add(which)
                    retx = (retx or 0) + 1
        if rtt_max is not None or retx is not None:
            basis = "unique_temporal_candidate"
        else:
            basis = "; ".join(sorted(reasons)) or "no probe-join association"
        return {"rtt_max_us_cand": rtt_max, "retx_cand": retx,
                "candidate_basis": basis}

    @staticmethod
    def _min_ns(current, candidate):
        if candidate is None:
            return current
        if current is None:
            return candidate
        return min(current, candidate)

    def _frontend_arrival(self, process_id, request):
        """The frontend's own request_bind time for this id (exact id)."""
        data = self.l1_rows.get(process_id)
        if not data or not request:
            return None
        arrivals = self._arrivals.get(process_id)
        if arrivals is None:
            # every request's earliest bind, in one pass over the capture
            arrivals = self._arrivals[process_id] = {}
            clock = self._capture_by_process(process_id).meta.get("clock_id")
            resolved = {}
            for event in data["events"]:
                if event.get("kind") != "request_bind":
                    continue
                if SUMMARY._is_member(event):
                    continue
                ref = event.get("request_ref") or 0
                if ref not in resolved:
                    resolved[ref] = data["decoder"].resolve(ref)
                name = _identity_key(resolved[ref])
                if name is None:
                    continue
                projected = self.project(clock, event.get("time_ns"))[0]
                if projected is not None and (
                    name not in arrivals or projected < arrivals[name]
                ):
                    arrivals[name] = projected
        return arrivals.get(_identity_key(request))

    def _posting_strip(self, source, tid):
        """Single-strip convenience over :meth:`_posting_strips`."""
        strips = self._posting_strips(None, tid, None, source=source)
        return strips[0] if strips else None

    def _posting_strips(self, process_id, tid, interval, source=None):
        """All thread strips of the transfer's posting thread that overlap
        the transport's measured interval: the worker generation (its own
        process capture), TID and lifetime select the strip — never
        busiest-first."""
        if tid is None:
            return []
        process_id = process_id if process_id is not None else (
            source.get("process_id") if source else None
        )
        capture = self._capture_by_process(process_id)
        if capture is None:
            return []
        meta = capture.meta
        lo, hi = interval or (None, None)
        out = []
        for strip in self.all_thread_strips:
            identity = strip["identity"]
            if identity["tid"] != tid or not strip.get(
                "joined_process", False
            ):
                continue
            if not (identity["boot_id"] == meta.get("boot_id")
                    and identity["net_namespace"] == meta.get("net_namespace")
                    and identity["pid_namespace"]
                    == meta.get("pid_namespace")
                    and identity["pid"] == meta.get("pid")):
                continue
            if lo is not None and hi is not None:
                # the strip's samples must actually cover the transport's
                # measured window (two lifetimes of one TID never both do)
                covers = any(
                    point["t0"] is not None and point["t1"] is not None
                    and point["t0"] < hi and point["t1"] > lo
                    for point in strip["points"]
                )
                if not covers:
                    continue
            out.append(strip)
        return out

    def _build_probe_candidates(self):
        """The probe join's qualified local flow candidates, loaded by path.

        Keyed (worker process id, transfer handle): (association, socket
        series (matched by the writer's own recorded entity), tcp events).
        Values reach a request only through a unique temporal candidate;
        everything else stays explicit with its reason.
        """
        import importlib.util

        self.probe_candidates = {}
        root = _CORE
        worker_files = [
            c.path for c in self.captures
            if c.layer == "l1" and not c.problems
            and c.context.get("role") == "worker"
        ]
        probe_files = [c.path for c in self.rows.get("l3", [])]
        if not worker_files or not probe_files:
            return
        name = f"{_PACKAGE}.probe_join"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, root / "probe_join.py"
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        probe_join = sys.modules[name]
        try:
            results = probe_join.candidates(
                worker_files, probe_files, self.group
            )
        except (ValueError, KeyError, OSError) as error:
            self._problem("probe_join", f"{type(error).__name__}: {error}")
            return
        entity_series = self.rtt_by_entity
        for result in results:
            association = result.get("association")
            series = []
            events = []
            for candidate in result.get("candidates", []):
                for key in entity_series.get(candidate.get("entity"), []):
                    match = next((s for s in self.rtt_series
                                  if self._rtt_key(s) == key), None)
                    if match is not None:
                        series.append(match)
                for tcp_event in candidate.get("tcp_events", []):
                    # The candidate association is temporal; the event's own
                    # time stays raw (kernel time), never re-anchored here.
                    events.append({**tcp_event, "t": None})
            self.probe_candidates[(
                result.get("process_id"), str(result.get("transfer"))
            )] = (association, series, events)

    @staticmethod
    def _rtt_key(series):
        identity = series["identity"]
        return (
            identity["net_namespace"], identity["local_ip"],
            identity["local_port"], identity["peer_ip"],
            identity["peer_port"], identity["incarnation"],
        )

    def _build_runkv(self):
        rows = [self._request_row(tag, row) for tag, row in self.spine.items()]
        self.request_rows = rows
        self.posting_strip_keys = {
            key for row in rows for key in row["posting_strips"]}
        self._serve_strips()
        # The header counts distinct scheduler requests — never the folded
        # frontend/producer observations, listed separately in /api/data.
        eligible = []
        throughputs = []
        for transport in self.transports:
            if transport["state"] == "completed" and transport.get(
                "duration_ns"
            ):
                eligible.append(transport["duration_ns"] / 1e6)
            if transport.get("throughput"):
                throughputs.append(transport["throughput"])
        median = self._pct(eligible, 50)
        self.runkv = {
            "requests": len(rows),
            "observations": len(self.observations),
            "transports": len(self.transports),
            "read_p50_ms": self._pct(eligible, 50),
            "read_p99_ms": self._pct(eligible, 99),
            "read_p95_ms": self._pct(eligible, 95),
            "read_max_ms": max(eligible) if eligible else None,
            "gbs_p50": self._pct(
                [t / 1e9 for t in throughputs], 50
            ) if throughputs else None,
            "gbs_p99": self._pct(
                [t / 1e9 for t in throughputs], 99
            ) if throughputs else None,
            "slow_reads": sum(
                1 for t in self.transports
                if t["state"] == "completed" and t.get("duration_ns")
                and median is not None
                and t["duration_ns"] / 1e6 > 2 * median
            ),
            "percentile_method": "nearest-rank over eligible completed "
            "transfers (the summary publishes p50/p95/max; p99 here)",
        }

    @staticmethod
    def _pct(samples, percent):
        if not samples:
            return None
        ordered = sorted(samples)
        return ordered[max(0, math.ceil(percent * len(ordered) / 100) - 1)]


    # ------------------------------------------------------------- payloads
    def transport_view(self):
        """Each worker's transport as the summary resolved it from every
        evidence input present: its entries (candidates, effective value,
        observations, the READ proof or why none) and the key its READs are
        aggregated under; the evidence that matched no worker, with the
        reason; and how many inputs of each kind were given."""
        read_key = {source: key
                    for key, bucket in self.summary["aggregates"]["transfers"].items()
                    for source in bucket["sources"]}  # fmt: skip
        contexts = {c.process_id: c.context for c in self.captures}
        observed = self.summary.get("transport_observed") or []
        workers = []
        for source in self.summary.get("sources", []):
            if source.get("role") != "worker":
                continue
            context = contexts.get(source["process_id"]) or {}
            workers.append({
                "source": source["source"],
                "process_id": source["process_id"],
                "engine": (self.registry.get(source.get("engine_id")) or {}).get(
                    "label", source.get("engine_id")),
                "rank": context.get("rank"),
                "kv_role": source.get("kv_role"),
                "entries": source.get("transport") or [],
                # the pull connector's READs, a push producer's WRITE batches
                "operation": source.get("transfer_operation"),
                "transfer_key": read_key.get(source["source"]),
                # each evidence row attributed to it, as measured, with the
                # collector target or document it came from
                "observations": [
                    {"text": SUMMARY.observation_text(row),
                     **{k: v for k, v in row.items()
                        if k not in ("intervals", "ranges")}}
                    for row in observed if row.get("source") == source["source"]],
            })  # fmt: skip
        evidence = self.summary.get("transport_evidence") or []
        return {
            "workers": workers,
            "diagnostics": [item for item in evidence if item.get("reason")],
            "attributed": sum(1 for item in evidence if not item.get("reason")),
            "inputs": {
                "collectors": len([c for c in self.captures if c.layer == "l2"]),
                "ucx_protocols": len(self.ucx_docs),
                "libfabric_providers": len(self.fi_docs),
            },
        }

    def features(self):
        """Where each request-timeline field comes from in this run."""
        if not getattr(self, "timelines", None):
            reason = "not recorded in this run's captures"
            return dict.fromkeys(
                ("prefill_window", "kv_wait", "decode_admission", "decode_window",
                 "ttft"), reason)  # fmt: skip
        return {
            "prefill_window": "producer timeline: intervals_ns.prefill_window",
            "kv_wait": "consumer timeline: stall.waiting_for_kv_ns",
            "decode_admission": "consumer timeline: intervals_ns.queued_to_admitted",
            "decode_window": "consumer timeline: decode_window, first token to finish",
            "ttft": "consumer timeline: api.arrival_ns to api.first_token_output_ns",
        }

    def api_run(self):
        captures = []
        for capture in self.captures:
            end_present = False
            complete = None
            if capture.layer == "l1":
                for row in self.l1_rows.get(capture.process_id, {}).get(
                    "rows", []
                ):
                    if row.get("type") == "end":
                        end_present = True
                        complete = row.get("complete")
            else:
                for _, row in capture.rows:
                    if row.get("type") == "end":
                        end_present = True
                        complete = row.get("complete")
            captures.append({
                "layer": capture.layer,
                "path": str(capture.path),
                "process_id": capture.process_id,
                "role": capture.context.get("role"),
                "kv_role": capture.context.get("kv_role"),
                "endpoint": capture.context.get("endpoint"),
                "pid": capture.meta.get("pid"),
                "fingerprint": capture.fingerprint[:16],
                "duplicates": capture.folded,
                "problems": capture.problems,
                "end_present": end_present,
                "complete": complete,
                "clock_id": capture.meta.get("clock_id"),
                "aligned": self.project(capture.meta.get("clock_id"),
                                        self.window[0] if self.window
                                        else 0)[0] is not None,
            })
        sources_present = {
            "l1": any(c.layer == "l1" for c in self.captures),
            "l2": bool(self.rows["l2"]),
            "l3": bool(self.rows["l3"]),
            "ebpf": self.ebpf.get("coverage") != "disabled",
            "ucx_protocols": bool(self.ucx_docs),
            "libfabric_providers": bool(self.fi_docs),
            "client_bench": bool(list(self.dir.rglob("bench.log"))),
        }
        absent = [
            name for name, present in sources_present.items() if not present
        ]
        return {
            "run_index": self.index,
            "run_dir": str(self.dir),
            "run_id": self.run_id,
            "reference_clock": self.reference_clock,
            "cross_node": self.cross_node,
            "calibrations": [
                {k: v for k, v in entry.items() if k != "mapping"}
                for entry in self.calibration_status
            ],
            "captures": captures,
            "problems": self.problems + self.summary.get("problems", []),
            "not_available": self.summary.get("not_available", []),
            "transport": self.transport_view(),
            "features": self.features(),
            "absent_sources": absent,
            "thread_strips_truncated": self.thread_strips_truncated,
            "engine_registry": self.registry,
            "percentile_method": self.runkv.get("percentile_method"),
            "thread_cpu_label": "shared thread activity during the sampled "
            "interval",
            "goodput_label": "completed payload bytes spread uniformly over "
            "each transfer's measured span (an estimate)",
            "rate_label": "deltas over the end-to-end elapsed time between "
            "consecutive readings of the same series",
        }

    def _strip_engine(self, strip):
        key = (strip["identity"]["boot_id"],
               strip["identity"]["net_namespace"],
               strip["identity"]["pid_namespace"],
               strip["identity"]["pid"])
        for capture in self.captures:
            if capture.layer != "l1":
                continue
            meta = capture.meta
            if (meta.get("boot_id"), meta.get("net_namespace"),
                    meta.get("pid_namespace"), meta.get("pid")) == key:
                return capture.context.get("engine_id")
        return None

    def _recorded(self):
        """What the run's observers and collectors were set to record, so the
        page can tell a source that was off from one that saw nothing."""
        observers = self.rows["l3"]

        def probes(capture):
            config = capture.meta.get("config") or {}
            return config.get("probes") or config

        return {
            "observers": len(observers),
            "collectors": len(self.rows["l2"]),
            "tcp": bool(self.rtt_series) or any(
                probes(capture).get("tcp") for capture in observers),
            "ebpf": self.ebpf["coverage"],
        }

    def api_data(self):
        pair_labels = {
            pair: self._pair_display(pair) for pair in self.lane_gbs
        }
        dots = []
        for t in sorted(self.transports, key=lambda t: t["t0"] or 0):
            if t["t0"] is None:
                continue
            dots.append({
                "t": t["t0"],
                "ms": (
                    t["duration_ns"] / 1e6 if t["duration_ns"] else None
                ),
                "pair": t["pair"],
                "state": t["state"],
                # throughput converted once: GB/s everywhere downstream
                "gbs": (round(t["throughput"] / 1e9, 3)
                        if t.get("throughput") else None),
                "thread": t.get("thread"),
                "thread_name": t.get("thread_name"),
                "key": t["key"],
            })
        return {
            "run_index": self.index,
            "window": {"t0": self.window[0], "t1": self.window[1]},
            "bin_ms": BIN_MS,
            "pairs": sorted(self.lane_gbs),
            "pair_labels": pair_labels,
            "features": self.features(),
            "dot_label": "one physical transfer call (READ or WRITE batch); "
            "duration = connector's own call/observation interval",
            "gbs_label": self.api_run()["goodput_label"],
            "dots": dots,
            "inflight": {
                pair: [[self.window[0] + b * BIN_MS * 1_000_000, v]
                       for b, v in enumerate(lane)]
                for pair, lane in self.lane_inflight.items()
            },
            "gbs": self.lane_gbs,
            "engine_labels": {
                engine: entry["label"]
                for engine, entry in self.registry.items()
            },
            "endpoints": self.endpoints,
            "recorded": self._recorded(),
            # the identity join keys by engine id; a process that hosts no
            # engine (an API server) has none and belongs to its endpoint
            "thread_strips": [
                {**strip, "engine_id": self._strip_engine(strip)}
                for strip in self.thread_strips
            ],
            "threads_sampled": [
                {"endpoint": self._endpoint_ids.get(process[:2]),
                 "pid": process[3], "threads": count}
                for process, count in sorted(
                    self.threads_sampled.items(), key=str)
            ],
            "netdev": self.netdev_series,
            "rtt": self.rtt_series,
            "irq": self.irq_lane,
            "ebpf": self.ebpf,
            "collector": self.collector_series,
            "requests": self.request_rows,
            # genuine observations that attach to no scheduler request,
            # listed separately and never counted as requests
            "observations": self.observations,
            "runkv": self.runkv,
            "peak_per_pair": {k or "?": v for k, v in self.lane_peaks.items()},
        }

    def api_config(self):
        configs = []
        for capture in self.captures:
            configs.append({
                "layer": capture.layer,
                "process_id": capture.process_id,
                "role": capture.context.get("role"),
                "endpoint": capture.context.get("endpoint"),
                "metadata_config": capture.meta.get("config"),
                "caps": {
                    key: capture.meta.get(key)
                    for key in ("capabilities", "start_ticks", "clock_id",
                                "boot_id", "net_namespace", "pid_namespace")
                },
            })
        return {"configs": configs, "ucx_protocols": self.ucx_docs,
                "libfabric_providers": self.fi_docs}

    def api_capture(self, process_id):
        capture = self._capture_by_process(process_id)
        if capture is None:
            return None
        payload = {
            "layer": capture.layer,
            "path": str(capture.path),
            "process_id": capture.process_id,
            "metadata": capture.meta,
            "duplicates": capture.folded,
            "problems": capture.problems,
        }
        if capture.layer == "l1":
            data = self.l1_rows.get(process_id, {})
            payload["threads"] = [
                row.get("threads") for row in data.get("rows", [])
                if row.get("type") == "threads"
            ]
        return payload

    def _request_binds(self, process_id):
        """A capture's request IDs, each with the sequences of its own bind
        rows in order: where its occurrences begin."""
        data = self.l1_rows.get(process_id)
        if not data:
            return {}
        binds = data.get("_request_binds")
        if binds is None:
            binds = data["_request_binds"] = {}
            for event in data["events"]:
                if (event.get("kind") != "request_bind"
                        or not event.get("request_ref")
                        or SUMMARY._is_member(event)):
                    continue
                name = data["decoder"].resolve(event["request_ref"])
                if isinstance(name, str):
                    binds.setdefault(name, []).append(event.get("sequence") or 0)
            for starts in binds.values():
                starts.sort()
        return binds

    # ------------------------------------------------ one request, explained

    def _entry_points(self, entry):
        """A timeline entry's milestones on the reference clock: scheduler
        times through the scheduler's clock, API times through the
        frontend's; one that does not project is None."""
        api = entry.get("api") or {}
        scheduler = entry.get("scheduler") or {}
        scheduler_clock = (self._source_clock(entry.get("source"))
                           or self.process_clock.get(entry.get("process_id")))
        frontend_clock = self._source_clock(api.get("source"))

        def at(clock, value):
            if value is None or clock is None:
                return None
            return self.project(clock, value)[0]

        admissions = scheduler.get("admissions") or []
        return {
            "arrival": at(frontend_clock, api.get("arrival_ns")),
            "queued": at(scheduler_clock, scheduler.get("queued_ns")),
            "load_prepared": at(scheduler_clock,
                                scheduler.get("load_prepared_ns")),
            "kv_received": at(scheduler_clock, scheduler.get("kv_received_ns")),
            "admitted": at(scheduler_clock,
                           admissions[0].get("time_ns") if admissions else None),
            "first_token": at(frontend_clock, api.get("first_token_output_ns")),
            "finished": at(frontend_clock, api.get("output_finished_ns")),
        }

    def _entry_phases(self, entry, side):
        """The consecutive phases of one node's timeline entry, each between
        two of its recorded milestones (never estimated): a milestone that is
        missing leaves its phases out."""
        points = self._entry_points(entry)
        stall = entry.get("stall") or {}
        window = entry.get("decode_window") or {}
        engine = entry.get("engine_id")
        waits = points["load_prepared"] is not None
        steps = stall.get("step_host_span_ns")
        plan = [("API server to engine queue", "arrival", "queued", "queue", None)]
        if waits:
            plan += [
                ("queued", "queued", "load_prepared", "queue", None),
                ("waiting for the KV cache", "load_prepared", "kv_received",
                 "kv", None),
                ("KV received to scheduled", "kv_received", "admitted",
                 "queue", None),
            ]
        else:
            plan.append(("queued", "queued", "admitted", "queue", None))
        phases = []
        for name, begin, end, kind, note in plan:
            self._phase(phases, side, engine, name, points[begin], points[end],
                        kind, note)
        admitted, first = points["admitted"], points["first_token"]
        # one uninterrupted model step: it starts where the scheduler's
        # hand-over to the step ends, and lasts its measured host span
        single = (steps and not stall.get("between_steps_ns")
                  and not stall.get("earlier_admissions_ns")
                  and not stall.get("preempted_ns"))
        if single and admitted is not None and first is not None:
            begin = admitted + (stall.get("other_ns") or 0)
            end = min(begin + steps, first)
            self._phase(phases, side, engine, "scheduled to model step",
                        admitted, begin, "queue", None)
            self._phase(phases, side, engine,
                        "model step" if waits else "prefill step",
                        begin, end, "compute", None)
            self._phase(phases, side, engine, "step end to first token out",
                        end, first, "output", None)
        else:
            note = (f"model steps {self._ns_ms(steps)} ms" if steps else None)
            self._phase(phases, side, engine, "scheduled to first token out",
                        admitted, first, "compute", note)
        tokens = window.get("tokens_after_first_output")
        per_token = self._ns_ms(window.get("mean_time_per_token_after_first_ns"))
        if tokens:
            self._phase(
                phases, side, engine, "decode", first, points["finished"],
                "decode", f"{tokens} more tokens"
                + (f", {per_token} ms per token" if per_token else ""))
        else:
            self._phase(phases, side, engine, "response end", first,
                        points["finished"], "output", None)
        return phases, points

    @staticmethod
    def _phase(phases, side, engine, name, begin, end, kind, note):
        if begin is None or end is None or end < begin:
            return
        phases.append({
            "side": side, "engine": engine, "name": name, "kind": kind,
            "t0": begin, "t1": end, "ms": round((end - begin) / 1e6, 3),
            "note": note,
        })

    def _request_phases(self, process_id, request, occurrence, transfers):
        """Where a request's time went: its producer's phases, the hop to the
        consumer and the consumer's phases on the reference clock, its
        transfers among them, and each phase's share of the time from the
        first of them to the consumer's first token."""
        entry, why = self._consumer_timeline(process_id, request, occurrence)
        if not self.timelines:
            why = "the run's captures record no request timeline"
        if entry is None:
            phases, first_token, reason = [], None, why
        else:
            reason = None
            phases, points = self._entry_phases(entry, "decode")
            first_token = points["first_token"]
            producer, _why = self._producer_timeline(
                self._joins_for(process_id, request, occurrence))
            if producer is not None:
                before, sent = self._entry_phases(producer, "prefill")
                left = sent["finished"] or sent["first_token"]
                hop = []
                cross = entry.get("cross_node") or {}
                uncertainty = self._ns_ms(cross.get("uncertainty_ns"))
                self._phase(
                    hop, "between", None, "prefill response to decode request",
                    left, points["arrival"], "hop",
                    f"the two hosts' clocks align within {uncertainty} ms"
                    if uncertainty else None)
                phases = before + hop + phases
        # a transfer inside the consumer's wait for the KV cache is a part of
        # it, with the wait before it and after it; any other is placed by
        # its own start
        placed = sorted((t for t in transfers
                         if t["t0"] is not None and t["t1"] is not None),
                        key=lambda t: t["t0"])

        def part(transfer):
            return {
                "side": "decode", "engine": None, "kind": "transfer",
                "name": "transfer", "t0": transfer["t0"], "t1": transfer["t1"],
                "ms": transfer["ms"] if transfer["ms"] is not None else round(
                    (transfer["t1"] - transfer["t0"]) / 1e6, 3),
                "note": None, "transfer": transfer["key"],
            }

        for wait in [phase for phase in phases if phase["kind"] == "kv"]:
            inside = [t for t in placed
                      if wait["t0"] <= t["t0"] and t["t1"] <= wait["t1"]]
            if not inside:
                continue
            parts, cursor = [], wait["t0"]
            for index, transfer in enumerate(inside):
                self._phase(
                    parts, "decode", None,
                    "transfer done to next transfer" if index
                    else "wait start to transfer", cursor, transfer["t0"],
                    "gap", None)
                parts.append(part(transfer))
                cursor = max(cursor, transfer["t1"])
                placed.remove(transfer)
            self._phase(parts, "decode", None, "transfer done to KV received",
                        cursor, wait["t1"], "gap", None)
            for item in parts:
                item["part"] = True
            at = phases.index(wait) + 1
            phases[at:at] = parts
        for transfer in placed:
            at = max((i for i, phase in enumerate(phases)
                      if phase["t0"] <= transfer["t0"]), default=-1)
            phases.insert(at + 1, part(transfer))
        started = min((phase["t0"] for phase in phases), default=None)
        total = (round((first_token - started) / 1e6, 3)
                 if first_token is not None and started is not None
                 and first_token > started else None)
        for phase in phases:
            phase["share"] = (
                round(phase["ms"] / total, 4)
                if total and phase["t1"] <= first_token else None)
        return {
            "phases": phases, "reason": reason, "t0": started,
            "first_token": first_token, "to_first_token_ms": total,
        }

    @staticmethod
    def _median(values):
        values = sorted(v for v in values if v is not None)
        if not values:
            return None
        half = len(values) // 2
        return (values[half] if len(values) % 2
                else (values[half - 1] + values[half]) / 2)

    def _pair_hosts(self, pair):
        """Whether a pair's endpoints are on one host ("same"), on several
        ("different"), or unknown (None)."""
        engines = set(pair.split("→", 1)) if pair and "→" in pair else set()
        boots = {entry["boot_id"] for entry in self.endpoints
                 if engines & set(entry["engines"])}
        found = {engine for entry in self.endpoints
                 for engine in entry["engines"]} & engines
        if found != engines or not boots:
            return None
        return "same" if len(boots) == 1 else "different"

    def _transfer_comparison(self, pair, own_keys, rates):
        """This request's transfer rate next to its pair's other completed
        transfers and to the run's fastest pair (medians of GB/s)."""
        by_pair = {}
        for transport in self.transports:
            if (transport.get("pair") and transport.get("throughput")
                    and transport["state"] == "completed"):
                by_pair.setdefault(transport["pair"], []).append(transport)
        medians = {
            key: self._median([t["throughput"] / 1e9 for t in group])
            for key, group in by_pair.items()
        }
        others = [t["throughput"] / 1e9 for t in by_pair.get(pair, [])
                  if t["key"] not in own_keys]
        fastest = max(medians, key=medians.get, default=None)
        return {
            "gbs": max(rates) if rates else None,
            "pair_others": len(others),
            "pair_median_gbs": self._median(others),
            "pair_all_median_gbs": medians.get(pair),
            "hosts": self._pair_hosts(pair),
            "pairs": len(medians),
            "fastest_pair": None if fastest is None or fastest == pair else {
                "pair": fastest, "label": self._pair_display(fastest),
                "median_gbs": medians[fastest],
                "hosts": self._pair_hosts(fastest),
            },
        }

    def _transfer_overlap(self, pair, own_keys, window):
        """The other transfers in flight during this request's."""
        producer, _, consumer = (pair or "→").partition("→")
        counts = {"same_pair": 0, "same_consumer": 0, "same_producer": 0,
                  "elsewhere": 0}
        if window is None:
            return counts
        for transport in self.transports:
            if (transport["key"] in own_keys or transport.get("t0") is None
                    or transport.get("t1") is None
                    or transport["t0"] >= window[1]
                    or transport["t1"] <= window[0]):
                continue
            other = transport.get("pair") or "→"
            source, _, sink = other.partition("→")
            if pair and other == pair:
                counts["same_pair"] += 1
            elif consumer and sink == consumer:
                counts["same_consumer"] += 1
            elif producer and source == producer:
                counts["same_producer"] += 1
            else:
                counts["elsewhere"] += 1
        return counts

    @staticmethod
    def _figure(key, group, name, value, unit, **more):
        return {"key": key, "group": group, "name": name, "value": value,
                "unit": unit, "level": None, "detail": None, "context": [],
                **more}

    @staticmethod
    def _within(begin, end, window):
        return (begin is not None and end is not None
                and begin < window[1] and end > window[0])

    def _observer_kept(self, endpoint):
        """What the captures of an endpoint's observer hold: the time of
        their first and last sample, and how many earlier captures the
        observer deleted when it rotated (the first one kept says so)."""
        if not hasattr(self, "_kept"):
            self._kept = {}
            for capture in self.rows["l3"]:
                times = [
                    projected for projected in (
                        self.project(capture.meta.get("clock_id"),
                                     row.get(name) or 0)[0]
                        for _line_no, row in capture.rows
                        if row.get("kind") == "endpoint_metrics"
                        for name in ("sample_begin_ns", "sample_end_ns")
                        if row.get(name))
                    if projected is not None]
                if not times:
                    continue
                index = (capture.meta.get("rotation") or {}).get("index") or 0
                kept = self._kept.setdefault(
                    self._endpoint_of(capture.meta),
                    {"t0": min(times), "t1": max(times), "deleted": index})
                kept["t0"] = min(kept["t0"], *times)
                kept["t1"] = max(kept["t1"], *times)
                kept["deleted"] = min(kept["deleted"], index)
        return self._kept.get(endpoint)

    def _endpoint_figures(self, endpoint, other, window, around, posting):
        """What one endpoint's sampled sources showed over the samples that
        overlap a window, with the samples around it as context: the figures
        of the request panel, the endpoint's threads and its connections to
        the other endpoint. A sample is as long as the observer's interval:
        its values include everything the endpoint did in it."""
        figures, lengths = [], []
        own = endpoint["id"]
        held = self._observer_kept(own)

        def context(points, value, begin="t0", end="t1"):
            return [
                [point[begin], point[end], value(point)]
                for point in points
                if self._within(point.get(begin), point.get(end), around)
                and value(point) is not None
            ]

        def during(points, begin="t0", end="t1"):
            found = [point for point in points
                     if self._within(point.get(begin), point.get(end), window)]
            lengths.extend(point[end] - point[begin] for point in found)
            return found

        threads = []
        for strip in self.all_thread_strips:
            if strip.get("endpoint") != own:
                continue
            points = [p for p in during(strip["points"])
                      if p["cpu"] is not None]
            if not points:
                continue
            waits = [p["wait_share"] for p in points
                     if p["wait_share"] is not None]
            threads.append({
                "key": strip["key"], "label": strip["label"],
                "process": strip.get("process_role"),
                "posted": strip["key"] in posting,
                "cpu": max(p["cpu"] for p in points),
                "mean": sum(p["cpu"] for p in points) / len(points),
                "wait": max(waits) if waits else None,
                "strip": strip,
            })
        threads.sort(key=lambda t: (-t["posted"], -t["cpu"]))
        for thread in threads:
            if not thread["posted"]:
                continue
            figure = self._figure(
                "posting", "CPU", "thread that posted the transfer",
                thread["cpu"], "cpu", label=thread["label"],
                detail=("waiting for a CPU "
                        f"{round(thread['wait'] * 100)}% of the time"
                        if thread["wait"] is not None else None),
                context=context(thread["strip"]["points"],
                                lambda p: p["cpu"]), scale=1.0)
            if thread["cpu"] >= SATURATED_CPU:
                figure["level"] = "bad"
            elif (thread["wait"] or 0) >= CPU_WAIT_SHARE:
                figure["level"] = "warn"
            figures.append(figure)
            break
        rest = sorted((t for t in threads if not t["posted"]),
                      key=lambda t: -t["cpu"])
        if rest:
            top = rest[0]
            figures.append(self._figure(
                "busiest", "CPU", "busiest other thread", top["cpu"], "cpu",
                label=top["label"], scale=1.0,
                level="bad" if top["cpu"] >= SATURATED_CPU else None,
                context=context(top["strip"]["points"], lambda p: p["cpu"])))
        if threads:
            figures.append(self._figure(
                "cpu_total", "CPU", "all sampled threads together",
                sum(t["mean"] for t in threads), "cpus",
                detail=f"{len(threads)} threads"))
        for series in self.netdev_series:
            if series["endpoint"] != own:
                continue
            points = during(series["points"])
            if not points:
                continue
            peak = max((max(p["rx_bytes_per_s"] or 0, p["tx_bytes_per_s"] or 0)
                        for p in series["points"]), default=0) or 1
            for key, name, column in (
                ("received", "received", "rx_bytes_per_s"),
                ("sent", "sent", "tx_bytes_per_s"),
            ):
                values = [p[column] for p in points if p[column] is not None]
                figures.append(self._figure(
                    f"{series['interface']}_{key}",
                    f"interface {series['interface']}", name,
                    max(values) if values else None, "bytes_per_s",
                    scale=peak, peak=max(
                        (p[column] or 0 for p in series["points"]), default=None),
                    context=context(
                        series["points"], lambda p, column=column: p[column])))
            bad = sum((p.get("errors") or 0) + (p.get("dropped") or 0)
                      for p in points)
            figures.append(self._figure(
                f"{series['interface']}_errors",
                f"interface {series['interface']}", "errors and drops", bad,
                "count",
                level="bad" if bad else None))
        sockets = [
            series for series in self.rtt_series
            if series["endpoint"] == own and not series["listening"]
            and other is not None and series["peer_endpoint"] == other["id"]
        ]
        connections = []
        ticks = {}
        for series in sockets:
            points = during(series["points"], "since", "t")
            moved = [(p["sent_bytes_per_s"] or 0) + (p["received_bytes_per_s"]
                                                    or 0) for p in points]
            rtts = [p["rtt_us"] for p in points if p["rtt_us"] is not None]
            windows = [p["cwnd_segments"] for p in points
                       if p.get("cwnd_segments") is not None]
            if points:
                connections.append({
                    "label": series["label"],
                    "sent_bytes_per_s": max(
                        p["sent_bytes_per_s"] or 0 for p in points),
                    "received_bytes_per_s": max(
                        p["received_bytes_per_s"] or 0 for p in points),
                    "rtt_us": max(rtts) if rtts else None,
                    "retransmits": sum(p["retransmits"] or 0 for p in points),
                    "cwnd_segments": min(windows) if windows else None,
                    "moved": max(moved, default=0),
                    "active": any(moved),
                })
            for point in series["points"]:
                if not self._within(point.get("since"), point.get("t"), around):
                    continue
                # the observer reads all of an endpoint's sockets in one
                # pass: the samples of one pass share a tick
                tick = ticks.setdefault(round(point["t"] / 5e7), {
                    "since": point["since"], "t": point["t"], "rtt_us": None,
                    "retransmits": 0, "bytes_per_s": 0.0})
                tick["since"] = min(tick["since"], point["since"])
                tick["t"] = max(tick["t"], point["t"])
                if point["rtt_us"] is not None:
                    tick["rtt_us"] = max(tick["rtt_us"] or 0, point["rtt_us"])
                tick["retransmits"] += point["retransmits"] or 0
                tick["bytes_per_s"] += ((point["sent_bytes_per_s"] or 0)
                                        + (point["received_bytes_per_s"] or 0))
        passes = [ticks[tick] for tick in sorted(ticks)]
        if connections:
            active = [c for c in connections if c["active"]]
            used = active or connections
            name = "TCP connections to the other endpoint"
            figures.append(self._figure(
                "tcp_bytes", name, "bytes both ways",
                max((p["bytes_per_s"] for p in during(passes, "since", "t")),
                    default=None), "bytes_per_s",
                detail=(f"{len(active)} of {len(connections)} connections "
                        "carried bytes"),
                context=context(passes, lambda p: p["bytes_per_s"],
                                "since", "t")))
            retransmitted = sum(c["retransmits"] for c in connections)
            figures.append(self._figure(
                "tcp_retransmits", name, "retransmitted segments",
                retransmitted, "segments",
                level="bad" if retransmitted else None,
                context=context(passes, lambda p: p["retransmits"],
                                "since", "t")))
            rtts = [c["rtt_us"] for c in used if c["rtt_us"] is not None]
            figures.append(self._figure(
                "tcp_rtt", name, "largest RTT",
                max(rtts) if rtts else None, "us",
                context=context(passes, lambda p: p["rtt_us"], "since", "t")))
            # the congestion window limits the end that sends
            most = max(used, key=lambda c: c["moved"])
            if most["sent_bytes_per_s"] >= most["received_bytes_per_s"]:
                figures.append(self._figure(
                    "tcp_cwnd", name, "congestion window of the busiest "
                    "connection", most["cwnd_segments"], "segments",
                    detail=most["label"].split(" · ")[0]))
        elif (self.rtt_series and other is not None and held is not None
              and window is not None
              and held["t0"] < window[1] and held["t1"] > window[0]):
            figures.append(self._figure(
                "tcp_bytes", "TCP connections to the other endpoint",
                "bytes both ways", None, "bytes_per_s",
                detail="no connection to it was sampled here"))
        irqs, last = [], None
        for point in self.irq_lane:
            if point.get("endpoint_id") != own or point.get("t") is None:
                continue
            if last is not None:
                irqs.append({"t0": last, "t1": point["t"],
                             "net_rx_per_s": point.get("net_rx_per_s")})
            last = point["t"]
        points = [p for p in during(irqs) if p["net_rx_per_s"] is not None]
        if points:
            figures.append(self._figure(
                "softirq", "host", "network receive softirqs",
                max(p["net_rx_per_s"] for p in points), "per_s",
                context=context(irqs, lambda p: p["net_rx_per_s"])))
        for series in self.collector_series:
            if series["endpoint"] != own:
                continue
            spans = [
                {**point, "t0": point["t"] - point["interval_ns"],
                 "t1": point["t"]}
                for point in series["points"]
                if point.get("t") is not None and point.get("interval_ns")
            ]
            names = sorted({name for point in during(spans)
                            for name in point["rates"]})
            for name in names:
                def rate(point, name=name):
                    return (point["rates"].get(name) or {}).get("rate")

                values = [rate(p) for p in during(spans)
                          if rate(p) is not None]
                unit = next(((p["rates"].get(name) or {}).get("unit")
                             for p in spans if name in p["rates"]), None)
                figures.append(self._figure(
                    f"collector:{series['kind']}:{name}",
                    "transport counters · " + " · ".join(
                        series["label"].split(" · ")[1:]), name,
                    max(values) if values else None,
                    "bytes_per_s" if unit == "bytes" else "per_s",
                    context=context(spans, rate)))
        return {
            "id": own, "label": endpoint["label"], "name": endpoint["name"],
            "role": endpoint["role"], "observed": endpoint["observed"],
            "kept": held,
            "figures": figures,
            "sample_ms": (round(self._median(lengths) / 1e6, 1)
                          if lengths else None),
            "threads": [
                {name: thread[name] for name in
                 ("label", "process", "posted", "cpu", "wait")}
                for thread in threads if thread["posted"]
                or thread["cpu"] >= QUIET_CPU
            ][:MAX_THREAD_STRIPS * 2],
            "threads_sampled": len(threads),
            "connections": sorted(connections, key=lambda c: -c["moved"]),
        }

    def _request_findings(self, logical, timing, compare, overlap, ends,
                          window):
        """What stands out in one request, each line from one stated rule
        over the figures the panel shows; nothing here is a cause."""
        found = []

        def say(level, text):
            found.append({"level": level, "text": text})

        def ms(value):
            return (f"{value / 1000:.2f} s" if value >= 1000
                    else f"{value:.1f} ms" if value >= 10 else f"{value:.2f} ms")

        def rate(value):
            return (f"{value:.2f} GB/s" if value >= 1
                    else f"{value * 1000:.0f} MB/s")

        def usec(value):
            return ms(value / 1000) if value >= 1000 else f"{value:.0f} µs"

        if logical["state"] != "completed":
            say("bad", f"The request's transfers are {logical['state']}"
                + (f": {'; '.join(map(str, logical['failures']))}."
                   if logical.get("failures") else "."))
        total = timing["to_first_token_ms"]
        measured = [p for p in timing["phases"] if p["share"] is not None
                    and p["kind"] != "transfer" and not p.get("part")]
        waits = [p for p in measured if p["kind"] == "kv"]
        transfer_ms = sum(p["ms"] for p in timing["phases"]
                          if p["kind"] == "transfer")
        if total and waits:
            wait_ms = sum(p["ms"] for p in waits)
            share = wait_ms / total
            say("bad" if share >= DOMINANT_SHARE else "info",
                f"Waiting for the KV cache is {round(share * 100)}% of the "
                f"time to first token ({ms(wait_ms)} of {ms(total)})"
                + (f"; the transfer itself is {ms(transfer_ms)} of it."
                   if transfer_ms else "."))
            if share < DOMINANT_SHARE and measured:
                top = max(measured, key=lambda p: p["ms"])
                where = ("between the two" if top["side"] == "between"
                         else f"on the {top['side']} side")
                say("info", f"The longest phase is \"{top['name']}\" {where} "
                    f"({ms(top['ms'])}, "
                    f"{round(top['share'] * 100)}%).")
        elif timing["reason"]:
            say("info", f"No phase breakdown: {timing['reason']}.")
        gbs, median = compare["gbs"], compare["pair_median_gbs"]
        if gbs and median and compare["pair_others"] >= 2:
            ratio = median / gbs
            if ratio >= SLOWER_THAN:
                say("warn", f"The transfer ran at {rate(gbs)}, {ratio:.1f}× "
                    f"below the median of its pair's {compare['pair_others']} "
                    f"other transfers ({rate(median)}).")
            else:
                say("info", f"The transfer ran at {rate(gbs)}, in line with "
                    f"its pair's {compare['pair_others']} other transfers "
                    f"(median {rate(median)}).")
        fastest, own = compare["fastest_pair"], compare["pair_all_median_gbs"]
        if fastest and own and fastest["median_gbs"] / own >= SLOWER_THAN:
            where = {"same": "on one host", "different": "on different hosts"}
            hosts = ""
            if compare["hosts"] and fastest["hosts"]:
                hosts = (f" This pair's endpoints are {where[compare['hosts']]}"
                         f", that pair's {where[fastest['hosts']]}.")
            say("warn", f"The pair is slow in this run: its median is "
                f"{rate(own)}, {fastest['median_gbs'] / own:.0f}× below "
                f"{fastest['label']} ({rate(fastest['median_gbs'])})." + hosts)
        figures = {(end["label"], figure["key"]): figure
                   for end in ends for figure in end["figures"]}

        def worst(key):
            values = [(figure["value"], label)
                      for (label, name), figure in figures.items()
                      if name == key and figure["value"] is not None]
            return max(values, default=(None, None))

        retransmitted, _ = worst("tcp_retransmits")
        rtt, _ = worst("tcp_rtt")
        if retransmitted is not None:
            tail = f" (largest RTT {usec(rtt)})." if rtt is not None else "."
            if retransmitted:
                say("bad", f"TCP retransmitted {retransmitted} segments on the "
                    "connections between the two endpoints in the samples "
                    "that overlap the transfer" + tail)
            else:
                say("ok", "No TCP segment was retransmitted between the two "
                    "endpoints in the samples that overlap the transfer" + tail)
        threads = [(figure["value"], figure.get("label"), label)
                   for (label, name), figure in figures.items()
                   if name in ("posting", "busiest")
                   and figure["value"] is not None]
        for cpu, thread, label in sorted(threads, reverse=True):
            if cpu >= SATURATED_CPU:
                say("bad", f"{thread} at {label} used {round(cpu * 100)}% of a "
                    "CPU in a sample that overlaps the transfer: a thread at "
                    "its limit.")
        if threads and max(threads)[0] < SATURATED_CPU:
            cpu, thread, label = max(threads)
            say("ok", "No sampled thread was near a full CPU (the busiest: "
                f"{thread} at {label}, {round(cpu * 100)}%).")
        for (label, name), figure in figures.items():
            if name == "posting" and figure["level"] == "warn":
                say("warn", f"The posting thread at {label} was "
                    f"{figure['detail']}.")
            if name.endswith("_errors") and figure["value"]:
                say("bad", f"{figure['group']} at {label}: {figure['value']} "
                    "errors and drops in the samples that overlap the "
                    "transfer.")
        others = sum(overlap.values())
        if window is not None:
            if others:
                parts = [f"{count} {text}" for count, text in (
                    (overlap["same_pair"], "of the same pair"),
                    (overlap["same_consumer"], "to the same decode engine"),
                    (overlap["same_producer"], "from the same prefill engine"),
                    (overlap["elsewhere"], "between other engines"),
                ) if count]
                say("warn" if overlap["same_pair"] + overlap["same_consumer"]
                    + overlap["same_producer"] else "info",
                    f"{others} other transfer{'s' if others > 1 else ''} "
                    f"in flight during it: {', '.join(parts)}.")
            else:
                say("ok", "No other transfer was in flight during it.")
        if not any(end["observed"] for end in ends):
            say("info", "Threads, interfaces and TCP connections were not "
                "recorded: no endpoint observer (L3) ran at its endpoints.")
        elif window is not None:
            for end in ends:
                kept = end.get("kept")
                if (not end["observed"] or end["sample_ms"] is not None
                        or not kept):
                    continue
                # the observer ran, and none of its samples overlaps the
                # transfer: say what it holds instead
                since = (kept["t0"] - self.window[0]) / 1e9
                until = (kept["t1"] - self.window[0]) / 1e9
                if window[1] <= kept["t0"] and kept["deleted"]:
                    captures = ("1 earlier capture was" if kept["deleted"] == 1
                                else f"{kept['deleted']} earlier captures were")
                    say("info", f"{end['label']}'s observer no longer holds "
                        f"the samples of this transfer: it keeps from "
                        f"{since:.1f} s of the run on ({captures} deleted as "
                        "it rotated).")
                else:
                    say("info", f"No sample of {end['label']}'s observer "
                        f"overlaps this transfer: its samples run from "
                        f"{since:.1f} s to {until:.1f} s of the run.")
            sample = max((end["sample_ms"] or 0 for end in ends), default=0)
            span = (window[1] - window[0]) / 1e6
            if sample > span:
                say("info", f"A sample is {ms(sample)} long and the transfer "
                    f"{ms(span)}: the sampled figures include what else the "
                    "endpoints did in the sample.")
        order = {"bad": 0, "warn": 1, "ok": 2, "info": 3}
        return sorted(found, key=lambda item: order[item["level"]])

    def _request_analysis(self, tag, row, logical):
        """One request explained from its own records: where its time went,
        its transfers next to the run's, what its two endpoints showed while
        they ran, and what stands out."""
        transfers = []
        for transport in row.get("transports", []):
            share = (transport.get("member_shares") or {}).get(tag[1])
            size = share[0] if share else transport.get("bytes")
            count = share[1] if share else transport.get("descriptors")
            transfers.append({
                "key": transport["key"], "t0": transport.get("t0"),
                "t1": transport.get("t1"), "state": transport.get("state"),
                "ms": (round(transport["duration_ns"] / 1e6, 3)
                       if transport.get("duration_ns") else None),
                "mib": None if size is None else round(size / 2 ** 20, 3),
                "descriptors": count,
                "gbs": (round(transport["throughput"] / 1e9, 3)
                        if transport.get("throughput") else None),
                "prep_ms": self._ns_ms(transport.get("prep_to_post_ns")),
                "thread": (f"{transport.get('thread_name') or '?'} "
                           f"({transport['thread']})"
                           if transport.get("thread") is not None else None),
                "batch": bool(transport.get("mooncake")),
            })
        timing = self._request_phases(*tag, transfers)
        spans = [(t["t0"], t["t1"]) for t in transfers
                 if t["t0"] is not None and t["t1"] is not None]
        basis = "transfer"
        if not spans:
            # no measured transfer: the consumer's wait for the KV cache
            spans = [(p["t0"], p["t1"]) for p in timing["phases"]
                     if p["kind"] == "kv"]
            basis = "KV wait"
        window = ((min(s[0] for s in spans), max(s[1] for s in spans))
                  if spans else None)
        pair = logical["pair"]
        own_keys = {t["key"] for t in transfers}
        compare = self._transfer_comparison(pair, own_keys, logical["gbs"])
        overlap = self._transfer_overlap(pair, own_keys, window)
        engines = pair.split("→", 1) if pair and "→" in pair else []
        ends = []
        for engine in engines:
            for endpoint in self.endpoints:
                if engine in endpoint["engines"] and endpoint not in ends:
                    ends.append(endpoint)
        figures = []
        if window is not None:
            lengths = [p["t1"] - p["t0"] for strip in self.all_thread_strips
                       for p in strip["points"][:4] if p["t0"] is not None]
            lengths += [p["t1"] - p["t0"] for series in self.netdev_series
                        for p in series["points"][:4]]
            lengths += [p["interval_ns"] for series in self.collector_series
                        for p in series["points"][:4] if p.get("interval_ns")]
            pad = max(CONTEXT_SAMPLES * (self._median(lengths) or 0),
                      2 * (window[1] - window[0]))
            around = (window[0] - pad, window[1] + pad)
            posting = set(logical["posting_strips"])
            for endpoint in ends:
                other = next((e for e in ends if e is not endpoint), None)
                figures.append({
                    "side": ("prefill" if engines[0] in endpoint["engines"]
                             else "decode"),
                    **self._endpoint_figures(
                        endpoint, other, window, around, posting)})
        else:
            around = None
        # a phase its timeline entry did not name (a transfer, a part of the
        # KV wait) is its side's engine of the pair
        sides = dict(zip(("prefill", "decode"), engines))
        for phase in timing["phases"]:
            engine = phase["engine"] or sides.get(phase["side"])
            if engine:
                phase["label"] = _label_of(engine, self.registry)
        return {
            **timing,
            "transfers": transfers,
            "window": window, "window_basis": basis, "around": around,
            "compare": compare, "overlap": overlap,
            "endpoints": figures,
            "findings": self._request_findings(
                logical, timing, compare, overlap, figures, window),
            "rules": {
                "saturated_cpu": SATURATED_CPU, "cpu_wait": CPU_WAIT_SHARE,
                "dominant_share": DOMINANT_SHARE, "slower_than": SLOWER_THAN,
            },
        }

    def api_records(self, scheduler_process_id, request, occurrence):
        """Every record joined to one logical request; real provenance."""
        tag = (scheduler_process_id, request, occurrence)
        row = self.spine.get(tag)
        if row is None:
            return None
        records = []
        spine = row["spine"]
        source_index = spine.get("source")
        spine_source = self._source_of(source_index)
        window = []
        for transport in row.get("transports", []):
            if transport.get("t0") is not None:
                window.append(transport["t0"])
            if transport.get("t1") is not None:
                window.append(transport["t1"])
        lo, hi = (min(window), max(window)) if window else (None, None)
        attached_processes = {spine_source.get("process_id")}
        for part in row.get("producer", []) + row.get("frontends", []) \
                + row.get("others", []):
            if part.get("source", {}).get("process_id"):
                attached_processes.add(part["source"].get("process_id"))
        for transport in row.get("transports", []):
            if transport.get("process_id"):
                attached_processes.add(transport["process_id"])
        producer_ids = {
            producer["entry"].get("request")
            for producer in row.get("producer", [])
        }
        # A request ID used again is several occurrences in one capture,
        # split by the ID's own bind rows (as the summary splits them): of a
        # process's rows that name the ID, only those of the occurrences
        # attached to this request are its records.
        attached = {spine_source.get("process_id"): {request: {occurrence}}}
        for part in row.get("producer", []) + row.get("frontends", []) \
                + row.get("others", []):
            entry = part.get("entry") or {}
            attached.setdefault(
                (part.get("source") or {}).get("process_id"), {}
            ).setdefault(entry.get("request"), set()).add(
                entry.get("request_occurrence") or 0
            )

        def of_this_occurrence(process_id, names, sequence):
            wanted = attached.get(process_id) or {}
            binds = self._request_binds(process_id)
            for name in names:
                starts = binds.get(name) or ()
                if len(starts) < 2 or name not in wanted:
                    return True  # one occurrence, or none known to tell apart
                index = max(bisect.bisect_right(starts, sequence or 0) - 1, 0)
                if index in wanted[name]:
                    return True
            return False

        # each attached transport's worker generation: the handle's rows
        # from its own bind through retirement in that worker's records
        generation_rows = {}
        for process_id in sorted(p for p in attached_processes if p):
            data = self.l1_rows.get(process_id)
            if not data:
                continue
            bucket = {}
            for event in data["events"]:
                handle = event.get("transfer")
                if not handle:
                    continue
                if event.get("kind") in (
                    "transfer_bind", "prepared", "post_begin", "post_return",
                    "complete_observed", "transfer_retire", "failed",
                ) or SUMMARY._is_member(event):
                    bucket.setdefault(str(handle), []).append(event)
            for transport in row.get("transports", []):
                if transport.get("process_id") != process_id:
                    continue
                handle = transport["key"].rsplit(":", 1)[-1]
                rows_handle = [row for row in bucket.get(handle, [])
                               if not SUMMARY._is_member(row)]
                rows_handle.sort(key=lambda row: row.get("sequence") or 0)
                binds = [
                    row for row in rows_handle
                    if row.get("kind") == "transfer_bind"
                    and row.get("time_ns") == transport.get("prepared_ns")
                ] or [row for row in rows_handle
                      if row.get("kind") == "transfer_bind"]
                if not binds:
                    continue
                begin = rows_handle.index(binds[0])
                generation_rows[(process_id, str(handle))] = set(
                    id(row) for row in rows_handle[begin:]
                )
        batch_handles = {
            str(transport["key"].rsplit(":", 1)[-1])
            for transport in row.get("transports", [])
            if transport.get("mooncake")
        }
        for process_id in sorted(p for p in attached_processes if p):
            data = self.l1_rows.get(process_id)
            if not data:
                continue
            capture = data["capture"]
            for event in data["events"]:
                names = set()
                for ref in ("request_ref", "handoff_ref"):
                    resolved = data["decoder"].resolve(event.get(ref) or 0)
                    if isinstance(resolved, str):
                        names.add(resolved)
                named = names & ({request} | producer_ids)
                match = (
                    bool(named) and of_this_occurrence(
                        process_id, named, event.get("sequence")
                    )
                    or (
                        event.get("kind") == "request_bind"
                        and SUMMARY._is_member(event)
                        and str(event.get("transfer")) in batch_handles
                    )
                    or id(event) in generation_rows.get(
                        (process_id, str(event.get("transfer"))), set()
                    )
                )
                if not match:
                    continue
                line = data["lines"].get(event.get("sequence"))
                projected = self.project(capture.meta.get("clock_id"),
                                         event.get("time_ns"))[0]
                records.append({
                    "layer": "L1",
                    "path": str(capture.path),
                    "line": line,
                    "t": projected,
                    "local_ns": event.get("time_ns"),
                    "clock_id": capture.meta.get("clock_id"),
                    "kind": event.get("kind"),
                    "process_id": process_id,
                    "role": capture.context.get("role"),
                    "resolved": {ref: data["decoder"].resolve(
                        event.get(ref) or 0
                    ) for ref in ("request_ref", "handoff_ref", "peer_ref")},
                    "raw": event,
                })
        for layer, captures in self.rows.items():
            for capture in captures:
                clock = capture.meta.get("clock_id")
                for line_no, event in capture.rows:
                    begin = event.get("sample_begin_ns")
                    if begin is None and event.get("scrape"):
                        begin = event["scrape"].get("begin_ns")
                    end = (event.get("sample_end_ns")
                           or event.get("time_ns"))
                    if end is None and event.get("scrape"):
                        end = event["scrape"].get("end_ns")
                    if begin is None or lo is None:
                        continue
                    one = self.project(clock, begin)[0]
                    two = self.project(clock, end)[0]
                    if one is None or two is None:
                        continue
                    if one > hi or two < lo:
                        continue
                    records.append({
                        "layer": "L3" if layer == "l3" else "L2",
                        "path": str(capture.path),
                        "line": line_no,
                        "t": one,
                        "local_ns": begin,
                        "clock_id": clock,
                        "kind": event.get("kind"),
                        "scope": event.get("scope"),
                        "process_id": capture.process_id,
                        "role": capture.context.get("role"),
                        "candidate_only": True,
                        "raw": event,
                    })
        records.sort(key=lambda r: (r["t"] if r["t"] is not None else 0))
        logical = self._request_row(tag, row)
        return {
            "key": {
                "run": self.index,
                "scheduler_process_id": scheduler_process_id,
                "request": request,
                "occurrence": occurrence,
            },
            "logical": logical,
            "analysis": self._request_analysis(tag, row, logical),
            "records": records,
        }


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class ViewerApp:
    """The parsed runs and the handler's data source."""

    def __init__(self, run_dirs):
        self.run_dirs = [str(d) for d in run_dirs]
        self.runs = []
        for index, run_dir in enumerate(run_dirs):
            try:
                self.runs.append([Run(run_dir, index)])
            except ViewerError as error:
                # which of the runs given, and why it cannot be viewed
                raise ViewerError(f"{run_dir}: {error}") from error

    def run(self, run_index, sub=None):
        return self.runs[run_index][0]


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "kv-viewer/1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, content_type="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, payload):
            self._send(code, json.dumps(
                payload, separators=(",", ":"), allow_nan=False
            ).encode())

        def do_GET(self):
            parsed = urlparse(self.path)
            query = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
            try:
                self._route(parsed.path, query)
            except ViewerError as error:
                self._json(500, {"error": str(error)})
            except (KeyError, TypeError, ValueError) as error:
                self._json(500, {"error": f"{type(error).__name__}: {error}"})

        def _int(self, query, name, default):
            value = query.get(name)
            if value is None:
                return default
            try:
                return int(value)
            except ValueError:
                raise ViewerError(
                    f"{name} must be an integer"
                ) from None

        def _route(self, path, query):
            if path == "/" or path == "/index.html":
                try:
                    body = _PAGE.read_bytes()
                except OSError:
                    self._send(500, b"viewer page missing", "text/plain")
                    return
                self._send(200, body, "text/html")
                return
            run_index = self._int(query, "run", 0)
            if not 0 <= run_index < len(app.runs):
                raise ViewerError(f"no run {run_index}")
            run = app.run(run_index, self._int(query, "sub", None))
            if path == "/api/index":
                self._json(200, {
                    "runs": [
                        {
                            "run": i, "dir": str(app.run_dirs[i]),
                        }
                        for i in range(len(app.run_dirs))
                    ]
                })
            elif path == "/api/run":
                self._json(200, run.api_run())
            elif path == "/api/data":
                self._json(200, run.api_data())
            elif path == "/api/config":
                self._json(200, run.api_config())
            elif path == "/api/capture":
                payload = run.api_capture(query.get("process_id"))
                if payload is None:
                    self._json(404, {"error": "unknown capture"})
                else:
                    self._json(200, payload)
            elif path == "/api/records":
                if not query.get("request"):
                    raise ViewerError(
                        "request, scheduler_process_id and occurrence "
                        "identify the logical request (correction 3: "
                        "process generation in the key)"
                    )
                payload = run.api_records(
                    query.get("scheduler_process_id"),
                    query.get("request"),
                    self._int(query, "occurrence", 0),
                )
                if payload is None:
                    self._json(404, {"error": "unknown logical request"})
                else:
                    self._json(200, payload)
            else:
                self._json(404, {"error": "not found"})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", help="one or more run dirs")
    parser.add_argument("--port", type=int, default=8321)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    try:
        app = ViewerApp(args.run_dirs)
    except ViewerError as error:
        parser.exit(2, f"viewer.py: {error}\n")
    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(app))
    server.daemon_threads = True
    print(f"kv request explorer: http://{args.host}:{args.port}/ "
          f"({len(app.runs)} run dir(s))")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
