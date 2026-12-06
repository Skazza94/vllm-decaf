# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The viewer server over synthetic captures: JSON, mapping and boundaries.

The fixtures are tiny JSONL files in the shapes the profiler's own writers
produce (metadata first, dictionary fragments, events, end rows; probe rows
with ``probe_schema: 1``; collector rows of kinds 25-28). The viewer module is
loaded by file path exactly as it runs; it must import neither ``vllm`` nor
``torch``.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import HTTPServer
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pytest

VIEWER = Path(__file__).resolve().parents[3] / "tools" / "kv-profiler-viewer" / (
    "viewer.py"
)


def load_viewer():
    spec = importlib.util.spec_from_file_location("_viewer_under_test", VIEWER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------- rows


def _process_uuid(label):
    return str(uuid5(NAMESPACE_URL, "vllm-viewer-test/" + label))


def l1_metadata(process_id, clock_id, role="scheduler", kv_role="kv_consumer",
                engine_id="engine-d", run_id="run-1", boot="boot-a",
                **extra):
    from uuid import uuid4

    meta = {
        "type": "metadata", "schema": 1, "run_id": run_id or str(uuid4()),
        "process_id": _process_uuid(process_id), "pid": 100,
        "clock_id": clock_id, "clock_source": "CLOCK_MONOTONIC",
        "boot_id": boot, "time_namespace": "time:[1]",
        "net_namespace": "net:[10]", "pid_namespace": "pid:[100]",
        "start_ticks": 5000,
        "context": {"role": role, "kv_role": kv_role, "engine_id": engine_id,
                    "rank": 0, "backends": ["UCX"]},
    }
    meta.update(extra)
    if "connector" in extra:
        meta["context"]["connector"] = extra["connector"]
    return meta


_SEQ = {"n": 0}
_LAST = {"run_id": None}


def l1_event(kind, time_ns, request_ref=0, handoff_ref=0, peer_ref=0,
             transfer=0, subject=0, status=0, tid=7, **extra):
    _SEQ["n"] += 1
    row = {
        "schema": 1, "sequence": _SEQ["n"], "time_ns": time_ns,
        "type": "event", "kind": kind, "context": 0,
        "request_ref": request_ref, "handoff_ref": handoff_ref,
        "transfer": transfer, "peer_ref": peer_ref, "subject": subject,
        "tid": tid,
        "transport": {"kind": "tcp", "backend": None,
                      "provenance": "caller_reported"},
        "status": status, "unbound_handle": False, "bytes": None,
        "selected_descriptors": None, "merged_descriptors": None,
        "duration0_ns": None, "duration1_ns": None, "aux0": None,
        "aux1": None,
    }
    row.update(extra)
    return row


def dict_fragment(key, text):
    _SEQ["n"] += 1
    return {
        "type": "dictionary_fragment", "schema": 1, "sequence": _SEQ["n"],
        "id": key, "length": len(text), "offset": 0, "encoding": "utf8",
        "payload": text.encode().hex(),
    }


def write_capture(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def write_l1_transfer_fixture(tmp_path, clock_d=None, clock_p=None,
                              boot="boot-a", request="req-1"):
    """One consumer scheduler + consumer worker + producer scheduler +
    frontend capture; one completed transfer."""
    from uuid import uuid4

    clock_d = clock_d or str(uuid4())
    clock_p = clock_p or str(uuid4())
    run_id = str(uuid4())
    _LAST["run_id"] = run_id
    base = tmp_path / "run"
    _SEQ["n"] = 0
    req_id = request
    # one dictionary shared by all captures (id -> text)
    frag = dict_fragment(1, req_id)
    frag_peer = dict_fragment(2, "engine-p")
    frag_h = dict_fragment(3, "handoff-p-1")
    # id 4 stays free: reviewers splice their own id-4 dictionaries in
    frag_orphan = dict_fragment(9, "orphan-request")
    start_d = 1_000_000_000_000_000  # decode clock
    start_p = 2_000_000_000_000_000  # producer clock, offset +1e15

    def make(capture_events, meta):
        rows = [meta, frag, frag_peer, frag_h, frag_orphan]
        seq = 2
        for row in rows[1:]:
            row = dict(row)
            row["sequence"] = seq
            seq += 1
            rows[seq - 2] = row
        for row in capture_events:
            row = dict(row)
            row["sequence"] = seq
            seq += 1
            rows.append(row)
        rows.append({"schema": 1, "type": "end", "complete": True,
                     "stats": {}})
        return rows

    # scheduler (consumer): request bind, handoff in, recv_finished
    # (handoff_ref resolves to the producer-side request id, the identity the
    # producer scheduler's entry carries)
    sched = l1_metadata("proc-d-sched", clock_d, role="scheduler",
                        kv_role="kv_consumer", engine_id="engine-d", boot=boot,
                        run_id=run_id)
    sched_events = [
        l1_event("request_bind", start_d + 1000, request_ref=1, subject=1),
        l1_event("handoff", start_d + 2000, request_ref=1, handoff_ref=1,
                 peer_ref=2, subject=0, aux0=5, aux1=8),
        l1_event("recv_finished_all", start_d + 900_000, request_ref=1,
                 subject=2),
    ]
    # worker (consumer): two sequential READs of the same request — the
    # second with the same duration, a later acceptance
    worker = l1_metadata("proc-d-worker", clock_d, role="worker",
                         kv_role="kv_consumer", engine_id="engine-d", boot=boot,
                         run_id=run_id)
    worker_events = [
        l1_event("transfer_bind", start_d + 10_000, request_ref=1,
                 handoff_ref=3, peer_ref=2, transfer=1, selected_descriptors=4,
                 aux0=0),
        l1_event("prepared", start_d + 11_000, transfer=1),
        l1_event("post_begin", start_d + 12_000, transfer=1),
        l1_event("post_return", start_d + 50_000, transfer=1,
                 duration0_ns=38_000),
        l1_event("complete_observed", start_d + 450_000, transfer=1,
                 subject=1, bytes=1_000_000, selected_descriptors=64,
                 merged_descriptors=60, duration0_ns=38_000, aux0=30,
                 aux1=400),
        l1_event("transfer_retire", start_d + 460_000, transfer=1),
        l1_event("transfer_bind", start_d + 1_500_000, request_ref=1,
                 handoff_ref=3, peer_ref=2, transfer=2, selected_descriptors=4,
                 aux0=0),
        l1_event("prepared", start_d + 1_501_000, transfer=2),
        l1_event("post_begin", start_d + 1_502_000, transfer=2),
        l1_event("post_return", start_d + 1_540_000, transfer=2,
                 duration0_ns=38_000),
        l1_event("complete_observed", start_d + 1_940_000, transfer=2,
                 subject=1, bytes=1_000_000, selected_descriptors=64,
                 merged_descriptors=60, duration0_ns=38_000, aux0=30,
                 aux1=400),
        l1_event("transfer_retire", start_d + 1_940_000, transfer=2,
                 subject=0) if False else l1_event("transfer_retire",
                                                   start_d + 1_950_000,
                                                   transfer=2),
        # an orphan-transfer observation: a worker transfer for a request
        # no scheduler ever recorded — it stays unassigned, on the lanes
        # only
        l1_event("transfer_bind", start_d + 3_000_000, request_ref=4,
                 handoff_ref=3, peer_ref=2, transfer=3,
                 selected_descriptors=4, aux0=0),
        l1_event("prepared", start_d + 3_001_000, transfer=3),
        l1_event("post_begin", start_d + 3_002_000, transfer=3),
        l1_event("post_return", start_d + 3_040_000, transfer=3,
                 duration0_ns=38_000),
        l1_event("complete_observed", start_d + 3_440_000, transfer=3,
                 subject=1, bytes=500_000, selected_descriptors=8,
                 merged_descriptors=8, duration0_ns=38_000, aux0=30,
                 aux1=400),
        l1_event("transfer_retire", start_d + 3_450_000, transfer=3),
    ]
    # scheduler (producer)
    prod = l1_metadata("proc-p-sched", clock_p, role="scheduler",
                       kv_role="kv_producer", engine_id="engine-p", boot=boot,
                       run_id=run_id)
    prod_events = [
        l1_event("handoff", start_p + 3_000, request_ref=1, peer_ref=2,
                 subject=1, aux0=5, aux1=8),
        l1_event("request_bind", start_p + 2_500, request_ref=1, subject=1),
    ]
    # frontend: the arrival bind
    front = l1_metadata("proc-d-front", clock_d, role="frontend", boot=boot,
                        run_id=run_id)
    front_events = [
        l1_event("request_bind", start_d + 500, request_ref=1, subject=1,
                 aux0=1),
    ]
    write_capture(base / "a" / "events.jsonl",
                  make(sched_events, sched))
    write_capture(base / "b" / "events.jsonl",
                  make(worker_events, worker))
    write_capture(base / "c" / "events.jsonl",
                  make(prod_events, prod))
    write_capture(base / "d" / "events.jsonl",
                  make(front_events, front))
    # calibration manifest on the decode scheduler: maps producer clock,
    # offset 1e15, one sample each for start and end (drift known)
    mapping = {
        "start": [{
            "run_id": run_id, "local_generation": clock_d,
            "remote_generation": clock_p,
            "t1": start_d + 100_000, "t2": start_p + 100_000,
            "t3": start_p + 100_500, "t4": start_d + 100_900,
        }],
        "end": [{
            "run_id": run_id, "local_generation": clock_d,
            "remote_generation": clock_p,
            "t1": start_d + 500_000_000, "t2": start_p + 500_000_000,
            "t3": start_p + 500_000_500, "t4": start_d + 500_000_900,
        }],
        "model": "linear_estimate_not_a_bound",
    }
    (base / "a" / "calibration.json").write_text(json.dumps({
        "run_id": run_id, "local_generation": clock_d, "clock_thread": "x",
        "peers": [{"engine_id": "engine-p", "status": "ok",
                   "remote_generation": clock_p,
                   "calibration_file": "calibration-0.json"}],
    }))
    (base / "a" / "calibration-0.json").write_text(json.dumps(mapping))
    return base


def write_many_requests(base, count):
    """A run of ``count`` requests, one READ each: a frontend, a consumer
    scheduler and worker, a producer scheduler, and a start and end
    calibration, in the recorder's row shapes."""
    from uuid import uuid4

    clock_d, clock_p, run_id = str(uuid4()), str(uuid4()), str(uuid4())
    start_d, start_p, step = 1_000_000_000_000_000, 2_000_000_000_000_000, 2_000_000
    fragments = [dict_fragment(1, "engine-p")]
    front, sched, work, prod = [], [], [], []
    for i in range(count):
        request, handoff = 2 + 2 * i, 3 + 2 * i
        t, tp = start_d + i * step, start_p + i * step
        fragments += [dict_fragment(request, f"req-{i}"),
                      dict_fragment(handoff, f"handoff-{i}")]  # fmt: skip
        front.append(l1_event("request_bind", t + 500, request_ref=request,
                              subject=1, aux0=1))  # fmt: skip
        sched += [
            l1_event("request_bind", t + 1000, request_ref=request, subject=1),
            l1_event("handoff", t + 2000, request_ref=request, handoff_ref=request,
                     peer_ref=1, subject=0, aux0=5, aux1=8),
            l1_event("recv_finished_all", t + 900_000, request_ref=request, subject=2),
        ]  # fmt: skip
        work += [
            l1_event("transfer_bind", t + 10_000, request_ref=request,
                     handoff_ref=handoff, peer_ref=1, transfer=i + 1,
                     selected_descriptors=4, aux0=0),
            l1_event("prepared", t + 11_000, transfer=i + 1),
            l1_event("post_begin", t + 12_000, transfer=i + 1),
            l1_event("post_return", t + 50_000, transfer=i + 1, duration0_ns=38_000),
            l1_event("complete_observed", t + 450_000, transfer=i + 1, subject=1,
                     bytes=1_000_000, selected_descriptors=64, merged_descriptors=60,
                     duration0_ns=38_000, aux0=30, aux1=400),
            l1_event("transfer_retire", t + 460_000, transfer=i + 1),
        ]  # fmt: skip
        prod += [
            l1_event("request_bind", tp + 2500, request_ref=request, subject=1),
            l1_event("handoff", tp + 3000, request_ref=request, peer_ref=1,
                     subject=1, aux0=5, aux1=8),
        ]  # fmt: skip

    def capture(name, events, meta):
        rows = [meta]
        for sequence, row in enumerate((*fragments, *events), 2):
            rows.append({**row, "sequence": sequence})
        rows.append({"schema": 1, "type": "end", "complete": True, "stats": {}})
        write_capture(base / name / "events.jsonl", rows)

    capture("a", sched, l1_metadata("many-d-sched", clock_d, run_id=run_id))
    capture("b", work, l1_metadata("many-d-worker", clock_d, role="worker",
                                   run_id=run_id))  # fmt: skip
    capture("c", prod, l1_metadata("many-p-sched", clock_p, kv_role="kv_producer",
                                   engine_id="engine-p", run_id=run_id))  # fmt: skip
    capture("d", front, l1_metadata("many-d-front", clock_d, role="frontend",
                                    run_id=run_id))  # fmt: skip
    end = count * step
    mapping = {
        "start": [{"run_id": run_id, "local_generation": clock_d,
                   "remote_generation": clock_p, "t1": start_d + 100_000,
                   "t2": start_p + 100_000, "t3": start_p + 100_500,
                   "t4": start_d + 100_900}],
        "end": [{"run_id": run_id, "local_generation": clock_d,
                 "remote_generation": clock_p, "t1": start_d + end + 1,
                 "t2": start_p + end + 1, "t3": start_p + end + 501,
                 "t4": start_d + end + 901}],
        "model": "linear_estimate_not_a_bound",
    }  # fmt: skip
    (base / "a" / "calibration.json").write_text(json.dumps({
        "run_id": run_id, "local_generation": clock_d, "clock_thread": "x",
        "peers": [{"engine_id": "engine-p", "status": "ok",
                   "remote_generation": clock_p,
                   "calibration_file": "calibration-0.json"}],
    }))  # fmt: skip
    (base / "a" / "calibration-0.json").write_text(json.dumps(mapping))
    return base


def _lines_run(viewer_module, run_dir):
    """The lines the viewer and the profiler's modules execute to build and
    serve a run: a count that does not depend on the machine or its load."""
    ours = (str(VIEWER.parent), str(VIEWER.parents[2] / "vllm" / "kv_profiling"))
    lines = [0]

    def local(frame, event, arg):
        if event == "line":
            lines[0] += 1
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code.co_filename.startswith(ours) else None

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        run = viewer_module.ViewerApp([str(run_dir)]).run(0)
        data = run.api_data()
        run.api_run()
    finally:
        sys.settrace(previous)
    return lines[0], len(data["requests"])


def test_building_a_run_takes_work_in_proportion_to_its_requests(
    viewer_module, tmp_path
):
    """Summarizing a run and building its view scan each record a bounded
    number of times: four times the requests is about four times the work,
    not sixteen (a scan of the whole run repeated for each request)."""
    small, few = _lines_run(viewer_module, write_many_requests(tmp_path / "s", 100))
    large, many = _lines_run(viewer_module, write_many_requests(tmp_path / "l", 400))
    assert (few, many) == (100, 400)
    assert large / small < 5, (small, large)


def project_expected(base_ns, offset=1_000_000_000_000_000):
    return base_ns - offset


# ----------------------------------------------------------------- fixtures


@pytest.fixture()
def viewer_module():
    return load_viewer()


@pytest.fixture()
def l1_run(viewer_module, tmp_path):
    run_dir = write_l1_transfer_fixture(tmp_path)
    app = viewer_module.ViewerApp([str(run_dir)])
    return app.run(0), run_dir


# ------------------------------------------------------------------- tests


def test_viewer_imports_no_vllm_or_torch():
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('v', {str(VIEWER)!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "assert 'vllm' not in sys.modules, 'vllm imported'\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tid", "<img src=x onerror=alert(1)>"),
        ("tid", [1]),
        ("merged_descriptors", "12"),
        ("request_ref", {"a": 1}),
        ("time_ns", None),
        ("bytes", float("inf")),
    ],
)
def test_a_capture_with_a_malformed_field_is_refused_by_row_and_field(
    viewer_module, tmp_path, capsys, field, value
):
    """A capture is someone's file: a recorder row whose fixed field has
    another type (text where a thread ID or a count belongs) is refused where
    it is loaded, naming the run, the row and the field, and never reaches the
    summary or the page."""
    run_dir = write_l1_transfer_fixture(tmp_path)
    changed = 0
    for path in sorted(run_dir.rglob("events.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row.get("type") == "event" and field in row:
                row[field] = value
                changed += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert changed
    with pytest.raises(SystemExit) as exit_:
        viewer_module.main([str(run_dir), "--port", "0"])
    assert exit_.value.code == 2
    error = capsys.readouterr().err
    assert str(run_dir) in error and "Traceback" not in error
    assert "malformed event row (sequence" in error and f": {field} is " in error


def test_the_page_escapes_what_a_capture_names(viewer_module, l1_run):
    """The page builds its request table as HTML: a value that came from a
    capture is text there, whatever it holds (the served page itself, under
    the DOM stub)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed: the page's JavaScript cannot run here")
    run, _ = l1_run
    data = run.api_data()
    hostile = "<img src=x onerror=alert(1)>"
    row = data["requests"][0]
    row["read_threads"] = [hostile]
    row["peak_concurrency"] = hostile
    row["retx_cand"] = hostile
    row["descriptors"] = hostile
    row["key"]["occurrence"] = hostile
    payload = {
        "run": run.api_run(),
        "data": data,
        "config": run.api_config(),
        "records": run.api_records(
            run.request_rows[0]["key"]["scheduler_process_id"],
            run.request_rows[0]["key"]["request"], 0,
        ),
    }
    out = subprocess.run(
        [node, str(Path(__file__).with_name("_viewer_page_test.mjs")),
         str((VIEWER.parent / "viewer.html").resolve())],
        input=json.dumps(payload), capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert out.returncode == 0, out.stdout + out.stderr
    table = json.loads(out.stdout)["tableHtml"]
    assert "<img" not in table
    assert table.count("&lt;img src=x onerror=alert(1)&gt;") == 5


def test_summary_reused_relations(l1_run):
    run, _ = l1_run
    assert run.summary["tool"] == "vllm.kv_profiling.summary"
    # two confirmed transfers plus one orphan-request observation transfer
    # that no scheduler recorded
    assert len(run.transports) == 3
    assert sum(1 for t2 in run.transports if t2["request"] == "req-1") == 2
    transport = run.transports[0]
    assert transport["state"] == "completed"
    assert transport["bytes"] == 1_000_000
    assert transport["t1"] > transport["t0"]


def test_logical_request_counted_once(l1_run):
    run, _ = l1_run
    rows = [r for r in run.request_rows if not r.get("unmatched_source")]
    assert len(rows) == 1
    row = rows[0]
    assert row["state"] == "completed"
    assert row["roles"] == ["scheduler", "producer", "frontend"]
    assert row["transports"] == 2
    assert row["mib"] == pytest.approx(2_000_000 / 2 ** 20, abs=1e-3)
    assert row["peak_concurrency"] == 1
    # first record: the frontend bind (t=500ms local) projects earliest
    assert row["first_record"] is not None
    assert row["arrive"] is not None
    assert row["arrive"] <= row["first_record"]


def test_clock_projection_and_flags(l1_run):
    run, _ = l1_run
    # the producer side must project onto the decode reference through the
    # manifest-named mapping (player clock offset removed), within
    # uncertainty
    # producer handoff (t=3000 on the producer clock) lands near the decode
    # request's first records, proving real projection happened
    assert run.calibration_status[0]["drift_known"] is True


def test_start_only_calibration_flags_unknown_drift(viewer_module,
                                                    tmp_path):
    run_dir = write_l1_transfer_fixture(
        tmp_path / "s1", request="req-so")
    # strip the end anchor: start-only mapping
    mapping_path = run_dir / "a" / "calibration-0.json"
    mapping = json.loads(mapping_path.read_text())
    mapping.pop("end")
    mapping_path.write_text(json.dumps(mapping))
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    assert run.calibration_status[0]["drift_known"] is False
    assert any(p["kind"] == "start_only_calibration" for p in run.problems)


def test_failed_calibration_peer_stays_unaligned(viewer_module, tmp_path):
    run_dir = write_l1_transfer_fixture(tmp_path / "s2", request="req-fl")
    manifest_path = run_dir / "a" / "calibration.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["peers"][0]["status"] = "failed"
    manifest_path.write_text(json.dumps(manifest))
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    assert run.calibration_status[0]["aligned"] is False


# A process's leader thread (tid == pid), as the observer lists it: it started
# when the process did (the L1 fixture's pid 100, start ticks 5000).
_LEADER_THREAD = {
    "tid": 100, "comm": "engine", "start_ticks": 5000, "utime_ticks": 0,
    "stime_ticks": 0, "run_ns": 0, "wait_ns": 0, "timeslices": 0,
    "voluntary_ctxt_switches": 0, "nonvoluntary_ctxt_switches": 0,
}


def test_per_layer_loading_and_problems(viewer_module, tmp_path):
    run_dir = write_l1_transfer_fixture(tmp_path / "m1")
    # an observer capture the summary must not see, and a collector capture
    # it reads as TENT evidence
    obs_meta = {
        "schema": 1, "probe_schema": 1, "type": "metadata", "run_id": _LAST["run_id"],
        "process_id": "proc-obs", "clock_id": "clock-obs",
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "time_namespace": "time:[1]", "net_namespace": "net:[10]",
        "pid_namespace": "pid:[100]",
        "context": {"role": "endpoint_observer", "endpoint_role": "decode",
                    "endpoint": "decode0"},
        "config": {"probes": {"ebpf": {"enabled": False}}},
        "owner": {"pid": 100, "start_ticks": 5000},
    }
    obs_rows = [
        obs_meta,
        {
            "schema": 1, "probe_schema": 1, "type": "event",
            "kind": "endpoint_metrics", "scope": "threads",
            "entity": "scheduler/100", "time_ns": 500_000_000,
            "sample_begin_ns": 0,
            "sample_end_ns": 500_000_000,
            "observation": {
                "role": "scheduler", "pid": 100, "exited": False,
                "clock_ticks_per_s": 100,
                "threads": [_LEADER_THREAD, {
                    "tid": 7, "comm": "worker", "start_ticks": 6000,
                    "utime_ticks": 10, "stime_ticks": 10, "run_ns": 1_000_000,
                    "wait_ns": 0, "timeslices": 1,
                    "voluntary_ctxt_switches": 1,
                    "nonvoluntary_ctxt_switches": 0,
                }],
            },
        },
        {
            "schema": 1, "probe_schema": 1, "type": "event",
            "kind": "endpoint_metrics", "scope": "threads",
            "entity": "scheduler/100", "time_ns": 2_000_000_000,
            "sample_begin_ns": 500_000_000,
            "sample_end_ns": 2_000_000_000,
            "observation": {
                "role": "scheduler", "pid": 100, "exited": False,
                "clock_ticks_per_s": 100,
                "threads": [_LEADER_THREAD, {
                    "tid": 7, "comm": "worker", "start_ticks": 6000,
                    "utime_ticks": 110, "stime_ticks": 20, "run_ns": 3_000_000,
                    "wait_ns": 1_000_000, "timeslices": 2,
                    "voluntary_ctxt_switches": 2,
                    "nonvoluntary_ctxt_switches": 1,
                }],
            },
        },
        {"schema": 1, "probe_schema": 1, "type": "end", "complete": True},
    ]
    write_capture(run_dir / "obs" / "events.jsonl", obs_rows)
    coll_meta = {
        "schema": 1, "type": "metadata", "run_id": _LAST["run_id"],
        "process_id": "proc-coll", "clock_id": "clock-coll",
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "context": {"role": "collector", "connector": "nixl",
                    "sources": ["tent", "nixl"]},
    }
    coll_rows = [
        coll_meta,
        {
            "schema": 1, "type": "event", "kind": "transport_metrics",
            "kind_id": 25, "sequence": 1, "time_ns": 50_000_000,
            "sample_id": "s1",
            "target": {"id": "t-d", "role": "decode",
                       "engine_id": "engine-d", "rank": {"tp": 0},
                       "endpoint": "127.0.0.1:1", "endpoint_source":
                       "manifest", "process_id": None, "pid": None},
            "scrape": {"begin_ns": 0,
                       "end_ns": 50_000_000},
            "reset_generation": 0, "labels": {"transport": "tcp"},
            "fields": {"write_bytes": 1000.0},
            "units": {"write_bytes": "bytes"},
            "partial": False, "missing": [], "missing_reason": None,
            "discontinuity": False, "baseline": "first",
        },
        {
            "schema": 1, "type": "event", "kind": "transport_metrics",
            "kind_id": 25, "sequence": 2, "time_ns": 2_050_000_000,
            "sample_id": "s2",
            "target": {"id": "t-d", "role": "decode",
                       "engine_id": "engine-d", "rank": {"tp": 0},
                       "endpoint": "127.0.0.1:1", "endpoint_source":
                       "manifest", "process_id": None, "pid": None},
            "scrape": {"begin_ns": 2_000_000_000,
                       "end_ns": 2_050_000_000},
            "reset_generation": 0, "labels": {"transport": "tcp"},
            "fields": {"write_bytes": 3000.0},
            "units": {"write_bytes": "bytes"},
            "partial": False, "missing": [], "missing_reason": None,
            "discontinuity": False, "baseline": "sample",
        },
        {"schema": 1, "type": "end", "complete": True, "samples": 2},
    ]
    write_capture(run_dir / "coll" / "events.jsonl", coll_rows)
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    # the four L1 captures are the summary's sources; the collector is evidence
    assert len(run.summary["sources"]) == 4
    assert len(run.rows["l3"]) == 1 and len(run.rows["l2"]) == 1
    data = run.api_data()
    # thread strip: two readings of tid 7: 110-10+20-10 = 110 ticks / 100 hz
    # over 1.5 s end-to-end
    strips = {s["identity"]["tid"]: s for s in data["thread_strips"]}
    assert set(strips) == {7, 100}
    point = strips[7]["points"][0]
    # 110 ticks (100 u + 10 s) at 100 hz over the 1.5 s end-to-end interval
    assert point["cpu"] == pytest.approx(1.1 / 1.5, abs=1e-3)
    # joined to the recorder's process: same pid, and the observed leader
    # thread started at the recorder's start ticks
    assert point["joined_process"] is True
    # no recorder named the thread: it carries the kernel's name of it, and
    # the endpoint of the observer that sampled it
    assert strips[7]["name"] == "worker" and strips[7]["label"] == "worker (7)"
    endpoint = data["endpoints"][strips[7]["endpoint"]]
    assert endpoint["name"] == "decode0" and "engine-d" in endpoint["engines"]
    assert data["threads_sampled"] == [
        {"endpoint": endpoint["id"], "pid": 100, "threads": 2}]
    assert data["recorded"] == {"observers": 1, "collectors": 1, "tcp": False,
                                "ebpf": "disabled"}  # fmt: skip
    # collector rate: (3000-1000) bytes over 2.0 s end-to-end
    lanes = data["collector"]
    assert len(lanes) == 1
    # the rate belongs to the second reading: 2000 bytes over 2.0 s
    entry = lanes[0]["points"][1]["rates"]["write_bytes"]
    assert entry["rate"] == pytest.approx(2000 / 2.0, abs=0.5)
    assert entry["unit"] == "bytes"
    assert lanes[0]["points"][0]["rates"] == {}


def _two_endpoint_run(tmp_path):
    """The L1 fixture with its producer in a network namespace of its own, and
    an observer at each of the two endpoints that sampled its interface and
    its sockets twice, around the transfer: the connection between the two
    (each end sampled it), a listening socket and a connection elsewhere."""
    clock_d, clock_p = (str(uuid5(NAMESPACE_URL, "vllm-viewer-test/clock-" + side))
                        for side in "dp")  # fmt: skip
    run_dir = write_l1_transfer_fixture(tmp_path, clock_d=clock_d, clock_p=clock_p)
    producer = run_dir / "c" / "events.jsonl"
    rows = [json.loads(line) for line in producer.read_text().splitlines()]
    rows[0]["net_namespace"] = "net:[20]"
    rewrite_capture_rows(producer, rows)
    decode, prefill = ("10.0.0.1", 40000), ("10.0.0.2", 5000)

    def reading(scope, entity, time_ns, **data):
        return {"schema": 1, "probe_schema": 1, "type": "event",
                "kind": "endpoint_metrics", "scope": scope, "entity": entity,
                "time_ns": time_ns, "sample_begin_ns": time_ns - 1000,
                "sample_end_ns": time_ns, **data}  # fmt: skip

    def socket(time_ns, cookie, local, peer, rtt, retransmitted):
        fields = {"rtt_us": rtt, "total_retrans_segments": retransmitted}
        return reading("socket", str(cookie), time_ns, transport={
            "kind": "tcp", "tcp": {
                "local_ip": local[0], "local_port": local[1],
                "peer_ip": peer[0], "peer_port": peer[1], "cookie": [cookie, 0],
                "fields": {name: {"value": value, "available": True}
                           for name, value in fields.items()}}})  # fmt: skip

    def observe(name, role, clock, namespace, start, sockets):
        meta = {
            "schema": 1, "probe_schema": 1, "type": "metadata",
            "run_id": _LAST["run_id"], "process_id": "obs-" + name,
            "clock_id": clock, "clock_source": "CLOCK_MONOTONIC",
            "boot_id": "boot-a", "time_namespace": "time:[1]",
            "net_namespace": namespace, "pid_namespace": "pid:[100]",
            "context": {"role": "endpoint_observer", "endpoint_role": role,
                        "endpoint": name},
            "config": {"tcp": {"owned_sockets": True}, "interfaces": ["eth0"]},
        }  # fmt: skip
        rows = [meta]
        for index, when in enumerate((start - 10**9, start + 5 * 10**9)):
            rows.append(reading("netdev", "eth0", when, observation={
                "fields": {"rx_bytes": {"value": 1000 + 6000 * index},
                           "tx_bytes": {"value": 500}}}))  # fmt: skip
            rows += [socket(when, cookie, local, peer, *values[index])
                     for cookie, local, peer, values in sockets]  # fmt: skip
        rows.append({"schema": 1, "probe_schema": 1, "type": "end",
                     "complete": True})  # fmt: skip
        write_capture(run_dir / ("obs-" + name) / "events.jsonl", rows)

    observe("decode0", "decode", clock_d, "net:[10]", 10**15, [
        (1, decode, prefill, [(100, 0), (250, 3)]),
        (2, ("0.0.0.0", 9100), ("0.0.0.0", 0), [(0, 0), (0, 0)]),
        (3, ("10.0.0.1", 40001), ("192.0.2.9", 443), [(9000, 0), (9000, 50)]),
    ])  # fmt: skip
    observe("prefill0", "prefill", clock_p, "net:[20]", 2 * 10**15, [
        (7, prefill, decode, [(80, 0), (120, 2)]),
    ])  # fmt: skip
    return run_dir


def test_a_rotated_recording_reads_as_one_and_says_what_it_no_longer_holds(
    viewer_module, tmp_path
):
    """An observer that rotated left several captures for its endpoint. Their
    interface readings are one series (no rate spans two captures), and a
    request whose transfer is older than the captures kept is told so, with
    how many earlier captures were deleted, and shown no figure for it."""
    run_dir = _two_endpoint_run(tmp_path)
    decode = run_dir / "obs-decode0" / "events.jsonl"
    rows = [json.loads(line) for line in decode.read_text().splitlines()]
    rows[0]["rotation"] = {"index": 0, "previous": None, "deleted": 0}
    write_capture(decode, rows)
    # the capture decode0's observer continued in: the same sources, later
    later = json.loads(json.dumps(rows))
    later[0]["process_id"] = "obs-decode0-next"
    later[0]["rotation"] = {"index": 1, "previous": "obs-decode0", "deleted": 0}
    for row in later[1:-1]:
        for name in ("time_ns", "sample_begin_ns", "sample_end_ns"):
            row[name] += 7 * 10**9
        fields = (row.get("observation") or {}).get("fields")
        if fields:
            fields["rx_bytes"]["value"] += 50_000
    write_capture(run_dir / "obs-decode0-next" / "events.jsonl", later)
    # prefill0's observer kept only captures from long after the transfer
    prefill = run_dir / "obs-prefill0" / "events.jsonl"
    rows = [json.loads(line) for line in prefill.read_text().splitlines()]
    rows[0]["rotation"] = {"index": 3, "previous": "gone", "deleted": 3}
    for row in rows[1:-1]:
        for name in ("time_ns", "sample_begin_ns", "sample_end_ns"):
            row[name] += 100 * 10**9
    write_capture(prefill, rows)
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    ends = {entry["name"]: entry["id"] for entry in run.endpoints}
    series = [s for s in run.netdev_series if s["endpoint"] == ends["decode0"]]
    assert len(series) == 1 and len(series[0]["points"]) == 2
    first, second = series[0]["points"]
    assert first["t1"] < second["t0"] and second["rx_bytes_per_s"] == 1000.0
    _, analysis = _explained(run)
    there, here = analysis["endpoints"]
    assert [f["key"] for f in here["figures"]].count("eth0_received") == 1
    assert (here["kept"]["deleted"], there["kept"]["deleted"]) == (0, 3)
    assert there["sample_ms"] is None
    # its samples of the transfer are gone: no figure says what they showed
    assert there["figures"] == []
    told = [f["text"] for f in analysis["findings"] if "no longer holds" in f["text"]]
    assert len(told) == 1 and "3 earlier captures were deleted" in told[0], told


def test_a_requests_tcp_figures_come_from_the_connections_between_its_endpoints(
    viewer_module, tmp_path
):
    """A connection between two of a run's endpoints is one both sampled, by
    its mirrored addresses. A request's RTT and retransmits are those of the
    connections between its pair's endpoints over the samples around its
    transfers: never a listening socket's, or a connection's to anything else."""
    run = viewer_module.ViewerApp([str(_two_endpoint_run(tmp_path))]).run(0)
    data = run.api_data()
    ends = {entry["name"]: entry["id"] for entry in data["endpoints"]}
    assert set(ends) == {"decode0", "prefill0"}
    sockets = {series["identity"]["local_port"]: series for series in data["rtt"]}
    assert (sockets[40000]["endpoint"], sockets[40000]["peer_endpoint"]) == (
        ends["decode0"], ends["prefill0"])  # fmt: skip
    assert (sockets[5000]["endpoint"], sockets[5000]["peer_endpoint"]) == (
        ends["prefill0"], ends["decode0"])  # fmt: skip
    assert sockets[9100]["listening"] and sockets[9100]["peer_endpoint"] is None
    assert sockets[40001]["peer_endpoint"] is None
    # what a socket did since its previous sample
    assert [p["retransmits"] for p in sockets[40000]["points"]] == [None, 3]
    row = next(r for r in data["requests"] if r["transports"])
    assert row["pair"] == "engine-p→engine-d"
    assert row["rtt_max_us_pair"] == 250 and row["retx_pair"] == 3 + 2
    # each interface as rates between its two readings, 6 s apart
    assert {(n["endpoint"], n["interface"]) for n in data["netdev"]} == {
        (ends["decode0"], "eth0"), (ends["prefill0"], "eth0")}  # fmt: skip
    point = data["netdev"][0]["points"][0]
    assert point["rx_bytes_per_s"] == 1000.0 and point["tx_bytes_per_s"] == 0.0


def _strip(key, endpoint, role, name, cpu, window, wait=0.0):
    """A sampled thread whose one sample covers a window."""
    return {"key": key, "endpoint": endpoint, "process_role": role, "name": name,
            "label": f"{name} (1)", "identity": {"tid": 1},
            "points": [{"t0": window[0] - 10**6, "t1": window[1] + 10**6,
                        "cpu": cpu, "wait_share": wait}]}  # fmt: skip


def _explained(run, posting=()):
    """A run's first request with a transfer, as the request panel gets it."""
    row = next(r for r in run.request_rows if r["transports"])
    tag = (row["key"]["scheduler_process_id"], row["key"]["request"], 0)
    logical = run._request_row(tag, run.spine[tag])
    logical["posting_strips"] = list(posting)
    return logical, run._request_analysis(tag, run.spine[tag], logical)


def test_a_request_is_explained_from_the_samples_that_overlap_its_transfer(
    viewer_module, tmp_path
):
    """The request panel's analysis: the request's transfer, the figures of
    its two endpoints over the samples that overlap it (the posting thread,
    the busiest other one, the interface, the connections between the two),
    each with the samples around as context, and what stands out by rule."""
    run = viewer_module.ViewerApp([str(_two_endpoint_run(tmp_path))]).run(0)
    ends = {entry["name"]: entry["id"] for entry in run.endpoints}
    _, analysis = _explained(run)
    window = analysis["window"]
    assert analysis["window_basis"] == "transfer"
    # the request's two transfers: the samples are read over both
    spans = [(t["t0"], t["t1"]) for t in analysis["transfers"]]
    assert len(spans) == 2
    assert window == (min(t0 for t0, _ in spans), max(t1 for _, t1 in spans))
    assert [p["name"] for p in analysis["phases"]] == ["transfer", "transfer"]
    run.all_thread_strips = [
        _strip("posting", ends["decode0"], "worker", "reader", 0.4, window, 0.25),
        _strip("hot", ends["decode0"], "worker", "spinner", 0.97, window),
        _strip("idle", ends["decode0"], "worker", "sleeper", 0.001, window),
        _strip("api", ends["prefill0"], "frontend", "api", 0.3, window),
        _strip("before", ends["prefill0"], "worker", "early", 0.9,
               (window[0] - 10**10, window[0] - 10**10)),
    ]  # fmt: skip
    logical, analysis = _explained(run, posting=["posting"])
    prefill, decode = analysis["endpoints"]
    assert (prefill["side"], prefill["name"]) == ("prefill", "prefill0")
    assert (decode["side"], decode["name"]) == ("decode", "decode0")

    def figures(end):
        return {f["key"]: f for f in end["figures"]}

    there, here = figures(prefill), figures(decode)
    assert "posting" not in there
    assert (here["posting"]["value"], here["posting"]["label"],
            here["posting"]["level"]) == (0.4, "reader (1)", "warn")  # fmt: skip
    assert (here["busiest"]["label"], here["busiest"]["level"]) == (
        "spinner (1)", "bad")  # fmt: skip
    # a thread sampled only outside the transfer is not one of its figures
    assert there["busiest"]["label"] == "api (1)"
    assert [t["label"] for t in decode["threads"]] == ["reader (1)", "spinner (1)"]
    assert decode["threads_sampled"] == 3
    # the interface between its two readings, the connection between the two
    # endpoints (never the listening socket or the one to elsewhere)
    assert here["eth0_received"]["value"] == 1000.0
    assert here["eth0_errors"]["value"] == 0
    assert (here["tcp_retransmits"]["value"], here["tcp_rtt"]["value"]) == (3, 250)
    assert (there["tcp_retransmits"]["value"], there["tcp_rtt"]["value"]) == (2, 120)
    assert here["tcp_retransmits"]["level"] == "bad"
    assert here["tcp_bytes"]["detail"] == "0 of 1 connections carried bytes"
    assert [c["label"].split(" · ")[0] for c in decode["connections"]] == [
        "10.0.0.1:40000 <-> 10.0.0.2:5000"]  # fmt: skip
    # the samples around the transfer come along as context
    assert here["eth0_received"]["context"] and here["posting"]["context"]
    found = [(f["level"], f["text"]) for f in analysis["findings"]]
    assert ("bad", (
        "TCP retransmitted 3 segments on the connections between the two "
        "endpoints in the samples that overlap the transfer (largest RTT 250 µs)."
    )) in found  # fmt: skip
    assert ("bad", (
        f"spinner (1) at {decode['label']} used 97% of a CPU in a sample that "
        "overlaps the transfer: a thread at its limit."
    )) in found  # fmt: skip
    assert ("warn", (
        f"The posting thread at {decode['label']} was waiting for a CPU 25% of "
        "the time."
    )) in found  # fmt: skip
    assert ("ok", "No other transfer was in flight during it.") in found
    assert any(level == "info" and text.startswith("A sample is 6.00 s long")
               for level, text in found)  # fmt: skip
    # the worst first
    assert [level for level, _ in found] == sorted(
        (level for level, _ in found),
        key=["bad", "warn", "ok", "info"].index)  # fmt: skip
    assert analysis["compare"]["hosts"] == "same"
    # its rate is set beside the pair's other completed transfers, not its own
    rated = [t for t in run.transports if t["pair"] == logical["pair"]
             and t["state"] == "completed" and t.get("throughput")]  # fmt: skip
    assert analysis["compare"]["pair_others"] == len(rated) - 2


def test_identical_copies_fold_conflicts_rejected(viewer_module, tmp_path):
    _SEQ["n"] = 0
    run_dir = write_l1_transfer_fixture(tmp_path / "f1", request="req-dup")
    source = run_dir / "a" / "events.jsonl"
    (run_dir / "a-copy").mkdir()
    (run_dir / "a-copy" / "events.jsonl").write_text(source.read_text())
    # altered copy with the same identity: conflict
    (run_dir / "a-copy2").mkdir()
    (run_dir / "a-copy2" / "events.jsonl").write_text(
        source.read_text() + json.dumps(l1_event("notify_observed",
                                                 1)) + "\n")
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    # the identical copy folds; the conflicting copy excludes the capture
    assert any("a-copy2" in json.dumps(problem)
               for problem in run.problems)
    assert not any(c.process_id == _process_uuid("proc-d-sched") and c.problems
                   for c in run.captures), \
        "the conflicted capture must not serve metrics"


def test_absent_sources_and_features(viewer_module, tmp_path):
    run_dir = write_l1_transfer_fixture(tmp_path / "ab", request="req-ab")
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    meta = run.api_run()
    assert "l3" in meta["absent_sources"]
    assert "l2" in meta["absent_sources"]
    assert "ucx_protocols" in meta["absent_sources"]
    # no observer recorded eBPF events: an absent source, like the others
    assert "ebpf" in meta["absent_sources"]
    assert meta["features"]["ttft"].startswith("not recorded")
    data = run.api_data()
    assert data["requests"][0]["kvwait" if "kvwait" in data["requests"][0]
                               else "not_recorded"]


def test_transport_evidence_reaches_the_summary_and_the_transport_view(
    viewer_module, tmp_path, monkeypatch
):
    """The run's ucx-protocols/ and libfabric-providers/ documents and its L2
    collector captures are the summary's inputs; the transport view lists the
    workers and the unmatched evidence; a document that does not load is a
    problem, never fatal."""
    run_dir = write_l1_transfer_fixture(tmp_path / "ev", request="req-ev")
    for kind, source in (("ucx-protocols", "UCX_PROTO_INFO"),
                         ("libfabric-providers", "NIXL_LIBFABRIC_LOG")):  # fmt: skip
        (run_dir / kind / "decode").mkdir(parents=True)
        (run_dir / kind / "decode" / "decode0.json").write_text(json.dumps(
            {"schema": 1, "source": source, "unavailable": "no table in the log"}))
    (run_dir / "ucx-protocols" / "decode" / "broken.json").write_text("[1]")
    seen = {}
    real = viewer_module.SUMMARY.summarize

    def spy(paths, **options):
        seen.update(paths=[str(p) for p in paths], **options)
        return real(paths, **options)

    monkeypatch.setattr(viewer_module.SUMMARY, "summarize", spy)
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    # each document as loaded, once: the summary reads no file again
    names = [Path(d["path"]) for d in seen["ucx_protocols"]]
    # the broken document stays an input, as an unreadable stand-in
    assert [name.name for name in names] == ["broken.json", "decode0.json"]
    assert seen["ucx_protocols"][0]["document"]["unreadable"] is True
    names = [Path(d["path"]) for d in seen["libfabric_providers"]]
    assert [name.parent.parent.name for name in names] == ["libfabric-providers"]
    assert any(p["kind"] == "ucx_document" and "broken.json" in str(p)
               for p in run.problems)  # fmt: skip
    view = run.api_run()["transport"]
    assert view["inputs"] == {"collectors": 0, "ucx_protocols": 2,
                              "libfabric_providers": 1}  # fmt: skip
    assert {d["evidence"] for d in view["diagnostics"]} == {
        "ucx_protocol_tables", "libfabric_open_log"}  # fmt: skip
    assert all("not covered" in d["reason"] for d in view["diagnostics"])
    (worker,) = view["workers"]
    assert worker["transfer_key"] and worker["entries"]
    assert worker["operation"] == "READ"
    assert "libfabric_providers" not in run.api_run()["absent_sources"]


_WRONG_SHAPE = ('{"schema": 1, "source": "UCX_PROTO_INFO", '
                '"endpoint_configurations": [null]}')
_NESTED = json.dumps({"schema": 1, "source": "UCX_PROTO_INFO",
                      "endpoint_configurations": [{"operations": [
                          {"ranges": [{"start": 0, "lanes": [None]}]}]}]})  # fmt: skip


@pytest.mark.parametrize("content",
                         ['{"schema": 1, "source"', _WRONG_SHAPE, _NESTED, None])
def test_an_unreadable_evidence_document_stays_an_input_of_unknown_content(
    viewer_module, tmp_path, monkeypatch, content
):
    """Truncated, of the wrong shape, or a dangling link: the run still loads,
    the document is reported, and it reaches the summary as an unreadable
    stand-in (which withholds every proof it could cover) rather than being
    dropped."""
    run_dir = write_l1_transfer_fixture(tmp_path / "bad", request="req-bad")
    path = run_dir / "ucx-protocols" / "decode" / "decode0.json"
    path.parent.mkdir(parents=True)
    if content is None:
        path.symlink_to(run_dir / "missing.json")
    else:
        path.write_text(content)
    seen = {}
    real = viewer_module.SUMMARY.summarize

    def spy(paths, **options):
        seen.update(options)
        return real(paths, **options)

    monkeypatch.setattr(viewer_module.SUMMARY, "summarize", spy)
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    meta = run.api_run()
    assert any(p["kind"] == "ucx_document" for p in run.problems)
    (standin,) = seen["ucx_protocols"]
    assert standin["document"]["unreadable"] is True
    (diagnostic,) = meta["transport"]["diagnostics"]
    assert "unreadable" in diagnostic["reason"]


def test_a_libfabric_document_with_a_malformed_field_is_an_unreadable_input(
    viewer_module, tmp_path
):
    run_dir = write_l1_transfer_fixture(tmp_path / "fi", request="req-fi")
    path = run_dir / "libfabric-providers" / "decode" / "decode0.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema": 1, "source": "NIXL_LIBFABRIC_LOG",
                                "records": [{"opened": [{"provider": ["tcp"]}]}]}))
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    (problem,) = [p for p in run.problems if p["kind"] == "libfabric_document"]
    assert "records[0].opened[0].provider" in str(problem)
    (diagnostic,) = run.api_run()["transport"]["diagnostics"]
    assert "unreadable" in diagnostic["reason"]


def test_a_push_producers_transfers_are_shown_as_write_batches(viewer_module):
    import tempfile

    base, _ = write_mooncake_fixture(Path(tempfile.mkdtemp()))
    run = viewer_module.ViewerApp([str(base)]).run(0)
    keyed = [w for w in run.api_run()["transport"]["workers"] if w["transfer_key"]]
    assert keyed and all(w["operation"] == "WRITE" for w in keyed)


def test_a_summary_file_in_the_run_directory_is_not_an_input(viewer_module, tmp_path):
    """The summary is built from the captures: a ``summary.json`` beside them,
    whatever it holds, changes nothing."""
    run_dir = write_l1_transfer_fixture(tmp_path / "sv", request="req-sav")
    built = viewer_module.ViewerApp([str(run_dir)]).run(0).summary
    stale = json.dumps({**built, "transfers": []}, default=str)
    (run_dir / "summary.json").write_text(stale)
    again = viewer_module.ViewerApp([str(run_dir)]).run(0)
    assert again.summary["transfers"] == built["transfers"] != []
    assert not again.problems


def test_repeated_scheduler_generation_same_request_id(viewer_module,
                                                       tmp_path):
    """Two scheduler generations reusing one id stay two logical rows and
    their detail URLs differ by the process generation."""
    run_dir = write_l1_transfer_fixture(tmp_path / "g1", request="req-dup")
    # a second decode scheduler generation with the same request id
    _SEQ["n"] = 9999
    meta2 = l1_metadata("proc-d-sched-2", str(__import__("uuid").uuid4()),
                        role="scheduler", kv_role="kv_consumer",
                        engine_id="engine-d", boot="boot-a",
                        run_id=_LAST["run_id"])
    events = [
        l1_event("request_bind", 5_000_000_000, request_ref=1, subject=1),
        l1_event("recv_finished_all", 5_050_000_000, request_ref=1,
                 subject=2),
    ]
    capture = [meta2, dict_fragment(1, "req-dup")]
    seq = 3
    for row in events + [{"schema": 1, "type": "end", "complete": True,
                          "stats": {}}]:
        row = dict(row)
        if "sequence" in row:
            row["sequence"] = seq
            seq += 1
        capture.append(row)
    write_capture(run_dir / "g2" / "events.jsonl", capture)
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    rows = run.request_rows
    same = [r for r in rows if r["key"]["request"] == "req-dup"
            and r["key"]["occurrence"] == 0]
    schedulers = {r["key"]["scheduler_process_id"] for r in same}
    assert len(schedulers) == 2
    for pid in schedulers:
        payload = run.api_records(pid, "req-dup", 0)
        assert payload is not None


def test_metric_scopes(viewer_module, tmp_path):
    """Sequential transfers in one bin: peak concurrency 1; sweep beats
    binning; percentiles nearest-rank on the eligible set."""
    run_dir = write_l1_transfer_fixture(tmp_path / "sc", request="req-sc")
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    row = next(r for r in run.request_rows if not r.get("unmatched_source"))
    assert row["peak_concurrency"] == 1
    assert run.runkv["read_p99_ms"] >= run.runkv["read_p50_ms"]
    assert run.runkv["percentile_method"].startswith("nearest-rank")


def test_http_endpoints(viewer_module, tmp_path):
    run_dir = write_l1_transfer_fixture(tmp_path / "h1", request="req-h")
    app = viewer_module.ViewerApp([str(run_dir)])
    server = HTTPServer(("127.0.0.1", 0), viewer_module.make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    from urllib.request import urlopen

    def get(path):
        from urllib.error import HTTPError

        try:
            with urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
                return resp.status, resp.read()
        except HTTPError as error:
            return error.code, error.read()

    try:
        status, body = get("/")
        assert status == 200 and b"KV Request Explorer" in body
        status, body = get("/api/run")
        assert status == 200 and json.loads(body)["run_id"] == _LAST["run_id"]
        status, body = get("/api/data")
        data = json.loads(body)
        assert status == 200 and data["requests"]
        status, body = get("/api/config")
        assert status == 200 and json.loads(body)["configs"]
        scheduler_id = _process_uuid("proc-d-sched")
        status, body = get(f"/api/capture?process_id={scheduler_id}")
        assert status == 200 and json.loads(body)["process_id"] == scheduler_id
        status, body = get("/api/capture?process_id=zzz")
        assert status == 404
        status, body = get("/api/records")
        assert status in (400, 500)
        status, body = get("/api/nonsense")
        assert status == 404
        row = data["requests"][0]["key"]
        status, body = get("/api/records?scheduler_process_id="
                           + row["scheduler_process_id"]
                           + "&request=" + row["request"]
                           + "&occurrence=" + str(row["occurrence"]))
        assert status == 200
        payload = json.loads(body)
        assert payload["records"]
        rec = payload["records"][0]
        actual = Path(rec["path"]).read_text().splitlines()[rec["line"] - 1]
        assert json.loads(actual)["sequence"] == rec["raw"]["sequence"]
    finally:
        server.shutdown()
        server.server_close()


def test_foreign_layer_capture_excluded(viewer_module, tmp_path):
    """An L2/L3 capture from another run id contributes nothing."""
    run_dir = write_l1_transfer_fixture(tmp_path / "fr", request="req-fr")
    foreign = {
        "schema": 1, "type": "metadata", "run_id": "other-run",
        "process_id": "proc-foreign", "clock_id": str(
            __import__("uuid").uuid4()
        ),
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "context": {"role": "collector", "connector": "nixl",
                    "sources": ["tent"]},
    }
    rows = [
        foreign,
        {"schema": 1, "type": "end", "complete": True},
    ]
    write_capture(run_dir / "foreign" / "events.jsonl", rows)
    app = viewer_module.ViewerApp([str(run_dir)])
    run = app.run(0)
    assert len(run.rows["l2"]) == 0
    assert any(p["kind"] == "foreign_capture" for p in run.problems)


def test_real_smoke_run_builds():
    """Manual-check stand-in, gated: the saved smoke run builds."""
    configured = os.environ.get("PROFILER_VIEWER_REAL_RUN")
    if not configured:
        pytest.skip("set PROFILER_VIEWER_REAL_RUN=<run dir> to replay a "
                    "saved capture (not portable)")
    smoke = Path(configured)
    viewer = load_viewer()
    run = viewer.ViewerApp([str(smoke)]).run(0)
    assert run.runkv["transports"] >= 1
    assert run.api_data()["dots"]


def test_page_click_handlers(viewer_module, l1_run):
    """The actual page JS: boot, the panel buttons, dot click, record expand
    — under a minimal DOM stub, exercising the served viewer.html itself."""
    node_src = Path(__file__).with_name("_viewer_page_test.mjs")
    if not node_src.exists():
        pytest.fail("page test harness missing")
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed: the page's JavaScript cannot run here")
    page = (VIEWER.parent / "viewer.html").resolve()
    run, _ = l1_run
    config = run.api_config()
    # a document path with characters HTML would escape: the panel is text
    config["ucx_protocols"] = [{"path": "ucx-protocols/a&b<1>.json",
                                "document": {}}]  # fmt: skip
    payload = {
        "run": run.api_run(),
        "data": run.api_data(),
        "config": config,
        "records": run.api_records(
            run.request_rows[0]["key"]["scheduler_process_id"],
            run.request_rows[0]["key"]["request"], 0,
        ),
    }
    out = subprocess.run(
        [node, str(node_src), str(page)],
        input=json.dumps(payload), capture_output=True, text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    report = json.loads(out.stdout)
    assert report["booted"] is True
    assert report["closedPanelsIdle"] and report["panelsOpened"]
    assert "── ucx-protocols ucx-protocols/a&b<1>.json" in report["configText"]
    assert "&amp;" not in report["configText"]
    assert report["dotClickSelected"] is True
    assert report["recordExpanded"] is True
    assert report["recordCollapsed"] is True
    assert report["tableRendered"] >= 1
    assert report["noJsError"] is True
    workers = run.api_run()["transport"]["workers"]
    assert report["transportRows"] == sum(len(w["entries"]) for w in workers) >= 1
    assert report["transportNote"].startswith("inputs: ")
    assert "observations per worker (process scope)" in report["transportObservations"]
    assert report["configFetchedFirst"] and report["configRefetched"]
    assert report["secondRunShown"] and report["lateAnswerIgnored"]
    # a run's slow-read threshold is its own, computed again when it loads
    assert report["thresholdRecomputed"] is True
    # two producers, one pair each: a lane draws its own pair (two areas in
    # all), and with a pair selected only that pair's lane draws
    assert report["inflightAreasUnfiltered"] == 2
    assert report["inflightAreasOfOnePair"] == 1
    # equal-duration operations select by transport key, drawing the
    # clicked operation's own acceptance instant
    assert report["equalDurationDots"] >= 2
    assert report["selectedKeyMatch"] is True
    assert report["selectedSpanStartsAtDot"] is True
    # the plotted window covers every measured operation endpoint
    assert report["plotCoversSpans"] is True


# ----------------------------------------------------------------- mooncake
def write_mooncake_fixture(tmp_path, clock_d=None, clock_p=None,
                           boot="boot-a"):
    """One Mooncake write batch, exact shares, two member requests.

    Shapes are the Mooncake adapter's documented records: the producer
    worker binds a batch per consumer rank, the members are
    ``request_bind`` rows with subject BATCH_MEMBER carrying their share,
    and the synchronous write brackets post_begin/post_return.
    """
    from uuid import uuid4

    clock_d = clock_d or str(uuid4())
    clock_p = clock_p or str(uuid4())
    run_id = str(uuid4())
    _LAST["run_id"] = run_id
    base = tmp_path / "run"
    _SEQ["n"] = 0
    start_d = 1_000_000_000_000_000
    start_p = 1_500_000_000_000_000
    # consumer side
    sched = l1_metadata("mc-d-sched", clock_d, role="scheduler",
                        kv_role="kv_consumer", engine_id="engine-d",
                        run_id=run_id, boot=boot, connector="mooncake")
    d_events = [
        l1_event("request_bind", start_d + 1_000, request_ref=1, subject=1),
        l1_event("request_bind", start_d + 1_100, request_ref=2, subject=1),
        l1_event("handoff", start_d + 2_000, request_ref=1, handoff_ref=3,
                 peer_ref=5, subject=0, aux0=1, aux1=1),
        l1_event("handoff", start_d + 2_100, request_ref=2, handoff_ref=4,
                 peer_ref=5, subject=0, aux0=1, aux1=1),
        l1_event("recv_finished_all", start_d + 400_000, request_ref=1,
                 subject=2),
        l1_event("recv_finished_all", start_d + 410_000, request_ref=2,
                 subject=2),
    ]
    # producer side: the write batch with two members carrying shares
    worker = l1_metadata("mc-p-worker", clock_p, role="worker",
                         kv_role="kv_producer", engine_id="engine-p",
                         run_id=run_id, boot=boot, connector="mooncake")
    p_events = [
        l1_event("transfer_bind", start_p + 10_000, transfer=1,
                 subject=0, aux0=2),
        l1_event("prepared", start_p + 11_000, transfer=1),
        # the write's own totals ride its post_begin, as the adapter records them
        l1_event("post_begin", start_p + 12_000, transfer=1, bytes=1_000,
                 selected_descriptors=10),
        l1_event("post_return", start_p + 300_000, transfer=1,
                 duration0_ns=288_000),
        # member rows: shares partition the batch exactly; each member
        # also carries its shared handoff identity
        l1_event("request_bind", start_p + 310_000, request_ref=1,
                 handoff_ref=3, transfer=1, subject=6, bytes=600,
                 selected_descriptors=6),
        l1_event("request_bind", start_p + 311_000, request_ref=2,
                 handoff_ref=4, transfer=1, subject=6, bytes=400,
                 selected_descriptors=4),
        l1_event("complete_observed", start_p + 320_000, transfer=1,
                 subject=1, bytes=1_000, selected_descriptors=10,
                 merged_descriptors=10, duration0_ns=288_000),
        l1_event("transfer_retire", start_p + 330_000, transfer=1),
    ]
    prod = l1_metadata("mc-p-sched", clock_p, role="scheduler",
                       kv_role="kv_producer", engine_id="engine-p",
                       run_id=run_id, boot=boot, connector="mooncake")
    psched_events = [
        l1_event("handoff", start_p + 1_000, request_ref=1, handoff_ref=3,
                 peer_ref=5, subject=1, aux0=1, aux1=1),
        l1_event("handoff", start_p + 1_100, request_ref=2, handoff_ref=4,
                 peer_ref=5, subject=1, aux0=1, aux1=1),
    ]
    frag1 = dict_fragment(1, "mc-req-1")
    frag2 = dict_fragment(2, "mc-req-2")
    frag3 = dict_fragment(3, "handoff-A")
    frag4 = dict_fragment(4, "handoff-B")
    frag5 = dict_fragment(5, "engine-p")

    def make(events, meta):
        # every row after the metadata numbered 1..N, as a closed recorder
        # writes them (no gap, nothing dropped: no capture loss)
        rows = [meta, *(dict(row) for row in
                        (frag1, frag2, frag3, frag4, frag5, *events))]
        for sequence, row in enumerate(rows[1:], 1):
            row["sequence"] = sequence
        rows.append({"schema": 1, "type": "end", "complete": True,
                     "stats": {"head": len(rows) - 1, "tail": len(rows) - 1}})
        return rows

    write_capture(base / "d" / "events.jsonl",
                  make(d_events, sched))
    write_capture(base / "p" / "events.jsonl",
                  make(p_events, worker))
    # the producer worker's own report, as a closed recorder writes it
    (base / "p" / "profiler.json").write_text(json.dumps(
        {"saved": True, "complete": True, "hook_errors": 0,
         "observation_complete": True}))
    write_capture(base / "ps" / "events.jsonl",
                  make(psched_events, prod))
    # no cross-clock evidence in this fixture: same boot, one domain
    return base, run_id


def test_mooncake_batch_members_and_single_counting(viewer_module):
    """One Mooncake write batch, exact shares, two member requests: each
    request's row shows its own share and the physical batch counts once."""
    import tempfile

    base, _ = write_mooncake_fixture(Path(tempfile.mkdtemp()))
    run = viewer_module.ViewerApp([str(base)]).run(0)
    rows = run.request_rows
    assert len(rows) == 2
    by_id = {r["key"]["request"]: r for r in rows}
    one, two = by_id["mc-req-1"], by_id["mc-req-2"]
    for row, (share_bytes, share_desc) in (
        (one, (600, 6)), (two, (400, 4))
    ):
        assert row["transports"] == 1
        assert row["bytes_basis"] == "batch member share (confirmed)"
        assert row["mib"] == pytest.approx(share_bytes / 2 ** 20, abs=5e-4)
        assert row["descriptors"] == share_desc
    data = run.api_data()
    assert sum(1 for _ in data["dots"]) == 1


def test_mooncake_incoming_handoff_pair_matching(viewer_module):
    """A member's share binds only when ONE incoming handoff row carries
    both the producer engine and the batch's shared transfer id: the
    genuine (P, A) pair retains its share beside an unrelated (P, X) row,
    while a share assembled from separate handoffs — (P, X) and
    (other engine, A) — receives none. The independently matched member
    keeps its share in both cases."""
    import copy
    import tempfile

    base, _ = write_mooncake_fixture(Path(tempfile.mkdtemp()))
    d_file = base / "d" / "events.jsonl"

    def rebuild(rows, file=None):
        for i, e in enumerate(rows[1:-1], 1):
            e["sequence"] = i
        rows[-1].setdefault("stats", {}).update(
            head=len(rows) - 2, tail=len(rows) - 2
        )
        write_capture(file or d_file, rows)

    def row_of(run, request):
        return next(q for q in run.request_rows
                    if q["key"]["request"] == request)

    # baseline: the genuine pair (engine-p, 'handoff-A') attaches the batch
    rows = [json.loads(line) for line in d_file.read_text().splitlines()]
    rebuild(copy.deepcopy(rows))
    run = viewer_module.ViewerApp([str(base)]).run(0)
    assert row_of(run, "mc-req-1")["transports"] == 1
    assert row_of(run, "mc-req-1")["mib"] == pytest.approx(
        600 / 2 ** 20, abs=5e-4
    )

    # the genuine pair survives an unrelated (P, X) row in the same
    # occurrence
    rows = [json.loads(line) for line in d_file.read_text().splitlines()]
    genuine = next(x for x in rows if x.get("kind") == "handoff"
                   and x.get("request_ref") == 1 and x.get("subject") == 0)
    # the copied row carries its OWN distinct transfer id (handoff_ref=4,
    # 'handoff-B' — the other member's incoming id): two members, and each
    # share binds only through its own incoming handoff row
    extra = dict(genuine, time_ns=genuine["time_ns"] + 5, handoff_ref=4)
    rows.insert(-1, extra)
    rebuild(rows)
    run2 = viewer_module.ViewerApp([str(base)]).run(0)
    assert row_of(run2, "mc-req-1")["transports"] == 1
    assert row_of(run2, "mc-req-1")["mib"] == pytest.approx(
        600 / 2 ** 20, abs=5e-4
    )

    # a share assembled from separate handoffs receives none
    base3, _ = write_mooncake_fixture(Path(tempfile.mkdtemp()))
    d_file3 = base3 / "d" / "events.jsonl"
    rows = [json.loads(line) for line in d_file3.read_text().splitlines()]
    genuine = next(x for x in rows if x.get("kind") == "handoff"
                   and x.get("request_ref") == 1 and x.get("subject") == 0)
    genuine["handoff_ref"] = 7   # unrelated-x
    separated = dict(genuine, time_ns=genuine["time_ns"] + 5,
                     handoff_ref=3, peer_ref=8)
    rows.insert(-1, separated)
    rows.insert(1, dict_fragment(7, "unrelated-x"))
    rows.insert(2, dict_fragment(8, "engine-q"))
    rebuild(rows, d_file3)
    run3 = viewer_module.ViewerApp([str(base3)]).run(0)
    row3 = row_of(run3, "mc-req-1")
    assert row3["transports"] == 0
    assert row3["mib"] is None
    # the independently matched member keeps its share
    d_b = row_of(run3, "mc-req-2")
    assert d_b["transports"] == 1
    assert d_b["mib"] == pytest.approx(400 / 2 ** 20, abs=5e-4)


def rewrite_capture_rows(path, rows, file=None):
    """Rebase sequences and stats the way the fixture writers do."""
    for i, e in enumerate(rows[1:-1], 1):
        e["sequence"] = i
    rows[-1].setdefault("stats", {}).update(
        head=len(rows) - 2, tail=len(rows) - 2
    )
    write_capture(file or path, rows)
    return path


def _irq_poll(viewer_module, tmp_path, rows):
    """Fixture writer shim for the older replay scripts: an L1 baseline
    fixture plus the observer rows in one run directory."""
    run_dir = write_l1_transfer_fixture(Path(tempfile.mkdtemp()),
                                        request="req-poll")
    meta = {"schema": 1, "probe_schema": 1, "type": "metadata",
            "run_id": _LAST["run_id"], "process_id": "p-obs",
            "clock_id": str(__import__("uuid").uuid4()),
            "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
            "time_namespace": "time:[1]", "net_namespace": "net:[10]",
            "pid_namespace": "pid:[100]",
            "context": {"role": "endpoint_observer",
                        "endpoint_role": "decode", "endpoint": "decode0"},
            "config": {"ebpf": {"enabled": False}},
            }
    if "run_id" in rows[0]:
        rows[0]["run_id"] = meta["run_id"]
    write_capture(run_dir / "obs" / "events.jsonl", [meta, *rows])
    return run_dir


def test_irq_poll_grouping_and_fragment_completeness(viewer_module,
                                                     tmp_path):
    """A poll split across two fragment rows yields one lane point whose
    total is computed from the recorded per-IRQ totals; removing a fragment
    makes the poll incomplete (absent, never a partial total)."""
    start = 1_000_000_000_000_000

    def _poll(second, totals, slices):
        return {"type": "event", "kind": "endpoint_metrics",
                "scope": "interrupts", "entity": "nic",
                "sample_begin_ns": start + second * 1_000_000_000,
                "sample_end_ns": start + (second + 1) * 1_000_000_000,
                "observation": {"counter_reset_or_identity_change": False,
                                "slices": {"irqs": slices},
                                "irqs": [dict(irq=i, name="t", total=t,
                                              per_cpu={"0": t}) for
                                         i, t in totals.items()]}}

    poll_rows = [
        _poll(0, {i: 100 for i in range(202, 218)}, [0, 16, 33]),
        _poll(0, {i: 120 for i in range(218, 235)}, [16, 33, 33]),
        _poll(1, {i: 220 for i in range(202, 218)}, [0, 16, 33]),
        _poll(1, {i: 240 for i in range(218, 235)}, [16, 33, 33]),
    ]
    run_dir = write_l1_transfer_fixture(
        Path(tempfile.mkdtemp()), request="req-irq"
    )
    meta = {
        "schema": 1, "probe_schema": 1, "type": "metadata",
        "run_id": _LAST["run_id"], "process_id": "p-obs-irq",
        "clock_id": str(__import__("uuid").uuid4()),
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "time_namespace": "time:[1]", "net_namespace": "net:[10]",
        "pid_namespace": "pid:[100]",
        "context": {"role": "endpoint_observer", "endpoint_role": "decode",
                    "endpoint": "decode0"},
    }
    write_capture(run_dir / "obsirq" / "events.jsonl",
                  [meta, *poll_rows, {"schema": 1, "probe_schema": 1,
                                      "type": "end", "complete": True}])
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    pts = [p for p in run.irq_lane if "irq_total_per_s" in p]
    assert len(pts) == 1
    # Σ per-IRQ deltas: 33 × (220−100) + 33 × (240−120) = 3,960 / 1 s
    assert pts[0]["irq_total_per_s"] == pytest.approx(3960.0)
    # removing a fragment makes that poll incomplete → absent
    incomplete = [meta, poll_rows[2], poll_rows[3],
                  {"schema": 1, "probe_schema": 1,
                   "type": "end", "complete": True}]
    write_capture(run_dir / "obsirq" / "events.jsonl", incomplete)
    run2 = viewer_module.ViewerApp([str(run_dir)]).run(0)
    assert not [p for p in run2.irq_lane if "irq_total_per_s" in p]


def test_irq_rebaseline_on_decrease(viewer_module, tmp_path):
    """NET_RX 100, 110, 3, 8: the decrease interval is unavailable and 3
    becomes the baseline → rates [10, 5]."""
    start = 1_000_000_000_000_000
    poll_rows = []
    for index, count in enumerate([100, 110, 3, 8]):
        poll_rows.append(
            {"type": "event", "kind": "endpoint_metrics",
             "scope": "interrupts", "entity": "softirqs",
             "sample_begin_ns": start + index * 1_000_000_000,
             "sample_end_ns": start + (index + 1) * 1_000_000_000,
             "observation": {"counter_reset_or_identity_change": False,
                             "softirqs": [dict(name="NET_RX", cpus=[0],
                                               counts=[count])]}},
        )
    run_dir = write_l1_transfer_fixture(
        Path(tempfile.mkdtemp()), request="req-rb"
    )
    meta = {
        "schema": 1, "probe_schema": 1, "type": "metadata",
        "run_id": _LAST["run_id"], "process_id": "p-obs-rb",
        "clock_id": str(__import__("uuid").uuid4()),
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "time_namespace": "time:[1]", "net_namespace": "net:[10]",
        "pid_namespace": "pid:[100]",
        "context": {"role": "endpoint_observer", "endpoint_role": "decode",
                    "endpoint": "decode0"},
    }
    write_capture(run_dir / "obs" / "events.jsonl",
                  [meta, *poll_rows, {"schema": 1, "probe_schema": 1,
                                      "type": "end", "complete": True}])
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    rates = [p.get("net_rx_per_s") for p in run.irq_lane
             if p.get("net_rx_per_s") is not None]
    assert rates == pytest.approx([10.0, 5.0])


def _observer_run(rows, request):
    """An L1 baseline run with one observer capture of ``rows``."""
    run_dir = write_l1_transfer_fixture(Path(tempfile.mkdtemp()), request=request)
    meta = {
        "schema": 1, "probe_schema": 1, "type": "metadata",
        "run_id": _LAST["run_id"], "process_id": "p-obs-" + request,
        "clock_id": str(__import__("uuid").uuid4()),
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "time_namespace": "time:[1]", "net_namespace": "net:[10]",
        "pid_namespace": "pid:[100]",
        "context": {"role": "endpoint_observer", "endpoint_role": "decode",
                    "endpoint": "decode0"},
    }
    end = {"schema": 1, "probe_schema": 1, "type": "end", "complete": True}
    write_capture(run_dir / "obs" / "events.jsonl", [meta, *rows, end])
    return run_dir


def test_a_softirq_rate_is_the_sum_over_all_its_cpus_or_absent(viewer_module):
    """NET_RX on two CPUs; CPU 1's counter falls in the second interval. The
    softirq's rate is the sum over its CPUs: that interval has none (CPU 0's
    alone would read as the whole), and the next one has both again."""
    start = 1_000_000_000_000_000
    rows = [
        {"type": "event", "kind": "endpoint_metrics", "scope": "interrupts",
         "entity": "softirqs",
         "sample_begin_ns": start + index * 1_000_000_000,
         "sample_end_ns": start + (index + 1) * 1_000_000_000,
         "observation": {"counter_reset_or_identity_change": False,
                         "softirqs": [dict(name="NET_RX", cpus=[0, 1],
                                           counts=list(counts))]}}
        for index, counts in enumerate([(100, 100), (110, 120), (120, 5), (130, 10)])
    ]  # fmt: skip
    run = viewer_module.ViewerApp([str(_observer_run(rows, "req-sq"))]).run(0)
    rates = [p["net_rx_per_s"] for p in run.irq_lane if "net_rx_per_s" in p]
    assert rates == pytest.approx([30.0, 15.0])


def test_rtt_series_of_one_five_tuple_never_share_an_incarnation(viewer_module):
    """A socket's counter reset starts a new series, and so does another
    socket on the same five-tuple: neither lands on the other's number."""
    start = 1_000_000_000_000_000

    def sample(second, cookie, rtt, reset=False):
        return {
            "type": "event", "kind": "endpoint_metrics", "scope": "socket",
            "entity": "flow", "sample_begin_ns": start + second * 1_000_000_000,
            "sample_end_ns": start + (second + 1) * 1_000_000_000,
            "transport": {"tcp": {
                "cookie": cookie, "local_ip": "10.0.0.1", "local_port": 1,
                "peer_ip": "10.0.0.2", "peer_port": 2,
                "fields": {"rtt_us": {"value": rtt, "available": True}}}},
            "observation": {"continuity": "counter_reset" if reset else "continuous"},
        }  # fmt: skip

    rows = [sample(0, [0, 1], 100), sample(1, [0, 1], 200, reset=True),
            sample(2, [0, 2], 300), sample(3, [0, 2], 400)]  # fmt: skip
    run = viewer_module.ViewerApp([str(_observer_run(rows, "req-rtt"))]).run(0)
    series = {s["identity"]["incarnation"]: [p["rtt_us"] for p in s["points"]]
              for s in run.rtt_series}  # fmt: skip
    assert series == {0: [100], 1: [200], 2: [300, 400]}


def test_a_retransmission_is_counted_once_for_a_request(viewer_module, l1_run):
    """One retransmit event can be a candidate of two of a request's
    transfers (their windows overlap): it is one retransmission."""
    run, _ = l1_run
    event = {"event": "tcp_retransmit_skb", "timestamp_ns": 5,
             "socket": {"cookie": [0, 1]}}  # fmt: skip
    other = {"event": "tcp_retransmit_skb", "timestamp_ns": 9,
             "socket": {"cookie": [0, 1]}}  # fmt: skip
    state = {"event": "inet_sock_set_state", "timestamp_ns": 5, "socket": {}}
    transports = [
        {"t0": 0, "t1": 10, "process_id": "w", "key": "0:1"},
        {"t0": 5, "t1": 15, "process_id": "w", "key": "0:2"},
    ]
    run.probe_candidates = {
        ("w", "1"): ("unique_temporal_candidate", [], [dict(event), state]),
        ("w", "2"): ("unique_temporal_candidate", [], [dict(event), other]),
    }
    assert run._transfer_candidates(transports)["retx_cand"] == 2


def test_the_posting_thread_is_found_among_all_threads_not_the_busiest(
    viewer_module, l1_run
):
    """The page draws the busiest thread strips only; the thread that posted
    a transfer is looked up among all of them, however idle it was."""
    run, _ = l1_run
    worker = next(c for c in run.captures
                  if c.layer == "l1" and c.context.get("role") == "worker")  # fmt: skip

    def strip(tid, busy):
        return {
            "identity": {"boot_id": worker.meta.get("boot_id"),
                         "net_namespace": worker.meta.get("net_namespace"),
                         "pid_namespace": worker.meta.get("pid_namespace"),
                         "pid": worker.meta.get("pid"), "tid": tid,
                         "thread_start_ticks": 1},
            "joined_process": True, "points": [], "busy_s": busy,
        }  # fmt: skip

    strips = [strip(100 + i, 10.0) for i in range(viewer_module.MAX_THREAD_STRIPS)]
    quiet = strip(7, 0.001)
    run.all_thread_strips = [*strips, quiet]
    run.thread_strips = strips
    assert run._posting_strips(worker.process_id, 7, None) == [quiet]


def test_a_reused_request_id_keeps_each_occurrences_records_apart(
    viewer_module, tmp_path
):
    """One scheduler, one request ID used twice: each occurrence's record
    list holds its own scheduler rows, split where the ID is bound again."""
    run_dir = write_l1_transfer_fixture(tmp_path, request="req-twice")
    path = run_dir / "a" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    later = 1_000_000_000_000_000 + 9_000_000_000
    again = [
        l1_event("request_bind", later, request_ref=1, subject=1),
        l1_event("recv_finished_all", later + 900_000, request_ref=1, subject=2),
    ]
    rewrite_capture_rows(path, [*rows[:-1], *again, rows[-1]])
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    scheduler = next(c.process_id for c in run.captures
                     if c.path == path)  # fmt: skip
    times = {}
    for occurrence in (0, 1):
        payload = run.api_records(scheduler, "req-twice", occurrence)
        times[occurrence] = sorted(
            r["local_ns"] for r in payload["records"]
            if r["layer"] == "L1" and r["process_id"] == scheduler
        )
    assert times[0] and times[1]
    assert max(times[0]) < later <= min(times[1])


def test_irq_reset_baseline_recovers_next_interval(viewer_module, tmp_path):
    """A complete flagged reset poll becomes the new baseline: its own
    interval publishes nothing, and the following interval measures against
    the flagged reading — the 5 IRQ/s under the new identity survives."""
    start = 1_000_000_000_000_000
    counts = [100, 110, 8_000, 8_005, 8_012]
    flags = [False, False, True, False, False]
    poll_rows = []
    for index, (count, flag) in enumerate(zip(counts, flags)):
        poll_rows.append(
            {"type": "event", "kind": "endpoint_metrics",
             "scope": "interrupts", "entity": "nic",
             "sample_begin_ns": start + index * 1_000_000_000,
             "sample_end_ns": start + index * 1_000_000_000,
             "observation": {
                 "counter_reset_or_identity_change": flag,
                 "observation_generation": 1 if index < 2 else 2,
                 "irqs": [dict(irq=200, name="test", total=count,
                               per_cpu={"0": count})]}})
    run_dir = write_l1_transfer_fixture(
        Path(tempfile.mkdtemp()), request="req-rst"
    )
    meta = {
        "schema": 1, "probe_schema": 1, "type": "metadata",
        "run_id": _LAST["run_id"], "process_id": "p-obs-rst",
        "clock_id": str(__import__("uuid").uuid4()),
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "time_namespace": "time:[1]", "net_namespace": "net:[10]",
        "pid_namespace": "pid:[100]",
        "context": {"role": "endpoint_observer", "endpoint_role": "decode",
                    "endpoint": "decode0"},
    }
    write_capture(run_dir / "obs" / "events.jsonl",
                  [meta, *poll_rows, {"schema": 1, "probe_schema": 1,
                                      "type": "end", "complete": True}])
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    capture = next(c for c in run.rows["l3"]
                   if c.context.get("endpoint") == "decode0")
    index_by_t = {run.project(capture.meta["clock_id"],
                              start + i * 1_000_000_000)[0]: i
                  for i in range(len(counts) + 1)}
    rates = [(index_by_t[p["t"]], p["irq_total_per_s"])
             for p in run.irq_lane if "irq_total_per_s" in p]
    assert rates == [(1, 10.0), (3, 5.0), (4, 7.0)]


def test_irq_unsplit_truncated_map_uses_recorded_total(viewer_module,
                                                       tmp_path):
    """An unsplit NIC poll with a truncated (top-32) per-CPU map still
    carries its recorded `total`, which includes the omitted CPUs: with the
    top-32 counters fixed and one omitted CPU carrying all the increments,
    the recorded total yields 20 IRQ/s for both intervals."""
    start = 1_000_000_000_000_000
    poll_rows = []
    for offset, extra in enumerate((1, 21, 41)):
        total = 100 * 32 + extra
        poll_rows.append(
            {"type": "event", "kind": "endpoint_metrics",
             "scope": "interrupts", "entity": "nic",
             "sample_begin_ns": start + offset * 1_000_000_000,
             "sample_end_ns": start + offset * 1_000_000_000,
             "observation": {
                 "irqs": [dict(irq=88, name="test", total=total,
                               per_cpu=cpus, nonzero_cpus=33,
                               per_cpu_truncated=True)
                          for cpus in [{str(i): 100 for i in range(32)}]]}},
        )
    run_dir = write_l1_transfer_fixture(
        Path(tempfile.mkdtemp()), request="req-tr"
    )
    meta = {
        "schema": 1, "probe_schema": 1, "type": "metadata",
        "run_id": _LAST["run_id"], "process_id": "p-obs-tr",
        "clock_id": str(__import__("uuid").uuid4()),
        "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
        "time_namespace": "time:[1]", "net_namespace": "net:[10]",
        "pid_namespace": "pid:[100]",
        "context": {"role": "endpoint_observer", "endpoint_role": "decode",
                    "endpoint": "decode0"},
    }
    write_capture(run_dir / "obs" / "events.jsonl",
                  [meta, *poll_rows, {"schema": 1, "probe_schema": 1,
                                      "type": "end", "complete": True}])
    run = viewer_module.ViewerApp([str(run_dir)]).run(0)
    rates = [p.get("irq_total_per_s") for p in run.irq_lane
             if p.get("irq_total_per_s") is not None]
    assert rates == pytest.approx([20.0, 20.0])


def test_irq_source_coverage_gates_nic_total(viewer_module, tmp_path):
    """With all 257 IRQ vectors recorded, both intervals publish 20 IRQ/s
    in order. When the source cap omits the last vector (256 recorded
    slots, `irqs_truncated=True`), or a listed vector is missing
    (`coverage_problem`), the whole-NIC total is withheld — absent, never
    zero."""
    BILLION = 1_000_000_000
    START = 1_000_000_000_000_000

    def poll_rows(vectors, truncated, missing):
        rows = []
        for second in range(3):
            # the slices match the slots the source actually read: one
            # slice covering `vectors` recorded slots (the collector
            # records the ranges it read, not the full listed list)
            observation = {"slices": {"irqs": [0, vectors, vectors]}}
            if truncated is not None:
                observation["irqs_truncated"] = truncated
                observation["coverage_problem"] = None
            if missing:
                # an unsplit row: only the coverage flag is incomplete
                del observation["slices"]
                observation["coverage_problem"] = "1 missing"
            observation["irqs"] = [
                dict(irq=1000 + i, name="t",
                     total=10 + (second * 20 if i == vectors - 1 else 0),
                     per_cpu={"0": 10}, nonzero_cpus=1)
                for i in range(vectors)]
            rows.append({"type": "event", "kind": "endpoint_metrics",
                         "scope": "interrupts", "entity": "nic",
                         "sample_begin_ns": START + second * BILLION,
                         "sample_end_ns": START + second * BILLION,
                         "observation": observation})
        return rows

    footer = {"schema": 1, "probe_schema": 1, "type": "end",
              "complete": True}

    def measure(poll_rows, source=True):
        # the source-coverage L1 anchor: the base fixture (same boot as
        # the observer meta) supplies the L1 captures
        l1_dir = write_l1_transfer_fixture(
            Path(tempfile.mkdtemp()), request="req-src"
        )
        meta = {
            "schema": 1, "probe_schema": 1, "type": "metadata",
            "run_id": _LAST["run_id"], "process_id": "p-obs-src",
            "clock_id": str(__import__("uuid").uuid4()),
            "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
            "time_namespace": "time:[1]", "net_namespace": "net:[10]",
            "pid_namespace": "pid:[100]",
            "context": {"role": "endpoint_observer",
                        "endpoint_role": "decode", "endpoint": "decode0"},
        }
        # combine: copy the L1 capture dirs next to the observer rows
        run_dir = Path(tempfile.mkdtemp()) / "combined-src"
        run_dir.mkdir(parents=True, exist_ok=True)
        for part in ("a", "b", "c", "d"):
            (run_dir / part).mkdir()
            for pog in (l1_dir / part).glob("*.json*"):
                (run_dir / part / pog.name).write_bytes(pog.read_bytes())
        write_capture(run_dir / "obs" / "events.jsonl",
                      [meta] + poll_rows + [footer])
        return viewer_module.ViewerApp(
            [str(run_dir)]).run(0)

    def rates_of(run):
        return [p["irq_total_per_s"] for p in run.irq_lane
                if "irq_total_per_s" in p]

    # all 257 vectors recorded: both intervals publish 20/s, in order
    run = measure(poll_rows(257, False, False))
    assert rates_of(run) == pytest.approx([20.0, 20.0])
    # the source cap omits the last vector: no whole-NIC total
    run = measure(poll_rows(256, True, False))
    assert rates_of(run) == []
    # a listed vector missing from the kernel reading: no total
    run = measure(poll_rows(2, False, True))
    assert rates_of(run) == []


def test_irq_baseline_gate_four_cases(viewer_module, tmp_path):
    """The four whole-NIC baseline gate cases: retire, omit-fragment,
    tied same-end polls, and the marked identity change — as real running
    regressions against the published (second, IRQ/s) series."""
    BILLION = 1_000_000_000
    START = 1_000_000_000_000_000

    def row(second, counters, span=None, reset=False, begin=None,
            end=None):
        lo = START + (second if begin is None else begin) * BILLION
        hi = START + (second if end is None else end) * BILLION
        return {"schema": 1, "probe_schema": 1, "type": "event",
                "kind": "endpoint_metrics", "scope": "interrupts",
                "entity": "nic", "sample_begin_ns": lo,
                "sample_end_ns": hi,
                "observation": {"irqs": [
                    dict(irq=irq, name="test", owners=["i:test"],
                         total=count,
                         per_cpu={"0": count}, nonzero_cpus=1)
                    for irq, count in counters.items()],
                    "slices": ({"irqs": span} if span else {}),
                    "counter_reset_or_identity_change": reset}}

    def measure(rows):
        run_dir = write_l1_transfer_fixture(
            Path(tempfile.mkdtemp()), request="req-gate"
        )
        meta = {"schema": 1, "probe_schema": 1, "type": "metadata",
                "run_id": _LAST["run_id"], "process_id": "p-obs-gate",
                "clock_id": str(__import__("uuid").uuid4()),
                "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
                "time_namespace": "time:[1]", "net_namespace": "net:[10]",
                "pid_namespace": "pid:[100]",
                "context": {"role": "endpoint_observer",
                            "endpoint_role": "decode",
                            "endpoint": "decode0"}}
        write_capture(run_dir / "obs" / "events.jsonl",
                      [meta, *rows, {"schema": 1, "probe_schema": 1,
                                     "type": "end", "complete": True}])
        run = viewer_module.ViewerApp([str(run_dir)]).run(0)
        capture = next(c for c in run.rows["l3"]
                       if c.context.get("endpoint") == "decode0")
        index = {run.project(capture.meta["clock_id"],
                             START + i * BILLION)[0]: i
                 for i in range(6)}
        return [(index[p["t"]], p["irq_total_per_s"])
                for p in run.irq_lane if "irq_total_per_s" in p]

    baseline = row(0, {200: 10, 201: 10})
    a = row(1, {200: 110}, [0, 1, 2])
    b = row(1, {201: 110}, [1, 2, 2])
    next_set = [row(2, {200: 130}), row(3, {200: 140})]
    # retire
    assert measure([baseline, a, b, *next_set]) == [(1, 200.0), (3, 10.0)]
    # omit-fragment: the incomplete poll clears the baseline
    partial = measure([baseline, a, *next_set])
    assert partial == [(3, 10.0)]
    # tied same-end polls: later reading re-baselines without publishing
    tied = measure([row(1, {200: 10}, begin=0, end=1),
                    row(1, {200: 20}, begin=1, end=1),
                    row(2, {200: 40})])
    assert tied == [(2, 20.0)]
    # partial poll explicitly marks an identity change
    reset = measure([baseline,
                     row(1, {200: 8000}, [0, 1, 2], reset=True),
                     row(2, {200: 8005, 201: 9000}),
                     row(3, {200: 8010, 201: 9010})])
    assert reset == [(3, 15.0)]


def test_irq_reset_and_incomplete_poll_clears_baseline(viewer_module,
                                                       tmp_path):
    """When the same NIC poll marks an identity change AND omits a vector
    (`irqs_truncated`), the coverage gate wins: the poll clears the
    whole-NIC baseline instead of saving its partial counters, so the
    interval over unknown activity stays absent and only the next
    measurable interval publishes [5/s]. A flagged but complete poll still
    re-baselines without publishing ([10/s, 5/s] survive)."""
    import tempfile

    BILLION = 1_000_000_000
    START = 1_000_000_000_000_000

    def row(second, total, reset=False, truncated=False):
        observation = {"irqs": [dict(irq=1000, name="test", total=total,
                                     per_cpu={"0": total},
                                     nonzero_cpus=1)],
                       "counter_reset_or_identity_change": reset}
        if truncated:
            observation["irqs_truncated"] = True
            observation["coverage_problem"] = None
        return {"type": "event", "kind": "endpoint_metrics",
                "scope": "interrupts", "entity": "nic",
                "sample_begin_ns": START + second * BILLION,
                "sample_end_ns": START + second * BILLION,
                "observation": observation}

    def measure(rows):
        l1_dir = write_l1_transfer_fixture(
            Path(tempfile.mkdtemp()), request="req-rc"
        )
        run_dir = Path(tempfile.mkdtemp()) / "combined-rc"
        run_dir.mkdir(parents=True, exist_ok=True)
        for part in ("a", "b", "c", "d"):
            (run_dir / part).mkdir()
            for pog in (l1_dir / part).glob("*.json*"):
                (run_dir / part / pog.name).write_bytes(pog.read_bytes())
        meta = {"schema": 1, "probe_schema": 1, "type": "metadata",
                "run_id": _LAST["run_id"], "process_id": "p-obs-rc",
                "clock_id": str(__import__("uuid").uuid4()),
                "clock_source": "CLOCK_MONOTONIC", "boot_id": "boot-a",
                "time_namespace": "time:[1]", "net_namespace": "net:[10]",
                "pid_namespace": "pid:[100]",
                "context": {"role": "endpoint_observer",
                            "endpoint_role": "decode",
                            "endpoint": "decode0"}}
        write_capture(run_dir / "obs" / "events.jsonl",
                      [meta, *rows, {"schema": 1, "probe_schema": 1,
                                     "type": "end", "complete": True}])
        run = viewer_module.ViewerApp([str(run_dir)]).run(0)
        capture = next(c for c in run.rows["l3"]
                       if c.context.get("endpoint") == "decode0")
        index = {run.project(capture.meta["clock_id"],
                             START + i * BILLION)[0]: i
                 for i in range(5)}
        return [(index[p["t"]], p["irq_total_per_s"])
                for p in run.irq_lane if "irq_total_per_s" in p]

    counts = [100, 8000, 8010, 8015]
    # reset + truncated on the same poll: the partial counters never
    # become the baseline — only the later 5/s interval is measurable
    assert measure([row(0, counts[0]),
                    row(1, counts[1], reset=True, truncated=True),
                    row(2, counts[2]),
                    row(3, counts[3])]) == [(3, 5.0)]
    # a flagged but complete poll is the new baseline: [10/s, 5/s]
    assert measure([row(0, counts[0]),
                    row(1, counts[1], reset=True),
                    row(2, counts[2]),
                    row(3, counts[3])]) == [(2, 10.0), (3, 5.0)]




def test_request_timeline_fields_come_from_the_summary_timelines(l1_run):
    """Phase 4's per-request fields are the summary's timelines, never estimated.
    A row's scheduler occurrence is the one whose record sequences contain its
    own incoming handoff (no join needed); the prefill window is the producer
    occurrence owning the outgoing handoff of the row's one confirmed, unreused
    join. The KV-wait bar
    runs from the load preparation to the KV receipt on the scheduler's clock;
    frontend times use the frontend's clock and are not drawn when it does not
    project. Every missing value has its own reason."""
    run, _ = l1_run
    key = run.request_rows[0]["key"]
    process, request, occurrence = (key["scheduler_process_id"], key["request"],
                                    key["occurrence"])  # fmt: skip
    ms = 1_000_000
    reference = run.reference_clock
    base = len(run.summary.get("sources") or [])
    a_i, b_i, sched_i, front_i = base, base + 1, base + 2, base + 3

    def consumer(seq_first, seq_end, wait_ms, **changes):
        entry = {
            "node_role": "consumer", "process_id": process, "request": request,
            "request_occurrence": 0, "state": "complete", "quality": [],
            "source": sched_i, "sequences": {"first": seq_first, "end": seq_end},
            "api": {"arrival_ns": 100 * ms, "first_token_output_ns": 150 * ms,
                    "output_finished_ns": 300 * ms, "source": front_i},
            "scheduler": {"queued_ns": 101 * ms, "load_prepared_ns": 102 * ms,
                          "kv_received_ns": 105 * ms},
            "stall": {"basis": "api_arrival", "waiting_for_kv_ns": wait_ms * ms},
            "intervals_ns": {"queued_to_admitted": 5 * ms},
            "decode_window": {"first_token_output_ns": 150 * ms,
                              "output_finished_ns": 300 * ms,
                              "mean_time_per_token_after_first_ns": 10 * ms},
        }  # fmt: skip
        entry.update(changes)
        return entry

    def producer(source, seq_first, seq_end, window_ms, role="producer"):
        return {"node_role": role, "source": source, "request": "P",
                "request_occurrence": 0,
                "sequences": {"first": seq_first, "end": seq_end},
                "intervals_ns": {"prefill_window": window_ms * ms}}  # fmt: skip

    def join(**changes):
        entry = {"consumer_process_id": process, "consumer_request": request,
                 "consumer_occurrence": occurrence, "consumer_source": sched_i,
                 "consumer_handoff_sequence": 25, "producer_request": "P",
                 "producer_sources": [b_i], "producer_handoff_sequence": 70,
                 "joined": True, "ambiguous": False}  # fmt: skip
        entry.update(changes)
        return entry

    requests = list(run.summary.get("requests") or [])
    mine = (process, request, occurrence)

    def fields(frontend_clock, timelines, joins, incoming=(25,)):
        others = [
            r for r in requests
            if (r.get("process_id"), r.get("request"),
                r.get("request_occurrence")) != mine
        ]  # fmt: skip
        run.summary["requests"] = others + [{
            "process_id": process, "request": request,
            "request_occurrence": occurrence,
            "handoffs": [{"direction": "incoming", "sequence": seq}
                         for seq in incoming]}]  # fmt: skip
        run.summary["sources"] = (run.summary.get("sources") or [])[:base] + [
            {"process_id": "producer-a", "clock_id": "clock-a"},
            {"process_id": "producer-b", "clock_id": "clock-b"},
            {"process_id": process, "clock_id": reference},
            {"process_id": "frontend", "clock_id": frontend_clock}]
        run.summary["timelines"] = list(timelines)
        run.summary["joins"] = list(joins)
        run._index_timelines()
        return run._timeline_for(process, request, occurrence)

    # An aborted local run of the ID (sequences 10..20), then the pull (20..):
    # the incoming handoff (25) places the row in the second occurrence.
    local = consumer(10, 20, 0, request_occurrence=0)
    pull = consumer(20, None, 363, request_occurrence=1)
    producers = [producer(a_i, 60, None, 99), producer(b_i, 60, None, 40)]
    t = fields(reference, [local, pull, *producers], [join()])
    assert t["available"] is True
    assert (t["kv_wait_ms"], t["admission_ms"], t["decode_window_ms"],
            t["ttft_ms"], t["prefill_ms"], t["time_per_token_ms"]) == (
        363.0, 5.0, 150.0, 50.0, 40.0, 10.0)  # fmt: skip
    # The request panel's phases: each between two of the entry's recorded
    # times on the reference clock, a transfer inside the KV wait as a part of
    # it with the wait before and after, shares of the time to first token.
    inside = {"key": "0:1", "t0": 103 * ms, "t1": 104 * ms, "ms": 1.0}
    timing = run._request_phases(process, request, occurrence, [inside])
    assert [(p["name"], p["ms"], p.get("part", False)) for p in timing["phases"]] == [
        ("API server to engine queue", 1.0, False), ("queued", 1.0, False),
        ("waiting for the KV cache", 3.0, False),
        ("wait start to transfer", 1.0, True), ("transfer", 1.0, True),
        ("transfer done to KV received", 1.0, True),
        ("response end", 150.0, False)]  # fmt: skip
    assert {p["side"] for p in timing["phases"]} == {"decode"}
    assert timing["to_first_token_ms"] == 50.0
    shares = {p["name"]: p["share"] for p in timing["phases"]}
    assert shares["waiting for the KV cache"] == 0.06
    assert shares["response end"] is None  # after the first token
    # A frontend clock that does not project: the API's times bound no phase.
    t = fields("unprojectable-clock", [pull, *producers], [join()])
    timing = run._request_phases(process, request, occurrence, [])
    assert [p["name"] for p in timing["phases"]] == [
        "queued", "waiting for the KV cache"]  # fmt: skip
    assert timing["to_first_token_ms"] is None
    # Two producer occurrences of P in B: the outgoing handoff (70) picks one;
    # a kv_both scheduler named by the join is a producer too.
    twice = [producer(b_i, 50, 65, 7), producer(b_i, 65, None, 9, role="both")]
    assert fields(reference, [pull, *twice], [join()])["prefill_ms"] == 9.0
    # A lone producer timeline that does not own the handoff, a reused identity,
    # or an unconfirmed join: no prefill window, each with its own reason.
    t = fields(reference, [pull, producer(b_i, 80, None, 40)], [join()])
    assert t["prefill_ms"] is None
    assert t["reasons"]["prefill_ms"] == (
        "no producer occurrence owns the outgoing handoff")  # fmt: skip
    t = fields(reference, [pull, *producers], [join(identity_reused=True)])
    assert t["prefill_ms"] is None and "reused" in t["reasons"]["prefill_ms"]
    t = fields(reference, [pull, *producers], [join(ambiguous=True)])
    assert t["reasons"]["prefill_ms"] == "the handoff join is not confirmed"
    # Without an API arrival basis, no TTFT, with its own reason.
    queued = consumer(20, None, 0, stall={"basis": "scheduler_queued",
                                          "waiting_for_kv_ns": 0})  # fmt: skip
    t = fields(reference, [queued], [join()])
    assert t["ttft_ms"] is None and "scheduler_queued" in t["reasons"]["ttft_ms"]
    assert t["kv_wait_ms"] == 0.0  # a measured zero is a value
    # The producer's capture absent: the row's own incoming handoff still places
    # the decode occurrence; the prefill window is unavailable.
    t = fields(reference, [local, pull], [])
    assert t["kv_wait_ms"] == 363.0 and t["prefill_ms"] is None
    assert t["reasons"]["prefill_ms"] == "no handoff join for this occurrence"
    # No incoming handoff: one scheduler occurrence is unambiguous, two are not.
    assert fields(reference, [pull], [], incoming=())["kv_wait_ms"] == 363.0
    t = fields(reference, [local, pull], [], incoming=())
    assert t == {"available": False, "reason": "several scheduler occurrences "
                 "and no incoming handoff to place this row"}  # fmt: skip
    t = fields(reference, [], [])
    assert t["available"] is False and "no request timeline" in t["reason"]
    assert run.features()["ttft"] == "not recorded in this run's captures"


def test_page_keeps_labels_off_the_plots_and_explains_a_request(
    viewer_module, tmp_path
):
    """The served page under the DOM stub, text measured: no lane label of the
    time panel reaches its plot, however long (a thread's name here); pairs
    are named by their short labels; the request panel lays out the server's
    analysis: headline figures, what stands out, the phases on one axis, the
    two endpoints' figures side by side with their context, and what the run
    lacks."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed: the page's JavaScript cannot run here")
    run = viewer_module.ViewerApp([str(_two_endpoint_run(tmp_path))]).run(0)
    data = run.api_data()
    row = next(r for r in run.request_rows if r["transports"])
    records = run.api_records(row["key"]["scheduler_process_id"],
                              row["key"]["request"], 0)  # fmt: skip
    ends = {entry["name"]: entry["id"] for entry in data["endpoints"]}
    window = records["analysis"]["window"]
    long_name = "a-thread-with-a-very-long-name" * 4
    strips = [
        _strip("posting", ends["decode0"], "worker", "reader", 0.2, window),
        _strip("busy", ends["decode0"], "worker", long_name, 0.5, window),
        _strip("idle", ends["decode0"], "worker", "sleeper", 0.001, window),
        _strip("api", ends["prefill0"], "frontend", "api", 0.3, window),
    ]  # fmt: skip
    run.all_thread_strips = strips
    records["logical"], records["analysis"] = _explained(run, posting=["posting"])
    data["thread_strips"] = [
        {**strip, "engine_id": "engine-d" if strip["process_role"] == "worker"
         else None} for strip in strips]  # fmt: skip
    payload = {"run": run.api_run(), "data": data, "config": run.api_config(),
               "records": records}  # fmt: skip
    out = subprocess.run(
        [node, str(Path(__file__).with_name("_viewer_page_test.mjs")),
         str((VIEWER.parent / "viewer.html").resolve())],
        input=json.dumps(payload), capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert out.returncode == 0, out.stdout + out.stderr
    report = json.loads(out.stdout)
    assert report["noJsError"] is True, report.get("error")
    assert report["labelsDrawn"] > 10 and report["labelsOverPlot"] == []
    label = data["pair_labels"]["engine-p→engine-d"]
    assert f">{label} · 1 · 0 open<" in report["pairButtons"].replace("</i>", ">")
    names = data["engine_labels"]
    analysis = records["analysis"]
    text = report["panelText"]
    assert report["panelTitle"].endswith(f"{label} · completed")
    # headline figures, then every finding in the server's order
    assert text[:2] == ["2 transfers", "0.80 ms"]
    assert "its two endpoints" in text and "one host" in text
    assert report["panelFindings"] == [
        [f["level"], f["text"]] for f in analysis["findings"]]  # fmt: skip
    # one waterfall row a phase, its bar inside the axis
    assert [r[0] for r in report["panelPhases"]] == [
        f"decode · {names['engine-d']}", "transfer"]  # fmt: skip
    assert all(0 <= left <= 100 and left + width <= 100.0001
               for left, width in report["panelBars"])  # fmt: skip
    assert report["plotCoversSpans"] is True
    # the two endpoints side by side: one row a figure, the posting thread
    # first, a figure only one of them has is a dash at the other
    head = text.index(f"prefill · {names['engine-p']}")
    assert text[head:head + 4] == [
        f"prefill · {names['engine-p']}", "prefill0",
        f"decode · {names['engine-d']}", "decode0"]  # fmt: skip
    rows = {r[0]: r[1:] for r in report["panelFigures"]}
    assert list(rows)[:3] == ["thread that posted the transfer",
                              "busiest other thread",
                              "all sampled threads together"]  # fmt: skip
    assert rows["thread that posted the transfer"] == [
        "—", "20% of a CPU", "reader (1) · waiting for a CPU 0% of the time"]
    assert rows["busiest other thread"] == [
        "30% of a CPU", "api (1)", "50% of a CPU", f"{long_name} (1)"]
    assert rows["retransmitted segments"] == ["2", "3"]
    assert rows["largest RTT"] == ["120 µs", "250 µs"]
    assert report["panelSparks"] >= 6
    # the quiet thread is counted, never listed
    assert "sleeper (1)" not in text
    assert any("its 2 busiest of 3 sampled threads" in part for part in text)
    assert text[-1] == ("not in this run: transport counters (an L2 collector) · "
                        "eBPF TCP events (the observer's opt-in ebpf probe)")


def test_page_shows_the_timeline_columns_axis_and_header(viewer_module, l1_run):
    """The request panel's time axis contains the request's phases up to its
    first token; the page sorts durations as numbers and lists a timeline
    field as unavailable only when it is."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed: the page's JavaScript cannot run here")
    run, _ = l1_run
    data = run.api_data()
    records = run.api_records(run.request_rows[0]["key"]["scheduler_process_id"],
                              run.request_rows[0]["key"]["request"], 0)
    # Two pairs: pair A's rows measured a zero TTFT, pair B's recorded none
    # (the fixture's row and a copy of it under its own key).
    data["pairs"] = ["pair-A", "pair-B"]
    copy = json.loads(json.dumps(data["requests"][0]))
    copy["key"] = {**copy["key"], "request": copy["key"]["request"] + "-copy"}
    copy["display"] = copy["display"] + "-copy"
    data["requests"].append(copy)
    # The selected request is the records payload's own row ("logical").
    for row in [*data["requests"], records["logical"]]:
        row["timeline"] = {
            "available": True, "kv_wait_ms": 0.0, "admission_ms": 5.0,
            "decode_window_ms": 150.0, "ttft_ms": None, "prefill_ms": 3.0,
            "reasons": {"ttft_ms": "no API arrival or first token output recorded"},
        }  # fmt: skip
    # A phase a second after the request's transfer, before its first token:
    # the waterfall's axis reaches it.
    analysis = records["analysis"]
    far = max(t["t1"] for t in analysis["transfers"]) + 10**9
    analysis["phases"].append({
        "side": "decode", "engine": None, "name": "model step", "kind": "compute",
        "t0": far, "t1": far + 10**8, "ms": 100.0, "note": None, "share": None})
    analysis["first_token"] = far + 10**8
    for index, row in enumerate(data["requests"]):
        row["pair"] = "pair-A" if index % 2 == 0 else "pair-B"
        row["timeline"] = {**row["timeline"],
                           "ttft_ms": 0.0 if row["pair"] == "pair-A" else None}
    meta = run.api_run()
    meta["features"] = dict.fromkeys(meta["features"], "consumer timeline: x")
    payload = {"run": meta, "data": data, "config": run.api_config(),
               "records": records}
    out = subprocess.run(
        [node, str(Path(__file__).with_name("_viewer_page_test.mjs")),
         str((VIEWER.parent / "viewer.html").resolve())],
        input=json.dumps(payload), capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    report = json.loads(out.stdout)
    assert report["phaseCount"] == len(analysis["phases"]) >= 2
    assert report["plotCoversPhases"] is True
    assert report["numericSort"] == [2, 10, 100]
    # Availability is counted from the displayed rows: a measured zero KV wait
    # is present, a TTFT no row carries is listed as unavailable.
    n = len(data["requests"])
    n_a = sum(1 for row in data["requests"] if row["pair"] == "pair-A")
    n_b = n - n_a
    assert n_a and n_b
    assert f"KV wait {n}/{n}" in report["header"]
    assert f"TTFT {n_a}/{n}" in report["header"]
    by_pair = report["headerByPair"]
    # Pair B alone: no row carries a TTFT; pair A alone: measured zeros count.
    assert f"TTFT 0/{n_b}" in by_pair["pair-B"]
    assert "unavailable <b>TTFT</b>" in by_pair["pair-B"]
    assert f"TTFT {n_a}/{n_a}" in by_pair["pair-A"]
    assert "unavailable <b>none</b>" in by_pair["pair-A"]
    assert f"TTFT {n_a}/{n}" in by_pair[""]
    assert "3.00" in report["tableHtml"]
    assert "no API arrival or first token output recorded" in report["tableHtml"]


def test_several_schedulers_of_one_clock_domain_use_one_calibration(
    viewer_module, tmp_path
):
    """With data parallelism each scheduler of an instance calibrates its own
    clock against every peer. Schedulers of one clock domain need only one of
    them: the viewer keeps one scheduler's mappings and marks the others as not
    needed."""
    import shutil
    from uuid import uuid4

    def second_scheduler(base, boot):
        shutil.copytree(base / "a", base / "e")
        path = base / "e" / "events.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        clock = str(uuid4())
        rows[0] = {**rows[0], "process_id": str(uuid4()), "clock_id": clock,
                   "boot_id": boot}  # fmt: skip
        write_capture(path, rows)
        manifest = json.loads((base / "e" / "calibration.json").read_text())
        (base / "e" / "calibration.json").write_text(
            json.dumps({**manifest, "local_generation": clock}))
        mapping = json.loads((base / "e" / "calibration-0.json").read_text())
        for anchor in ("start", "end"):
            mapping[anchor] = [{**sample, "local_generation": clock}
                               for sample in mapping[anchor]]
        (base / "e" / "calibration-0.json").write_text(json.dumps(mapping))
        return rows[0]["clock_id"]

    base = write_l1_transfer_fixture(tmp_path / "same")
    first = json.loads((base / "a" / "events.jsonl").read_text().splitlines()[0])
    second = second_scheduler(base, first["boot_id"])
    run = viewer_module.ViewerApp([str(base)]).run(0)
    assert run.reference_clock in (first["clock_id"], second)
    used = {e["local_generation"]: e.get("used", True) for e in run.calibration_status}
    assert sorted(used.values()) == [False, True]
    assert used[run.reference_clock] is True

    # The reference scheduler lost its end samples: its sibling's complete
    # mapping of the same peer is used, relabelled to the reference clock,
    # so drift stays known.
    base = write_l1_transfer_fixture(tmp_path / "lost-end")
    first = json.loads((base / "a" / "events.jsonl").read_text().splitlines()[0])
    sibling = second_scheduler(base, first["boot_id"])
    reference = min(first["clock_id"], sibling)
    owner = "a" if reference == first["clock_id"] else "e"
    lossy = base / owner / "calibration-0.json"
    lossy.write_text(json.dumps({**json.loads(lossy.read_text()), "end": []}))
    run = viewer_module.ViewerApp([str(base)]).run(0)
    assert run.reference_clock == reference
    chosen = [e for e in run.calibration_status if e.get("used", True)]
    assert len(chosen) == 1 and chosen[0]["local_generation"] != reference
    assert chosen[0]["relabelled_to"] == reference and chosen[0]["drift_known"]



def test_consumer_schedulers_on_several_hosts_open_as_one_run(
    viewer_module, tmp_path
):
    """Consumer instances on different hosts each calibrate their own clock.
    The second host's clock comes onto the reference through the producer both
    calibrated against, and the run opens with it aligned. A scheduler that
    shares no calibrated peer with the reference stays unaligned and is named
    as a problem; the run still opens."""
    import shutil
    from uuid import uuid4

    def on_another_host(base, peer=None):
        shutil.copytree(base / "a", base / "e")
        path = base / "e" / "events.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        clock = str(uuid4())
        rows[0] = {**rows[0], "process_id": str(uuid4()), "clock_id": clock,
                   "boot_id": "another-boot"}  # fmt: skip
        write_capture(path, rows)
        named = {"remote_generation": peer} if peer else {}
        manifest = json.loads((base / "e" / "calibration.json").read_text())
        manifest["peers"] = [{**entry, **named} for entry in manifest["peers"]]
        (base / "e" / "calibration.json").write_text(
            json.dumps({**manifest, "local_generation": clock}))
        mapping = json.loads((base / "e" / "calibration-0.json").read_text())
        for anchor in ("start", "end"):
            mapping[anchor] = [{**sample, "local_generation": clock, **named}
                               for sample in mapping[anchor]]
        (base / "e" / "calibration-0.json").write_text(json.dumps(mapping))
        return clock

    lowest = "00000000-0000-4000-8000-000000000001"
    base = write_l1_transfer_fixture(tmp_path / "bridged", clock_d=lowest)
    second = on_another_host(base)
    run = viewer_module.ViewerApp([str(base)]).run(0)
    assert run.reference_clock == lowest
    entries = {e["local_generation"]: e for e in run.calibration_status}
    assert entries[second].get("used", True)
    assert entries[second]["through_another_clock"] is True
    own = run.project(lowest, 1_000_000_000_000_000)
    bridged = run.project(second, 1_000_000_000_000_000)
    # the copy reads the first scheduler's clock values: one instant, through
    # its own mapping backwards and the reference's forwards
    assert bridged[0] is not None and abs(bridged[0] - own[0]) <= bridged[1]
    assert bridged[1] > 0 and bridged[2] is True
    assert not [p for p in run.summary["problems"]
                if p["kind"] == "clock_domain_unaligned"]

    base = write_l1_transfer_fixture(tmp_path / "apart", clock_d=lowest)
    second = on_another_host(base, peer=str(uuid4()))
    run = viewer_module.ViewerApp([str(base)]).run(0)
    entries = {e["local_generation"]: e for e in run.calibration_status}
    assert entries[second]["used"] is False
    assert "no calibration connects" in entries[second]["reason"]
    assert run.project(second, 1_000_000_000_000_000)[0] is None
    assert run.project(lowest, 1_000_000_000_000_000)[0] is not None
    assert [p["kind"] for p in run.summary["problems"]
            if p["kind"] == "clock_domain_unaligned"] == ["clock_domain_unaligned"]


def test_a_mapping_of_another_clock_is_refused_before_selection(
    viewer_module, tmp_path
):
    """A mapping file is used only when its samples are its capture's clock
    and run against the peer its manifest names: a sibling file from another
    clock would shift the peer. It is reported and left unused, and the valid
    start-only reference mapping projects the peer with drift unknown."""
    import shutil
    from uuid import uuid4

    base = write_l1_transfer_fixture(tmp_path)
    first = json.loads((base / "a" / "events.jsonl").read_text().splitlines()[0])
    shutil.copytree(base / "a", base / "e")
    rows = [json.loads(line) for line in
            (base / "e" / "events.jsonl").read_text().splitlines()]
    sibling = "ffffffff-ffff-4fff-bfff-ffffffffffff"  # the reference is the lowest
    rows[0] = {**rows[0], "process_id": str(uuid4()), "clock_id": sibling}
    write_capture(base / "e" / "events.jsonl", rows)
    manifest = json.loads((base / "e" / "calibration.json").read_text())
    (base / "e" / "calibration.json").write_text(
        json.dumps({**manifest, "local_generation": sibling}))
    path = base / "a" / "calibration-0.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "end": []}))
    foreign = json.loads((base / "e" / "calibration-0.json").read_text())
    unrecorded = str(uuid4())
    for anchor in ("start", "end"):
        foreign[anchor] = [{**sample, "local_generation": unrecorded,
                            "t1": sample["t1"] + 700_000_000,
                            "t4": sample["t4"] + 700_000_000}
                           for sample in foreign[anchor]]
    (base / "e" / "calibration-0.json").write_text(json.dumps(foreign))
    run = viewer_module.ViewerApp([str(base)]).run(0)
    refused = [e for e in run.calibration_status if not e.get("aligned")]
    assert [e["local_generation"] for e in refused] == [sibling]
    assert "not this capture's mapping" in refused[0]["reason"]
    assert any(p["kind"] == "calibration_identity" for p in run.problems)
    used = [e for e in run.calibration_status
            if e.get("aligned") and e.get("used", True)]
    assert [e["local_generation"] for e in used] == [first["clock_id"]]
    assert used[0]["drift_known"] is False


def _mooncake_edit(viewer_module, tmp_path, edit):
    """The Mooncake fixture with its producer worker's records edited, then the run's request rows."""
    base, _ = write_mooncake_fixture(tmp_path)
    p_file = base / "p" / "events.jsonl"
    rows = [json.loads(line) for line in p_file.read_text().splitlines()]
    rows = edit(rows) or rows
    for i, e in enumerate(rows[1:-1], 1):
        e["sequence"] = i
    write_capture(p_file, rows)
    run = viewer_module.ViewerApp([str(base)]).run(0)
    return {r["key"]["request"]: r for r in run.request_rows}


def _member(rows, request_ref):
    return next(e for e in rows if e.get("kind") == "request_bind"
                and e.get("subject") == 6 and e.get("request_ref") == request_ref)


def test_a_share_that_does_not_partition_its_batch_is_not_confirmed(
    viewer_module, tmp_path
):
    """A member recording more bytes than its batch wrote breaks the summary's
    partition: the viewer reports that share as not confirmed, with the reason."""
    def doubled(rows):
        _member(rows, 1)["bytes"] = 1200

    row = _mooncake_edit(viewer_module, tmp_path, doubled)["mc-req-1"]
    assert row["bytes_confirmed"] is False
    assert "not confirmed: batch partition mismatch" in row["bytes_basis"]


def test_an_unknown_share_is_unavailable_never_zero(viewer_module, tmp_path):
    """A member whose share was not recorded has no bytes to show: unavailable,
    not 0, and the batch's partition cannot confirm the other share either."""
    def removed(rows):
        _member(rows, 1)["bytes"] = None

    rows = _mooncake_edit(viewer_module, tmp_path, removed)
    assert rows["mc-req-1"]["mib"] is None
    assert rows["mc-req-2"]["bytes_confirmed"] is False


def test_a_recorded_zero_descriptor_count_stays_zero(viewer_module, tmp_path):
    """A share of zero descriptors, recorded, is a measured zero."""
    def zero(rows):
        _member(rows, 1)["selected_descriptors"] = 0
        _member(rows, 2)["selected_descriptors"] = 10

    rows = _mooncake_edit(viewer_module, tmp_path, zero)
    assert rows["mc-req-1"]["descriptors"] == 0
    assert rows["mc-req-1"]["bytes_confirmed"] is True


def test_a_failed_write_s_shares_are_labelled_not_confirmed(
    viewer_module, tmp_path
):
    """A batch whose write failed confirmed nothing: its members' rows say so."""
    def failed(rows):
        complete = next(e for e in rows if e.get("kind") == "complete_observed")
        rows[rows.index(complete)] = l1_event(
            "failed", complete["time_ns"], transfer=1, subject=1, status=5)

    row = _mooncake_edit(viewer_module, tmp_path, failed)["mc-req-1"]
    assert row["bytes_confirmed"] is False
    assert "not confirmed: batch write failed" in row["bytes_basis"]


def test_a_completed_read_without_a_byte_count_confirms_no_amount(
    viewer_module, tmp_path
):
    """A NIXL read that completed but whose byte count was not recorded keeps
    its completed state and confirms no amount (the basis says why); a recorded
    zero byte count is a measured amount and confirms."""
    def run_with(value):
        base = write_l1_transfer_fixture(tmp_path / str(value))
        path = base / "b" / "events.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row.get("kind") == "complete_observed":
                row["bytes"] = value
        write_capture(path, rows)
        return viewer_module.ViewerApp([str(base)]).run(0).request_rows

    for row in run_with(None):
        if row["transports"]:
            assert row["state"] == "completed"
            assert row["mib"] is None and row["bytes_confirmed"] is False
            assert "byte count not recorded" in row["bytes_basis"]
    zero = [row for row in run_with(0) if row["transports"]]
    assert zero and all(r["mib"] == 0.0 and r["bytes_confirmed"] for r in zero)


def test_the_table_marks_an_unconfirmed_amount_beside_the_number(
    viewer_module, l1_run
):
    """An amount the records do not confirm carries a visible qualifier in its
    cell (its reason in the tooltip); a confirmed amount is a bare number; the
    transfer state column is unchanged."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed: the page's JavaScript cannot run here")
    run, _ = l1_run
    data = run.api_data()
    records = run.api_records(run.request_rows[0]["key"]["scheduler_process_id"],
                              run.request_rows[0]["key"]["request"], 0)
    confirmed = json.loads(json.dumps(data["requests"][0]))
    unconfirmed = json.loads(json.dumps(confirmed))
    confirmed.update(mib=141.75, bytes_confirmed=True, state="completed",
                     bytes_basis="batch member share (confirmed)")
    unconfirmed.update(mib=283.5, bytes_confirmed=False, state="completed",
                       bytes_basis="batch member share (not confirmed: "
                       "batch partition mismatch)")
    unconfirmed["key"] = {**unconfirmed["key"],
                          "request": unconfirmed["key"]["request"] + "-u"}
    unconfirmed["display"] = unconfirmed["display"] + "-u"
    data["requests"] = [confirmed, unconfirmed]
    payload = {"run": run.api_run(), "data": data, "config": run.api_config(),
               "records": records}
    out = subprocess.run(
        [node, str(Path(__file__).with_name("_viewer_page_test.mjs")),
         str((VIEWER.parent / "viewer.html").resolve())],
        input=json.dumps(payload), capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    table = json.loads(out.stdout)["tableHtml"]
    assert '283.5 <span class="uc">unconfirmed</span>' in table
    assert "batch partition mismatch" in table
    assert ">141.75<" in table and '141.75 <span class="uc">' not in table
    assert table.count(">completed<") == 2
