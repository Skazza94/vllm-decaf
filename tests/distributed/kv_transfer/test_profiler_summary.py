# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real recorder and sink into the offline summary; no fabricated rows."""

import json
import os
import re
import shutil
import time
from pathlib import Path
from uuid import uuid4

import pytest

from vllm.kv_profiling.config import NetworkProfilerConfig
from vllm.kv_profiling.core import ProcessRecorder
from vllm.kv_profiling.schema import EventKind, Failure, Transport
from vllm.kv_profiling.summary import (
    _COMPLETE,
    _POST_RETURN,
    _PREPARED,
    _REQUEST_KINDS,
    summarize,
)

C1 = os.environ.get("PROFILER_SUMMARY_C1")
POSITIVE = os.environ.get("PROFILER_SUMMARY_POSITIVE")


def fields(
    kind,
    request=None,
    *,
    context=0,
    handoff=None,
    peer=None,
    handle=None,
    size=None,
    selected=None,
    merged=None,
    aux0=None,
    aux1=None,
    transport=Transport.TCP,
    status=0,
    subject=0,
):
    """The sixteen positional fields of the native record call."""
    return (
        kind,
        context,
        request,
        handoff,
        peer,
        handle,
        size,
        selected,
        merged,
        None,
        None,
        aux0,
        aux1,
        transport,
        status,
        subject,
    )


@pytest.fixture
def recorders(tmp_path):
    resources = []

    def create(**overrides):
        options = dict(
            level="l1",
            run_id=str(uuid4()),
            output_dir=str(tmp_path),
            ring_records=128,
            id_slots=32,
            id_bytes=4096,
            handle_slots=16,
            shutdown_timeout_s=2,
            context={
                "role": "worker",
                "kv_role": "kv_consumer",
                "engine_id": "engine-decode",
                "backend": ["Test"],
                "transport": "tcp",
                "rank": 0,
            },
        )
        options.update(overrides)
        recorder = ProcessRecorder(NetworkProfilerConfig(**options))
        resources.append(recorder)
        return recorder

    yield create
    for recorder in resources:
        recorder.close()
        if recorder.ring_dir.exists():
            shutil.rmtree(recorder.ring_dir)


def rows_of(recorder):
    path = recorder.output_dir / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def generation_of(recorder, selected):
    """The native generation allocated for the bind with these descriptors."""
    return next(
        row["transfer"]
        for row in rows_of(recorder)
        if row.get("kind") == "transfer_bind"
        and row["selected_descriptors"] == selected
    )


def kinds_of(summary):
    """The problem kinds of a summary, apart from the adapter's health: the bare recorders of these tests have no adapter,
    hence no ``profiler.json`` (that case has its own test)."""
    return [p["kind"] for p in summary["problems"] if p["kind"] != "adapter_unhealthy"]


def by_transfer(summary, transfer):
    return next(
        item for item in summary["transfers"] if item["transfer"] == transfer
    )


def test_literal_kind_sets_match_the_schema():
    names = {item.name.lower() for item in EventKind}
    assert _PREPARED | _POST_RETURN | _COMPLETE | _REQUEST_KINDS <= names


def test_known_sequence_is_summarized_exactly(recorders):
    run_id = str(uuid4())
    recorder = recorders(run_id=run_id)
    assert recorder.wait_ready()
    record = recorder.record
    record(*fields(EventKind.HANDSHAKE_BEGIN, peer="prod-engine"))
    record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-c",
            handoff="req-p",
            peer="prod-engine",
            handle=5,
            selected=10,
            aux0=0,
            subject=0,
        )
    )
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-c",
            handoff="req-p",
            peer="prod-engine",
            handle=6,
            selected=20,
            aux0=0,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=5))
    record(*fields(EventKind.POST_RETURN, handle=6))
    record(
        *fields(
            EventKind.COMPLETE_OBSERVED,
            handle=5,
            size=1000,
            merged=10,
            aux0=100,
            aux1=200,
            subject=1,
        )
    )
    record(
        *fields(
            EventKind.FAILED,
            handle=6,
            status=int(Failure.TRANSFER_FAILED),
            subject=1,
        )
    )
    record(*fields(EventKind.HANDSHAKE_END, peer="prod-engine"))
    record(*fields(EventKind.RELEASE_REQUESTED, "req-c", subject=2))
    record(*fields(EventKind.TRANSFER_RETIRE, handle=5))
    result = recorder.close()
    assert result.saved and result.complete
    # An orphan post of an unknown generation is recorded loss-free on its
    # own recorder; the summary reports it, and never summarizes less.
    orphan = recorders(run_id=run_id)
    assert orphan.wait_ready()
    orphan.record(*fields(EventKind.POST_RETURN, handle=99))
    orphan_result = orphan.close()
    assert orphan_result.saved and not orphan_result.complete

    def time(kind, transfer=None):
        return next(
            row["time_ns"]
            for row in rows_of(recorder)
            if row.get("kind") == kind
            and (transfer is None or row["transfer"] == transfer)
        )

    summary = summarize([recorder.output_dir, orphan.output_dir])
    # The orphan post's handle was never bound, so the recorder drops the
    # generation (loss) and the summary reports the event it cannot pair.
    summary_problems = set(kinds_of(summary))
    assert summary_problems == {"capture_loss", "orphan_transfer_event"}
    assert len(summary["transfers"]) == 2
    # The recorder maps local handles to sequential native generations.
    gen_done = generation_of(recorder, 10)
    gen_failed = generation_of(recorder, 20)
    done = by_transfer(summary, gen_done)
    failed = by_transfer(summary, gen_failed)
    assert done["state"] == "completed"
    assert done["bytes"] == 1000
    assert done["selected_descriptors"] == 10
    assert done["merged_descriptors"] == 10
    assert done["nixl_post_us"] == 100
    assert done["nixl_xfer_us"] == 200
    assert done["prepared_to_posted_ns"] == (
        time("post_return", gen_done) - time("transfer_bind", gen_done)
    )
    assert done["posted_to_completed_ns"] == (
        time("complete_observed", gen_done) - time("post_return", gen_done)
    )
    assert done["throughput_bytes_per_s"] == (
        1000 * 1_000_000_000 / done["posted_to_completed_ns"]
    )
    assert done["handshake_duration_ns"] == (
        time("handshake_end") - time("handshake_begin")
    )
    assert done["retired_time_ns"] == time("transfer_retire", gen_done)
    assert failed["state"] == "failed"
    assert failed["failure_code"] == "TRANSFER_FAILED"
    assert failed["posted_to_completed_ns"] is None
    assert failed["throughput_bytes_per_s"] is None
    assert len(summary["requests"]) == 1
    request = summary["requests"][0]
    assert request["request"] == "req-c"
    # One completed READ does not complete a request whose other READ failed.
    assert request["state"] == "failed"
    assert request["post_completion_failures"] == []
    assert request["transfers"] == 2
    assert request["request_occurrence"] == 0
    assert request["bytes"] == 1000 and request["bytes_samples"] == 1
    assert request["duration_sum_ns"] == (
        (time("complete_observed", gen_done)
         - time("transfer_bind", gen_done))
        + (time("failed", gen_failed) - time("transfer_bind", gen_failed))
    )
    assert request["duration_sum_samples"] == 2
    assert request["release_requested_time_ns"] == time("release_requested")
    assert request["failures"] == []
    key = summary["aggregates"]["transfers"]["Test/tcp (configured)"]
    assert key["count"] == 2 and key["completed"] == 1 and key["failed"] == 1
    assert key["incomplete"] == 0
    assert key["bytes"] == {"sum": 1000, "samples": 1}
    assert key["posted_to_completed_ns"]["samples"] == 1
    assert key["posted_to_completed_ns"]["p50"] == done[
        "posted_to_completed_ns"
    ]
    handshake = summary["aggregates"]["handshakes"]["Test/tcp (configured)"]
    assert handshake["count"] == 1
    assert handshake["duration_ns"]["p50"] == done["handshake_duration_ns"]
    scopes = [item["scope"] for item in summary["not_available"]]
    assert "per transfer" in scopes and "per request" in scopes


def test_multi_rank_handshake_and_request_edges(recorders):
    run_id = str(uuid4())
    consumer = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_consumer",
            "engine_id": "engine-decode",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        }
    )
    producer_a = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_producer",
            "engine_id": "prod",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    producer_b = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_producer",
            "engine_id": "prod",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 1,
        }
    )
    for recorder in (consumer, producer_a, producer_b):
        assert recorder.wait_ready()
    record = consumer.record
    record(*fields(EventKind.HANDSHAKE_BEGIN, peer="prod"))
    # Rank 1 answers first with a distinct remote rank; the rank-0 end is a
    # separate rank end of the same attempt, and the attempt counts once.
    record(*fields(EventKind.HANDSHAKE_END, peer="prod", aux0=0, subject=1))
    record(*fields(EventKind.HANDSHAKE_END, peer="prod", aux0=0, subject=0))
    record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    record(*fields(EventKind.HANDOFF, "req-c", handoff="req-p", peer="prod"))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-c",
            handoff="req-p",
            peer="prod",
            handle=10,
            selected=4,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=10))
    record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=10, size=64, subject=1)
    )
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-c",
            handoff="req-p",
            peer="prod",
            handle=11,
            selected=5,
            subject=1,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=11))
    record(
        *fields(
            EventKind.COMPLETE_OBSERVED, handle=11, size=32, subject=1
        )
    )
    record(
        *fields(
            EventKind.FAILED,
            "req-c",
            status=int(Failure.LATE_NOTIFICATION),
            subject=0,
        )
    )
    # A second READ of this occurrence is still running: the request stays
    # incomplete until every transfer finishes.
    record(*fields(EventKind.REQUEST_BIND, request="req-e"))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-e",
            handoff="req-p",
            peer="prod",
            handle=12,
            selected=6,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=12))
    # Repeated ids stay separate occurrences, each carrying its own READ.
    record(*fields(EventKind.REQUEST_BIND, request="req-d"))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-d",
            handoff="req-p",
            peer="prod",
            handle=20,
            selected=7,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=20))
    record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=20, size=70, subject=1)
    )
    record(*fields(EventKind.REQUEST_BIND, request="req-d"))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-d",
            handoff="req-p",
            peer="prod",
            handle=21,
            selected=8,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=21))
    record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=21, size=80, subject=1)
    )
    # One producer id recorded by two processes of one engine: the join is
    # ambiguous and stays unavailable rather than guessed.
    for producer in (producer_a, producer_b):
        producer.record(*fields(EventKind.REQUEST_BIND, request="req-p"))
        producer.record(
            *fields(EventKind.HANDOFF, "req-p", peer="prod",
                    aux0=1, aux1=2, subject=1)
        )
    assert producer_a.close().saved and producer_b.close().saved
    result = consumer.close()
    assert result.saved
    summary = summarize(
        [producer_a.output_dir, producer_b.output_dir, consumer.output_dir]
    )
    handshakes = summary["aggregates"]["handshakes"]["Test/tcp (configured)"]
    assert handshakes["count"] == 1
    (consumer_handshake,) = [
        item
        for item in summary["handshakes"]
        if item["state"] == "completed"
    ]
    assert consumer_handshake["peer"] == "prod"
    ranks = {end["subject"] for end in consumer_handshake["ends"]}
    assert ranks == {0, 1}
    by_rank = {item["source_rank"]: item for item in summary["transfers"]
               if item["request"] == "req-c"}
    assert by_rank[0]["state"] == "completed"
    assert by_rank[0]["handshake_duration_ns"] is not None
    assert by_rank[1]["state"] == "completed"
    assert by_rank[1]["handshake_duration_ns"] is not None
    aggregate = summary["aggregates"]["transfers"]["Test/tcp (configured)"]
    assert aggregate["count"] == 5 and aggregate["completed"] == 4
    assert aggregate["incomplete"] == 1
    request = next(
        item
        for item in summary["requests"]
        if item["request"] == "req-c"
    )
    assert request["state"] == "completed"
    assert request["transfers"] == 2
    assert [item["code"] for item in request["failures"]] == [
        "LATE_NOTIFICATION"
    ]
    # The late-notification error is cleanup after all movement completed.
    assert request["post_completion_failures"] == request["failures"]
    incomplete = next(
        item for item in summary["requests"] if item["request"] == "req-e"
    )
    assert incomplete["state"] == "incomplete"
    assert incomplete["transfers"] == 1
    assert incomplete["post_completion_failures"] == []
    (join,) = summary["joins"]
    assert join["matches"] == 2 and join["ambiguous"]
    assert not join["joined"]
    reasons = [item["reason"] for item in summary["not_available"]]
    assert any("ambiguous" in reason for reason in reasons)
    # The two req-d occurrences carry exactly their own READ each: sizes,
    # counts and first posts are never pooled across occurrences.
    occurrences = [
        item for item in summary["requests"] if item["request"] == "req-d"
    ]
    assert [item["request_occurrence"] for item in occurrences] == [0, 1]
    assert [item["transfers"] for item in occurrences] == [1, 1]
    assert [item["bytes"] for item in occurrences] == [70, 80]
    assert all(item["state"] == "completed" for item in occurrences)
    assert len(
        {item["first_posted_time_ns"] for item in occurrences}
    ) == 2
    # Without calibration no cross-process span is invented; this join is
    # ambiguous, so nothing was joinable in the first place.
    assert summary["cross_process_spans"] == []


def test_handshake_attempts_by_role(recorders):
    """Served replies belong to schedulers; worker ends without a begin are
    problems, and repeated begins are separate attempts that each count."""
    run_id = str(uuid4())
    worker = recorders(
        run_id=run_id,
        context={
            "role": "worker",
            "kv_role": "kv_consumer",
            "engine_id": "engine-decode",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        }
    )
    scheduler = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_producer",
            "engine_id": "prod",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        }
    )
    assert worker.wait_ready() and scheduler.wait_ready()
    # A worker peer end before any begin: no local begin, no duration.
    worker.record(*fields(EventKind.HANDSHAKE_END, peer="p", subject=0))
    worker.record(*fields(EventKind.HANDSHAKE_BEGIN, peer="p"))
    worker.record(*fields(EventKind.HANDSHAKE_END, peer="p", subject=0))
    worker.record(*fields(EventKind.HANDSHAKE_BEGIN, peer="p"))
    worker.record(*fields(EventKind.HANDSHAKE_END, peer="p", subject=0))
    assert worker.close().saved
    # The producer scheduler's served reply has no local begin by design.
    scheduler.record(*fields(EventKind.HANDSHAKE_END, peer="engine-decode"))
    assert scheduler.close().saved
    summary = summarize([worker.output_dir, scheduler.output_dir])
    kinds = set(kinds_of(summary))
    assert kinds == {"missing_handshake_begin"}
    states = [(item["peer"], item["state"]) for item in summary["handshakes"]]
    completed = [
        item for item in summary["handshakes"] if item["state"] == "completed"
    ]
    assert ("engine-decode", "served_reply") in states
    assert ("p", "no_local_begin") not in states
    assert len(completed) == 2
    assert {item["peer"] for item in completed} == {"p"}
    aggregate = summary["aggregates"]["handshakes"]["Test/tcp (configured)"]
    # The two attempts are two handshakes; each its own begin/end interval.
    assert aggregate["count"] == 2
    assert aggregate["duration_ns"]["samples"] == 2


def test_setup_failure_and_aggregate_after_failure(recorders):
    """A required setup failure keeps the request failed even when every
    created handle completes, and receive-finished cannot mark a failed
    request successful."""
    run_id = str(uuid4())
    worker = recorders(
        run_id=run_id,
        context={
            "role": "worker",
            "kv_role": "kv_consumer",
            "engine_id": "engine-decode",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    scheduler = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_consumer",
            "engine_id": "engine-decode",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    assert worker.wait_ready() and scheduler.wait_ready()
    record = worker.record
    record(*fields(EventKind.REQUEST_BIND, request="req-s"))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-s",
            handoff="req-p",
            peer="prod",
            handle=1,
            selected=4,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=1))
    # A sibling READ fails setup before the running READ completes: the
    # required work of this request never fully succeeded.
    record(
        *fields(
            EventKind.FAILED,
            "req-s",
            status=int(Failure.TRANSFER_SETUP_FAILED),
            subject=0,
        )
    )
    record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=1, size=10, subject=1)
    )
    assert worker.close().saved
    # A receive that failed, followed by the terminal aggregate event.
    scheduler.record(*fields(EventKind.REQUEST_BIND, request="req-f"))
    scheduler.record(
        *fields(
            EventKind.FAILED,
            "req-f",
            status=int(Failure.TRANSFER_FAILED),
            subject=0,
        )
    )
    scheduler.record(
        *fields(EventKind.COMPLETE_OBSERVED, request="req-f", subject=2)
    )
    assert scheduler.close().saved
    summary = summarize([worker.output_dir, scheduler.output_dir])
    requests = {
        item["request"]: item for item in summary["requests"]
    }
    assert requests["req-s"]["state"] == "failed"
    assert [
        item["code"] for item in requests["req-s"]["failures"]
    ] == ["TRANSFER_SETUP_FAILED"]
    assert requests["req-s"]["post_completion_failures"] == []
    assert requests["req-s"]["transfers"] == 1
    # The aggregate receive-finished event is kept with its time, but it
    # does not turn the failed request successful.
    assert requests["req-f"]["state"] == "failed"
    assert requests["req-f"]["recv_finished_time_ns"] is not None
    assert requests["req-f"]["post_completion_failures"] == []


def test_span_selects_by_projected_order_and_consumer_identity(
    recorders, tmp_path
):
    """The earliest READ is chosen after projection, and only among READs
    of the consumer's own engine and request."""
    from vllm.kv_profiling.clock import ClockMapping, ClockSample

    run_id = str(uuid4())

    def engine(engine_id, role="worker", kv="kv_consumer", rank=0):
        return recorders(
            run_id=run_id,
            context={
                "role": role,
                "kv_role": kv,
                "engine_id": engine_id,
                "backend": ["Test"],
                "transport": "tcp",
                "rank": rank,
            },
        )

    producer = engine("prod", role="scheduler", kv="kv_producer")
    scheduler = engine("engine-decode", role="scheduler")
    unrelated = engine("other-engine")
    worker_a = engine("engine-decode", rank=0)
    worker_b = engine("engine-decode", rank=1)
    for recorder in (
        producer, scheduler, unrelated, worker_a, worker_b,
    ):
        assert recorder.wait_ready()
    producer.record(*fields(EventKind.REQUEST_BIND, request="req-p"))
    producer.record(
        *fields(EventKind.HANDOFF, "req-p", peer="prod",
                aux0=1, aux1=2, subject=1)
    )
    assert producer.close().saved
    # An unrelated consumer engine records the earliest raw READ of the
    # same producer identity: it must not be selected for the span.
    unrelated.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    unrelated.record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-c",
            handoff="req-p",
            peer="prod",
            handle=30,
            selected=9,
            subject=0,
        )
    )
    unrelated.record(*fields(EventKind.POST_RETURN, handle=30))
    unrelated.record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=30, size=5, subject=1)
    )
    assert unrelated.close().saved
    scheduler.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    scheduler.record(
        *fields(EventKind.HANDOFF, "req-c", handoff="req-p", peer="prod")
    )
    assert scheduler.close().saved
    for recorder, handle, selected, size in (
        (worker_a, 1, 1, 10),
        (worker_b, 2, 2, 20),
    ):
        recorder.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
        recorder.record(
            *fields(
                EventKind.TRANSFER_BIND,
                "req-c",
                handoff="req-p",
                peer="prod",
                handle=handle,
                selected=selected,
                subject=0,
            )
        )
        recorder.record(*fields(EventKind.POST_RETURN, handle=handle))
        recorder.record(
            *fields(
                EventKind.COMPLETE_OBSERVED,
                handle=handle,
                size=size,
                subject=1,
            )
        )
    assert worker_a.close().saved and worker_b.close().saved

    def clock_of(recorder):
        (meta,) = [
            row for row in rows_of(recorder) if row.get("type") == "metadata"
        ]
        return meta["clock_id"]

    reference = clock_of(producer)
    # worker_a projects by identity (raw RTT 1000); worker_b's clock runs
    # far behind, so its small raw values project later than worker_a's.
    samples = {
        worker_a: (1000, 1000, 2000, 2000),
        worker_b: (0, 0, 0, 1_000_000),
    }
    files = []
    for recorder, times in samples.items():
        mapping = ClockMapping.from_samples(
            [
                ClockSample(
                    run_id=run_id,
                    local_generation=reference,
                    remote_generation=clock_of(recorder),
                    t1=times[0],
                    t2=times[1],
                    t3=times[2],
                    t4=times[3],
                )
            ]
        )
        path = tmp_path / f"calibration-{len(files)}.json"
        path.write_text(json.dumps(mapping.to_json()))
        files.append(str(path))
    summary = summarize(
        [
            producer.output_dir,
            scheduler.output_dir,
            unrelated.output_dir,
            worker_a.output_dir,
            worker_b.output_dir,
        ],
        calibration=files,
    )
    (span,) = summary["cross_process_spans"]
    # worker_b has the earliest raw post value, but worker_a is earliest
    # after projection, and the unrelated engine is excluded.
    assert span["post_source"] == 3
    assert span["uncertainty_ns"] == 1000

    def only_time(recorder, kind):
        (event,) = [
            row for row in rows_of(recorder) if row.get("kind") == kind
        ]
        return event["time_ns"]

    assert span["duration_ns"] == (
        only_time(worker_a, "post_return")
        - only_time(producer, "handoff")
    )
    (join,) = summary["joins"]
    assert join["joined"] and not join["ambiguous"]


def test_one_incoming_handoff_with_two_producer_occurrences(recorders):
    """Occurrence ordinals are local, not correlation evidence: with one
    consumer incoming handoff and two producer outgoing handoffs of the
    same recorded identity, the join stays ambiguous and no span is made."""
    run_id = str(uuid4())

    producer = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_producer",
            "engine_id": "prod",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    consumer = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_consumer",
            "engine_id": "engine-decode",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    assert producer.wait_ready() and consumer.wait_ready()
    producer.record(*fields(EventKind.REQUEST_BIND, request="req-p"))
    producer.record(
        *fields(EventKind.HANDOFF, "req-p", peer="prod",
                aux0=1, aux1=2, subject=1)
    )
    producer.record(
        *fields(EventKind.HANDOFF, "req-p", peer="prod",
                aux0=2, aux1=3, subject=1)
    )
    assert producer.close().saved
    consumer.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    consumer.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    consumer.record(
        *fields(EventKind.HANDOFF, "req-c", handoff="req-p", peer="prod")
    )
    assert consumer.close().saved
    summary = summarize([producer.output_dir, consumer.output_dir])
    (join,) = summary["joins"]
    assert join["matches"] == 2 and join["ambiguous"]
    assert not join["joined"]
    assert summary["cross_process_spans"] == []
    reasons = [item["reason"] for item in summary["not_available"]]
    assert any("ambiguous" in reason for reason in reasons)


def test_setup_failure_after_completed_read_stays_failed(recorders):
    """A setup failure recorded after a finished READ is still required
    work that failed: timestamps never rebrand it as cleanup."""
    recorder = recorders()
    assert recorder.wait_ready()
    record = recorder.record
    record(*fields(EventKind.REQUEST_BIND, request="req-s"))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-s",
            handoff="req-p",
            peer="prod",
            handle=1,
            selected=4,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=1))
    record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=1, size=10, subject=1)
    )
    record(
        *fields(
            EventKind.FAILED,
            "req-s",
            status=int(Failure.TRANSFER_SETUP_FAILED),
            subject=0,
        )
    )
    assert recorder.close().saved
    summary = summarize([recorder.output_dir])
    (request,) = summary["requests"]
    assert request["state"] == "failed"
    assert [item["code"] for item in request["failures"]] == [
        "TRANSFER_SETUP_FAILED"
    ]
    assert request["post_completion_failures"] == []
    # A real late-notification error after proven movement stays cleanup.
    recorder2 = recorders()
    assert recorder2.wait_ready()
    recorder2.record(*fields(EventKind.REQUEST_BIND, request="req-l"))
    recorder2.record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-l",
            handoff="req-p",
            peer="prod",
            handle=1,
            selected=4,
            subject=0,
        )
    )
    recorder2.record(*fields(EventKind.POST_RETURN, handle=1))
    recorder2.record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=1, size=10, subject=1)
    )
    recorder2.record(
        *fields(
            EventKind.FAILED,
            "req-l",
            status=int(Failure.LATE_NOTIFICATION),
            subject=0,
        )
    )
    assert recorder2.close().saved
    summary = summarize([recorder2.output_dir])
    (request,) = summary["requests"]
    assert request["state"] == "completed"
    assert request["post_completion_failures"] == request["failures"]


def test_worker_occurrence_ambiguity_and_missing_engine(recorders, tmp_path):
    """Two worker occurrences of one recorded identity stop the span, and a
    consumer without its engine identity can never wildcard one."""
    from vllm.kv_profiling.clock import ClockMapping, ClockSample

    run_id = str(uuid4())
    producer = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_producer",
            "engine_id": "prod",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    scheduler = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_consumer",
            "engine_id": "engine-decode",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    engineless = recorders(
        run_id=run_id,
        context={
            "role": "scheduler",
            "kv_role": "kv_consumer",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    worker = recorders(
        run_id=run_id,
        context={
            "role": "worker",
            "kv_role": "kv_consumer",
            "engine_id": "engine-decode",
            "backend": ["Test"],
            "transport": "tcp",
            "rank": 0,
        },
    )
    for recorder in (producer, scheduler, engineless, worker):
        assert recorder.wait_ready()
    producer.record(*fields(EventKind.REQUEST_BIND, request="req-p"))
    producer.record(
        *fields(EventKind.HANDOFF, "req-p", peer="prod",
                aux0=1, aux1=2, subject=1)
    )
    assert producer.close().saved
    scheduler.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    scheduler.record(
        *fields(EventKind.HANDOFF, "req-c", handoff="req-p", peer="prod")
    )
    assert scheduler.close().saved
    engineless.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    engineless.record(
        *fields(EventKind.HANDOFF, "req-c", handoff="req-p", peer="prod")
    )
    assert engineless.close().saved
    record = worker.record
    handle = 1
    for occurrence in range(2):
        record(*fields(EventKind.REQUEST_BIND, request="req-c"))
        record(
            *fields(
                EventKind.TRANSFER_BIND,
                "req-c",
                handoff="req-p",
                peer="prod",
                handle=handle,
                selected=4 + occurrence,
                subject=0,
            )
        )
        record(*fields(EventKind.POST_RETURN, handle=handle))
        record(
            *fields(
                EventKind.COMPLETE_OBSERVED,
                handle=handle,
                size=10 + occurrence,
                subject=1,
            )
        )
        handle += 1
    assert worker.close().saved

    (meta,) = [
        row for row in rows_of(worker) if row.get("type") == "metadata"
    ]
    (producer_meta,) = [
        row for row in rows_of(producer) if row.get("type") == "metadata"
    ]
    mapping = ClockMapping.from_samples(
        [
            ClockSample(
                run_id=run_id,
                local_generation=producer_meta["clock_id"],
                remote_generation=meta["clock_id"],
                t1=1000,
                t2=1000,
                t3=2000,
                t4=2000,
            )
        ]
    )
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(mapping.to_json()))
    ambiguous = summarize(
        [producer.output_dir, scheduler.output_dir, worker.output_dir],
        calibration=[str(calibration)],
    )
    (join,) = ambiguous["joins"]
    assert join["joined"] and not join["ambiguous"]
    # Both worker occurrences carry the identity; no ordinal can select.
    assert ambiguous["cross_process_spans"] == []
    reasons = [item["reason"] for item in ambiguous["not_available"]]
    assert any(
        "more than one request occurrence" in reason for reason in reasons
    )
    engineless_summary = summarize(
        [producer.output_dir, engineless.output_dir, worker.output_dir],
        calibration=[str(calibration)],
    )
    assert engineless_summary["cross_process_spans"] == []
    reasons = [item["reason"] for item in engineless_summary["not_available"]]
    assert any(
        "consumer engine identity is not recorded" in reason
        for reason in reasons
    )


def test_calibrated_cross_process_span(recorders, tmp_path):
    """Handoff to first READ posted over a saved clock mapping.

    The real topology: the incoming handoff is in the consumer's scheduler,
    the READ post in the consumer's worker; the span must resolve the
    worker's READ by the transfer's own recorded identity and project the
    worker's clock.
    """
    from vllm.kv_profiling.clock import ClockMapping, ClockSample

    run_id = str(uuid4())

    def scaler(role, kv_role, engine, rank):
        return recorders(
            run_id=run_id,
            context={
                "role": role,
                "kv_role": kv_role,
                "engine_id": engine,
                "backend": ["Test"],
                "transport": "tcp",
                "rank": rank,
            },
        )

    producer_scheduler = scaler("scheduler", "kv_producer", "prod", 0)
    consumer_scheduler = scaler(
        "scheduler", "kv_consumer", "engine-decode", 0
    )
    consumer_worker = scaler("worker", "kv_consumer", "engine-decode", 0)
    producer_scheduler.record(*fields(EventKind.REQUEST_BIND, "req-p"))
    producer_scheduler.record(
        *fields(EventKind.HANDOFF, "req-p", peer="prod",
                aux0=1, aux1=2, subject=1)
    )
    assert producer_scheduler.close().saved
    record = consumer_worker.record
    record(*fields(EventKind.REQUEST_BIND, "req-c"))
    record(*fields(EventKind.HANDSHAKE_BEGIN, peer="prod"))
    record(*fields(EventKind.HANDSHAKE_END, peer="prod", aux0=0, subject=0))
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            "req-c",
            handoff="req-p",
            peer="prod",
            handle=3,
            selected=4,
            subject=0,
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=3))
    record(
        *fields(EventKind.COMPLETE_OBSERVED, handle=3, size=64, subject=1)
    )
    assert consumer_worker.close().saved
    consumer_scheduler.record(*fields(EventKind.REQUEST_BIND, "req-c"))
    consumer_scheduler.record(
        *fields(EventKind.HANDOFF, "req-c", handoff="req-p", peer="prod")
    )
    assert consumer_scheduler.close().saved

    def clock_of(recorder):
        (meta,) = [
            row for row in rows_of(recorder) if row.get("type") == "metadata"
        ]
        return meta["clock_id"]

    reference = clock_of(producer_scheduler)
    # Offset-zero mappings of both consumer clocks onto the producer's, in
    # the exact to/from-JSON shape a calibration run saves.
    mappings = []
    for recorder in (consumer_scheduler, consumer_worker):
        mappings.append(
            ClockMapping.from_samples(
                [
                    ClockSample(
                        run_id=run_id,
                        local_generation=reference,
                        remote_generation=clock_of(recorder),
                        t1=1000,
                        t2=1000,
                        t3=2000,
                        t4=2000,
                    )
                ]
            )
        )
    calibration_files = []
    for index, mapping in enumerate(mappings):
        path = tmp_path / f"calibration-{index}.json"
        path.write_text(json.dumps(mapping.to_json()))
        calibration_files.append(str(path))
    summary = summarize(
        [
            producer_scheduler.output_dir,
            consumer_scheduler.output_dir,
            consumer_worker.output_dir,
        ],
        calibration=calibration_files,
    )
    (span,) = summary["cross_process_spans"]
    assert span["kind"] == "handoff_to_first_read_posted"
    # The post source is the worker (input index 2), not the scheduler that
    # recorded the incoming handoff.
    assert span["post_source"] == 2

    def only_time(recorder, kind):
        (event,) = [
            row for row in rows_of(recorder) if row.get("kind") == kind
        ]
        return event["time_ns"]

    assert span["duration_ns"] == (
        only_time(consumer_worker, "post_return")
        - only_time(producer_scheduler, "handoff")
    )
    # Each consumer projection contributes its raw RTT; the producer
    # reference contributes none.
    assert span["uncertainty_ns"] == 1000
    assert span["drift_known"] is False
    assert span["model"] == "linear_estimate_not_a_bound"
    (join,) = summary["joins"]
    assert join["joined"] and not join["ambiguous"]
    # A calibration saved for another run must be refused.
    foreign_run = str(uuid4())
    foreign_files = []
    for index, mapping in enumerate(mappings):
        document = json.loads(json.dumps(mapping.to_json()))
        document["start"][0]["run_id"] = foreign_run
        path = tmp_path / f"foreign-{index}.json"
        path.write_text(json.dumps(document))
        foreign_files.append(str(path))
    with pytest.raises(ValueError, match="calibration belongs to run"):
        summarize(
            [
                producer_scheduler.output_dir,
                consumer_scheduler.output_dir,
                consumer_worker.output_dir,
            ],
            calibration=foreign_files,
        )


def test_duplicate_inputs_fold_and_conflicts_reject(recorders):
    run_id = str(uuid4())
    recorder = recorders(run_id=run_id)
    assert recorder.wait_ready()
    recorder.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    recorder.close()
    events = recorder.output_dir / "events.jsonl"
    copied = recorder.output_dir / "copied-events.jsonl"
    copied.write_text(events.read_text())
    once = summarize([recorder.output_dir])
    twice = summarize([recorder.output_dir, copied, recorder.output_dir])
    assert len(once["sources"]) == len(twice["sources"]) == 1
    assert len(twice["transfers"]) == 0
    assert twice["duplicate_inputs"]
    edited = recorder.output_dir / "edited-events.jsonl"
    edited.write_text(events.read_text() + events.read_text())
    with pytest.raises(ValueError, match="conflicting duplicate"):
        summarize([copied, edited])


def test_the_helpers_run_the_servers_own_package_from_any_directory(
    recorders, tmp_path, monkeypatch
):
    """The writer helper is started by module name: from a working directory
    that holds another ``vllm`` tree it must still import the package this
    process runs, not that tree."""
    import vllm
    from vllm.kv_profiling.config import helper_command

    stray = tmp_path / "elsewhere"
    (stray / "vllm").mkdir(parents=True)
    (stray / "vllm" / "__init__.py").write_text("raise ImportError('the wrong tree')")
    monkeypatch.chdir(stray)
    command, environment = helper_command("vllm.kv_profiling.sink")
    assert command[1:3] == ["-P", "-m"]
    root = str(Path(vllm.__file__).resolve().parent.parent)
    assert environment["PYTHONPATH"].split(os.pathsep)[0] == root
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    assert recorder.close().complete


def test_a_table_too_small_for_one_event_is_named_with_its_remedy(recorders):
    """A full identity table starts again, so no run is too long for it; one
    that cannot hold a single event's identities drops the event, and the
    summary says so on its own."""
    recorder = recorders(id_slots=2)
    assert recorder.wait_ready()
    recorder.record(
        *fields(EventKind.REQUEST_BIND, request="a", handoff="b", peer=b"c")
    )
    assert not recorder.close().complete
    summary = summarize([recorder.output_dir])
    (problem,) = [p for p in summary["problems"]
                  if p["kind"] == "identity_table_too_small"]  # fmt: skip
    assert "id_slots" in problem["detail"]


def test_a_recorder_naming_more_identities_than_its_table_keeps_every_request(
    recorders,
):
    """Eight requests through a table of four: the capture is complete, and a
    request named before and after the table started again is one request."""
    recorder = recorders(id_slots=4)
    assert recorder.wait_ready()
    names = [f"req-{index}" for index in range(8)] + ["req-0"]
    for name in names:
        recorder.record(*fields(EventKind.REQUEST_BIND, request=name))
    assert recorder.close().complete
    summary = summarize([recorder.output_dir])
    assert not [p for p in summary["problems"] if "identity" in p["kind"]]
    from vllm.kv_profiling.perfetto import _load

    (capture,) = Path(recorder.output_dir).rglob("events.jsonl")
    _, events, decoder, _, missing = _load(capture)
    assert not missing
    assert [decoder.resolve(e["request_ref"]) for e in events] == names
    assert events[0]["request_ref"] == events[-1]["request_ref"]


def test_the_users_context_is_bounded_before_the_adapters_add_theirs(tmp_path):
    """A user's context is checked alone, where every process validates it at
    startup; what the adapters add (roles, ranks, the derived transport) has
    its own room, so a context that passes cannot fail later in a worker."""
    from vllm.kv_profiling.config import (
        CONTEXT_BYTES,
        USER_CONTEXT_BYTES,
        profiler_config,
    )

    def extra(context):
        return {"network_profiler": {"level": "l1", "run_id": str(uuid4()),
                                     "output_dir": str(tmp_path),
                                     "context": context}}  # fmt: skip

    derived = {"transport": "x" * (CONTEXT_BYTES - USER_CONTEXT_BYTES - 64)}
    fits = {"note": "y" * (USER_CONTEXT_BYTES - 16)}
    assert profiler_config(extra(fits), derived).context["note"] == fits["note"]
    with pytest.raises(ValueError, match=f"exceeds {USER_CONTEXT_BYTES} bytes"):
        profiler_config(extra({"note": "y" * USER_CONTEXT_BYTES}), {})


def test_loss_and_run_rules(recorders, tmp_path):
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    recorder.close()
    assert not summarize([recorder.output_dir])["sources"][0]["loss"]
    path = recorder.output_dir / "events.jsonl"
    kept = [
        line for line in path.read_text().splitlines() if '"type":"end"'
        not in line
    ]
    truncated = tmp_path / "truncated"
    truncated.write_text("\n".join(kept) + "\n")
    summary = summarize([truncated])
    assert summary["sources"][0]["loss"]
    assert not summary["sources"][0]["loss_detail"]["end_present"]
    assert kinds_of(summary) == ["capture_loss"]
    other = recorders()
    assert other.wait_ready()
    other.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    other.close()
    with pytest.raises(ValueError, match="different runs"):
        summarize([recorder.output_dir, other.output_dir])


@pytest.mark.skipif(not C1 or not Path(C1).exists(), reason="capture missing")
def test_incomplete_capture_regression():
    """The stage 3 recorders never closed: report loss, keep the bindings."""
    summary = summarize([C1])
    closed = [s for s in summary["sources"] if s["role"] == "frontend"]
    unclosed = [s for s in summary["sources"] if s["role"] != "frontend"]
    assert len(closed) == 2
    assert len(unclosed) == 4
    assert all(not source["loss"] for source in closed)
    assert all(source["loss"] for source in unclosed)
    assert summary["transfers"] == []
    assert summary["aggregates"]["transfers"] == {}
    # The 48 flushed frontend bindings are retained, never discarded.
    assert len(summary["requests"]) == 48
    assert all(item["bytes"] is None for item in summary["requests"])
    assert {item["kind"] for item in summary["problems"]} == {"capture_loss"}


@pytest.mark.skipif(
    not POSITIVE or not Path(POSITIVE).exists(), reason="capture missing"
)
def test_saved_capture_with_one_completed_read():
    summary = summarize([POSITIVE])
    sources = summary["sources"]
    assert len(sources) == 6
    assert all(not source["loss"] for source in sources)
    assert summary["problems"] == []
    (transfer,) = summary["transfers"]
    assert transfer["state"] == "completed"
    assert transfer["bytes"] == 37748736
    assert transfer["selected_descriptors"] == 144
    assert transfer["merged_descriptors"] == 36
    assert transfer["nixl_post_us"] > 0 and transfer["nixl_xfer_us"] > 0
    assert transfer["posted_to_completed_ns"] > 0
    assert transfer["throughput_bytes_per_s"] > 0
    states = [item["state"] for item in summary["handshakes"]]
    assert states.count("completed") == 1
    assert states.count("served_reply") == 1
    (handshake,) = [
        item for item in summary["handshakes"] if item["state"] == "completed"
    ]
    assert handshake["duration_ns"] == transfer["handshake_duration_ns"]
    (join,) = summary["joins"]
    assert join["joined"] and not join["ambiguous"]
    entries = summary["aggregates"]["transfers"]["Mooncake/tcp (configured)"]
    assert entries["count"] == 1 and entries["completed"] == 1
    assert entries["bytes"] == {"sum": 37748736, "samples": 1}


def test_cli_writes_the_document(recorders, tmp_path):
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    recorder.close()
    from vllm.kv_profiling.summary import main as summary_main

    output = tmp_path / "out" / "summary.json"
    summary_main([str(recorder.output_dir), "--output", str(output)])
    document = json.loads(output.read_text())
    assert document["tool"] == "vllm.kv_profiling.summary"
    assert document["requests"][0]["request"] == "req-c"


# ------------------------------------------------------- post groups and write batches
WORKER = {
    "role": "worker",
    "kv_role": "kv_consumer",
    "engine_id": "engine-decode",
    "backend": ["Test"],
    "transport": "tcp",
    "rank": 0,
}


def bind(record, handle, request, post_pass, selected, *, leg=0, peer="prod-engine"):
    """A NIXL READ's bind: its first value word is the post pass (never bytes)."""
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            request,
            handoff=f"{request}-p",
            peer=peer,
            handle=handle,
            size=post_pass,
            selected=selected,
            aux0=leg,
            aux1=1,
            subject=0,
        )
    )


def done(record, handle, size, merged, post_us=10, xfer_us=20):
    record(
        *fields(
            EventKind.COMPLETE_OBSERVED,
            handle=handle,
            size=size,
            merged=merged,
            aux0=post_us,
            aux1=xfer_us,
            subject=1,
        )
    )


def post_groups_capture(recorders, *, capabilities=True, with_pass=True, close=True):
    """Pass 1 posts reads 1 and 2 with another record (a notification sent from inside the
    pass) between them; pass 2 posts read 3 right after, adjacent in the ring with no
    record between: the sequence alone cannot tell the passes apart. Pass 3 holds a failed
    unused leg and a completed one."""
    context = {**WORKER}
    if capabilities:
        context["capabilities"] = {"post_pass": True}
    recorder = recorders(context=context)
    assert recorder.wait_ready()
    record = recorder.record
    pass_of = (lambda n: n) if with_pass else (lambda n: None)
    bind(record, 1, "req-a", pass_of(1), 10)
    record(*fields(EventKind.NOTIFY_SEND_RETURN, "req-z"))
    bind(record, 2, "req-b", pass_of(1), 20)
    record(*fields(EventKind.POST_RETURN, handle=1))
    record(*fields(EventKind.POST_RETURN, handle=2))
    bind(record, 3, "req-c", pass_of(2), 30)
    record(*fields(EventKind.POST_RETURN, handle=3))
    bind(record, 4, "req-d", pass_of(3), 40, leg=2)
    bind(record, 5, "req-d", pass_of(3), 50, leg=1)
    record(
        *fields(
            EventKind.FAILED, handle=4, status=int(Failure.TRANSFER_FAILED), subject=1
        )
    )
    record(*fields(EventKind.POST_RETURN, handle=5))
    done(record, 1, 100, 5)
    done(record, 2, 200, 8)
    done(record, 3, 300, 9)
    done(record, 5, 500, 11)
    for handle in (1, 2, 3, 4, 5):
        record(*fields(EventKind.TRANSFER_RETIRE, handle=handle))
    if close:
        assert recorder.close().complete
        adapter_summary(recorder)
    return recorder


def adapter_summary(recorder, **overrides):
    """The adapter's ``profiler.json`` next to a synthetic capture (the recorders here are bare: no adapter writes one)."""
    document = {
        "hook_errors": 0,
        "first_error": None,
        "shutdown_failures": [],
        "saved": True,
        "complete": True,
        **overrides,
    }
    (recorder.output_dir / "profiler.json").write_text(json.dumps(document))


def edit_events(recorder, keep):
    path = recorder.output_dir / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows if keep(row)))


def group_of(summary, number):
    return next(g for g in summary["post_groups"] if g["post_pass"] == number)


def test_the_sink_names_the_bind_word_the_post_pass_and_leaves_bytes_unset(recorders):
    recorder = post_groups_capture(recorders)
    binds = [r for r in rows_of(recorder) if r.get("kind") == "transfer_bind"]
    assert [r["post_pass"] for r in binds] == [1, 1, 2, 3, 3]
    assert all(r["bytes"] is None for r in binds)
    others = [
        r
        for r in rows_of(recorder)
        if r.get("type") == "event" and r["kind"] != "transfer_bind"
    ]
    assert others and all("post_pass" not in r for r in others)
    # A completion's bytes are still bytes.
    assert {r["bytes"] for r in others if r["kind"] == "complete_observed"} == {
        100,
        200,
        300,
        500,
    }


def test_post_groups_follow_the_recorded_pass_never_ring_adjacency(recorders):
    recorder = post_groups_capture(recorders)
    summary = summarize([recorder.output_dir])
    assert [g["post_pass"] for g in summary["post_groups"]] == [1, 2, 3]
    one, two = group_of(summary, 1), group_of(summary, 2)
    # Pass 1: two reads, split in the ring by another record; pass 2 is adjacent to it.
    assert (one["reads"], one["requests"], one["completeness"], one["reasons"]) == (
        2, ["req-a", "req-b"], "exact", [])  # fmt: skip
    assert (one["bytes"], one["selected_descriptors"], one["merged_descriptors"]) == (
        300,
        30,
        13,
    )
    assert (two["reads"], two["bytes"], two["completeness"]) == (1, 300, "exact")
    assert [
        m["transfer"] == by_transfer(summary, m["transfer"])["transfer"]
        for m in one["members"]
    ]
    # "First accepted post to last observed completion", never a group transport time.
    times = {t["transfer"]: t for t in summary["transfers"]}
    ids = [m["transfer"] for m in one["members"]]
    assert one["first_post_time_ns"] == min(times[i]["posted_time_ns"] for i in ids)
    assert (
        one["completion_span_ns"]
        == max(times[i]["completed_time_ns"] for i in ids) - one["first_post_time_ns"]
    )
    assert one["posting_span_ns"] == max(times[i]["posted_time_ns"] for i in ids) - min(
        times[i]["prepared_time_ns"] for i in ids)  # fmt: skip
    assert one["read_xfer_us_sum"] == 40 and one["read_post_us_sum"] == 20
    # No request is split or doubled by the groups: reads stay first-class transfers.
    assert len(summary["transfers"]) == 5


def test_a_failed_post_and_an_unused_leg_are_members_with_outcomes(recorders):
    recorder = post_groups_capture(recorders)
    three = group_of(summarize([recorder.output_dir]), 3)
    assert (three["reads"], three["requests"]) == (2, ["req-d"])
    assert three["outcomes"] == {
        "completed": 1,
        "failed": 1,
        "unused": 0,
        "submission_failed": 1,
        "incomplete": 0,
        "not_posted": 1,
    }
    assert [(m["leg"], m["state"], m["posted"]) for m in three["members"]] == [
        ("dram", "failed", False), ("device", "completed", True)]  # fmt: skip
    # The failed leg was never accepted: the group's totals are not whole, its observed bytes are.
    assert (
        three["bytes"] is None
        and three["bytes_observed"] == 500
        and three["bytes_observed_reads"] == 1
    )
    assert three["completeness"] == "exact"
    assert three["selected_descriptors"] == 90
    # Spans cover the accepted posts only.
    assert (
        three["posting_span_ns"] is not None and three["completion_span_ns"] is not None
    )


def test_a_lost_member_makes_every_group_observed_only_with_no_whole_pass_total(
    recorders,
):
    recorder = post_groups_capture(recorders)
    lost = next(
        r["transfer"]
        for r in rows_of(recorder)
        if r.get("kind") == "transfer_bind" and r["selected_descriptors"] == 20
    )
    edit_events(recorder, lambda r: r.get("transfer") != lost)
    summary = summarize([recorder.output_dir])
    assert any(p["kind"] == "capture_loss" for p in summary["problems"])
    one = group_of(summary, 1)
    assert one["completeness"] == "observed_only" and one["reads"] == 1
    assert one["bytes"] is None and one["bytes_observed"] == 100
    assert one["posting_span_ns"] is None and one["completion_span_ns"] is None
    assert any("capture loss" in r for r in one["reasons"])
    assert all(g["completeness"] == "observed_only" for g in summary["post_groups"])


def test_a_capture_that_ends_mid_pass_is_observed_only_only_where_it_may_be_unfinished(
    recorders,
):
    recorder = recorders(context={**WORKER, "capabilities": {"post_pass": True}})
    assert recorder.wait_ready()
    record = recorder.record
    bind(record, 1, "req-a", 1, 10)
    record(*fields(EventKind.POST_RETURN, handle=1))
    done(record, 1, 100, 5)
    bind(record, 2, "req-b", 2, 20)
    bind(record, 3, "req-c", 2, 30)
    record(*fields(EventKind.POST_RETURN, handle=2))
    record(*fields(EventKind.POST_RETURN, handle=3))
    # the capture ends after pass 2's posts: nothing recorded later is in the file
    done(record, 2, 200, 8)
    done(record, 3, 300, 9)
    assert recorder.close().complete
    adapter_summary(recorder)
    last_post = generation_of(recorder, 30)
    cut = next(
        r["sequence"]
        for r in rows_of(recorder)
        if r.get("kind") == "post_return" and r["transfer"] == last_post
    )
    edit_events(
        recorder, lambda r: r.get("type") != "end" and r.get("sequence", -1) <= cut
    )
    summary = summarize([recorder.output_dir])
    one, two = group_of(summary, 1), group_of(summary, 2)
    # Pass 1 finished before the end of the capture; pass 2 may not have (a pass counter does not prove it did).
    assert (one["completeness"], one["bytes"], one["reasons"]) == ("exact", 100, [])
    assert two["completeness"] == "observed_only" and two["bytes"] is None
    assert any("no complete end" in r for r in two["reasons"])
    assert any("no observed completion" in r for r in two["reasons"])
    assert two["completion_span_ns"] is None and two["outcomes"]["incomplete"] == 2


def test_a_capture_without_the_pass_or_its_capability_has_no_groups_and_says_why(
    recorders,
):
    for kwargs in ({"capabilities": False}, {"with_pass": False}):
        recorder = post_groups_capture(recorders, **kwargs)
        summary = summarize([recorder.output_dir])
        assert summary["post_groups"] == []
        assert any(
            "post_group unavailable" in n["reason"] for n in summary["not_available"]
        ), kwargs
        assert len(summary["transfers"]) == 5


MOONCAKE = {
    "role": "worker",
    "kv_role": "kv_producer",
    "engine_id": "engine-prefill",
    "backend": ["Mooncake"],
    "transport": "tcp",
    "connector": "mooncake",
    "rank": 0,
    "capabilities": {"batch_member_shares": True},
}


def member(record, handle, request, ok, share):
    size, selected = share if share else (None, None)
    record(
        *fields(
            EventKind.REQUEST_BIND,
            request,
            handoff=f"{request}-t",
            handle=handle,
            size=size,
            selected=selected,
            status=0 if ok else 1,
            subject=6,
        )
    )


def write_batch(
    record,
    handle,
    shares,
    *,
    declared=None,
    posted=None,
    ok=True,
    complete=True,
    no_write=False,
    peer="consumer:1",
):
    """One Mooncake write batch of members ``{request: (bytes, descriptors)}``
    (a NIXL READ from ``peer``, an engine, rank 0, the same way)."""
    record(
        *fields(
            EventKind.TRANSFER_BIND,
            handle=handle,
            peer=peer,
            aux0=declared if declared is not None else len(shares),
            subject=0,
        )
    )
    total = (
        posted
        if posted is not None
        else (
            sum(s[0] for s in shares.values() if s),
            sum(s[1] for s in shares.values() if s),
        )
    )
    if not no_write:
        record(*fields(EventKind.PREPARED, handle=handle))
        record(
            *fields(
                EventKind.POST_BEGIN, handle=handle, size=total[0], selected=total[1]
            )
        )
        record(*fields(EventKind.POST_RETURN, handle=handle))
        if ok and complete:
            record(
                *fields(
                    EventKind.COMPLETE_OBSERVED,
                    handle=handle,
                    size=total[0],
                    selected=total[1],
                    status=0,
                    subject=1,
                )
            )
        elif not ok:
            record(
                *fields(
                    EventKind.FAILED,
                    handle=handle,
                    status=int(Failure.TRANSFER_FAILED),
                    subject=1,
                )
            )
    for request, share in shares.items():
        member(record, handle, request, ok, share)
    record(*fields(EventKind.TRANSFER_RETIRE, handle=handle))


def mooncake_summary(recorders, build, **overrides):
    recorder = recorders(context={**MOONCAKE, **overrides})
    assert recorder.wait_ready()
    build(recorder.record)
    assert recorder.close().complete
    adapter_summary(recorder)
    return summarize([recorder.output_dir])


MOONCAKE_CONSUMER = {
    **MOONCAKE,
    "kv_role": "kv_consumer",
    "engine_id": "engine-decode",
    "capabilities": {"receive_completion": True},
}


def receipts_summary(
    recorders, transfer_ids, declared="both", failed_first=False, handle=None
):
    """A Mooncake consumer worker's receive completions of one request ID, one
    per transfer ID, the capability declared in the metadata, the context,
    both or neither; optionally after a failed receive of the request, or
    each giving ``handle`` (one the recorder never bound)."""
    recorder = recorders(context=MOONCAKE_CONSUMER)
    assert recorder.wait_ready()
    if failed_first:
        recorder.record(*fields(EventKind.FAILED, "d-req", handoff="tx-0",
                                status=int(Failure.RECEIVE_FAILED)))  # fmt: skip
    for transfer_id in transfer_ids:
        recorder.record(*fields(EventKind.COMPLETE_OBSERVED, "d-req",
                                handoff=transfer_id, handle=handle,
                                subject=1))  # fmt: skip
    # an unbound handle is the recorder's loss (an unknown handle)
    assert recorder.close().complete is (handle is None)
    adapter_summary(recorder)
    path = recorder.output_dir / "events.jsonl"
    lines = path.read_text().splitlines()
    meta = json.loads(lines[0])
    if declared in ("context", "neither"):
        meta.pop("capabilities")
    if declared in ("metadata", "neither"):
        meta["context"].pop("capabilities")
    path.write_text("\n".join([json.dumps(meta), *lines[1:]]) + "\n")
    summary = summarize([recorder.output_dir])
    requests = [r for r in summary["requests"] if r["request"] == "d-req"]
    return summary, requests


def test_a_reused_request_id_keeps_every_receive_completion(recorders):
    """Two receives of one request ID (two transfer IDs): both are kept, in
    order; the single values stay empty rather than pick one."""
    summary, (request,) = receipts_summary(recorders, ["tx-1", "tx-2"])
    assert "orphan_transfer_event" not in kinds_of(summary)
    first, second = request["receive_completions"]
    assert (first["transfer_id"], second["transfer_id"]) == ("tx-1", "tx-2")
    assert first["time_ns"] <= second["time_ns"]
    assert request["receive_completed_time_ns"] is None
    assert request["receive_transfer_id"] is None
    assert request["state"] == "completed"


def test_a_worker_completion_with_an_unbound_handle_stays_an_orphan(recorders):
    """A completion that gave a handle the recorder never bound (the recorder
    marks it unbound, generation 0) is no receive completion: it stays an
    orphan, with no receipt and no inferred completion."""
    summary, requests = receipts_summary(recorders, ["tx-1"], handle=42)
    assert "orphan_transfer_event" in kinds_of(summary)
    assert not any(r.get("receive_completions") for r in requests)
    assert all(r["state"] != "completed" for r in requests)


def test_a_receive_completion_proves_movement_but_not_over_an_earlier_failure(
    recorders,
):
    """A consumer rank moves no transfer of its own: its receive completion is
    the request's proof of movement (completed); a receive failure before it
    keeps the request failed."""
    _, (request,) = receipts_summary(recorders, ["tx-1"])
    assert request["state"] == "completed"
    _, (request,) = receipts_summary(recorders, ["tx-1"], failed_first=True)
    assert request["state"] == "failed"


@pytest.mark.parametrize("declared", ["both", "metadata", "context", "neither"])
def test_a_receive_completion_is_recognized_only_where_declared(recorders, declared):
    """The capability is read from the capture's metadata, else its context;
    undeclared, a worker completion without a generation stays an orphan."""
    summary, requests = receipts_summary(recorders, ["tx-1"], declared)
    if declared == "neither":
        assert "orphan_transfer_event" in kinds_of(summary)
        assert not any(r.get("receive_completions") for r in requests)
    else:
        assert "orphan_transfer_event" not in kinds_of(summary)
        (request,) = requests
        assert request["receive_transfer_id"] == "tx-1"
        assert request["receive_completed_time_ns"] is not None


def test_write_batch_members_partition_the_batch_exactly(recorders):
    def build(record):
        write_batch(
            record,
            1,
            {"d-a": (768, 1), "d-b": (256, 1), "d-c": (512, 2), "d-empty": (0, 0)},
        )

    summary = mooncake_summary(recorders, build)
    (batch,) = summary["write_batches"]
    assert batch["view"] == "write_batch" and batch["write"] == "written"
    assert (batch["members_declared"], batch["members_recorded"]) == (4, 4)
    assert (batch["bytes"], batch["descriptors"]) == (1536, 4)
    assert batch["partition"] == {
        "status": "exact",
        "members_bytes": 1536,
        "members_descriptors": 4,
        "reasons": [],
    }
    assert [(m["request"], m["bytes"], m["descriptors"]) for m in batch["members"]] == [
        ("d-a", 768, 1), ("d-b", 256, 1), ("d-c", 512, 2), ("d-empty", 0, 0)]  # fmt: skip


def test_a_member_off_by_one_or_a_missing_zero_byte_member_is_detected(recorders):
    off_by_one = mooncake_summary(
        recorders,
        lambda r: write_batch(
            r, 1, {"d-a": (769, 1), "d-b": (256, 1)}, posted=(1024, 2)
        ),
    )
    (batch,) = off_by_one["write_batches"]
    assert (
        batch["partition"]["status"] == "mismatch"
        and "1025 bytes" in batch["partition"]["reasons"][0]
    )
    off_descriptor = mooncake_summary(
        recorders,
        lambda r: write_batch(
            r, 1, {"d-a": (768, 2), "d-b": (256, 1)}, posted=(1024, 2)
        ),
    )
    assert off_descriptor["write_batches"][0]["partition"]["status"] == "mismatch"
    # The sums still match, but a zero-byte member was never recorded: count and identity catch it.
    missing = mooncake_summary(
        recorders,
        lambda r: write_batch(
            r, 1, {"d-a": (768, 1), "d-b": (256, 1)}, declared=3, posted=(1024, 2)
        ),
    )
    partition = missing["write_batches"][0]["partition"]
    assert (
        partition["status"] == "member_mismatch"
        and "3 members declared, 2 recorded" in partition["reasons"][0]
    )
    twice = mooncake_summary(
        recorders,
        lambda r: (
            write_batch(r, 1, {"d-a": (1024, 2)}, declared=2, posted=(1024, 2)) or None
        ),
    )
    assert twice["write_batches"][0]["partition"]["status"] == "member_mismatch"


def test_a_mooncake_write_is_timed_from_its_call_entry_to_its_return(recorders):
    """Mooncake's write is one synchronous call: its bytes move between the
    call's entry and its return, and the completion is recorded right after
    the return. The transfer's interval and throughput use the call, never
    the bookkeeping gap after it."""
    recorder = recorders(context=MOONCAKE)
    assert recorder.wait_ready()
    record = recorder.record
    record(*fields(EventKind.TRANSFER_BIND, handle=1, peer="consumer:1", aux0=1,
                   subject=0))  # fmt: skip
    record(*fields(EventKind.PREPARED, handle=1))
    record(*fields(EventKind.POST_BEGIN, handle=1, size=4096, selected=1))
    time.sleep(0.02)  # the write
    record(*fields(EventKind.POST_RETURN, handle=1))
    record(*fields(EventKind.COMPLETE_OBSERVED, handle=1, size=4096, selected=1,
                   status=0, subject=1))  # fmt: skip
    member(record, 1, "d-a", True, (4096, 1))
    record(*fields(EventKind.TRANSFER_RETIRE, handle=1))
    assert recorder.close().complete
    adapter_summary(recorder)
    summary = summarize([recorder.output_dir])
    (transfer,) = summary["transfers"]
    assert transfer["transfer_interval"] == "post_begin_to_post_return"
    call = transfer["posted_time_ns"] - transfer["post_begin_time_ns"]
    assert call >= 20_000_000
    assert transfer["posted_to_completed_ns"] == call
    assert transfer["throughput_bytes_per_s"] == 4096 * 1_000_000_000 / call
    assert transfer["prepared_to_posted_ns"] == (
        transfer["post_begin_time_ns"] - transfer["prepared_time_ns"]
    )
    (bucket,) = summary["aggregates"]["transfers"].values()
    assert bucket["posted_to_completed_ns"]["p50"] == call


def test_an_interrupted_write_and_an_unused_leg_are_not_transport_failures(
    recorders,
):
    """A write the profiler stopped observing while it was live has no known
    result, and a READ leg released without a post never reached the
    transport: neither counts among the failures the transport reported."""
    def build(record):
        record(*fields(EventKind.TRANSFER_BIND, handle=1, peer="consumer:1",
                       aux0=1, subject=0))  # fmt: skip
        record(*fields(EventKind.PREPARED, handle=1))
        record(*fields(EventKind.POST_BEGIN, handle=1, size=512, selected=2))
        record(*fields(EventKind.FAILED, handle=1,
                       status=int(Failure.INTERRUPTED), subject=1))  # fmt: skip
        write_batch(record, 2, {"d-f": (512, 2)}, ok=False)

    summary = mooncake_summary(recorders, build)
    interrupted, failed = summary["write_batches"]
    assert (interrupted["write"], failed["write"]) == ("interrupted", "failed")
    (bucket,) = summary["aggregates"]["transfers"].values()
    assert (bucket["count"], bucket["failed"], bucket["interrupted"]) == (2, 1, 1)

    reader = recorders()
    assert reader.wait_ready()
    reader.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    reader.record(*fields(EventKind.TRANSFER_BIND, "req-c", handle=7, peer="p",
                          selected=4, aux0=1, subject=0))  # fmt: skip
    unused = int(Failure.TRANSFER_NOT_POSTED)
    reader.record(*fields(EventKind.FAILED, handle=7, status=unused, subject=1))
    reader.record(*fields(EventKind.TRANSFER_RETIRE, handle=7))
    assert reader.close().complete
    (bucket,) = summarize([reader.output_dir])["aggregates"]["transfers"].values()
    assert (bucket["count"], bucket["failed"], bucket["unused"]) == (1, 0, 1)


def test_a_capture_cut_in_its_last_row_is_summarized_as_lost_not_refused(
    recorders, tmp_path
):
    """A writer killed mid-row, a full disk or a copy taken while live leaves
    a last line without its newline: it is dropped and reported as loss, the
    rows before it are summarized. A damaged line elsewhere is still an
    error."""
    from vllm.kv_profiling import perfetto

    recorder = recorders()
    assert recorder.wait_ready()
    recorder.record(*fields(EventKind.REQUEST_BIND, request="req-c"))
    recorder.close()
    lines = (recorder.output_dir / "events.jsonl").read_text().splitlines()
    kept = [line for line in lines if '"type":"end"' not in line]
    cut = tmp_path / "cut" / "events.jsonl"
    cut.parent.mkdir()
    cut.write_text("\n".join(kept) + '\n{"schema":1,"type":"event","seq')
    summary = summarize([cut])
    (source,) = summary["sources"]
    assert source["loss"] and source["loss_detail"]["truncated"]
    assert kinds_of(summary) == ["capture_loss"]
    perfetto.export_traces([str(cut)], str(tmp_path / "export"))
    middle = tmp_path / "middle" / "events.jsonl"
    middle.parent.mkdir()
    middle.write_text("\n".join([kept[0], '{"schema":1,"ty', *kept[1:]]) + "\n")
    with pytest.raises(ValueError):
        summarize([middle])


def test_unknown_shares_unposted_batches_and_failed_writes_are_not_exact_and_never_zero(
    recorders,
):
    def build(record):
        write_batch(
            record, 1, {"d-a": None, "d-b": None}, posted=(512, 2), ok=False
        )  # exception before the build ended
        write_batch(
            record, 2, {"d-r": (0, 0)}, no_write=True, ok=False
        )  # every member rejected
        write_batch(
            record, 3, {"d-f": (512, 2)}, ok=False
        )  # the write failed: planned shares kept

    summary = mooncake_summary(recorders, build)
    unknown, rejected, failed = summary["write_batches"]
    assert unknown["partition"]["status"] == "shares_unavailable"
    assert unknown["partition"]["members_bytes"] is None
    assert [m["bytes"] for m in unknown["members"]] == [None, None]
    assert (rejected["partition"]["status"], rejected["write"]) == (
        "not_posted",
        "incomplete",
    )
    assert failed["write"] == "failed" and failed["partition"]["status"] == "exact"
    assert (failed["bytes"], failed["partition"]["members_bytes"]) == (512, 512)


def test_an_unhealthy_or_unknown_adapter_never_gives_an_exact_partition_or_group(
    recorders,
):
    def build(record):
        write_batch(record, 1, {"d-a": (768, 1), "d-b": (256, 1)})

    def capture(**health):
        recorder = recorders(context={**MOONCAKE})
        assert recorder.wait_ready()
        build(recorder.record)
        assert recorder.close().complete
        adapter_summary(recorder, **health)
        return recorder

    (clean,) = summarize([capture().output_dir])["write_batches"]
    assert clean["partition"]["status"] == "exact"
    for health in (
        {"hook_errors": 1, "first_error": "TypeError"},
        {"observation_complete": False},
        {"interrupted_generations": 1},
        {"inflight_overflow": 2},
        {"late_hooks": 1},
        {"timeline_tracked_overflow": 3},
        {"shutdown_failures": ["recorder: OSError"]},
        {"complete": False},
    ):
        recorder = capture(**health)
        summary = summarize([recorder.output_dir])
        (batch,) = summary["write_batches"]
        assert batch["partition"]["status"] == "observed_only", health
        assert any("adapter:" in r for r in batch["partition"]["reasons"]), health
        assert any(p["kind"] == "adapter_unhealthy" for p in summary["problems"])
    # no profiler.json at all: unknown is not healthy
    recorder = capture()
    (recorder.output_dir / "profiler.json").unlink()
    summary = summarize([recorder.output_dir])
    assert summary["write_batches"][0]["partition"]["status"] == "observed_only"
    assert "profiler.json missing" in summary["sources"][0]["adapter_health"][0]


def test_a_submission_failure_and_an_unused_leg_are_told_apart(recorders):
    recorder = recorders(context={**WORKER, "capabilities": {"post_pass": True}})
    assert recorder.wait_ready()
    record = recorder.record
    bind(record, 1, "req-a", 1, 10, leg=2)
    bind(record, 2, "req-a", 1, 20, leg=1)
    # the first leg's post raised, the second was released unused (what the connector records)
    record(
        *fields(
            EventKind.FAILED, handle=1, status=int(Failure.TRANSFER_FAILED), subject=1
        )
    )
    record(
        *fields(
            EventKind.FAILED,
            handle=2,
            status=int(Failure.TRANSFER_NOT_POSTED),
            subject=1,
        )
    )
    record(*fields(EventKind.TRANSFER_RETIRE, handle=1))
    record(*fields(EventKind.TRANSFER_RETIRE, handle=2))
    bind(record, 3, "req-b", 2, 30)
    record(*fields(EventKind.POST_RETURN, handle=3))
    done(record, 3, 300, 9)
    assert recorder.close().complete
    adapter_summary(recorder)
    one = group_of(summarize([recorder.output_dir]), 1)
    assert one["outcomes"] == {
        "completed": 0,
        "failed": 2,
        "unused": 1,
        "submission_failed": 1,
        "incomplete": 0,
        "not_posted": 2,
    }
    assert [(m["leg"], m["failure"]) for m in one["members"]] == [
        ("dram", "TRANSFER_FAILED"),
        ("device", "TRANSFER_NOT_POSTED"),
    ]
    assert one["completeness"] == "exact" and one["bytes"] is None


def test_a_graceful_close_during_an_unfinished_last_pass_is_observed_only(recorders):
    """The recorder ends cleanly with every row drained, but nothing recorded later shows
    that the last pass finished posting: a clean end alone proves nothing."""
    recorder = recorders(context={**WORKER, "capabilities": {"post_pass": True}})
    assert recorder.wait_ready()
    record = recorder.record
    bind(record, 1, "req-a", 1, 10)
    record(*fields(EventKind.POST_RETURN, handle=1))
    done(record, 1, 100, 5)
    bind(record, 2, "req-b", 2, 20)
    record(*fields(EventKind.POST_RETURN, handle=2))
    assert recorder.close().complete and rows_of(recorder)[-1]["complete"] is True
    adapter_summary(recorder)
    summary = summarize([recorder.output_dir])
    one, two = group_of(summary, 1), group_of(summary, 2)
    assert (one["completeness"], one["bytes"]) == ("exact", 100)
    assert two["completeness"] == "observed_only" and two["bytes"] is None
    assert any("posting ended" in r for r in two["reasons"])
    assert two["completion_span_ns"] is None


def test_a_capture_with_loss_never_claims_an_exact_partition(recorders):
    def build(record):
        write_batch(record, 1, {"d-a": (768, 1), "d-b": (256, 1)})

    recorder = recorders(context={**MOONCAKE})
    assert recorder.wait_ready()
    build(recorder.record)
    assert recorder.close().complete
    gone = next(
        r["sequence"] for r in rows_of(recorder) if r.get("kind") == "request_bind"
    )
    edit_events(recorder, lambda r: r.get("sequence") != gone)
    (batch,) = summarize([recorder.output_dir])["write_batches"]
    assert batch["partition"]["status"] == "member_mismatch"


def test_batch_membership_is_an_association_not_a_request_occurrence(recorders):
    def build(record):
        record(*fields(EventKind.REQUEST_BIND, "d-a", handoff="d-a-t", subject=7))
        write_batch(record, 1, {"d-a": (768, 1), "d-b": (256, 1)})
        write_batch(
            record, 2, {"d-a": (512, 2)}, ok=False
        )  # the same request in a later batch whose write failed
        write_batch(record, 3, {"d-a": None}, posted=(0, 0), ok=False, no_write=True)

    summary = mooncake_summary(recorders, build)
    (a,) = [r for r in summary["requests"] if r["request"] == "d-a"]
    assert (a["request_occurrences"], a["repeated_id"]) == (1, False)
    assert len(a["write_batches"]) == 3
    # Posted shares, planned-but-unconfirmed shares and unknown shares are kept apart.
    assert (a["write_bytes_posted"], a["write_descriptors_posted"]) == (768, 1)
    assert (
        a["write_bytes_planned_unconfirmed"],
        a["write_descriptors_planned_unconfirmed"],
    ) == (512, 2)
    assert a["write_shares_unknown"] == 1
    assert [(b["write"], b["basis"]) for b in a["write_batches"]] == [
        ("written", "posted"), ("failed", "planned"), ("incomplete", "unknown")]  # fmt: skip
    (b,) = [r for r in summary["requests"] if r["request"] == "d-b"]
    assert (b["request_occurrences"], b["write_bytes_posted"]) == (1, 256)


_TENT_ENTRY = {
    "backend": "Mooncake", "candidates": ["tcp"], "engine": "tent",
    "reason": "TENT enables transports from MC_TENT_CONF",
    "source": {"name": "MC_TENT_CONF", "value": {}},
}  # fmt: skip


def reading(label, written, *, number, generation=0, baseline=None, read=None,
            partial=False, **target):  # fmt: skip
    """One TENT transport_metrics row of target prefill-tp0 (scrape ``number``),
    its baseline established after the first scrape unless given; ``written``
    None is a counter the page did not serve (listed as missing)."""
    return {
        "schema": 1, "type": "event", "kind": "transport_metrics",
        "sample_id": f"c0ffee00-prefill-tp0-{number}", "time_ns": 1000 * number,
        "target": {"id": "prefill-tp0", "rank": {"dp": 0, "tp": 0},
                   "endpoint": "127.0.0.1:9100", "engine_id": None,
                   "process_id": None, **target},
        "scrape": {"begin_ns": 1000 * number - 500, "end_ns": 1000 * number},
        "reset_generation": generation, "labels": {"transport": label},
        "fields": {**({} if written is None else {"write_bytes": written}),
                   **({} if read is None else {"read_bytes": read})},
        "missing": [name for name, value in (("read_bytes", read),
                                             ("write_bytes", written))
                    if value is None],
        "partial": partial,
        "discontinuity": False,
        "baseline": baseline or ("first" if number == 1 else "established"),
    }  # fmt: skip


def series(label, values, start=1):
    return [reading(label, v, number=start + i) for i, v in enumerate(values)]


_ENDPOINT = {"host": "127.0.0.1", "port": 9100, "listener": "owned"}


def tent_evidence(recorders, tmp_path, readings, *, namespace=None,
                  entry=_TENT_ENTRY, endpoint=_ENDPOINT, transfer=False,
                  copies=None, target=None, twins=0,
                  twin_listener="owned"):  # fmt: skip
    """A Mooncake TENT worker (a derived entry recording ``endpoint`` as its
    metrics endpoint, none when None; DP 0 TP 0; optionally one completed write
    batch) and an L2 collector capture of ``readings``; ``namespace`` is the
    collector's network namespace, ``copies`` extra collector files (each a
    function of the rows) passed after the first, ``twins`` more workers (TP
    1, 2, …) recording the same endpoint."""
    entry = dict(entry)
    if endpoint is not None:
        entry["metrics_endpoint"] = endpoint
    context = {**MOONCAKE, "transport": [entry], "tp_rank": 0, "dp_rank": 0}
    recorder = recorders(context=context)
    assert recorder.wait_ready()
    if transfer:
        write_batch(recorder.record, 0x10, {"m-req": (4096, 1)})
    recorder.close()
    adapter_summary(recorder)
    path = recorder.output_dir / "events.jsonl"
    lines = path.read_text().splitlines()
    meta = json.loads(lines[0])
    meta.setdefault("net_namespace", "net:[1]")
    meta.setdefault("boot_id", "boot-1")
    path.write_text("\n".join([json.dumps(meta), *lines[1:]]) + "\n")
    if target is not None:  # target fields from the worker's own metadata
        readings = [{**row, "target": {**row["target"], **target(meta)}}
                    for row in readings]  # fmt: skip
    rows = [{
        "type": "metadata", "schema": 1, "run_id": meta["run_id"],
        "process_id": str(uuid4()), "clock_id": str(uuid4()),
        "boot_id": meta["boot_id"],
        "net_namespace": namespace or meta["net_namespace"],
        "context": {"role": "collector", "connector": "mooncake"},
    }, *readings]  # fmt: skip
    collectors = []
    for index, variant in enumerate([lambda r: r, *(copies or [])]):
        collector = tmp_path / f"collector{index}" / "events.jsonl"
        collector.parent.mkdir(parents=True)
        collector.write_text(
            "\n".join(json.dumps(row) for row in variant(rows)) + "\n")
        collectors.append(collector)
    outputs = [recorder.output_dir]
    for index in range(twins):
        twin_entry = {**entry, "metrics_endpoint": {**_ENDPOINT,
                                                    "listener": twin_listener}}
        twin = recorders(context={**context, "transport": [twin_entry],
                                  "tp_rank": index + 1})  # fmt: skip
        assert twin.wait_ready()
        twin.close()
        adapter_summary(twin)
        twin_path = twin.output_dir / "events.jsonl"
        twin_lines = twin_path.read_text().splitlines()
        twin_meta = {**json.loads(twin_lines[0]), "run_id": meta["run_id"],
                     "net_namespace": meta["net_namespace"], "boot_id": meta["boot_id"]}
        twin_path.write_text("\n".join([json.dumps(twin_meta), *twin_lines[1:]]) + "\n")
        outputs.append(twin.output_dir)
    summary = summarize([*outputs, *collectors])
    (resolved,) = summary["sources"][0]["transport"]
    return summary, resolved


def test_damaged_collector_rows_are_reported_not_dropped_silently(
    recorders, tmp_path
):
    """A collector capture with lines that do not parse is still read, and
    says how many it skipped."""
    summary, _ = tent_evidence(recorders, tmp_path, series("hp_tcp", [0, 4096]))
    assert "collector_damaged_rows" not in kinds_of(summary)
    collector = tmp_path / "collector0" / "events.jsonl"
    collector.write_text(collector.read_text() + '{"schema":1,"type":"ev\n')
    worker = Path(summary["sources"][0]["path"]).parent
    (problem,) = [p for p in summarize([worker, collector])["problems"]
                  if p["kind"] == "collector_damaged_rows"]  # fmt: skip
    assert problem["detail"].startswith("1 line(s)")


def test_a_tent_workers_byte_counters_are_observed_by_worker_and_interval(
    recorders, tmp_path
):
    """Positive write-byte deltas on hp_tcp, at the worker's own metrics
    endpoint in its network namespace, are reported for that worker, by
    transport and interval."""
    summary, entry = tent_evidence(recorders, tmp_path,
                                   series("hp_tcp", [0, 4096, 8192]))  # fmt: skip
    assert entry["observed"] == ["tcp"] and entry["kind"] == "unknown"
    (row,) = summary["transport_observed"]
    assert (row["source"], row["transport"], row["kind"]) == (0, "hp_tcp", "tcp")
    assert (row["target"], row["collector"]) == (
        "prefill-tp0", summary["transport_evidence"][0]["collector"])  # fmt: skip
    assert row["write_bytes"] == 8192
    assert row["read_bytes"] is None  # never measured, not zero
    assert [i["write_bytes"] for i in row["intervals"]] == [4096, 4096]
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] == 0
    assert attribution["basis"] == "metrics endpoint"


def test_a_workers_counters_never_label_its_transfers(recorders, tmp_path):
    """Counters show the worker moved bytes over TCP, not which path a given
    transfer took: its transfers stay keyed unknown."""
    readings = series("hp_tcp", [0, 4096])
    summary, entry = tent_evidence(recorders, tmp_path, readings, transfer=True)
    assert entry["observed"] == ["tcp"]
    assert list(summary["aggregates"]["transfers"]) == ["Mooncake/unknown"]


def test_bytes_over_two_transports_are_both_kept(recorders, tmp_path):
    entry = {**_TENT_ENTRY, "candidates": ["rdma", "tcp"]}
    summary, resolved = tent_evidence(
        recorders, tmp_path,
        series("hp_tcp", [0, 10]) + series("rdma", [0, 20]), entry=entry)  # fmt: skip
    assert resolved["observed"] == ["rdma", "tcp"]
    assert {r["transport"] for r in summary["transport_observed"]} == {
        "hp_tcp", "rdma"}  # fmt: skip
    assert "transport_outside_configuration" not in kinds_of(summary)


@pytest.mark.parametrize("candidates", [["tcp"], []])
def test_bytes_outside_the_candidates_are_reported(recorders, tmp_path, candidates):
    """An observed kind its candidates exclude, an explicitly empty list
    included, is reported."""
    summary, resolved = tent_evidence(
        recorders, tmp_path, series("rdma", [0, 20]),
        entry={**_TENT_ENTRY, "candidates": candidates})  # fmt: skip
    assert resolved["observed"] == ["rdma"]
    assert "transport_outside_configuration" in kinds_of(summary)


def test_a_reset_or_zero_counter_confirms_nothing(recorders, tmp_path):
    """A decrease starts a new reset generation: no delta spans it; a steady
    counter is a zero delta."""
    readings = [reading("hp_tcp", 500, number=1),
                reading("hp_tcp", 100, number=2, generation=1),
                reading("hp_tcp", 100, number=3, generation=1)]  # fmt: skip
    summary, entry = tent_evidence(recorders, tmp_path, readings)
    assert entry["observed"] == [] and summary["transport_observed"] == []
    assert "no positive byte delta" in entry["observation"]


@pytest.mark.parametrize(
    "readings",
    [
        # scrape 2 missed: 1 -> 3 spans a gap
        [reading("hp_tcp", 0, number=1), reading("hp_tcp", 4096, number=3)],
        # the later reading's baseline is unavailable (history evicted)
        [reading("hp_tcp", 0, number=1),
         reading("hp_tcp", 4096, number=2, baseline="unavailable")],
    ],
)  # fmt: skip
def test_a_missed_scrape_or_unavailable_baseline_breaks_the_series(
    recorders, tmp_path, readings
):
    summary, entry = tent_evidence(recorders, tmp_path, readings)
    assert entry["observed"] == [] and summary["transport_observed"] == []


def test_another_ranks_counters_are_not_attributed(recorders, tmp_path):
    """A target naming TP 1 at the TP 0 worker's endpoint is a wrong rank:
    nothing is attributed, and it is reported."""
    readings = [reading("hp_tcp", v, number=i + 1, rank={"dp": 0, "tp": 1})
                for i, v in enumerate([0, 4096])]  # fmt: skip
    summary, entry = tent_evidence(recorders, tmp_path, readings)
    assert entry["observed"] is None
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] is None and "rank" in attribution["reason"]
    assert "transport_evidence_rank_mismatch" in kinds_of(summary)


@pytest.mark.parametrize(
    "case", ["namespace", "no recorded endpoint", "unresolved endpoint"])
def test_without_sufficient_endpoint_identity_nothing_is_attributed(
    recorders, tmp_path, case
):
    """Another network namespace, a worker that recorded no metrics endpoint,
    or one whose endpoint could not be resolved at open, identify no worker by
    its loopback endpoint."""
    options = {
        "namespace": {"namespace": "net:[2]"},
        "no recorded endpoint": {"endpoint": None},
        "unresolved endpoint": {
            "endpoint": {"unavailable": "the target's MC_TENT_CONF is unreadable"}},
    }[case]
    summary, entry = tent_evidence(recorders, tmp_path,
                                   series("hp_tcp", [0, 4096]), **options)  # fmt: skip
    assert entry["observed"] is None
    assert summary["transport_evidence"][0]["source"] is None


def test_tents_default_endpoint_identifies_the_worker(recorders, tmp_path):
    """Recorded at open from a configuration that sets no port, TENT's default
    is the endpoint it really serves, its listener owned: it identifies the
    worker."""
    default = {"host": "127.0.0.1", "port": 9100, "listener": "owned"}
    readings = series("hp_tcp", [0, 4096])
    summary, entry = tent_evidence(recorders, tmp_path, readings, endpoint=default)
    assert entry["observed"] == ["tcp"]
    assert summary["transport_evidence"][0]["basis"] == "metrics endpoint"


def test_conflicting_collector_copies_are_refused(recorders, tmp_path):
    """Two copies of one collector process that differ are refused, whatever
    their order; identical copies fold into one."""

    def altered(rows):
        return [*rows[:-1], {**rows[-1], "fields": {"write_bytes": 1}}]

    with pytest.raises(ValueError, match="conflicting duplicate collector"):
        tent_evidence(recorders, tmp_path / "a", series("hp_tcp", [0, 4096]),
                      copies=[altered])  # fmt: skip
    summary, entry = tent_evidence(recorders, tmp_path / "b",
                                   series("hp_tcp", [0, 4096]),
                                   copies=[lambda rows: rows])  # fmt: skip
    assert entry["observed"] == ["tcp"] and len(summary["transport_evidence"]) == 1


def test_a_capture_before_the_derivation_keeps_its_label_as_configured(recorders):
    """An old capture's manual label is kept, never taken as observed."""
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.close()
    summary = summarize([recorder.output_dir])
    (entry,) = summary["sources"][0]["transport"]
    assert entry == {"backend": "Test", "kind": "tcp", "provenance": "configured"}
    assert summary["transport_evidence"] == []


def test_a_recorder_without_a_transport_has_no_entry(recorders):
    """A recorder with no derivation and no label (a frontend) declares no
    transport, configured or otherwise."""
    recorder = recorders(context={"role": "frontend", "kv_role": "kv_consumer"})
    assert recorder.wait_ready()
    recorder.close()
    (source,) = summarize([recorder.output_dir])["sources"]
    assert source["transport"] == []


def test_a_measured_zero_direction_stays_zero(recorders, tmp_path):
    readings = [reading("hp_tcp", w, number=i + 1, read=0)
                for i, w in enumerate([0, 4096])]  # fmt: skip
    summary, _ = tent_evidence(recorders, tmp_path, readings)
    (row,) = summary["transport_observed"]
    assert (row["read_bytes"], row["write_bytes"]) == (0, 4096)
    assert row["intervals"][0]["read_bytes"] == 0


def test_two_collectors_of_one_worker_are_separate_streams(recorders, tmp_path):
    """Two collectors scraping the same cumulative counters are two streams of
    one worker, each with its own total: never summed into one."""

    def second(rows):
        return [{**rows[0], "process_id": str(uuid4())}, *rows[1:]]

    readings = series("hp_tcp", [0, 4096])
    summary, entry = tent_evidence(recorders, tmp_path, readings, copies=[second])
    rows = summary["transport_observed"]
    assert len(rows) == 2 and len({row["collector"] for row in rows}) == 2
    assert [row["write_bytes"] for row in rows] == [4096, 4096]


def test_a_process_and_engine_that_disagree_attribute_nothing(recorders, tmp_path):
    """A target naming this worker's process but another engine names no
    single worker: nothing is credited to either."""
    summary, entry = tent_evidence(
        recorders, tmp_path, series("hp_tcp", [0, 4096]),
        target=lambda meta: {"process_id": meta["process_id"],
                             "engine_id": "engine-decode"})  # fmt: skip
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] is None and entry["observed"] is None
    assert attribution["reason"] == (
        "the process_id and engine_id name no single worker")
    agreeing, entry = tent_evidence(
        recorders, tmp_path / "agree", series("hp_tcp", [0, 4096]),
        target=lambda meta: {"process_id": meta["process_id"],
                             "engine_id": "engine-prefill"})  # fmt: skip
    assert agreeing["transport_evidence"][0]["basis"] == "process_id and engine_id"
    assert entry["observed"] == ["tcp"]


_UCX_ENTRY = {
    "backend": "UCX", "candidates": ["tcp"], "reason": "UCX selects at runtime",
    "source": {"name": "UCX_TLS", "value": "tcp,self"},
    "effective": {"value": "tcp,self", "origin": "environment"},
}  # fmt: skip


AGENT = "e56dbb66-7907-4c3a-b674-7a967eaba96f"


def ucx_range(*lanes, start=0, end=None, selections=None):
    share = 100 // len(lanes)
    return {"start": start, "end": end, "selections": selections,
            "description": "software emulation", "estimated": False,
            "config": ", ".join(f"{share}% on {lane}/data0" for lane in lanes),
            "lanes": [{"transport": lane, "device": "data0", "path": None,
                       "share_percent": share} for lane in lanes]}  # fmt: skip


def ucx_operation(*ranges, api="ucp_get*", counts=False):
    return {"time_s": 1.0, "ucs_thread": "nixl", "locality": None,
            "operation": f"remote memory read by {api}(multi) into host memory",
            "api": api, "selection_counts": counts, "ranges": list(ranges)}  # fmt: skip


def ucx_evidence(recorders, tmp_path, operations, *, locality="inter-node",
                 kv_role="kv_consumer", entry=_UCX_ENTRY, run_id=True,
                 joined=True, documents=1, transfer=False,
                 context_name=AGENT[:31], extra=(), coverage=None):  # fmt: skip
    """A UCX worker (a derived entry, NIXL agent ``AGENT``) and a
    ucx_protocols document whose one endpoint configuration of its process,
    in UCP context ``context_name``, holds ``operations``; ``extra`` are more
    documents (written as given)."""
    context = {"role": "worker", "kv_role": kv_role, "engine_id": "engine-d",
               "backend": ["UCX"], "transport": [entry], "rank": 0,
               "tp_rank": 0, "dp_rank": 0, "nixl_agent": AGENT,
               "connector": "nixl"}  # fmt: skip
    recorder = recorders(context=context)
    assert recorder.wait_ready()
    if transfer:
        write_batch(recorder.record, 0x10, {"u-req": (4096, 1)})
    recorder.close()
    adapter_summary(recorder)
    meta = json.loads((recorder.output_dir / "events.jsonl").read_text()
                      .splitlines()[0])  # fmt: skip
    document = {
        "schema": 1, "source": "UCX_PROTO_INFO",
        "run_id": meta["run_id"] if run_id else None,
        "endpoint_configurations": [{
            "host": "decode0", "pid": meta["pid"],
            "recorder": {"run_id": meta["run_id"],
                         "process_id": meta["process_id"], "role": "worker",
                         "rank": 0, "engine_id": "engine-d"} if joined else None,
            "recorder_candidates": 1 if joined else 2,
            "context": context_name, "ep_config": 1, "locality": locality,
            "worker_collision_detected": True,
            "operations": operations,
        }],
        **(coverage or {}),
    }  # fmt: skip
    paths = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for index, written in enumerate([document] * documents + list(extra)):
        path = tmp_path / f"ucx{index}.json"
        path.write_text(json.dumps(written))
        paths.append(str(path))
    summary = summarize([recorder.output_dir], ucx_protocols=paths)
    (source,) = summary["sources"]
    (resolved,) = source["transport"]
    return summary, resolved


def test_a_ucx_workers_kv_reads_are_observed_from_its_own_tables(
    recorders, tmp_path
):
    """Its inter-node ucp_get* table selects TCP for every size: the worker
    observes tcp, at process scope; its transfers stay unknown."""
    operations = [ucx_operation(ucx_range("tcp"))]
    summary, entry = ucx_evidence(recorders, tmp_path, operations, transfer=True)
    assert entry["observed"] == ["tcp"] and entry["kind"] == "unknown"
    (row,) = summary["transport_observed"]
    assert (row["basis"], row["locality"], row["kinds"]) == (
        "ucx_protocol_tables", "inter-node", ["tcp"])  # fmt: skip
    (attribution,) = summary["transport_evidence"]
    assert attribution["basis"] == "pid and NIXL agent"
    assert list(summary["aggregates"]["transfers"]) == ["UCX/unknown"]


def test_only_a_ucx_kv_read_on_another_process_counts(recorders, tmp_path):
    """A table of another operation (a put, active messages), or of the
    process's own endpoint (self), is no KV read."""
    put = ucx_operation(ucx_range("tcp"), api="ucp_put*")
    summary, entry = ucx_evidence(recorders, tmp_path, [put])
    assert entry["observed"] is None and summary["transport_observed"] == []
    summary, entry = ucx_evidence(recorders, tmp_path / "self",
                                  [ucx_operation(ucx_range("tcp"))],
                                  locality="self")  # fmt: skip
    assert entry["observed"] is None
    summary, entry = ucx_evidence(recorders, tmp_path / "intra",
                                  [ucx_operation(ucx_range("sysv"))],
                                  locality="intra-node")  # fmt: skip
    assert entry["observed"] == []
    assert "no network lane" in entry["observation"]


def test_size_ranges_that_select_different_transports_stay_unresolved(
    recorders, tmp_path
):
    """Without selection counts the read sizes are unknown, so ranges that
    select different transports resolve nothing; counts name the ones used."""
    ranges = (ucx_range("rc_mlx5", end=8191), ucx_range("tcp", start=8192))
    both = {**_UCX_ENTRY, "candidates": ["rdma", "tcp"]}
    _, entry = ucx_evidence(recorders, tmp_path, [ucx_operation(*ranges)], entry=both)
    assert entry["observed"] == []
    assert "message sizes are not recorded" in entry["observation"]
    counted = (ucx_range("rc_mlx5", end=8191, selections=0),
               ucx_range("tcp", start=8192, selections=12))  # fmt: skip
    _, entry = ucx_evidence(recorders, tmp_path / "counts",
                            [ucx_operation(*counted, counts=True)])  # fmt: skip
    assert entry["observed"] == ["tcp"]
    unused = (ucx_range("tcp", selections=0),)
    _, entry = ucx_evidence(recorders, tmp_path / "unused",
                            [ucx_operation(*unused, counts=True)])  # fmt: skip
    assert entry["observed"] == [] and "selected" in entry["observation"]


@pytest.mark.parametrize("case", ["other run", "ambiguous pid"])
def test_a_table_not_tied_to_one_recorder_of_this_run_is_not_attributed(
    recorders, tmp_path, case
):
    options = {"other run": {"run_id": False}, "ambiguous pid": {"joined": False}}
    summary, entry = ucx_evidence(recorders, tmp_path,
                                  [ucx_operation(ucx_range("tcp"))],
                                  **options[case])  # fmt: skip
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] is None and attribution["reason"]
    assert entry["observed"] is None


def test_a_ucx_lane_outside_the_candidates_is_reported(recorders, tmp_path):
    summary, entry = ucx_evidence(recorders, tmp_path,
                                  [ucx_operation(ucx_range("rc_verbs"))])  # fmt: skip
    assert entry["observed"] == ["rdma"]
    assert "transport_outside_configuration" in kinds_of(summary)


def test_a_producer_without_kv_reads_and_repeated_documents(recorders, tmp_path):
    """A producer issues no ucp_get*: nothing is observed, and it says why.
    The same document given twice folds into one."""
    summary, entry = ucx_evidence(recorders, tmp_path, [],
                                  kv_role="kv_producer")  # fmt: skip
    assert entry["observed"] is None and "issues none" in entry["observation"]
    operations = [ucx_operation(ucx_range("tcp"))]
    summary, _ = ucx_evidence(recorders, tmp_path / "twice", operations, documents=2)
    assert len(summary["transport_observed"]) == 1


def test_a_table_of_another_agent_reusing_the_pid_is_only_a_diagnostic(
    recorders, tmp_path
):
    """Another process instance (another run's log, another UCP context) with
    this worker's PID names another NIXL agent: nothing is attributed, and
    its table stays as a diagnostic."""
    other = "0b26985e-dd05-4256-9576-74644c96f1aa"[:31]
    summary, entry = ucx_evidence(recorders, tmp_path,
                                  [ucx_operation(ucx_range("tcp"))],
                                  context_name=other)  # fmt: skip
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] is None
    assert attribution["reason"] == "its UCP context is not this worker's NIXL agent"
    assert attribution["tables"][0]["kinds"] == ["tcp"]
    assert entry["observed"] is None and summary["transport_observed"] == []
    assert entry["observation"] == "no ucp_get* table attributed to this worker"


def test_a_producer_only_workers_get_table_raises_nothing(recorders, tmp_path):
    """A ucp_get* table on a producer-only worker is not NIXL's pull read: no
    observation and no outside-configuration alert."""
    summary, entry = ucx_evidence(recorders, tmp_path,
                                  [ucx_operation(ucx_range("rc_verbs"))],
                                  kv_role="kv_producer")  # fmt: skip
    assert summary["transport_evidence"][0]["reason"] == (
        "its recorder is not a consumer-capable worker")
    assert "transport_outside_configuration" not in kinds_of(summary)


def test_partial_lanes_keep_the_known_selection_and_name_the_rest(
    recorders, tmp_path
):
    """A range half on TCP and half on an unclassified lane keeps TCP and
    names the other lane; selected shared-memory and TCP ranges keep TCP and
    name the local lane."""
    half = [ucx_operation(ucx_range("tcp", "mystery"))]
    summary, entry = ucx_evidence(recorders, tmp_path, half)
    assert entry["observed"] == ["tcp"]
    assert entry["unclassified_lanes"] == ["mystery/data0"]
    counted = (ucx_range("sysv", end=8191, selections=5),
               ucx_range("tcp", start=8192, selections=8))  # fmt: skip
    summary, entry = ucx_evidence(recorders, tmp_path / "counted",
                                  [ucx_operation(*counted, counts=True)])  # fmt: skip
    assert entry["observed"] == ["tcp"]
    (row,) = summary["transport_observed"]
    assert row["local"] == ["sysv/data0"] and row["unresolved"] is None


def test_a_node_without_tables_is_a_coverage_gap_not_an_error(recorders, tmp_path):
    """The harness's ``unavailable`` record for one node is reported; the
    other node's observations stay."""
    unavailable = {"unavailable": "no UCX_PROTO_INFO table in the server log",
                   "log": {"path": "logs/prefill.log", "after_stop": True}}  # fmt: skip
    summary, entry = ucx_evidence(recorders, tmp_path,
                                  [ucx_operation(ucx_range("tcp"))],
                                  extra=[unavailable])  # fmt: skip
    assert entry["observed"] == ["tcp"]
    gaps = [a for a in summary["transport_evidence"]
            if (a["reason"] or "").startswith("node not covered")]  # fmt: skip
    assert len(gaps) == 1


def test_only_the_applicable_ranges_feed_every_lane_class(recorders, tmp_path):
    """With counts, unselected local and unknown ranges stay in the raw detail
    only; without, TCP stays known when every range includes it, an unknown
    lane beside it named; an unknown-only selection says so."""
    counted = (ucx_range("tcp", selections=8), ucx_range("sysv", selections=0),
               ucx_range("mystery", selections=0))  # fmt: skip
    summary, entry = ucx_evidence(recorders, tmp_path,
                                  [ucx_operation(*counted, counts=True)])  # fmt: skip
    (row,) = summary["transport_observed"]
    assert entry["observed"] == ["tcp"] and "unclassified_lanes" not in entry
    assert (row["local"], row["unclassified"], len(row["ranges"])) == ([], [], 3)
    both = (ucx_range("tcp", end=8191), ucx_range("tcp", "mystery", start=8192))
    _, entry = ucx_evidence(recorders, tmp_path / "every",
                            [ucx_operation(*both)])  # fmt: skip
    assert entry["observed"] == ["tcp"]
    assert entry["unclassified_lanes"] == ["mystery/data0"]
    _, entry = ucx_evidence(recorders, tmp_path / "unknown",
                            [ucx_operation(ucx_range("mystery"))])  # fmt: skip
    assert entry["observed"] == []
    assert entry["observation"] == "its selected transport is unclassified"


def test_a_partly_parsed_log_is_reported_beside_the_observations(
    recorders, tmp_path
):
    """Tables the parser could not read, or recorders it skipped, are reported
    for the node: a lost table is never read as a worker that issued no GET."""
    coverage = {"unparsed": 1, "unparsed_examples": [
        {"time_s": 1.0, "pid": 81, "reason": "unrecognized header"}],
        "recorders_skipped": 0}  # fmt: skip
    summary, entry = ucx_evidence(recorders, tmp_path,
                                  [ucx_operation(ucx_range("tcp"))],
                                  coverage=coverage)  # fmt: skip
    assert entry["observed"] == ["tcp"]
    (partial,) = [a for a in summary["transport_evidence"]
                  if (a["reason"] or "").startswith("node partly covered")]  # fmt: skip
    assert partial["unparsed_pids"] == [81]


def fi_entry(value="tcp", candidates=("tcp",)):
    return {"backend": "LIBFABRIC", "candidates": list(candidates),
            "reason": "FI_PROVIDER filters the providers",
            "source": {"name": "FI_PROVIDER", "value": value},
            "providers": value}  # fmt: skip


def fi_record(agent, manager="tcp", opened=("tcp",), rails=None, tid=None,
              effective="tcp"):  # fmt: skip
    """A rail record; ``tid`` None is the worker's own PID (its main thread)."""
    rails = len(opened) if rails is None else rails
    return {"log": "decode.log", "tid": tid, "agent": agent, "time": "21:26:39",
            "lines": [1, 9], "manager_provider": manager, "rails": rails,
            "rail_fabrics": [f"n{i}" for i in range(rails)],
            "opened": [{"fabric": f"n{i}", "provider": p, "version": "2.7"}
                       for i, p in enumerate(opened)],
            "libfabric_logging": bool(opened),
            "effective_filter": effective if opened else "unknown"}  # fmt: skip


def fi_document(records):
    return {"schema": 1, "source": "NIXL_LIBFABRIC_LOG", "records": records,
            "conflicts": [], "unparsed": 0, "unparsed_examples": []}  # fmt: skip


def fi_evidence(recorders, tmp_path, records, *, kv_roles=("kv_consumer",),
                entry=None, documents=None, transfer=False):  # fmt: skip
    """LIBFABRIC workers, one per role (agents agent-0, agent-1, …) with a
    derived entry, and libfabric_providers documents (one of ``records``
    unless ``documents``); a record's ``tid`` None becomes this process's PID,
    which every recorder here has."""
    run_id = str(uuid4())
    outputs = []
    for index, kv_role in enumerate(kv_roles):
        context = {"role": "worker", "kv_role": kv_role, "engine_id": f"e-{index}",
                   "backend": ["LIBFABRIC"], "transport": [entry or fi_entry()],
                   "rank": 0, "tp_rank": 0, "dp_rank": 0,
                   "nixl_agent": f"agent-{index}", "connector": "nixl"}  # fmt: skip
        recorder = recorders(run_id=run_id, context=context)
        assert recorder.wait_ready()
        if transfer:
            write_batch(recorder.record, 0x10, {f"r{index}": (4096, 1)})
        recorder.close()
        adapter_summary(recorder)
        outputs.append(recorder.output_dir)
    paths = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for index, written in enumerate(documents or [fi_document(records)]):
        for record in written.get("records") or []:
            if record["tid"] is None:
                record["tid"] = os.getpid()
        path = tmp_path / f"fi{index}.json"
        path.write_text(json.dumps(written))
        paths.append(str(path))
    summary = summarize(outputs, libfabric_providers=paths)
    entries = [s["transport"][0] for s in summary["sources"]]
    return summary, entries


def test_a_libfabric_workers_opened_provider_confirms_its_transport(
    recorders, tmp_path
):
    """Producer and consumer alike: libfabric opened tcp on every rail of the
    worker's main thread, the manager chose tcp; only the consumer's READs
    become process-proven, the producer's records keep the declared key."""
    summary, entries = fi_evidence(
        recorders, tmp_path, [fi_record("agent-0"), fi_record("agent-1")],
        kv_roles=("kv_producer", "kv_consumer"), transfer=True)  # fmt: skip
    assert [e["observed"] for e in entries] == [["tcp"], ["tcp"]]
    assert all(e["provider"] == "tcp" and e["opened_providers"] == ["tcp"]
               and e["effective_filter"] == "tcp" for e in entries)  # fmt: skip
    assert {r["basis"] for r in summary["transport_observed"]} == {"libfabric_open_log"}
    assert sorted(summary["aggregates"]["transfers"]) == [
        "LIBFABRIC/tcp (process-proven)", "LIBFABRIC/unknown"]  # fmt: skip
    assert not [p for p in kinds_of(summary) if "provider" in p or "outside" in p]


def test_a_record_off_the_workers_main_thread_is_not_attributed(
    recorders, tmp_path
):
    """Its agent's UUID, but opened on thread 181 while the worker is another
    PID: not the worker's main-thread open."""
    elsewhere = [fi_record("agent-0", tid=os.getpid() + 100)]
    summary, (entry,) = fi_evidence(recorders, tmp_path, elsewhere)
    assert entry["observed"] is None
    assert "main thread" in summary["transport_evidence"][0]["reason"]


@pytest.mark.parametrize(
    "record, observation",
    [
        (fi_record("agent-0", opened=()), "no libfabric open record"),
        (fi_record("agent-0", opened=("ofi_rxm",)), "utility provider alone"),
        (fi_record("agent-0", manager="psm3", opened=("psm3",)), "unclassified"),
    ],
)  # fmt: skip
def test_an_open_that_names_no_wire_confirms_nothing(
    recorders, tmp_path, record, observation
):
    _, (entry,) = fi_evidence(recorders, tmp_path, [dict(record)],
                              entry=fi_entry(value=None, candidates=()))  # fmt: skip
    assert entry["observed"] == [] and observation in entry["observation"]


@pytest.mark.parametrize(
    "manager, opened",
    [("tcp", ("verbs",)), ("tcp", ("tcp", "verbs")), ("tcp", ("efa",)),
     ("tcp", ("ofi_rxm", "verbs"))],  # a utility rail never hides the other
)  # fmt: skip
def test_every_rail_must_open_the_managers_provider(
    recorders, tmp_path, manager, opened
):
    """One rail on another core provider, even an unclassified one, is a
    disagreement: unresolved, both kept, reported."""
    record = fi_record("agent-0", manager=manager, opened=opened)
    summary, (entry,) = fi_evidence(recorders, tmp_path, [record])
    assert entry["observed"] == [] and entry["provider"] == manager
    assert entry["opened_providers"] == list(opened)
    assert "libfabric_provider_disagreement" in kinds_of(summary)
    (row,) = summary["transport_observed"]
    assert [o["provider"] for o in row["opened"]] == list(opened)


def test_records_of_no_worker_or_none_at_all(recorders, tmp_path):
    """Another agent's record stays a diagnostic; a worker without a record
    keeps its candidate."""
    summary, (entry,) = fi_evidence(recorders, tmp_path, [fi_record("stranger")])
    assert entry["observed"] is None
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] is None
    assert attribution["record"]["agent"] == "stranger"


@pytest.mark.parametrize(
    "effective, opened, alert",
    [
        ("tcp", "verbs", True),
        ("TCP", "tcp", False),  # libfabric compares names case-insensitively
        ("^verbs", "verbs", True),
        ("^VERBS", "verbs", True),
        ("^tcp;ofi_rxm", "tcp", False),  # a layered exclusion keeps the core
        ("tcp;ofi_rxm", "tcp", False),  # layered: not decided here
        ("ofi_rxm", "verbs", False),  # a utility filter names no core
        (None, "verbs", False),  # no filter
        ("unknown", "verbs", False),  # only the environment's value is known
    ],
)  # fmt: skip
def test_a_filter_alert_needs_libfabrics_effective_filter_to_exclude(
    recorders, tmp_path, effective, opened, alert
):
    record = fi_record("agent-0", manager=opened, opened=(opened,))
    record["effective_filter"] = effective
    either = fi_entry(value="tcp", candidates=("rdma", "tcp"))
    summary, _ = fi_evidence(recorders, tmp_path, [record], entry=either)
    assert ("provider_outside_filter" in kinds_of(summary)) is alert


def test_the_effective_filter_overrides_the_environment(recorders, tmp_path):
    """FI_PROVIDER=verbs in the environment, but libfabric read tcp (a system
    configuration preferred) and opened tcp: no configuration alert."""
    summary, (entry,) = fi_evidence(
        recorders, tmp_path, [fi_record("agent-0", effective="tcp")],
        entry=fi_entry(value="verbs", candidates=("rdma",)))  # fmt: skip
    assert entry["observed"] == ["tcp"]
    assert not [p for p in kinds_of(summary) if "outside" in p]


@pytest.mark.parametrize("effective", ["tcp", "TCP"])
def test_a_kind_outside_the_effective_filter_is_reported(
    recorders, tmp_path, effective
):
    """The effective filter's candidates, its names compared as libfabric
    compares them (case-insensitively)."""
    record = fi_record("agent-0", manager="verbs", opened=("verbs",),
                       effective=effective)  # fmt: skip
    summary, (entry,) = fi_evidence(recorders, tmp_path, [record])
    assert entry["observed"] == ["rdma"]
    assert "transport_outside_configuration" in kinds_of(summary)


def test_without_the_effective_filter_no_contradiction_is_claimed(
    recorders, tmp_path
):
    """The environment says verbs, libfabric logged no filter, it opened tcp:
    the observation and the derived candidates stay, no alert is raised."""
    record = fi_record("agent-0", effective="unknown")
    env_verbs = fi_entry(value="verbs", candidates=("rdma",))
    summary, (entry,) = fi_evidence(recorders, tmp_path, [record], entry=env_verbs)
    assert entry["observed"] == ["tcp"] and entry["candidates"] == ["rdma"]
    assert not [p for p in kinds_of(summary) if "outside" in p]


def test_differing_records_of_one_agent_stay_diagnostics_across_inputs(
    recorders, tmp_path
):
    """Whatever the grouping into documents, an agent named by differing
    records confirms nothing; an identical copy folds and changes nothing."""
    tcp, verbs = fi_record("agent-0"), fi_record("agent-0", "verbs", ("verbs",))
    for index, documents in enumerate([
        [fi_document([tcp, verbs])],
        [fi_document([tcp]), fi_document([verbs])],
        [fi_document([tcp, verbs]), fi_document([dict(tcp, log="copy.log")])],
    ]):
        summary, (entry,) = fi_evidence(recorders, tmp_path / str(index), [],
                                        documents=documents)  # fmt: skip
        assert entry["observed"] is None and summary["transport_observed"] == []
    summary, (entry,) = fi_evidence(
        recorders, tmp_path / "copies", [],
        documents=[fi_document([tcp]),
                   fi_document([dict(tcp, log="copy.log")])])  # fmt: skip
    assert entry["observed"] == ["tcp"]


def test_unavailable_and_partial_documents(recorders, tmp_path):
    partial = {**fi_document([fi_record("agent-0")]), "unparsed": 1,
               "unparsed_examples": [{"tid": 1, "reason": "rail counts disagree"}]}
    unavailable = {"unavailable": "no LIBFABRIC rail record in the server log"}
    summary, (entry,) = fi_evidence(recorders, tmp_path, [],
                                    documents=[partial, unavailable])  # fmt: skip
    assert entry["observed"] == ["tcp"]
    reasons = [a["reason"] or "" for a in summary["transport_evidence"]]
    assert any(r.startswith("node partly covered") for r in reasons)
    assert any(r.startswith("node not covered") for r in reasons)


def test_a_counters_first_appearance_counts_from_zero(recorders, tmp_path):
    """TENT creates a byte counter at its first write: after complete readings
    that lacked it, its first value is a delta from zero (marked), so a burst
    before the counter appeared still confirms the transport."""
    readings = [reading("hp_tcp", None, number=1), reading("hp_tcp", None, number=2),
                reading("hp_tcp", 4096, number=3, baseline="first"),
                reading("hp_tcp", 4096, number=4)]  # fmt: skip
    summary, entry = tent_evidence(recorders, tmp_path, readings)
    assert entry["observed"] == ["tcp"]
    (row,) = summary["transport_observed"]
    (interval,) = row["intervals"]
    assert interval["write_bytes"] == 4096 and interval["from_zero"] == ["write_bytes"]


def test_a_new_transport_series_counts_from_zero(recorders, tmp_path):
    """The transport's series absent from the previous complete page (another
    transport's served): its first reading counts from zero."""
    readings = [reading("shm", None, number=1), reading("shm", None, number=2),
                reading("hp_tcp", 8192, number=3, baseline="first")]  # fmt: skip
    summary, entry = tent_evidence(recorders, tmp_path, readings)
    assert entry["observed"] == ["tcp"]
    (row,) = [r for r in summary["transport_observed"] if r["transport"] == "hp_tcp"]
    assert row["write_bytes"] == 8192


@pytest.mark.parametrize(
    "readings",
    [
        # the previous page was partial: the counter may have been cut off
        [reading("hp_tcp", None, number=1, partial=True),
         reading("hp_tcp", 4096, number=2, baseline="first")],
        # its history was evicted: a reset cannot be told apart
        [reading("hp_tcp", None, number=1),
         reading("hp_tcp", 4096, number=2, baseline="unavailable")],
        # not new: a counter that had a value cannot start from zero again
        [reading("hp_tcp", None, number=1),
         reading("hp_tcp", 4096, number=2, baseline="established")],
        # the first scrape of the target: nothing before it is known
        [reading("hp_tcp", 4096, number=1, baseline="first")],
    ],
)  # fmt: skip
def test_a_first_appearance_needs_a_complete_previous_page(
    recorders, tmp_path, readings
):
    summary, entry = tent_evidence(recorders, tmp_path, readings)
    assert summary["transport_observed"] == [] and entry["observed"] == []


def test_a_run_directory_skips_endpoint_observer_captures(recorders, tmp_path):
    """An L3 endpoint observer's capture under the run directory is listed as
    skipped, never summarized as a recorder (no bogus label or problems)."""
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.close()
    adapter_summary(recorder)
    meta = json.loads((recorder.output_dir / "events.jsonl").read_text()
                      .splitlines()[0])  # fmt: skip
    observer = recorder.output_dir.parent / "endpoint-probes" / "events.jsonl"
    observer.parent.mkdir()
    observer.write_text("\n".join(json.dumps(row) for row in [
        {"type": "metadata", "schema": 1, "probe_schema": 1, "run_id": meta["run_id"],
         "process_id": str(uuid4()), "clock_id": str(uuid4()),
         "context": {"role": "endpoint_observer"}},
        {"schema": 1, "type": "event", "kind": "endpoint_metrics", "sequence": 1,
         "time_ns": 1, "transport": {"kind": "tcp", "provenance": "kernel_observed"}},
    ]) + "\n")  # fmt: skip
    whole = summarize([recorder.output_dir.parent])
    alone = summarize([recorder.output_dir])
    assert [x["path"] for x in whole["skipped_inputs"]] == [str(observer)]
    assert len(whole["sources"]) == len(alone["sources"]) == 1
    assert kinds_of(whole) == kinds_of(alone)


def test_a_counter_seen_before_never_counts_from_zero_again(recorders, tmp_path):
    """A write counter that disappears for one scrape and returns unchanged,
    beside a new read counter, adds no write bytes: only the read is new."""
    readings = [reading("hp_tcp", 4096, number=1),
                reading("hp_tcp", None, number=2),
                reading("hp_tcp", 4096, number=3, read=128,
                        baseline="first")]  # fmt: skip
    summary, _ = tent_evidence(recorders, tmp_path, readings)
    (row,) = summary["transport_observed"]
    assert (row["write_bytes"], row["read_bytes"]) == (None, 128)
    assert row["intervals"][0]["from_zero"] == ["read_bytes"]


def test_two_workers_claiming_one_endpoint_attribute_nothing(recorders, tmp_path):
    """One endpoint can be served by one process only: two workers recording it
    leave its counters unowned, whatever rank the target names."""
    readings = series("hp_tcp", [0, 4096])
    summary, entry = tent_evidence(recorders, tmp_path, readings, twins=1)
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] is None
    assert attribution["reason"] == (
        "ambiguous: 2 workers own a listener on the metrics endpoint")
    assert entry["observed"] is None


def test_only_the_listeners_owner_is_credited_by_endpoint(recorders, tmp_path):
    """Another worker configured for the same port but not owning its listener
    (TENT degraded to log-only) gets nothing: the owner is credited. With no
    owner at all, the endpoint stays a candidate, with the reason."""
    readings = series("hp_tcp", [0, 4096])
    summary, entry = tent_evidence(recorders, tmp_path, readings, twins=1,
                                   twin_listener="not owned")  # fmt: skip
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] == 0 and entry["observed"] == ["tcp"]
    unowned = {**_ENDPOINT, "listener": "unknown"}
    summary, entry = tent_evidence(recorders, tmp_path / "none", readings,
                                   endpoint=unowned)  # fmt: skip
    (attribution,) = summary["transport_evidence"]
    assert attribution["source"] is None and entry["observed"] is None
    assert attribution["reason"] == (
        "1 worker(s) configured the metrics endpoint, none recorded owning its "
        "listener")


def test_a_large_or_unreadable_header_is_classified_explicitly(recorders, tmp_path):
    """An observer capture whose metadata line is over a mebibyte is still
    recognized and skipped; a header that does not parse is reported."""
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.close()
    adapter_summary(recorder)
    meta = json.loads((recorder.output_dir / "events.jsonl").read_text()
                      .splitlines()[0])  # fmt: skip
    root = recorder.output_dir.parent
    large = root / "observer" / "events.jsonl"
    large.parent.mkdir()
    large.write_text(json.dumps({
        "type": "metadata", "schema": 1, "probe_schema": 1, "run_id": meta["run_id"],
        "process_id": str(uuid4()), "clock_id": str(uuid4()),
        "context": {"role": "endpoint_observer"},
        "inventory": ["x" * 6000] * 181}) + "\n")  # fmt: skip
    broken = root / "broken" / "events.jsonl"
    broken.parent.mkdir()
    broken.write_text('{"type": "metadata", "schema": 1,\n')
    summary = summarize([root])
    assert len(large.read_text()) > 1 << 20
    reasons = {Path(x["path"]).parent.name: x["reason"]
               for x in summary["skipped_inputs"]}  # fmt: skip
    assert reasons["observer"].startswith("an L3 endpoint observer")
    assert reasons["broken"] == "its metadata header does not parse"
    assert len(summary["sources"]) == 1


def test_headers_are_read_per_file_from_the_first_nonempty_line(recorders, tmp_path):
    """A recorder after a leading blank line loads as its reader loads it; a
    header that is not UTF-8 is skipped with its reason; input with no
    recorder names what it skipped."""
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.close()
    adapter_summary(recorder)
    path = recorder.output_dir / "events.jsonl"
    path.write_text("\n" + path.read_text())
    root = recorder.output_dir.parent
    binary = root / "binary" / "events.jsonl"
    binary.parent.mkdir()
    binary.write_bytes(b'{"type": "metadata", "x": "\xff"}\n')
    summary = summarize([root])
    assert len(summary["sources"]) == 1
    (skipped,) = summary["skipped_inputs"]
    assert skipped["reason"] == "its metadata header does not decode as UTF-8"
    with pytest.raises(ValueError, match="no recorder captures.*not decode"):
        summarize([binary])


@pytest.mark.parametrize(
    "content, reason",
    [
        ('{"schema": 1, "type": "event", "kind": "x"}\n',
         "its first record is not a metadata header"),
        ('{"schema": 1, "type": "metadata", "process_id": "p"}\n',
         "its metadata header lacks the capture identity"),
        # a whitespace line is a record to the readers, and not JSON
        (' \t\n{"schema": 1, "type": "metadata", "run_id": "r", "process_id": "p"}\n',
         "its metadata header does not parse"),
    ],
)  # fmt: skip
def test_an_input_without_a_usable_header_is_skipped_beside_a_recorder(
    recorders, tmp_path, content, reason
):
    """Checked per file: one input whose first record is not a metadata
    header with the capture's identity is skipped with its reason; the valid
    recorder beside it is still summarized."""
    recorder = recorders()
    assert recorder.wait_ready()
    recorder.close()
    adapter_summary(recorder)
    bad = recorder.output_dir.parent / "bad" / "events.jsonl"
    bad.parent.mkdir()
    bad.write_text(content)
    summary = summarize([recorder.output_dir.parent])
    assert len(summary["sources"]) == 1
    (skipped,) = summary["skipped_inputs"]
    assert skipped["reason"] == reason


@pytest.mark.parametrize(
    "recorded, target, same_namespace, attributed",
    [
        ("::1", "[0:0:0:0:0:0:0:1]:9100", False, False),
        ("0:0:0:0:0:0:0:1", "[0:0:0:0:0:0:0:1]:9100", False, False),
        ("::ffff:127.0.0.1", "[::ffff:127.0.0.1]:9100", False, False),
        ("::1", "[0:0:0:0:0:0:0:1]:9100", True, True),
        ("127.0.0.1", "[::ffff:127.0.0.1]:9100", True, True),
        # a wildcard destination reaches loopback: a namespace is needed
        ("::", "[::]:9100", False, False),
        ("0.0.0.0", "[::ffff:0.0.0.0]:9100", False, False),
        ("::1", "[::]:9100", True, True),
        ("127.0.0.1", "0.0.0.0:9100", True, True),
    ],
)  # fmt: skip
def test_an_endpoint_is_one_address_however_it_is_spelled(
    recorders, tmp_path, recorded, target, same_namespace, attributed
):
    """Endpoints are compared as parsed addresses, and every loopback spelling
    needs the collector's own network namespace."""
    endpoint = {"host": recorded, "port": 9100, "listener": "owned"}
    readings = [reading("hp_tcp", v, number=i + 1, endpoint=target)
                for i, v in enumerate([0, 4096])]  # fmt: skip
    summary, entry = tent_evidence(
        recorders, tmp_path, readings, endpoint=endpoint,
        namespace=None if same_namespace else "net:[2]")  # fmt: skip
    (attribution,) = summary["transport_evidence"]
    assert (attribution["source"] == 0) is attributed
    assert entry["observed"] == (["tcp"] if attributed else None)


@pytest.mark.parametrize("effective, alert", [
    ({"value": "tcp,self", "origin": "environment"}, True),
    ({"unknown": "UCX is not loaded in this process"}, False),
])  # fmt: skip
def test_a_ucx_contradiction_needs_the_effective_ucx_tls(
    recorders, tmp_path, effective, alert
):
    """A lane outside the candidates contradicts UCX's effective UCX_TLS only
    when the worker recorded it; candidates from the environment alone (its
    configuration files not read) claim none."""
    entry = {**_UCX_ENTRY, "effective": effective}
    summary, resolved = ucx_evidence(recorders, tmp_path,
                                     [ucx_operation(ucx_range("rc_verbs"))],
                                     entry=entry)  # fmt: skip
    assert resolved["observed"] == ["rdma"]
    assert ("transport_outside_configuration" in kinds_of(summary)) is alert


# ------------------------------------------------- process-proven READ keys
_PRINTING = {"proto_info": "y", "log_file": "stderr"}
_COVERED = {"logs": ["decode.log"], "recorders_skipped": 0, "unparsed": 0,
            "unparsed_examples": [],
            "coverage": {"from_launch": True, "after_stop": True}}  # fmt: skip


def proven_range(*lanes, description="software emulation", complete=True,
                 start=0, end=None):  # fmt: skip
    return {**ucx_range(*lanes, start=start, end=end), "description": description,
            "lanes_complete": complete}  # fmt: skip


def ucx_entry(value="tcp,self", logging=_PRINTING):
    candidates = sorted({"tcp": "tcp", "rc": "rdma"}[t] for t in value.split(",")
                        if t in ("tcp", "rc"))  # fmt: skip
    return {"backend": "UCX", "candidates": candidates or None,
            "reason": "UCX selects at runtime",
            "source": {"name": "UCX_TLS", "value": value},
            "effective": {"value": value, "origin": "environment",
                          "print_bound": 126},
            "logging": dict(logging)}  # fmt: skip


def ucx_read_pair(recorders, tmp_path, ranges, *, consumer=None,
                  producer="tcp,self", produced=True, kv_role="kv_consumer",
                  change=None, extra=None, agent="agent-p",
                  producer_effective=None, lossy=False,
                  no_documents=False):  # fmt: skip
    """A UCX consumer (NIXL agent ``AGENT``) that handshook with producer
    engine ``engine-p`` rank 0 (agent ``agent-p``) and READ one block from it,
    the producer's recorder (its effective UCX_TLS ``producer``; left out when
    not ``produced``), and a covered ucx_protocols document whose consumer GET
    table holds ``ranges``, updated by ``change(document, consumer_meta)``;
    ``extra(document)`` gives more documents; a ``lossy`` consumer capture
    ends with a dropped record."""
    run_id = str(uuid4())
    outputs, metas = [], {}
    roles = [("consumer", kv_role)] + ([("producer", "kv_producer")] if produced
                                      else [])  # fmt: skip
    for name, role in roles:
        context = {"role": "worker", "kv_role": role, "connector": "nixl",
                   "engine_id": "engine-d" if name == "consumer" else "engine-p",
                   "backend": ["UCX"], "rank": 0, "tp_rank": 0, "dp_rank": 0,
                   "nixl_agent": AGENT if name == "consumer" else "agent-p",
                   "transport": [consumer or ucx_entry() if name == "consumer"
                                 else {**ucx_entry(producer), **(
                                     {"effective": producer_effective}
                                     if producer_effective else {})}]}  # fmt: skip
        recorder = recorders(run_id=run_id, context=context)
        assert recorder.wait_ready()
        if name == "consumer":
            recorder.record(*fields(EventKind.HANDSHAKE_BEGIN, peer="engine-p"))
            recorder.record(*fields(EventKind.HANDSHAKE_END, peer="engine-p",
                                    subject=0, handoff=agent))  # fmt: skip
            write_batch(recorder.record, 0x10, {"r-1": (4096, 1)}, peer="engine-p")
        recorder.close()
        adapter_summary(recorder)
        if lossy and name == "consumer":
            events = recorder.output_dir / "events.jsonl"
            rows = [json.loads(line) for line in events.read_text().splitlines()]
            for row in rows:
                if row.get("type") == "end":
                    row["stats"]["drop_full"] = 1
                    row["complete"] = False
            events.write_text("".join(json.dumps(row) + "\n" for row in rows))
        outputs.append(recorder.output_dir)
        metas[name] = json.loads((recorder.output_dir / "events.jsonl")
                                 .read_text().splitlines()[0])  # fmt: skip
    meta = metas["consumer"]
    written = {
        "schema": 1, "source": "UCX_PROTO_INFO", "run_id": run_id, **_COVERED,
        "endpoint_configurations": [{
            "host": "decode0", "pid": meta["pid"],
            "recorder": {"run_id": run_id, "process_id": meta["process_id"],
                         "role": "worker", "rank": 0, "engine_id": "engine-d"},
            "recorder_candidates": 1, "context": AGENT[:31], "ep_config": 1,
            "locality": "inter-node", "worker_collision_detected": True,
            "operations": [ucx_operation(*ranges)],
        }],
    }  # fmt: skip
    if change:
        change(written, meta)
    paths = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate([written, *(extra(written) if extra else [])]):
        path = tmp_path / f"ucx{index}.json"
        path.write_text(json.dumps(item))
        paths.append(str(path))
    summary = summarize(outputs, ucx_protocols=None if no_documents else paths)
    entry = summary["sources"][0]["transport"][0]
    return summary, entry, metas


def _read_keys(summary):
    return sorted(summary["aggregates"]["transfers"])


@pytest.mark.parametrize("agent", ["agent-p", b"agent-p"])  # NIXL hands bytes
def test_an_emulated_tcp_get_is_proven_by_the_tables_and_its_producer(
    recorders, tmp_path, agent
):
    """Software-emulated GETs on TCP, and the one producer read from allows
    only TCP between processes: the READ is keyed process-proven, the
    handshake keeps the declared key (its duration is not aggregated under the
    proven one), and the READ counts once."""
    summary, entry, metas = ucx_read_pair(recorders, tmp_path, [proven_range("tcp")],
                                          agent=agent)  # fmt: skip
    assert _read_keys(summary) == ["UCX/tcp (process-proven)"], entry.get(
        "read_proof_missing")
    proof = entry["read_proof"]
    assert proof["kind"] == "tcp" and proof["tables"] == 1
    assert proof["producers"] == [metas["producer"]["process_id"]]
    assert proof["basis"] == ["ucx_protocol_tables", "producers' effective UCX_TLS"]
    assert sorted(summary["aggregates"]["handshakes"]) == ["UCX/unknown"]
    (bucket,) = summary["aggregates"]["transfers"].values()
    assert bucket["count"] == len(summary["transfers"]) == 1
    (transfer,) = summary["transfers"]
    assert transfer["handshake_duration_ns"] is not None
    assert bucket["handshake_duration_ns"]["samples"] == 0


def test_an_emulated_get_is_not_proven_from_a_capture_with_loss(
    recorders, tmp_path
):
    """An emulated GET's proof checks every producer the worker read from;
    a capture that lost records could hide one, so it proves nothing."""
    summary, entry, _ = ucx_read_pair(recorders, tmp_path, [proven_range("tcp")],
                                      lossy=True)  # fmt: skip
    assert _read_keys(summary) == ["UCX/unknown"]
    assert "capture shows loss" in entry["read_proof_missing"]
    # a GET on the worker's own lane needs no producer: loss does not matter
    ranges = [proven_range("rc_mlx5", description="zero-copy")]
    summary, _, _ = ucx_read_pair(recorders, tmp_path / "rma", ranges,
                                  consumer=ucx_entry("rc,self"),
                                  lossy=True)  # fmt: skip
    assert _read_keys(summary) == ["UCX/rdma (process-proven)"]


def test_an_rma_read_is_proven_by_the_readers_own_lane(recorders, tmp_path):
    """A zero-copy or copy-out GET reads on the consumer's lane: its producer's
    configuration does not matter (here it allows every transport)."""
    ranges = [proven_range("rc_mlx5", description="copy-out", end=8176),
              proven_range("rc_mlx5", description="zero-copy", start=8177)]  # fmt: skip
    summary, entry, _ = ucx_read_pair(recorders, tmp_path, ranges,
                                      consumer=ucx_entry("rc,self"),
                                      producer="all")  # fmt: skip
    assert _read_keys(summary) == ["UCX/rdma (process-proven)"]
    assert entry["read_proof"]["basis"] == ["ucx_protocol_tables"]


@pytest.mark.parametrize("ranges, options, reason", [
    # a partly decoded lane list ("50% on tcp/data1 and 50% on opaque")
    ([proven_range("tcp", complete=False)], {}, "not fully decoded"),
    ([proven_range("tcp", "rc_mlx5")], {"consumer": ucx_entry("tcp,rc,self")},
     "not exactly one network lane kind"),
    ([proven_range("tcp", "sysv")], {}, "not exactly one network lane kind"),
    ([proven_range("tcp", description="rendezvous")], {}, "unclassified"),
    ([proven_range("tcp")], {"consumer": ucx_entry(logging={
        "proto_info": "used", "log_file": "stderr"})}, "UCX_PROTO_INFO=used"),
    ([proven_range("tcp")], {"consumer": ucx_entry(logging={
        "proto_info": "*get*", "log_file": "stderr"})}, "does not print every"),
    ([proven_range("tcp")], {"consumer": ucx_entry(logging={
        "proto_info": "y", "log_file": ""})}, "not stderr"),
    ([proven_range("tcp")], {"consumer": {**ucx_entry(), "logging": {
        "unknown": "UCX is not loaded in this process"}}}, "logging is unknown"),
    # the producer could answer on shared memory
    ([proven_range("tcp")], {"producer": "tcp,sm,self"}, "does not allow only"),
    ([proven_range("tcp")], {"producer": "all"}, "does not allow only"),
    ([proven_range("tcp")], {"produced": False}, "not one input worker"),
    # a known configuration that excludes what the tables show
    ([proven_range("tcp")], {"consumer": ucx_entry("rc,self")}, "contradicts"),
    # a lane accounts only for its range's sizes: a cut table, a gap, an overlap
    ([proven_range("tcp", end=31)], {}, "do not cover every GET size"),
    ([proven_range("tcp", end=31), proven_range("tcp", start=64)], {},
     "do not cover every GET size"),
    ([proven_range("tcp", end=64), proven_range("tcp", start=32)], {},
     "do not cover every GET size"),
    # the producer's UCX_TLS printed cut at UCX's print bound
    ([proven_range("tcp")], {"producer_effective": {"unknown": "UCX printed "
     "UCX_TLS cut at its print bound: the full value is not known"}},
     "not known to be complete"),
    # a producer recorded before the bound was checked: a 126-character prefix
    # of a list whose cut tail enabled sysv
    ([proven_range("tcp")], {"producer_effective": {
        "value": ",".join(["tcp"] * 32)[:126], "origin": "environment"}},
     "not known to be complete"),
    ([proven_range("tcp")], {"producer_effective": {
        "value": ",".join(["tcp"] * 32)[:126], "origin": "environment",
        "print_bound": 126}}, "not known to be complete"),
])  # fmt: skip
def test_inconclusive_ucx_evidence_keeps_the_read_key(
    recorders, tmp_path, ranges, options, reason
):
    summary, entry, _ = ucx_read_pair(recorders, tmp_path, ranges, **options)
    assert _read_keys(summary) == ["UCX/unknown"]
    assert "read_proof" not in entry and reason in entry["read_proof_missing"]


@pytest.mark.parametrize("change, reason", [
    ({"coverage": {"from_launch": True, "after_stop": False}}, "through the stop"),
    ({"coverage": {"from_launch": False, "after_stop": True}}, "through the stop"),
    ({"logs": ["a.log", "b.log"]}, "merges 2 logs"),
    ({"recorders_skipped": 1}, "skipped recorders"),
    # more unparsed tables than examples: one could be this worker's
    ({"unparsed": 33}, "unparsed tables"),
])  # fmt: skip
def test_a_document_that_may_miss_the_workers_tables_keeps_the_read_key(
    recorders, tmp_path, change, reason
):
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "a", [proven_range("tcp")])
    assert _read_keys(summary) == ["UCX/tcp (process-proven)"]
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "b", [proven_range("tcp")],
                                      change=lambda d, _: d.update(change))  # fmt: skip
    assert _read_keys(summary) == ["UCX/unknown"]
    assert reason in entry["read_proof_missing"]


def test_gaps_confined_to_other_workers_do_not_block_the_proof(recorders, tmp_path):
    """An unparsed table of another PID, and another node's partial document,
    cannot be this worker's: the proof holds. A document of no known node,
    unavailable, could be: the key stays."""
    def other_pid(document, meta):
        document.update(unparsed=1, unparsed_examples=[
            {"host": "decode0", "pid": meta["pid"] + 1, "reason": "x"}])  # fmt: skip

    def other_node(document):
        endpoint = {**document["endpoint_configurations"][0], "host": "prefill0",
                    "recorder": None, "recorder_candidates": 0, "pid": 1}  # fmt: skip
        return [{**document, "endpoint_configurations": [endpoint],
                 "recorders_skipped": 3, "unparsed_examples": [
                     {"host": "prefill0", "pid": 1, "reason": "x"}]}]  # fmt: skip

    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "b", [proven_range("tcp")],
                                      change=other_pid, extra=other_node)  # fmt: skip
    assert _read_keys(summary) == ["UCX/tcp (process-proven)"], entry.get(
        "read_proof_missing")
    def same_host_gap(document):
        # a supplemental document of the worker's node and PID, contributing no
        # attributed table, with one GET table left unparsed
        pid = document["endpoint_configurations"][0]["pid"]
        return [{**document, "endpoint_configurations": [{
            **document["endpoint_configurations"][0], "pid": pid + 1,
            "recorder": None, "recorder_candidates": 0}], "unparsed": 1,
            "unparsed_examples": [{"pid": pid, "reason": "not closed"}]}]  # fmt: skip

    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "d", [proven_range("tcp")],
                                      extra=same_host_gap)  # fmt: skip
    assert "unparsed tables" in entry["read_proof_missing"]

    def combined(host):
        # one document of two logs: another node's parsed table, and this
        # worker's PID's GET left unparsed on ``host`` (None: not printed)
        def extra(document):
            pid = document["endpoint_configurations"][0]["pid"]
            endpoint = {**document["endpoint_configurations"][0],
                        "host": "prefill0", "pid": pid + 7, "recorder": None,
                        "recorder_candidates": 0}  # fmt: skip
            return [{**document, "endpoint_configurations": [endpoint],
                     "logs": ["prefill.log", "decode.log"], "unparsed": 1,
                     "unparsed_examples": [{"host": host, "pid": pid,
                                            "reason": "not closed"}]}]  # fmt: skip
        return extra

    for host in ("decode0", None):
        summary, entry, _ = ucx_read_pair(recorders, tmp_path / f"g{host}",
                                          [proven_range("tcp")],
                                          extra=combined(host))  # fmt: skip
        assert "unparsed tables" in entry["read_proof_missing"], host
    # the same PID's error on another node leaves the proof
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "h", [proven_range("tcp")],
                                      extra=combined("prefill0"))  # fmt: skip
    assert _read_keys(summary) == ["UCX/tcp (process-proven)"], entry.get(
        "read_proof_missing")

    def unjoined(host):
        def extra(document):
            endpoint = {**document["endpoint_configurations"][0], "host": host,
                        "recorder": None, "recorder_candidates": 0}  # fmt: skip
            return [{**document, "endpoint_configurations": [endpoint]}]
        return extra

    # an unjoined table of the same numeric PID on another node is not this
    # worker's; on its own node it could be
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "e", [proven_range("tcp")],
                                      extra=unjoined("prefill0"))  # fmt: skip
    assert _read_keys(summary) == ["UCX/tcp (process-proven)"], entry.get(
        "read_proof_missing")
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "f", [proven_range("tcp")],
                                      extra=unjoined("decode0"))  # fmt: skip
    assert "joined to no single recorder" in entry["read_proof_missing"]

    def unnamed(recorder):
        # a table of its host and PID whose join names no recorder process
        def extra(document):
            endpoint = {**document["endpoint_configurations"][0],
                        "recorder": recorder}  # fmt: skip
            return [{**document, "endpoint_configurations": [endpoint]}]
        return extra

    for index, recorder in enumerate(({}, {"process_id": None, "run_id": None})):
        summary, entry, _ = ucx_read_pair(recorders, tmp_path / f"n{index}",
                                          [proven_range("tcp")],
                                          extra=unnamed(recorder))  # fmt: skip
        assert _read_keys(summary) == ["UCX/unknown"], recorder
        assert "joined to no single recorder" in entry["read_proof_missing"]
        assert any(a.get("reason") == "its recorder names no process"
                   for a in summary["transport_evidence"])  # fmt: skip

    def named_without_run(drop):
        # a supplemental table that names this very worker: proven only when
        # its run is verified (an identical copy is harmless)
        def extra(document):
            endpoint = document["endpoint_configurations"][0]
            recorder = {k: v for k, v in endpoint["recorder"].items() if k != drop}
            return [{**document,
                     "endpoint_configurations": [{**endpoint, "recorder": recorder}]}]
        return extra

    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "r0", [proven_range("tcp")],
                                      extra=named_without_run(None))  # fmt: skip
    assert _read_keys(summary) == ["UCX/tcp (process-proven)"], entry.get(
        "read_proof_missing")
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "r1", [proven_range("tcp")],
                                      extra=named_without_run("run_id"))  # fmt: skip
    assert _read_keys(summary) == ["UCX/unknown"]
    assert "run cannot be verified" in entry["read_proof_missing"]
    unavailable = {"schema": 1, "source": "UCX_PROTO_INFO", "unavailable": "x"}
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "c", [proven_range("tcp")],
                                      extra=lambda d: [unavailable])  # fmt: skip
    assert "unavailable" in entry["read_proof_missing"]


def test_a_producer_only_worker_and_absent_evidence_are_left_as_declared(
    recorders, tmp_path
):
    """A producer-only worker posts no READ, and a consumer given no evidence
    of its backend has nothing to prove from: both keep their declared key,
    with no proof and no reason one is missing."""
    summary, entry, _ = ucx_read_pair(recorders, tmp_path, [proven_range("tcp")],
                                      kv_role="kv_producer")  # fmt: skip
    assert "read_proof" not in entry and "read_proof_missing" not in entry
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "absent",
                                      [proven_range("tcp")],
                                      no_documents=True)  # fmt: skip
    assert _read_keys(summary) == ["UCX/unknown"]
    assert "read_proof" not in entry and "read_proof_missing" not in entry


def test_libfabric_rails_opened_by_one_provider_prove_the_read_key(
    recorders, tmp_path
):
    """Every declared rail opened once on its fabric by the manager's core
    provider: the consumer's READs are process-proven; the producer, which
    posts none, keeps its key."""
    summary, entries = fi_evidence(
        recorders, tmp_path, [fi_record("agent-0", opened=("tcp", "tcp")),
                              fi_record("agent-1")],
        kv_roles=("kv_consumer", "kv_producer"), transfer=True)  # fmt: skip
    assert entries[0]["read_proof"] == {
        "kind": "tcp", "basis": ["libfabric_open_log"],
        "documents": [entries[0]["read_proof"]["documents"][0]], "rails": 2,
        "provider": "tcp"}  # fmt: skip
    assert "read_proof" not in entries[1]
    assert sorted(summary["aggregates"]["transfers"]) == [
        "LIBFABRIC/tcp (process-proven)", "LIBFABRIC/unknown"]  # fmt: skip
    assert sorted(summary["aggregates"]["handshakes"]) in ([], ["LIBFABRIC/unknown"])


@pytest.mark.parametrize("record, document, reason", [
    # two declared rails, one opening logged
    (dict(opened=("tcp",), rails=2), {}, "opening(s) for 2 declared rail(s)"),
    # libfabric opened tcp against an exclusion-only filter
    (dict(effective="^tcp"), {}, "contradicts it: provider_outside_filter"),
    (dict(manager="verbs"), {}, "contradicts it: libfabric_provider_disagreement"),
    (dict(), {"unparsed": 1}, "not paired or failed"),
])  # fmt: skip
def test_inconclusive_libfabric_evidence_keeps_the_read_key(
    recorders, tmp_path, record, document, reason
):
    written = {**fi_document([fi_record("agent-0", **record)]), **document}
    summary, (entry,) = fi_evidence(recorders, tmp_path, [], documents=[written],
                                    transfer=True)  # fmt: skip
    assert sorted(summary["aggregates"]["transfers"]) == ["LIBFABRIC/unknown"]
    assert reason in entry["read_proof_missing"]


@pytest.mark.parametrize("partial_first", [False, True])
def test_libfabric_evidence_is_combined_whatever_the_input_order(
    recorders, tmp_path, partial_first
):
    """A clean document and a copy of its records with two unpaired sequences
    of the same threads: in either order, the gaps could be the worker's."""
    clean = fi_document([fi_record("agent-0", tid=os.getpid())])
    cut = "the log ends before the agent's self-connection"
    partial = {**fi_document([fi_record("agent-0", tid=os.getpid())]),
               "unparsed": 2, "unparsed_examples": [
                   {"log": "x.log", "tid": os.getpid(), "line": None, "reason": cut},
                   {"log": "x.log", "tid": os.getpid() + 1, "line": None,
                    "reason": cut}]}  # fmt: skip
    documents = [partial, clean] if partial_first else [clean, partial]
    summary, (entry,) = fi_evidence(recorders, tmp_path, [], documents=documents,
                                    transfer=True)  # fmt: skip
    assert sorted(summary["aggregates"]["transfers"]) == ["LIBFABRIC/unknown"]
    assert "could be this worker's" in entry["read_proof_missing"]


def test_the_table_sizes_its_columns_to_their_widest_value():
    """Wide latencies never run into the next column: every cell keeps two
    spaces from its neighbours, whatever its width."""
    from vllm.kv_profiling.summary import _columns

    lines = _columns(["key", "p50 ns", "p95 ns", "note"],
                     [["a", "1,234,567,890,123", "9", "x"],
                      ["much-longer-key", "1", "98,765,432,109,876", "y"]])  # fmt: skip
    cells = [[c for c in line.split("  ") if c] for line in lines]
    assert all(len(row) == 4 for row in cells), lines
    assert len({len(line.rstrip().rsplit("  ", 1)[0]) for line in lines}) == 1


def test_the_table_lists_each_workers_transport_and_read_key(recorders, tmp_path):
    from vllm.kv_profiling.summary import _table

    summary, _, _ = ucx_read_pair(recorders, tmp_path, [proven_range("tcp")])
    text = _table(summary)
    (consumer,) = [line for line in text.splitlines() if "kv_consumer" in line]
    assert "UCX/tcp (process-proven)" in consumer
    assert "proven: ucx_protocol_tables" in consumer
    (producer,) = [line for line in text.splitlines() if "kv_producer" in line]
    assert producer.split()[4:7] == ["tcp", "tcp,self", "-"]
    summary, _, _ = ucx_read_pair(recorders, tmp_path / "b", [proven_range("tcp")],
                                  producer="tcp,sm,self")  # fmt: skip
    (consumer,) = [line for line in _table(summary).splitlines()
                   if "kv_consumer" in line]  # fmt: skip
    assert "UCX/unknown" in consumer and "does not allow only tcp" in consumer


def _exported(directory):
    loaded = [json.loads(path.read_text())
              for path in sorted(Path(directory).glob("*.perfetto.json"))]  # fmt: skip
    statuses = [document["metadata"]["transport_evidence"] for document in loaded]
    assert all(status == statuses[0] for status in statuses)
    return statuses[0], [e for document in loaded for e in document["traceEvents"]]


def test_the_trace_export_keeps_worker_evidence_with_the_process(
    recorders, tmp_path, monkeypatch
):
    """With the summary's resolution, a worker's process-scope evidence is on
    one process-scoped instant, never on a metadata event; only its transfer
    events, and the transfer
    spans they close, carry the key and operation its transfers are
    aggregated under; a handshake keeps its recorded transport. Without it,
    neither appears."""
    from vllm.kv_profiling import perfetto

    summary, _, metas = ucx_read_pair(recorders, tmp_path / "run",
                                      [proven_range("tcp")])  # fmt: skip
    traces = sorted(str(p) for p in tmp_path.rglob("events.jsonl"))
    perfetto.export_traces(traces, str(tmp_path / "with"),
                           evidence=perfetto.process_evidence(summary))  # fmt: skip
    status, events = _exported(tmp_path / "with")
    assert status == {"requested": True, "applied": "yes"}
    proven = {"operation": "READ", "key": "UCX/tcp (process-proven)"}
    keyed = {e["name"] for e in events
             if (e.get("args") or {}).get("transport", {}).get("transfer")}  # fmt: skip
    assert keyed and keyed <= {"transfer_bind", "prepared", "post_begin",
                               "post_return", "complete_observed",
                               "transfer_retire", "prepared to posted",
                               "post call", "READ until observed DONE"}  # fmt: skip
    (bind,) = [e["args"]["transport"] for e in events if e["name"] == "transfer_bind"]
    assert bind["transfer"] == proven and bind["provenance"] == "derived"
    (handshake,) = [e["args"]["transport"] for e in events
                    if e["name"] == "handshake_begin"]  # fmt: skip
    assert "transfer" not in handshake
    consumer = metas["consumer"]["process_id"]
    # once per process, as a process-scoped instant Perfetto keeps (a
    # process_name event's arguments are dropped on import)
    instants = [e for e in events if e.get("name") == "worker transport evidence"]
    assert all(e["ph"] == "i" and e["s"] == "p" and e["ts"] >= 0 for e in instants)
    assert not [e for e in events if e.get("ph") == "M"
                and "transport_evidence" in e["args"]]  # fmt: skip
    (named,) = [e["args"]["transport_evidence"] for e in instants
                if e["args"]["transport_evidence"]["transfer_key"]]  # fmt: skip
    assert named["scope"].startswith("worker process")
    assert named["transfer_key"] == proven["key"]
    (backend,) = named["backends"]
    assert backend["read_proof"]["kind"] == "tcp"
    assert named["observations"][0]["basis"] == "ucx_protocol_tables"
    assert consumer in perfetto.process_evidence(summary)
    # a byte-identical copy of a capture among the inputs: still one instant
    # per process, so summing what Perfetto imports counts once
    copy = tmp_path / "copy" / "events.jsonl"
    copy.parent.mkdir()
    consumer_trace = next(t for t in traces
                          if json.loads(Path(t).read_text().splitlines()[0])
                          ["process_id"] == consumer)  # fmt: skip
    copy.write_text(Path(consumer_trace).read_text())
    perfetto.export_traces([*traces, str(copy)], str(tmp_path / "copied"),
                           evidence=perfetto.process_evidence(summary))  # fmt: skip
    _, copied = _exported(tmp_path / "copied")
    per_process = [e["pid"] for e in copied
                   if e.get("name") == "worker transport evidence"]  # fmt: skip
    assert len(per_process) == len(set(per_process)) == len(instants)
    perfetto.export_traces(traces, str(tmp_path / "bare"))
    status, events = _exported(tmp_path / "bare")
    assert status == {"requested": False}
    assert not [e for e in events if "transfer" in (e.get("args") or {}).get(
        "transport", {}) or "transport_evidence" in (e.get("args") or {})]


def test_only_events_of_a_transfer_carry_its_transfer_key():
    """A completion or failure carries the process's transfer key only when it
    names a transfer: a Mooncake worker that also receives records receive
    completions without one, and they are not its WRITEs."""
    from vllm.kv_profiling.perfetto import _transfer_tag

    evidence = {"operation": "WRITE", "transfer_key": "MOONCAKE/tcp"}
    tag = {"operation": "WRITE", "key": "MOONCAKE/tcp"}
    for kind in ("transfer_bind", "post_return", "transfer_retire"):
        assert _transfer_tag(evidence, {"kind": kind, "transfer": 3}) == tag
    for kind in ("complete_observed", "failed"):
        assert _transfer_tag(evidence, {"kind": kind, "transfer": 3}) == tag
        assert _transfer_tag(evidence, {"kind": kind, "transfer": 0}) is None
    assert _transfer_tag(evidence, {"kind": "handshake_begin"}) is None
    assert _transfer_tag({"transfer_key": None}, {"kind": "transfer_bind"}) is None


def test_the_export_cli_says_what_evidence_was_requested_and_applied(
    recorders, tmp_path, monkeypatch
):
    """The documents supplied resolve the key; the flag with no evidence input
    is requested but not applied; collector captures with no recorder export
    as before, reported as evidence the summary could not use."""
    from vllm.kv_profiling import perfetto

    ucx_read_pair(recorders, tmp_path / "run", [proven_range("tcp")])
    traces = sorted(str(p) for p in tmp_path.rglob("events.jsonl"))

    def cli(name, *argv):
        monkeypatch.setattr("sys.argv", ["perfetto", *argv, "--output-dir",
                                         str(tmp_path / name)])  # fmt: skip
        perfetto.main()
        return _exported(tmp_path / name)

    status, events = cli("docs", *traces, "--ucx-protocols",
                         str(tmp_path / "run" / "ucx0.json"))  # fmt: skip
    assert status == {"requested": True, "applied": "yes", "supplied": {
        "collectors": 0, "ucx_protocols": 1, "libfabric_providers": 0}}  # fmt: skip
    assert any(e["args"]["transport"].get("transfer") for e in events
               if e["name"] == "transfer_bind")  # fmt: skip
    status, events = cli("flag", *traces, "--transport-evidence")
    assert status["applied"] == "no: no evidence input was supplied"
    assert not [e for e in events if "transfer" in (e.get("args") or {}).get(
        "transport", {})]
    collector = tmp_path / "collector" / "events.jsonl"
    collector.parent.mkdir()
    collector.write_text("\n".join(json.dumps(row) for row in [
        {"type": "metadata", "schema": 1, "run_id": str(uuid4()),
         "process_id": str(uuid4()), "clock_id": str(uuid4()),
         "boot_id": "boot-1", "net_namespace": "net:[1]",
         "context": {"role": "collector", "connector": "nixl"}},
        {"schema": 1, "type": "end", "complete": True, "samples": 0},
    ]) + "\n")  # fmt: skip
    status, events = cli("collector", str(collector), "--transport-evidence")
    assert status["supplied"]["collectors"] == 1
    assert status["applied"].startswith("no: the summary could not use it")
    assert events


def test_the_exported_process_evidence_keeps_tents_target_and_bytes(
    recorders, tmp_path
):
    from vllm.kv_profiling.perfetto import process_evidence

    summary, _ = tent_evidence(recorders, tmp_path,
                               series("hp_tcp", [0, 4096, 8192]))  # fmt: skip
    worker = summary["sources"][0]["process_id"]
    (observation,) = process_evidence(summary)[worker]["observations"]
    assert observation["transport"] == "hp_tcp" and observation["target"]
    assert observation["write_bytes"] == 8192
    assert "hp_tcp on target" in observation["text"]
    assert "intervals" not in observation


def test_an_unreadable_evidence_document_withholds_the_proofs_it_could_cover(
    recorders, tmp_path
):
    """Its content unknown, a stand-in could be any node's document: no UCX or
    LIBFABRIC READ is proven beside it."""
    from vllm.kv_profiling.summary import unreadable_document

    standin = unreadable_document("UCX_PROTO_INFO", "x.json", ValueError("cut"))
    summary, entry, _ = ucx_read_pair(recorders, tmp_path / "u",
                                      [proven_range("tcp")],
                                      extra=lambda _: [standin["document"]])
    assert _read_keys(summary) == ["UCX/unknown"]
    assert "unavailable" in entry["read_proof_missing"]
    standin = unreadable_document("NIXL_LIBFABRIC_LOG", "y.json", ValueError("cut"))
    summary, (entry,) = fi_evidence(
        recorders, tmp_path / "f", [],
        documents=[fi_document([fi_record("agent-0")]), standin["document"]],
        transfer=True)  # fmt: skip
    assert sorted(summary["aggregates"]["transfers"]) == ["LIBFABRIC/unknown"]
    assert "could not be read" in entry["read_proof_missing"]


@pytest.mark.parametrize("loader, document, field", [
    ("load_ucx_protocols", {"source": "UCX_PROTO_INFO",
                            "endpoint_configurations": [None]},
     "document.endpoint_configurations[0] is not an object"),
    # a field the proofs read, deep in the document
    ("load_ucx_protocols", {"source": "UCX_PROTO_INFO",
                            "endpoint_configurations": [{"operations": [
                                {"ranges": [{"start": 0, "lanes": [None]}]}]}]},
     "operations[0].ranges[0].lanes[0] is not an object"),
    ("load_ucx_protocols", {"source": "UCX_PROTO_INFO",
                            "unparsed_examples": [{"pid": "82"}]},
     "unparsed_examples[0].pid is str, not int or NoneType"),
    ("load_ucx_protocols", {"source": "UCX_PROTO_INFO", "endpoint_configurations": [
        {"recorder": {"process_id": ["p"]}}]},
     "endpoint_configurations[0].recorder.process_id is list"),
    ("load_libfabric_providers", {"source": "NIXL_LIBFABRIC_LOG",
                                  "records": [{"opened": "tcp"}]},
     "records[0].opened is not a list"),
    ("load_libfabric_providers", {"source": "NIXL_LIBFABRIC_LOG", "records": [
        {"opened": [{"provider": ["tcp"]}]}]},
     "records[0].opened[0].provider is list, not str or NoneType"),
    ("load_libfabric_providers", {"source": "NIXL_LIBFABRIC_LOG",
                                  "records": [{"rails": True}]},
     "records[0].rails is bool"),
])  # fmt: skip
def test_an_evidence_document_of_the_wrong_shape_is_refused_by_field(
    tmp_path, loader, document, field
):
    """Every field the summary reads is checked, however deep: a malformed one
    is refused by its path, never half-read."""
    from vllm.kv_profiling import summary as module

    path = tmp_path / "doc.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=re.escape(field)):
        getattr(module, loader)(path)


def test_each_observation_names_what_was_measured_and_where():
    from vllm.kv_profiling.summary import observation_text

    assert observation_text({
        "basis": "tent_byte_deltas", "transport": "hp_tcp",
        "target": "prefill-dp0-tp0", "read_bytes": None,
        "write_bytes": 330301440.0, "collector": "0123456789"}) == (
        "hp_tcp on target prefill-dp0-tp0: read - B, written 330,301,440 B "
        "(collector 01234567)")  # fmt: skip
    assert "(d.json)" in observation_text({
        "basis": "ucx_protocol_tables", "locality": "inter-node", "ep_config": 1,
        "operation": "remote memory read", "kinds": ["tcp"], "document": "d.json"})
    assert "opened tcp,tcp" in observation_text({
        "basis": "libfabric_open_log", "manager_provider": "tcp", "rails": 2,
        "opened": [{"provider": "tcp"}, {"provider": "tcp"}], "document": "f.json"})


def test_the_export_moves_its_origin_so_no_event_starts_before_it():
    """A span read before the document's first record would get a negative
    timestamp, which Perfetto drops: the origin moves back by the least whole
    number of ns, every event with it."""
    from vllm.kv_profiling.perfetto import _shift_to_non_negative

    events = [{"ph": "X", "ts": -1.2345, "dur": 3.0}, {"ph": "i", "ts": 0.0},
              {"ph": "M", "name": "process_name"}]  # fmt: skip
    origin, shift = _shift_to_non_negative(events, 10_000)
    assert (origin, shift) == (10_000 - 1235, 1235)
    assert min(e["ts"] for e in events if "ts" in e) >= 0
    assert events[1]["ts"] == pytest.approx(1.235)
    assert _shift_to_non_negative([{"ph": "i", "ts": 5.0}], 7) == (7, 0)


def test_partly_overlapping_spans_move_to_an_overlap_lane_of_their_track():
    """Spans that nest stay on their track; one that partly overlaps an open
    span moves to the first lane of that track where it nests, a named
    track of its own; nothing is dropped."""
    from vllm.kv_profiling.perfetto import _overlap_lanes

    def span(ts, dur, name):
        return {"ph": "X", "pid": 1, "tid": 3, "ts": ts, "dur": dur, "name": name}

    events = [span(0, 10, "outer"), span(0, 4, "same start"), span(1, 2, "nested"),
              span(8, 6, "partial"), span(9, 1, "inside outer"),
              span(9.5, 6, "third"), span(12, 5, "after outer")]  # fmt: skip
    assert _overlap_lanes(events) == 2
    lane = {e["name"]: e["tid"] for e in events if e["ph"] == "X"}
    assert {lane[n] for n in ("outer", "same start", "nested", "inside outer",
                              "after outer")} == {3}  # fmt: skip
    assert len({3, lane["partial"], lane["third"]}) == 3
    names = [e["args"]["name"] for e in events if e["ph"] == "M"]
    assert names == ["track 3, overlap lane 1", "track 3, overlap lane 2"]
    for tid in set(lane.values()):  # every track nests now
        stack = []
        for e in sorted((e for e in events if e["ph"] == "X" and e["tid"] == tid),
                        key=lambda e: (e["ts"], -e["dur"])):  # fmt: skip
            while stack and stack[-1] <= e["ts"]:
                stack.pop()
            assert not stack or e["ts"] + e["dur"] <= stack[-1], e["name"]
            stack.append(e["ts"] + e["dur"])


def _edge_capture(recorders, tmp_path):
    """One recorded worker capture with the import edge cases: two READs of one
    request genuinely in flight together, a step whose host span starts before
    the capture's first record, and two steps sharing an exact boundary. Also
    a calibration with a small clock drift, which maps those whole-ns
    boundaries to fractional ns."""
    from vllm.kv_profiling.clock import ClockGroup, ClockMapping, ClockSample

    context = {"role": "worker", "kv_role": "kv_consumer", "connector": "nixl",
               "engine_id": "engine-d", "backend": ["UCX"], "rank": 0}  # fmt: skip
    recorder = recorders(context=context)
    assert recorder.wait_ready()
    # a handshake, its times set below (ending where a step begins)
    recorder.record(*fields(EventKind.HANDSHAKE_BEGIN, peer="engine-p"))
    recorder.record(*fields(EventKind.HANDSHAKE_END, peer="engine-p", subject=0,
                            handoff="agent-p"))  # fmt: skip
    for handle in (0x21, 0x22):  # two READs of "r-1", both posted before either ends
        recorder.record(*fields(EventKind.TRANSFER_BIND, "r-1", handle=handle,
                                peer="engine-p", aux0=1))  # fmt: skip
        recorder.record(*fields(EventKind.PREPARED, "r-1", handle=handle))
        recorder.record(*fields(EventKind.POST_BEGIN, "r-1", handle=handle,
                                size=4096, selected=1))  # fmt: skip
        recorder.record(*fields(EventKind.POST_RETURN, "r-1", handle=handle))
    for handle in (0x21, 0x22):  # the first completes while the second flies
        recorder.record(*fields(EventKind.COMPLETE_OBSERVED, "r-1", handle=handle,
                                size=4096, selected=1, merged=1))  # fmt: skip
    recorder.close()
    path = recorder.output_dir / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    meta, events, end = rows[0], rows[1:-1], rows[-1]
    ends = ("handshake_begin", "handshake_end")
    handshake = [row for row in events if row.get("kind") in ends]
    # the export's origin is its earliest event: anchor everything there
    timed = [row for row in events if row.get("type") == "event"]
    first = min(row["time_ns"] for row in timed if row not in handshake)
    last = max(row["time_ns"] for row in timed)
    # the handshake ends exactly where step 6 begins, a time that projects
    # to half a ns
    handshake[0]["time_ns"] = first + 200_000
    handshake[1]["time_ns"] = first + 1_035_000
    sequence = max(row.get("sequence", 0) for row in events)

    def step(index, begin, end_ns):
        return {"schema": 1, "sequence": sequence + index, "time_ns": end_ns,
                "type": "event", "kind": "step_span", "context": 0,
                "request_ref": 0, "handoff_ref": 0, "transfer": 0,
                "peer_ref": 0, "subject": 1, "tid": meta["pid"],
                "transport": {"kind": "unknown", "backend": None,
                              "provenance": "caller_reported"},
                "status": 0, "unbound_handle": False, "step": index,
                "scope": 1, "begin_ns": begin, "end_ns": end_ns}  # fmt: skip

    steps = [step(1, first - 500_000, first + 100_000),  # starts before the first
             step(2, last + 10_000_000, last + 11_002_100),
             step(3, last + 11_002_100, last + 12_004_200),  # adjacent to step 2
             # adjacent, their boundary projecting to exactly half a ns, where
             # a float start plus duration would round it the other way
             step(4, first + 1_111_877, first + 2_035_000),
             step(5, first + 2_035_000, first + 2_958_123),
             step(6, first + 1_035_000, first + 1_100_000)]  # handshake's end
    path.write_text("".join(json.dumps(row) + "\n"
                            for row in [meta, *events, *steps, end]))  # fmt: skip
    local = str(uuid4())

    def sample(at, offset):
        return ClockSample(meta["run_id"], local, meta["clock_id"],
                           at - offset - 10, at, at, at - offset + 10)  # fmt: skip

    # a rate of exactly 0.9999: first + 2,035,000 ns maps 2,034,796.5 ns on
    group = ClockGroup(local, {meta["clock_id"]: ClockMapping(
        sample(first, 0), sample(first + 100_000_000, 10_000))})
    return path, group


def test_an_export_imports_into_perfetto_without_dropped_or_spilled_events(
    recorders, tmp_path
):
    """With Perfetto's trace processor available (PERFETTO_TRACE_PROCESSOR, or
    trace_processor_shell on the PATH): a capture with an early-starting step,
    two READs in flight together, and adjacent spans (steps, and a handshake
    then a step) under a drifting calibration imports with no dropped or
    spilled event and every span and instant as a slice; adjacent spans keep
    their track and meet exactly, the overlapping READ moves to a lane."""
    processor = os.environ.get("PERFETTO_TRACE_PROCESSOR") or shutil.which(
        "trace_processor_shell")
    if not processor:
        pytest.skip("Perfetto's trace processor is not available")
    import subprocess

    from vllm.kv_profiling import perfetto

    path, group = _edge_capture(recorders, tmp_path)
    (document,) = perfetto.export_traces([str(path)], str(tmp_path / "out"),
                                         group).values()  # fmt: skip
    exported = json.loads(Path(document).read_text())
    query = tmp_path / "check.sql"
    query.write_text(
        "SELECT (SELECT COALESCE(SUM(value), 0) FROM stats WHERE name = "
        "'trace_sorter_negative_timestamp_dropped'), (SELECT COALESCE(SUM(value), "
        "0) FROM stats WHERE name = 'slice_spill_overlapping_complete_event'), "
        "(SELECT count(*) FROM stats WHERE value > 0 AND severity IN ('error', "
        "'data_loss')), (SELECT count(*) FROM slice);")  # fmt: skip
    out = subprocess.run([processor, "-q", str(query), str(document)],
                         capture_output=True, text=True, timeout=120)  # fmt: skip
    assert out.returncode == 0, out.stderr[-1000:]
    dropped, spilled, errors, slices = map(
        int, out.stdout.strip().splitlines()[-1].split(","))
    spans = [e for e in exported["traceEvents"] if e.get("ph") == "X"]
    instants = [e for e in exported["traceEvents"] if e.get("ph") in ("i", "I")]
    assert (dropped, spilled, errors) == (0, 0, 0)
    assert slices == len(spans) + len(instants)
    assert exported["metadata"]["origin_shift_ns"] > 0
    steps = {e["args"]["step"]: e for e in spans
             if e["name"] == "step host span (shared batch)"}  # fmt: skip
    assert sorted(steps) == [1, 2, 3, 4, 5, 6]
    (handshake,) = [e for e in spans if e["name"] == "handshake"]
    # adjacent spans meet exactly, on one track: two step pairs, and a
    # handshake ending where a step begins
    for one, two in ((steps[2], steps[3]), (steps[4], steps[5]),
                     (handshake, steps[6])):  # fmt: skip
        assert round((one["ts"] + one["dur"]) * 1000) == round(two["ts"] * 1000)
        assert one["tid"] == two["tid"], (one["name"], two["name"])
    reads = [e for e in spans if e["name"] == "READ until observed DONE"]
    assert len(reads) == 2 and reads[0]["tid"] != reads[1]["tid"]
    assert exported["metadata"]["spans_on_overlap_lanes"] >= 1


def test_handoff_flows_pair_by_rank_and_run_forward_in_time(recorders, tmp_path):
    """NIXL with two ranks: each consumer READ names its remote rank, so it
    pairs with that producer rank's notification, never an ambiguous fan-in.
    Mooncake: the consumer's record of a handoff came first, so the arrow
    runs from it (Perfetto drops a flow ending before it starts). With
    Perfetto's trace processor available, every drawn flow imports."""
    from vllm.kv_profiling import perfetto

    run_id = str(uuid4())

    def worker(role, engine, rank, connector="nixl", kind="worker"):
        recorder = recorders(run_id=run_id, context={
            "role": kind, "kv_role": role, "engine_id": engine, "rank": rank,
            "connector": connector, "backend": ["UCX"]})  # fmt: skip
        assert recorder.wait_ready()
        return recorder

    consumers = [worker("kv_consumer", "engine-d", rank) for rank in (0, 1)]
    producers = [worker("kv_producer", "engine-p", rank) for rank in (0, 1)]
    for rank, consumer in enumerate(consumers):  # READs of "p-req", rank r from r
        consumer.record(*fields(EventKind.TRANSFER_BIND, "d-req", handoff="p-req",
                                peer="engine-p", handle=0x30 + rank, aux0=1,
                                subject=rank))  # fmt: skip
    mooncake_consumer = worker("kv_consumer", "engine-d2", 0, "mooncake", "scheduler")
    mooncake_producer = worker("kv_producer", "engine-p2", 0, "mooncake", "scheduler")
    mooncake_consumer.record(*fields(EventKind.HANDOFF, "d-req2", handoff="t-1",
                                     peer="engine-p2", subject=0))  # fmt: skip
    for rank, producer in enumerate(producers):  # later: each rank's notification
        producer.record(*fields(EventKind.NOTIFY_OBSERVED, "p-req", context=rank,
                                aux0=1, aux1=1))  # fmt: skip
    mooncake_producer.record(*fields(EventKind.HANDOFF, "p-req2", handoff="t-1",
                                     peer="engine-p2", subject=1))  # fmt: skip
    traces = []
    for recorder in [*consumers, *producers, mooncake_consumer, mooncake_producer]:
        recorder.close()
        traces.append(str(recorder.output_dir / "events.jsonl"))
    # one clock domain: every recorder's clock mapped onto the first's, offset 0
    from vllm.kv_profiling.clock import ClockGroup, ClockMapping, ClockSample

    clocks = [json.loads(Path(t).read_text().splitlines()[0])["clock_id"]
              for t in traces]  # fmt: skip
    reference = str(uuid4())

    def sample(clock, at):
        return ClockSample(run_id, reference, clock, at - 10, at, at, at + 10)

    group = ClockGroup(reference, {
        clock: ClockMapping(sample(clock, 10**9), sample(clock, 10**9 + 10**8))
        for clock in set(clocks)})  # fmt: skip
    documents = perfetto.export_traces(traces, str(tmp_path / "out"), group)
    loaded = [json.loads(Path(path).read_text()) for path in documents.values()]
    events = [e for document in loaded for e in document["traceEvents"]]
    starts = {e["id"]: e for e in events if e.get("ph") == "s"}
    ends = {e["id"]: e for e in events if e.get("ph") == "f"}
    assert len(starts) == len(ends) == 3
    assert all(starts[i]["ts"] <= ends[i]["ts"] for i in starts)
    assert sum(d["metadata"]["flows_time_ordered_reversed"] for d in loaded) == 1
    assert sum(d["metadata"]["flows_omitted_ambiguous"] for d in loaded) == 0
    pids = {e["pid"]: e["args"]["name"] for e in events
            if e.get("ph") == "M" and e.get("name") == "process_name"}  # fmt: skip
    for flow in starts:  # each NIXL arrow joins a consumer rank to its producer rank
        start, end = pids[starts[flow]["pid"]], pids[ends[flow]["pid"]]
        if "'nixl'" in start:
            assert "'kv_consumer'" in start and "'kv_producer'" in end
            assert start.split("'rank': ")[1][0] == end.split("'rank': ")[1][0]
    processor = os.environ.get("PERFETTO_TRACE_PROCESSOR") or shutil.which(
        "trace_processor_shell")
    if not processor:
        return
    import subprocess

    query = tmp_path / "flows.sql"
    query.write_text("SELECT (SELECT count(*) FROM flow), (SELECT count(*) FROM "
                     "stats WHERE name GLOB 'flow*' AND value > 0);")  # fmt: skip
    imported = 0
    for path in documents.values():
        out = subprocess.run([processor, "-q", str(query), str(path)],
                             capture_output=True, text=True, timeout=120)  # fmt: skip
        assert out.returncode == 0, out.stderr[-1000:]
        flows, problems = map(int, out.stdout.strip().splitlines()[-1].split(","))
        assert problems == 0, path
        imported += flows
    assert imported == 3
