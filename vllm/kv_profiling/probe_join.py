# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline, qualified local flow candidates; never apportion endpoint counters."""

from pathlib import Path

from .endpoint_probes.health import inspect_trace
from .perfetto import _clock_aliases, _domain, _load


def _admitted_owners(samples) -> dict:
    """Each admission's cookie and owners, from the capture's
    ``socket_ownership`` admitted records, a record split over several rows
    reassembled from its slices; an admission whose slices are incomplete, or
    disagree on the cookie, is left out (its owners unavailable)."""
    parts = {}
    for row in samples:
        observation = row.get("observation") or {}
        if row.get("scope") != "socket_ownership" or observation.get("change") != (
            "admitted"
        ):
            continue
        owners = observation.get("owners") or []
        start, _, total = (observation.get("slices") or {}).get(
            "owners", (0, len(owners), len(owners))
        )
        entry = parts.setdefault(
            observation.get("admission"), [total, {}, {observation.get("cookie")}]
        )
        entry[2].add(observation.get("cookie"))
        for offset, owner in enumerate(owners):
            entry[1][start + offset] = owner
    return {
        admission: {
            "cookie": next(iter(cookies)),
            "owners": [items[index] for index in range(total)],
        }  # fmt: skip
        for admission, (total, items, cookies) in parts.items()
        if len(cookies) == 1
        and None not in cookies
        and len(items) == total
        and all(index in items for index in range(total))
    }


def _owners(flow, admitted) -> list:
    """A sampled flow's owners: those of the admission its selection names,
    when that admission's record is of the same cookie; a flow without a
    selection (an older capture), those it carries."""
    selection = flow.get("selection")
    if not selection or selection.get("admission") is None:
        return flow.get("owners") or []
    record = admitted.get(selection["admission"])
    if record is None or record["cookie"] != selection.get("cookie"):
        return []
    return record["owners"]


# the eBPF event schema before owned-socket selection: tuple candidates only
LEGACY_EVENT_SCHEMAS = (2,)


def _with_tcp_events(samples, admitted):
    """Offer eBPF events as socket candidates. An event selected in the kernel as an
    owned socket is its admission's (whose record, in this capture, names the
    owners) only when verified in force at the event; an unverified one is no
    candidate. Captures without a selection fall back to tuple/cookie inventory
    candidates, never event-time ownership proof."""
    result = list(samples)
    sockets = [s for s in samples if s.get("scope") == "socket"]
    keys = ("family", "local_ip", "local_port", "peer_ip", "peer_port")
    for sample in samples:
        tcp = sample.get("transport", {}).get("tcp")
        if (
            sample.get("scope") != "ebpf"
            or not tcp
            or tcp.get("type") != "tcp_event"
            or not tcp.get("time_conversion_qualified")
        ):
            continue
        if tcp.get("schema") not in LEGACY_EVENT_SCHEMAS:
            # selected in the kernel: the event, its selection and the
            # admission's record must name one cookie and one admission
            selection = tcp.get("selection") or {}
            admission = tcp.get("admission")
            record = admitted.get(admission)
            if (
                selection.get("by") == "owned_socket"
                and selection.get("verified") is True
                and selection.get("cookie") == tcp.get("cookie")
                and selection.get("admission") == admission
                and record is not None
                and record["cookie"] == tcp.get("cookie")
            ):
                result.append(
                    {
                        **sample,
                        "scope": "socket",
                        "entity": str(tcp["cookie"]),
                        "transport": {
                            **sample["transport"],
                            "tcp": {
                                **tcp,
                                "owners": record["owners"],
                                "candidate_owner_basis": "verified_admission",
                            },
                        },
                    }
                )
            continue
        for flow in sockets:
            data = flow["transport"]["tcp"]
            if any(tcp.get(k) != data.get(k) for k in keys):
                continue
            parts = data.get("cookie")
            cookie = (
                (parts[0] | (parts[1] << 32))
                if isinstance(parts, list) and len(parts) == 2
                else parts
            )
            if cookie and tcp.get("cookie") and tcp["cookie"] != cookie:
                continue
            result.append(
                {
                    **sample,
                    "scope": "socket",
                    "entity": flow["entity"],
                    "transport": {
                        **sample["transport"],
                        "tcp": {
                            **tcp,
                            "owners": data.get("owners", []),
                            "selection": data.get("selection"),
                            "candidate_owner_basis": "tuple_cookie_inventory"
                            if cookie and tcp.get("cookie")
                            else "tuple_inventory_only",
                        },
                    },
                }
            )
    return result


def _plan(meta, engine, rank, observed, offer, group, aliases) -> dict:
    """What one worker can match in one probe capture, whatever the transfer:
    whether some sampled socket is another owner's, whether the capture is of
    another host or namespace, and the worker's own socket samples with their
    intervals (projected onto the reference clock when the two captures are
    not of one clock domain, with the projection's uncertainty)."""
    admitted, socket_samples = offer
    # one clock domain: the same boot and clock source, and the same time
    # namespace (None on a kernel without them, where every process reads the
    # host's monotonic clock)
    boot, _, source = _domain(meta)
    same = _domain(meta) == _domain(observed) and bool(boot and source)
    plan = {
        "same": same,
        "other_owner": False,
        "owned": False,
        "elsewhere": (
            not meta.get("boot_id")
            or observed.get("boot_id") != meta.get("boot_id")
            or observed.get("net_namespace") != meta.get("net_namespace")
        ),
        "unprojected": False,
        "samples": [],
    }
    for sample in socket_samples:
        flow = sample["transport"]["tcp"]
        if not any(
            owner.get("engine_id") == engine
            and owner.get("rank") == rank
            and owner.get("pid") == meta.get("pid")
            and owner.get("start_ticks") == meta.get("start_ticks")
            and owner.get("net_namespace") == meta.get("net_namespace")
            and owner.get("pid_namespace") == meta.get("pid_namespace")
            for owner in _owners(flow, admitted)
        ):
            plan["other_owner"] = True
            continue
        plan["owned"] = True
        if plan["elsewhere"]:
            continue
        begin, end, uncertainty = sample["sample_begin_ns"], sample["sample_end_ns"], 0
        if not same:
            clock = aliases.get(observed["clock_id"], observed["clock_id"])
            ends = [group.project(clock, t) if group else None for t in (begin, end)]
            if any(item is None for item in ends):
                plan["unprojected"] = True
                continue
            begin, end = ends[0].time_ns, ends[1].time_ns
            uncertainty = max(p.uncertainty_ns for p in ends)
        plan["samples"].append((sample, flow, begin, end, uncertainty))
    return plan


def candidates(core_paths, probe_paths, group=None):
    """Associate only validated local engine/rank owners and projected intervals.

    A unique temporal candidate is not causal attribution. Unaligned clocks,
    missing ownership and missing completion remain explicit unmatched results.
    QP observations have no proven incarnation and are not READ associations.
    """
    core_paths, probe_paths = list(core_paths), list(probe_paths)
    core = [_load(Path(path)) for path in core_paths]
    probes = [_load(Path(path)) for path in probe_paths]
    metas = [item[0] for item in core + probes]
    runs = {meta["run_id"] for meta in metas}
    if len(runs) != 1 or (group and group.run_id not in (None, next(iter(runs)))):
        raise ValueError("candidate association requires a single run")
    aliases = _clock_aliases(metas, group)
    core_health = {
        item[0]["process_id"]: inspect_trace(path)
        for path, item in zip(core_paths, core)
    }
    probe_health = {
        item[0]["process_id"]: inspect_trace(path, probe=True)
        for path, item in zip(probe_paths, probes)
    }
    # Per probe capture, once: its admissions' owners and its socket samples
    # (eBPF events offered as such). Per worker and probe, once: which of
    # those samples the worker owns, on its host, and their intervals on the
    # reference clock. A transfer then only compares intervals.
    offers, plans = {}, {}

    def offered(number):
        if number not in offers:
            samples = probes[number][1]
            admitted = _admitted_owners(samples)
            offers[number] = (
                admitted,
                [
                    sample
                    for sample in _with_tcp_events(samples, admitted)
                    if sample.get("scope") == "socket"
                ],
            )
        return offers[number]

    results = []
    for meta, rows, _, _, missing in core:
        context = meta.get("context", {})
        if context.get("role") != "worker":
            continue
        engine, rank = context.get("engine_id"), context.get("rank")
        if not isinstance(engine, str) or type(rank) is not int:
            raise ValueError("READ engine/rank identity missing")
        starts = {}
        for row in rows:
            transfer = row["transfer"]
            if row["kind"] == "post_return" and transfer:
                starts[transfer] = row["time_ns"]
            if row["kind"] != "complete_observed" or transfer not in starts:
                continue
            start = starts.pop(transfer)
            found, reasons = {}, set()
            health_reasons = {
                "core: " + problem
                for problem in core_health[meta["process_id"]]["problems"]
            }
            if missing:
                reasons.add("core_sequence_loss")
            for number, (observed, _, _, _, _) in enumerate(probes):
                if "probe_schema" not in observed:
                    raise ValueError("expected endpoint probe stream")
                expected_role = {"kv_producer": "prefill", "kv_consumer": "decode"}.get(
                    context.get("kv_role")
                )
                if observed["context"].get("endpoint_role") != expected_role:
                    continue
                if not observed["context"].get("endpoint"):
                    raise ValueError("probe endpoint identity missing")
                health_reasons.update(
                    "probe: " + problem
                    for problem in probe_health[observed["process_id"]]["problems"]
                )
                plan = plans.get((meta["process_id"], number))
                if plan is None:
                    plan = plans[meta["process_id"], number] = _plan(
                        meta, engine, rank, observed, offered(number), group, aliases
                    )
                if plan["other_owner"]:
                    reasons.add("ownership_unavailable_or_other_engine")
                if not plan["owned"]:
                    continue
                if plan["elsewhere"]:
                    reasons.add("host_or_namespace_mismatch")
                    continue
                left, right, transfer_uncertainty = start, row["time_ns"], 0
                if not plan["same"]:
                    clock = aliases.get(meta["clock_id"], meta["clock_id"])
                    ends = [
                        group.project(clock, t) if group else None
                        for t in (left, right)
                    ]
                    if any(item is None for item in ends):
                        reasons.add("unaligned_clocks")
                        continue
                    if plan["unprojected"]:
                        reasons.add("unaligned_clocks")
                    left, right = ends[0].time_ns, ends[1].time_ns
                    transfer_uncertainty = max(p.uncertainty_ns for p in ends)
                for sample, flow, begin, end, sample_uncertainty in plan["samples"]:
                    uncertainty = transfer_uncertainty + sample_uncertainty
                    if end + uncertainty < left or begin - uncertainty > right:
                        continue
                    match = found.setdefault(
                        sample["entity"],
                        {
                            "entity": sample["entity"],
                            "endpoint": observed["context"]["endpoint"],
                            "sample_interval_ns": [
                                sample["sample_begin_ns"],
                                sample["sample_end_ns"],
                            ],
                            "clock_uncertainty_ns": uncertainty,
                            "association": "temporal_candidate_not_causal",
                        },
                    )
                    if flow.get("type") == "tcp_event":
                        candidate_event = {
                            "event": flow["event"],
                            "timestamp_ns": sample["sample_begin_ns"],
                            "socket": {
                                k: flow.get(k)
                                for k in (
                                    "family",
                                    "local_ip",
                                    "local_port",
                                    "peer_ip",
                                    "peer_port",
                                    "cookie",
                                )
                            },
                            "admission": (flow.get("selection") or {}).get("admission"),
                            "ownership_basis": flow["candidate_owner_basis"],
                            "exact": False,
                        }
                        events = match.setdefault("tcp_events", [])
                        if candidate_event not in events:
                            events.append(candidate_event)
            results.append(
                {
                    "run_id": meta["run_id"],
                    "process_id": meta["process_id"],
                    "engine_id": engine,
                    "rank": rank,
                    "transfer": transfer,
                    "association": "partial_coverage"
                    if health_reasons
                    else "unmatched"
                    if not found
                    else "unique_temporal_candidate"
                    if len(found) == 1
                    else "ambiguous",
                    "candidates": list(found.values()),
                    "coverage_complete": not health_reasons,
                    "coverage_scope": "provided_JSONL_streams",
                    "reasons": sorted(reasons | health_reasons),
                    "exact": False,
                }
            )
        for transfer in starts:
            results.append(
                {
                    "process_id": meta["process_id"],
                    "transfer": transfer,
                    "association": "unmatched",
                    "exact": False,
                    "reasons": ["missing_completion"],
                    "candidates": [],
                }
            )
    return results
