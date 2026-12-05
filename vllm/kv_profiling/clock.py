# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent bounded control exchange; no NIXL or serving protocol changes."""

import contextlib
import errno
import hashlib
import os
import select
import socket
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from uuid import UUID, uuid4

PROBE = struct.Struct("!4sBBH16s16sQQ")
# The reply names its server's engine (a digest of its ID), so a consumer never
# takes another engine's clock, as a same-run server on a colliding port, for
# the peer it asked for.
REPLY = struct.Struct("!4sBBH16s16s16s16sQQQQ")
MAGIC = b"KVP1"
VERSION = 2


def engine_digest(engine_id: str | None) -> bytes:
    """16 bytes naming ``engine_id`` (zeros for a server that names none)."""
    if engine_id is None:
        return bytes(16)
    return hashlib.blake2b(engine_id.encode(), digest_size=16).digest()


def _check_port(port, low: int) -> int:
    if type(port) is not int or not low <= port <= 65535:
        raise ValueError(f"clock port {port!r} is out of range {low}-65535")
    return port


@dataclass(frozen=True)
class ClockSample:
    run_id: str
    local_generation: str
    remote_generation: str
    t1: int
    t2: int
    t3: int
    t4: int

    def __post_init__(self):
        for value in (self.run_id, self.local_generation, self.remote_generation):
            UUID(value)
        if any(
            type(v) is not int or not 0 <= v < 1 << 64
            for v in (self.t1, self.t2, self.t3, self.t4)
        ):
            raise ValueError("timestamps must be unsigned integer nanoseconds")
        if self.t4 < self.t1 or self.t3 < self.t2 or self.network_rtt_ns < 0:
            raise ValueError("invalid four-timestamp sample")

    @property
    def network_rtt_ns(self):
        return self.t4 - self.t1 - (self.t3 - self.t2)

    @property
    def raw_rtt_ns(self):
        return self.t4 - self.t1

    @property
    def offset(self):
        return Fraction((self.t2 - self.t1) + (self.t3 - self.t4), 2)

    @property
    def anchor(self):
        return Fraction(self.t1 + self.t4, 2)

    def to_json(self):
        return asdict(self)


def select_min_rtt(samples: list[ClockSample]) -> ClockSample:
    if not samples:
        raise ValueError("no valid clock samples")
    identities = {(s.run_id, s.local_generation, s.remote_generation) for s in samples}
    if len(identities) != 1:
        raise ValueError("clock generation changed")
    return min(samples, key=lambda s: (s.network_rtt_ns, s.raw_rtt_ns))


@dataclass(frozen=True)
class Projection:
    time_ns: Fraction
    uncertainty_ns: int
    drift_known: bool
    extrapolated: bool


@dataclass(frozen=True)
class ClockMapping:
    start: ClockSample
    end: ClockSample | None = None
    raw_start: tuple[ClockSample, ...] = ()
    raw_end: tuple[ClockSample, ...] = ()

    def __post_init__(self):
        if self.raw_start and select_min_rtt(list(self.raw_start)) != self.start:
            raise ValueError("start anchor is not minimum RTT")
        if self.raw_end and select_min_rtt(list(self.raw_end)) != self.end:
            raise ValueError("end anchor is not minimum RTT")
        if self.end is not None:
            select_min_rtt([self.start, self.end])
            if self.end.anchor <= self.start.anchor:
                raise ValueError("end calibration must follow start")
            if 1 + self.slope <= 0:
                raise ValueError("non-monotonic clock mapping")

    @classmethod
    def from_samples(cls, start, end=None):
        return cls(
            select_min_rtt(start),
            select_min_rtt(end) if end else None,
            tuple(start),
            tuple(end or ()),
        )

    def to_json(self):
        return {
            "start": [s.to_json() for s in self.raw_start or (self.start,)],
            "end": [
                s.to_json() for s in self.raw_end or ((self.end,) if self.end else ())
            ],
            "model": "linear_estimate_not_a_bound",
        }

    @classmethod
    def from_json(cls, value):
        return cls.from_samples(
            [ClockSample(**s) for s in value["start"]],
            [ClockSample(**s) for s in value["end"]],
        )

    @property
    def slope(self):
        if self.end is None:
            return Fraction(0)
        return (self.end.offset - self.start.offset) / (
            self.end.anchor - self.start.anchor
        )

    @property
    def run_id(self):
        return self.start.run_id

    @property
    def uncertainty_ns(self):
        return max(self.start.raw_rtt_ns, self.end.raw_rtt_ns if self.end else 0)

    def _at(self, time, local) -> Projection:
        return Projection(
            time,
            self.uncertainty_ns,
            self.end is not None,
            (local != self.start.anchor)
            if self.end is None
            else (local < self.start.anchor or local > self.end.anchor),
        )

    def project(self, remote_ns) -> Projection:
        local = (remote_ns - self.start.offset + self.slope * self.start.anchor) / (
            1 + self.slope
        )
        return self._at(local, local)

    def unproject(self, local_ns) -> Projection:
        """The remote clock's reading at a local time: ``project`` backwards."""
        remote = (
            local_ns * (1 + self.slope)
            + self.start.offset
            - self.slope * self.start.anchor
        )
        return self._at(remote, local_ns)


@dataclass(frozen=True)
class ClockPath:
    """A clock brought onto the reference through other clocks.

    Its mappings in the order they apply, each read from its remote clock to
    its local one, or backwards (local to remote). The uncertainties add;
    drift is known when every mapping knows it, and a time is extrapolated
    when any mapping extrapolates it."""

    steps: tuple[tuple[ClockMapping, bool], ...]

    @property
    def run_id(self):
        return self.steps[0][0].run_id

    def project(self, timestamp) -> Projection:
        time, uncertainty = Fraction(timestamp), 0
        drift_known, extrapolated = True, False
        for mapping, backwards in self.steps:
            step = mapping.unproject(time) if backwards else mapping.project(time)
            time = step.time_ns
            uncertainty += step.uncertainty_ns
            drift_known = drift_known and step.drift_known
            extrapolated = extrapolated or step.extrapolated
        return Projection(time, uncertainty, drift_known, extrapolated)

    def to_json(self):
        return {
            "path": [
                {**mapping.to_json(), "backwards": backwards}
                for mapping, backwards in self.steps
            ]
        }


class ClockGroup:
    """One reference epoch after alignment, never one zero per process."""

    def __init__(
        self,
        reference: str,
        mappings: dict[str, ClockMapping | ClockPath] | None = None,
        used: frozenset[tuple[str, str]] = frozenset(),
        unaligned: tuple[str, ...] = (),
    ):
        """``used``: the (local, remote) calibrations ``clock_group`` built the
        mappings from. ``unaligned``: calibrating clocks it could not bring
        onto the reference."""
        UUID(reference)
        self.reference = reference
        self.mappings = dict(mappings or {})
        self.used = used
        self.unaligned = unaligned
        runs = {m.run_id for m in self.mappings.values()}
        if len(runs) > 1:
            raise ValueError("clock group mixes runs")
        self.run_id = next(iter(runs), None)
        for clock, mapping in self.mappings.items():
            if isinstance(mapping, ClockMapping) and (
                mapping.start.local_generation != reference
                or mapping.start.remote_generation != clock
            ):
                raise ValueError("mapping does not belong to this clock group")

    def project(self, clock: str, timestamp: int) -> Projection | None:
        if clock == self.reference:
            return Projection(Fraction(timestamp), 0, True, False)
        mapping = self.mappings.get(clock)
        return mapping.project(timestamp) if mapping is not None else None


def clock_group(payloads, domains, reference=None) -> ClockGroup | None:
    """The clock group of a run's calibration documents (``ClockMapping``
    JSON), or None without any.

    One scheduler's calibrations share its clock as the local one. With
    several calibrating schedulers, ``domains`` maps a captured clock ID to its
    domain, and clocks of one domain are one clock:

    - Schedulers of the reference's domain (data parallelism, instances on one
      host): any of them maps a peer onto the reference. Per peer the best
      mapping is used (an end anchor first, then the reference's own, then the
      lowest clock ID), relabelled to the reference.
    - Schedulers of another domain come onto the reference through a clock
      both sides know: a clock of their domain the reference already maps, or
      a peer they calibrated against that is on the reference, their mapping
      of it read backwards (a ``ClockPath``). Their other peers follow through
      them.
    - Schedulers that no calibration connects to the reference are left out
      and named in the group's ``unaligned``.

    A calibrating clock (or the reference) without a capture is refused."""
    payloads = list(payloads)
    if not payloads:
        return None
    mappings = [ClockMapping.from_json(payload) for payload in payloads]
    local = {m.start.local_generation for m in mappings}
    if reference is None:
        reference = mappings[0].start.local_generation
    if local == {reference}:
        return ClockGroup(
            reference,
            {m.start.remote_generation: m for m in mappings},
            frozenset((reference, m.start.remote_generation) for m in mappings),
        )
    unknown = sorted(clock for clock in local | {reference} if clock not in domains)
    if unknown:
        raise ValueError(
            f"calibrations of several local clocks need each one's capture among "
            f"the inputs; none for {unknown}"
        )
    home = domains[reference]
    # per (calibrating domain, peer), the best mapping
    best: dict[tuple, tuple] = {}
    for payload, mapping in zip(payloads, mappings):
        key = (domains[mapping.start.local_generation], mapping.start.remote_generation)
        rank = (
            mapping.end is None,
            mapping.start.local_generation != reference,
            mapping.start.local_generation,
        )
        if key not in best or rank < best[key][0]:
            best[key] = (rank, payload, mapping)
    # in a fixed order: the calibrating domains by their lowest clock, then the peer
    lowest = {
        domain: min(clock for clock in local if domains[clock] == domain)
        for domain in {domains[clock] for clock in local}
    }
    ordered = sorted(best.items(), key=lambda item: (lowest[item[0][0]], item[0][1]))
    chosen: dict[str, ClockMapping | ClockPath] = {}
    used: set[tuple[str, str]] = set()
    # the steps that bring a domain's clocks onto the reference
    reach: dict[tuple, tuple] = {home: ()}

    def steps_of(clock):
        if clock == reference:
            return ()
        if clock in chosen:
            known = chosen[clock]
            return known.steps if isinstance(known, ClockPath) else ((known, False),)
        return reach.get(domains.get(clock)) if clock in domains else None

    def cost(steps):
        return (
            any(mapping.end is None for mapping, _ in steps),
            len(steps),
            sum(mapping.uncertainty_ns for mapping, _ in steps),
            [
                (mapping.start.local_generation, mapping.start.remote_generation)
                for mapping, _ in steps
            ],
        )

    def use(steps):
        used.update(
            (mapping.start.local_generation, mapping.start.remote_generation)
            for mapping, _ in steps
        )

    for (domain, peer), (_, payload, mapping) in ordered:
        if (
            domain != home
            or peer == reference
            or (peer in local and domains[peer] == home)
        ):
            continue  # a clock of the reference's own domain needs no mapping
        use(((mapping, False),))
        if mapping.start.local_generation != reference:
            mapping = ClockMapping.from_json(
                {
                    **payload,
                    **{
                        anchor: [
                            {**sample, "local_generation": reference}
                            for sample in payload.get(anchor) or []
                        ]
                        for anchor in ("start", "end")
                    },
                }
            )
        chosen[peer] = mapping
        if peer in domains:
            reach.setdefault(domains[peer], ((mapping, False),))
    while True:
        # a calibrating domain is reached backwards through a peer already on
        # the reference
        found: dict[tuple, tuple] = {}
        for (domain, peer), (_, _, mapping) in ordered:
            if domain in reach or (tail := steps_of(peer)) is None:
                continue
            steps = ((mapping, True), *tail)
            if domain not in found or cost(steps) < cost(found[domain]):
                found[domain] = steps
        for domain, steps in found.items():
            reach[domain] = steps
            use(steps)
            for clock in local:
                if domains[clock] == domain:
                    chosen[clock] = ClockPath(steps)
        # and the peers only it calibrated against follow through it
        followed = False
        for (domain, peer), (_, _, mapping) in ordered:
            if domain == home or domain not in reach or steps_of(peer) is not None:
                continue
            steps = ((mapping, False), *reach[domain])
            chosen[peer] = ClockPath(steps)
            use(steps)
            if peer in domains:
                reach.setdefault(domains[peer], steps)
            followed = True
        if not found and not followed:
            break
    return ClockGroup(
        reference,
        chosen,
        frozenset(used),
        tuple(sorted(clock for clock in local if domains[clock] not in reach)),
    )


def _read(sock: socket.socket, length: int, deadline: float) -> bytes:
    data = bytearray()
    while len(data) < length:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("clock exchange deadline")
        sock.settimeout(remaining)
        part = sock.recv(length - len(data))
        if not part:
            raise EOFError("short clock frame")
        data.extend(part)
    return bytes(data)


def _server(sock: socket.socket, run: str, generation: str, engine, ready, parent):
    run_bytes, generation_bytes = UUID(run).bytes, UUID(generation).bytes
    engine_bytes = bytes.fromhex(engine)
    sock.settimeout(0.1)
    os.write(ready, b"ready")
    os.close(ready)
    while os.getppid() == parent:
        try:
            connection, _ = sock.accept()
        except TimeoutError:
            continue
        with connection:
            try:
                while True:
                    deadline = time.monotonic() + 1
                    prefix = _read(connection, 8, deadline)
                    magic, version, kind, length = struct.unpack("!4sBBH", prefix)
                    if (magic, version, kind, length) != (
                        MAGIC,
                        VERSION,
                        1,
                        PROBE.size,
                    ):
                        break
                    request = PROBE.unpack(
                        prefix + _read(connection, PROBE.size - 8, deadline)
                    )
                    t2 = time.monotonic_ns()
                    if request[4] != run_bytes:
                        break
                    _, _, _, _, _, initiator, nonce, t1 = request
                    t3 = time.monotonic_ns()
                    reply = REPLY.pack(
                        MAGIC,
                        VERSION,
                        2,
                        REPLY.size,
                        run_bytes,
                        initiator,
                        generation_bytes,
                        engine_bytes,
                        nonce,
                        t1,
                        t2,
                        t3,
                    )
                    connection.settimeout(max(0.001, deadline - time.monotonic()))
                    connection.sendall(reply)
            except (OSError, EOFError):
                pass


# Consumers calibrate a producer at the same moment (a run's start, its end):
# connections wait here while one is served.
_BACKLOG = 128

# A wildcard dual-stack bind failing with these means the host has no usable
# IPv6; any other error (an occupied port) is the bind's own.
_NO_IPV6 = (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL, errno.EPROTONOSUPPORT)


def listen(host: str | None, port: int) -> tuple[socket.socket, str, str | None]:
    """A listening socket, its family (``ipv4``, ``ipv6`` or ``dual``) and why a
    wildcard fell back to IPv4 (None otherwise).

    ``host`` None is the wildcard: dual-stack where the host supports it, else
    IPv4. Otherwise the family is the one ``host`` resolves to first (an IPv6
    literal binds IPv6 only), and its bind error is raised as is.
    """
    _check_port(port, 0)  # never let the resolver wrap it (0 is ephemeral)
    if host is None:
        fallback = "dual-stack IPv6 not supported"
        if socket.has_dualstack_ipv6():
            try:
                sock = socket.create_server(
                    ("::", port),
                    family=socket.AF_INET6,
                    backlog=_BACKLOG,
                    dualstack_ipv6=True,
                )
                return sock, "dual", None
            except OSError as error:
                if error.errno not in _NO_IPV6:
                    raise
                fallback = f"IPv6 unavailable: {os.strerror(error.errno)}"
        sock = socket.create_server(
            ("0.0.0.0", port), family=socket.AF_INET, backlog=_BACKLOG
        )
        return sock, "ipv4", fallback
    family, _, _, _, address = socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )[0]
    sock = socket.create_server(address, family=family, backlog=_BACKLOG)
    return sock, "ipv6" if family == socket.AF_INET6 else "ipv4", None


class ClockServer:
    """A separate helper process in the caller's time namespace.

    Integration with first connection/end-of-run waits for the adapter stage.
    No listener is created just by importing this module.
    """

    def __init__(
        self,
        run_id: str,
        *,
        generation: str | None = None,
        engine_id: str | None = None,
        host: str | None = "127.0.0.1",
        port: int = 0,
    ):
        self.run_id = str(UUID(run_id))
        self.generation = str(UUID(generation)) if generation else str(uuid4())
        self.engine_id = engine_id
        self.socket, self.family, self.fallback = listen(host, port)
        self.address = self.socket.getsockname()[:2]
        receive = send = None
        try:
            receive, send = os.pipe()
            # This file, run as a script: it imports the standard library
            # alone, so the helper is ready in well under its deadline (by
            # module name it would import the whole vllm package first).
            # ``-P`` keeps the script's directory off its import path.
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    os.path.abspath(__file__),
                    str(self.socket.fileno()),
                    self.run_id,
                    self.generation,
                    engine_digest(engine_id).hex(),
                    str(send),
                    str(os.getpid()),
                ],
                pass_fds=(self.socket.fileno(), send),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except BaseException:
            # nothing of a failed start stays open: the pipe and the listener
            for fd in (receive, send):
                if fd is not None:
                    os.close(fd)
            self.socket.close()
            raise
        os.close(send)
        try:
            # poll, not select: the pipe may be any descriptor number
            ready = select.poll()
            ready.register(receive, select.POLLIN)
            if not ready.poll(5000) or os.read(receive, 5) != b"ready":
                raise TimeoutError("clock helper did not start")
        except BaseException:
            # a helper that may already listen is stopped and reaped, and the
            # listener closed, so the port is free again
            self.close()
            raise
        finally:
            os.close(receive)

    def close(self, timeout=0.5):
        if self.process.poll() is None:
            # it holds no state and ignores SIGTERM (see its entry point)
            self.process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout)
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def start_server(
    run_id: str, generation: str, engine_id: str, host: str | None, port: int
):
    """``(server, report)``: a producer's clock server, or None when it cannot
    listen or start, so only the clock is unavailable (never the recorder). The
    report goes into ``profiler.json``."""
    try:
        server = ClockServer(
            run_id, generation=generation, engine_id=engine_id, host=host, port=port
        )
    except (OSError, ValueError) as error:  # out of range, the bind, the helper
        return None, {
            "state": "unavailable",
            "host": host,
            "port": port,
            "error": f"{type(error).__name__}: {error}",
        }
    return server, {
        "state": "available",
        "family": server.family,
        "fallback": server.fallback,
        "address": list(server.address),
    }


def measure_peer(
    address: tuple[str, int],
    run_id: str,
    local_generation: str,
    *,
    expected_engine: str | None = None,
    expected_remote: str | None = None,
    samples: int = 7,
    timeout_s: float = 1,
) -> list[ClockSample]:
    """Keep all raw samples; the caller persists start/end separately.

    Raises:
        ValueError: an out-of-range port, a reply of another run, origin or
            exchange, of another engine than ``expected_engine`` (when given),
            or a changed generation.

    """
    if not 1 <= samples <= 32 or not 0 < timeout_s <= 10:
        raise ValueError("invalid clock sample count or deadline")
    _check_port(address[1], 1)
    engine = None if expected_engine is None else engine_digest(expected_engine)
    run, local = UUID(run_id).bytes, UUID(local_generation).bytes
    deadline = time.monotonic() + timeout_s
    result = []
    with socket.create_connection(address, timeout=timeout_s) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for nonce in range(samples):
            t1 = time.monotonic_ns()
            request = PROBE.pack(MAGIC, VERSION, 1, PROBE.size, run, local, nonce, t1)
            sock.settimeout(max(0.001, deadline - time.monotonic()))
            sock.sendall(request)
            raw = _read(sock, REPLY.size, deadline)
            t4 = time.monotonic_ns()
            (m, version, kind, length, r, origin, remote, answering, n, echoed, t2,
             t3) = REPLY.unpack(raw)  # fmt: skip
            if (
                (m, version, kind, length) != (MAGIC, VERSION, 2, REPLY.size)
                or r != run
                or origin != local
                or n != nonce
                or echoed != t1
            ):
                raise ValueError("clock reply mismatch")
            if engine is not None and answering != engine:
                raise ValueError("clock answered by another engine")
            generation = str(UUID(bytes=remote))
            if expected_remote is not None and generation != expected_remote:
                raise ValueError("clock generation changed")
            result.append(
                ClockSample(
                    run_id,
                    local_generation,
                    generation,
                    t1,
                    t2,
                    t3,
                    t4,
                )
            )
    select_min_rtt(result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket_fd", type=int)
    parser.add_argument("run_id")
    parser.add_argument("generation")
    parser.add_argument("engine_digest")
    parser.add_argument("ready_fd", type=int)
    parser.add_argument("parent_pid", type=int)
    args = parser.parse_args()
    # The helper ends with its parent, never with a signal meant for the
    # server: Ctrl-C and a process-group SIGTERM reach it too, and consumers
    # still take their end calibration during the server's shutdown.
    import signal

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, signal.SIG_IGN)
    with socket.socket(fileno=args.socket_fd) as listener:
        _server(
            listener,
            args.run_id,
            args.generation,
            args.engine_digest,
            args.ready_fd,
            args.parent_pid,
        )
