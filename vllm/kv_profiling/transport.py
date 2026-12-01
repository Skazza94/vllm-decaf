# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV transport each backend's configuration allows, derived per recorder.

A backend's configuration constrains its transport; it does not say which one
the backend then selects. Each entry therefore names the ``candidates`` its
configuration allows (``tcp``, ``rdma``; None when unconstrained, empty when
neither), the ``source`` setting it was read from and the ``reason`` it is not
more. Only evidence of the transport in use resolves one (see the summary).
"""

import contextlib
import os
import re
import sys
from typing import Any

KINDS = ("tcp", "rdma")

_UCX_NETWORK = {
    "tcp": "tcp",
    "ib": "rdma",
    "rc": "rdma",
    "rc_v": "rdma",
    "rc_x": "rdma",
    "rc_verbs": "rdma",
    "rc_mlx5": "rdma",
    "dc": "rdma",
    "dc_x": "rdma",
    "dc_mlx5": "rdma",
    "ud": "rdma",
    "ud_v": "rdma",
    "ud_x": "rdma",
    "ud_verbs": "rdma",
    "ud_mlx5": "rdma",
}
_UCX_LOCAL = {"self", "sm", "shm", "mm", "posix", "sysv", "cma", "knem", "xpmem"}
_UCX_LOCAL_PREFIXES = ("cuda", "rocm", "gdr", "ze")
# libfabric core providers by wire transport: None is neither TCP nor RDMA
# (udp). Any other provider is unclassified: psm3 or efa alone need not be
# hardware RDMA, so it leaves the candidates unconstrained.
_FI_PROVIDERS = {"tcp": "tcp", "sockets": "tcp", "verbs": "rdma", "udp": None}
# TENT's network transports, their kind, and whether TENT enables one its
# configuration leaves unset (hp_tcp is opt-in; rdma needs an RDMA NIC too).
_TENT_NETWORK = {"rdma": ("rdma", True), "tcp": ("tcp", True), "hp_tcp": ("tcp", False)}
# A derived value or reason is recorded within these bounds, redacted as the
# configuration snapshot is: the recorder's metadata must stay openable.
MAX_TEXT = 256
MAX_NAMES = 8


def _bounded(value):
    from .snapshot import sanitize

    value = sanitize(value)
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + f"... ({len(value)} characters)"
    if isinstance(value, dict):
        return {key: _bounded(item) for key, item in list(value.items())[:MAX_NAMES]}
    if isinstance(value, list):
        kept = [_bounded(item) for item in value[:MAX_NAMES]]
        return kept + ([f"... ({len(value)} items)"] if len(value) > MAX_NAMES else [])
    return value


def _names(names) -> str:
    shown = sorted(names)[:MAX_NAMES]
    more = len(names) - len(shown)
    return f"{shown}" + (f" and {more} more" if more > 0 else "")


def _entry(backend, candidates, reason, name, value, **extra) -> dict[str, Any]:
    return {
        "backend": backend,
        "candidates": None if candidates is None else sorted(candidates),
        "reason": _bounded(reason),
        "source": {"name": name, "value": _bounded(value)},
        **{key: _bounded(item) for key, item in extra.items()},
    }


def ucx_lane_class(transport: str) -> str:
    """A UCX lane's transport (``tcp``, ``rc_mlx5``, ``sysv``, …) as ``tcp``,
    ``rdma``, ``local`` (shared memory, self, devices) or ``unclassified``."""
    name = transport.split(":")[0]
    if name in _UCX_NETWORK:
        return _UCX_NETWORK[name]
    if name.startswith(("rc_", "dc_", "ud_")):
        return "rdma"
    if name in _UCX_LOCAL or name.startswith(_UCX_LOCAL_PREFIXES):
        return "local"
    return "unclassified"


def _engine_config_items(engine_config, environment):
    """The KEY=VALUE items NIXL's UCX backend applies from its engine_config,
    in order: split on every comma, an item without '=' dropped, and an item
    skipped when the environment sets UCX_<KEY> literally (NIXL's check)."""
    items = []
    for item in str(engine_config or "").split(","):
        key, equals, value = item.partition("=")
        if equals and f"UCX_{key}" not in environment:
            items.append((key, value))
    return items


_UCX_VALUES = ("UCX_TLS", "UCX_PROTO_INFO", "UCX_LOG_FILE")


_UCX_LIBRARY = re.compile(r"lib(ucp|ucs)(?:-[0-9a-f]+)?\.so(?:\.[0-9.]+)?")


def _mapped_ucx(maps_lines):
    """The UCX libraries in ``/proc/self/maps`` lines, by kind (``ucp``,
    ``ucs``): each mapped file as (path, deleted). The pathname is everything
    after the five fixed fields (it may hold spaces); a file unlinked while
    mapped is marked `` (deleted)`` and still counts as loaded."""
    found: dict[str, set[tuple[str, bool]]] = {"ucp": set(), "ucs": set()}
    for line in maps_lines:
        fields = line.rstrip("\n").split(maxsplit=5)
        if len(fields) < 6 or not fields[5].startswith("/"):
            continue
        path, deleted = fields[5], fields[5].endswith(" (deleted)")
        if deleted:
            path = path[: -len(" (deleted)")]
        match = _UCX_LIBRARY.fullmatch(os.path.basename(path))
        if match:
            found[match.group(1)].add((path, deleted))
    return found


def _named(mapped):
    return sorted(f"{path} (deleted)" if deleted else path for path, deleted in mapped)


def _unique_libucp(found):
    """(path, None) for the one libucp mapped from a file still on disk, else
    (None, reason): several loaded copies are not guessed between."""
    if not found["ucp"]:
        return None, "UCX is not loaded in this process"
    if len(found["ucp"]) > 1:
        return None, f"several libucp are loaded: {_named(found['ucp'])}"
    ((path, deleted),) = found["ucp"]
    if deleted:
        return None, f"libucp is mapped from a deleted file: {path}"
    return path, None


def ucx_library(maps_lines):
    """The one libucp this process mapped: (path, None) or (None, reason)."""
    return _unique_libucp(_mapped_ucx(maps_lines))


def ucx_libraries(maps_lines):
    """The libucp and libucs this process mapped, from ``/proc/self/maps``
    lines: (libucp path, libucs path, None), or (None, None, reason). The
    names match a system install (``libucp.so.0``) and a wheel's bundled copy
    (``libucp-<hash>.so.0``); libucs must be the one beside libucp, and
    several loaded installations (deleted mappings included) are not guessed
    between."""
    found = _mapped_ucx(maps_lines)
    ucp, reason = _unique_libucp(found)
    if reason is not None:
        return None, None, reason
    beside = [(path, deleted) for path, deleted in found["ucs"]
              if os.path.dirname(path) == os.path.dirname(ucp)]  # fmt: skip
    if len(beside) != 1 or beside[0][1]:
        return None, None, (f"no single libucs on disk beside {ucp}: "
                            f"{_named(found['ucs'])}")  # fmt: skip
    return ucp, beside[0][0], None


def _ucx_config(items=()):
    """UCX_TLS, UCX_PROTO_INFO and UCX_LOG_FILE as UCX itself gives them in this
    process: its configuration reader (environment, then its ucx.conf files
    with their sections, then its default), then ``items`` applied through
    ucp_config_modify in order, as NIXL applies them (UCX resolves the names,
    wildcards included), and its global options; asked through the libucp and
    libucs already loaded. UCX prints a value into a bounded buffer and cuts
    it silently, so the bound is measured on a scratch configuration (a long
    UCX_TLS printed back) and a value reaching it is listed in
    ``"_truncated"``. (None, reason) when UCX is not loaded here or cannot be
    asked."""
    import ctypes

    try:
        with open("/proc/self/maps") as maps:
            path, ucs_path, reason = ucx_libraries(maps)
        if reason is not None:
            return None, reason
        ucp = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
        ucs = ctypes.CDLL(ucs_path, mode=os.RTLD_NOLOAD)
        ucs.ucs_global_opts_print.argtypes = [ctypes.c_void_p, ctypes.c_int]
        libc = ctypes.CDLL(None)
        libc.open_memstream.restype = ctypes.c_void_p
        libc.open_memstream.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.POINTER(ctypes.c_size_t)]  # fmt: skip
        libc.fclose.argtypes = [ctypes.c_void_p]
        libc.free.argtypes = [ctypes.c_void_p]
        ucp.ucp_config_read.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                                        ctypes.POINTER(ctypes.c_void_p)]  # fmt: skip
        ucp.ucp_config_print.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_char_p, ctypes.c_int]  # fmt: skip
        ucp.ucp_config_release.argtypes = [ctypes.c_void_p]
        ucp.ucp_config_modify.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                          ctypes.c_char_p]  # fmt: skip

        def printed(write):
            buffer, size = ctypes.c_void_p(), ctypes.c_size_t()
            stream = libc.open_memstream(ctypes.byref(buffer), ctypes.byref(size))
            if not stream:
                raise OSError("no memory stream for UCX's configuration")
            write(stream)
            libc.fclose(stream)
            text = ctypes.string_at(buffer, size.value).decode("utf-8", "replace")
            libc.free(buffer)
            return text

        config = ctypes.c_void_p()
        status = ucp.ucp_config_read(None, None, ctypes.byref(config))
        if status != 0:
            return None, f"UCX's ucp_config_read failed ({status})"
        try:
            for key, value in items:  # a rejected item is skipped, as NIXL does
                ucp.ucp_config_modify(config, key.encode(), value.encode())
            # 1: UCS_CONFIG_PRINT_CONFIG
            text = printed(lambda stream: ucp.ucp_config_print(config, stream,
                                                               None, 1))  # fmt: skip
        finally:
            ucp.ucp_config_release(config)
        text += printed(lambda stream: ucs.ucs_global_opts_print(stream, 1))
        status = ucp.ucp_config_read(None, None, ctypes.byref(config))
        if status != 0:
            return None, f"UCX's ucp_config_read failed ({status})"
        try:
            ucp.ucp_config_modify(config, b"TLS", b"x" * 4096)
            scratch = printed(lambda stream: ucp.ucp_config_print(config, stream,
                                                                  None, 1))  # fmt: skip
        finally:
            ucp.ucp_config_release(config)
    except (OSError, AttributeError, UnicodeError) as error:
        return None, f"UCX's configuration cannot be read: {type(error).__name__}"
    values = {}
    for line in text.splitlines():
        name, equals, value = line.partition("=")
        if equals and name in _UCX_VALUES:
            values.setdefault(name, value)
    if "UCX_TLS" not in values:
        return None, "UCX's configuration names no UCX_TLS"
    bound = next((len(line) - len("UCX_TLS=") for line in scratch.splitlines()
                  if line.startswith("UCX_TLS=")), 0)  # fmt: skip
    values["_truncated"] = sorted(name for name, value in values.items()
                                  if len(value) >= bound)  # fmt: skip
    values["_bound"] = bound
    return values, None


def ucx_effective(environment, engine_config=None):
    """The UCX_TLS NIXL's UCX context starts with, as UCX itself resolves it
    (its configuration: environment, ucx.conf files, default; then the
    backend's engine_config items NIXL applies), and UCX's protocol logging
    (UCX_PROTO_INFO, UCX_LOG_FILE). Each is unknown, with the reason, when UCX
    cannot be asked or the engine_config cannot be read (an exception)."""
    if environment is not os.environ:  # UCX reads only this process's
        unknown = {"unknown": "the environment given is not this process's"}
        return unknown, unknown
    if isinstance(engine_config, BaseException):
        unknown = {"unknown": "the UCX backend's engine_config cannot be read: "
                              f"{type(engine_config).__name__}"}  # fmt: skip
        return unknown, unknown
    items = _engine_config_items(engine_config, environment)
    values, reason = _ucx_config(items)
    if values is None:
        return {"unknown": reason}, {"unknown": reason}
    truncated = values.get("_truncated") or []

    def cut(name):
        return {"unknown": f"UCX printed {name} cut at its print bound: the full "
                           "value is not known"}  # fmt: skip
    if items:
        origin = "UCX's configuration, then NIXL's engine_config"
    elif "UCX_TLS" in environment:
        origin = "environment"
    else:
        origin = "UCX's configuration (its files, else its default)"
    logging = {"proto_info": values.get("UCX_PROTO_INFO"),
               "log_file": values.get("UCX_LOG_FILE")}  # fmt: skip
    for name in ("UCX_PROTO_INFO", "UCX_LOG_FILE"):
        if name in truncated:
            logging = cut(name)
    if "UCX_TLS" in truncated:
        return cut("UCX_TLS"), logging
    # the bound the value was checked against: it was printed in full
    return {"value": values["UCX_TLS"], "origin": origin,
            "print_bound": values.get("_bound")}, logging


def ucx(environment, engine_config=None) -> dict[str, Any]:
    """UCX selects among the transports its effective UCX_TLS allows, at
    runtime; that UCX_TLS is UCX's own, not only the environment's (its
    configuration files can set it). When it cannot be known the candidates
    come from the environment, marked so: no contradiction is claimed. The
    entry also records UCX's protocol logging, which the summary needs before
    it trusts UCX's protocol tables to cover the worker."""
    effective, logging = ucx_effective(environment, engine_config)
    entry = _ucx_entry(effective.get("value") if "value" in effective
                       else environment.get("UCX_TLS"))  # fmt: skip
    entry["effective"] = {key: _bounded(value) for key, value in effective.items()}
    entry["logging"] = {key: _bounded(value) for key, value in logging.items()}
    return entry


def _ucx_entry(value) -> dict[str, Any]:
    runtime = "UCX selects among the allowed transports at runtime"
    if not value or value.strip() == "all":
        return _entry("UCX", None, f"UCX_TLS unset or all; {runtime}",
                      "UCX_TLS", value)  # fmt: skip
    if value.startswith("^"):
        return _entry("UCX", None, f"UCX_TLS excludes transports; {runtime}",
                      "UCX_TLS", value)  # fmt: skip
    kinds, unclassified = set(), []
    for token in filter(None, (t.strip() for t in value.split(","))):
        name = token.split(":")[0]
        if name in _UCX_NETWORK:
            kinds.add(_UCX_NETWORK[name])
        elif name not in _UCX_LOCAL and not name.startswith(_UCX_LOCAL_PREFIXES):
            unclassified.append(name)
    if unclassified:
        return _entry("UCX", None, f"UCX_TLS names unclassified transports "
                      f"{_names(set(unclassified))}; {runtime}", "UCX_TLS",
                      value)  # fmt: skip
    return _entry("UCX", kinds, runtime, "UCX_TLS", value)


def libfabric(environment) -> dict[str, Any]:
    """FI_PROVIDER filters the providers libfabric may select."""
    value = environment.get("FI_PROVIDER")
    if not value:
        return _entry("LIBFABRIC", None, "FI_PROVIDER unset: libfabric selects "
                      "the provider", "FI_PROVIDER", value)  # fmt: skip
    if value.startswith("^"):
        return _entry("LIBFABRIC", None, "FI_PROVIDER excludes providers: "
                      "libfabric selects among the rest", "FI_PROVIDER",
                      value)  # fmt: skip
    # libfabric compares provider names case-insensitively
    providers = [p.strip().split(";")[0].lower() for p in value.split(",")
                 if p.strip()]  # fmt: skip
    unclassified = {p for p in providers if p not in _FI_PROVIDERS}
    reason = (
        "FI_PROVIDER filters the providers; the one libfabric opened is shown "
        "only by its own log"
    )
    kinds = {_FI_PROVIDERS[p] for p in providers if p in _FI_PROVIDERS} - {None}
    if unclassified:
        reason += f"; the wire transport of {_names(unclassified)} is unclassified"
        kinds = None
    return _entry("LIBFABRIC", kinds, reason, "FI_PROVIDER", value,
                  providers=",".join(providers))  # fmt: skip


def _get(settings, key, accept=None):
    """TENT's lookup: the '/'-separated key as a nested path, else the exact
    flat key; a null is absent. With ``accept`` (Config::get<T>), a nested
    value of the wrong type falls back to the flat key too, then to None
    (the caller's default)."""
    node = settings
    for segment in key.split("/"):
        if not isinstance(node, dict) or segment not in node:
            node = None
            break
        node = node[segment]
    if node is not None and (accept is None or accept(node)):
        return node
    flat = settings.get(key)
    if flat is not None and (accept is None or accept(flat)):
        return flat
    return None


def _is_bool(value) -> bool:
    return isinstance(value, bool)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tent_enabled(settings):
    """Each network transport's enable as TENT reads it. tcp and rdma use
    Config::get, which falls back to the default on a type mismatch; hp_tcp's
    own parser reads only the ``transports/hp_tcp`` object (nested or that
    exact flat key), and refuses a non-boolean enable (its type is kept)."""
    flags = {}
    for name in ("tcp", "rdma"):
        flags[name] = _get(settings, f"transports/{name}/enable", _is_bool)
    hp_tcp = _get(settings, "transports/hp_tcp")
    if hp_tcp is None:
        flags["hp_tcp"] = None
    elif not isinstance(hp_tcp, dict):
        flags["hp_tcp"] = f"invalid: {type(hp_tcp).__name__}"
    elif "enable" not in hp_tcp:
        flags["hp_tcp"] = None  # absent: off by default
    else:
        enable = hp_tcp["enable"]  # present: a boolean, else invalid (null too)
        flags["hp_tcp"] = (
            enable if isinstance(enable, bool)
            else f"invalid: {type(enable).__name__}"
        )  # fmt: skip
    return flags


def tent(backend, tent_settings) -> dict[str, Any]:
    """TENT enables its transports from MC_TENT_CONF, its defaults (tcp and
    rdma on, hp_tcp off) and the devices it finds (rdma needs an RDMA NIC)."""
    reason = (
        "TENT enables transports from MC_TENT_CONF and the devices it finds; "
        "its per-transport byte counters are the evidence"
    )
    if tent_settings is None:
        return _entry(backend, None, "MC_TENT_CONF unset: " + reason,
                      "MC_TENT_CONF", None, engine="tent")  # fmt: skip
    settings = tent_settings.get("settings")
    if not isinstance(settings, dict):
        return _entry(backend, None, "MC_TENT_CONF unreadable: " + reason,
                      "MC_TENT_CONF", None, engine="tent")  # fmt: skip
    flags = _tent_enabled(settings)
    if isinstance(flags["hp_tcp"], str):
        return _entry(backend, None, "an invalid transports/hp_tcp in "
                      "MC_TENT_CONF: " + reason, "MC_TENT_CONF",
                      {f"{name}.enable": flags[name] for name in sorted(flags)},
                      engine="tent")  # fmt: skip
    kinds = {
        _TENT_NETWORK[name][0]
        for name, enable in flags.items()
        if (enable if enable is not None else _TENT_NETWORK[name][1])
    }
    return _entry(backend, kinds, reason, "MC_TENT_CONF",
                  {f"{name}.enable": flags[name] for name in sorted(flags)},
                  engine="tent")  # fmt: skip


def _uses_tent(environment) -> bool:
    """The Transfer Engine selects TENT when either variable is present, whatever
    its value (empty and 0 included)."""
    return "MC_USE_TENT" in environment or "MC_USE_TEV1" in environment


def classic(backend, environment, extra=None) -> dict[str, Any]:
    """The classic engine discovers its transport (TCP even under the default
    ``mooncake_protocol`` rdma) unless MC_FORCE_TCP forces TCP."""
    protocol = (extra or {}).get("mooncake_protocol")
    if "MC_FORCE_TCP" in environment:
        return _entry(backend, {"tcp"}, "MC_FORCE_TCP forces the classic Transfer "
                      "Engine onto TCP; it records no per-transport counters",
                      "MC_FORCE_TCP", environment["MC_FORCE_TCP"],
                      engine="classic", protocol=protocol)  # fmt: skip
    return _entry(backend, None, "the classic Transfer Engine discovers its "
                  "transport whatever its protocol; it records no per-transport "
                  "counters", "mooncake_protocol", protocol,
                  engine="classic")  # fmt: skip


def mooncake_engine(environment, tent_settings, extra) -> dict[str, Any]:
    """The Mooncake connector's engine: TENT when selected, else classic."""
    if _uses_tent(environment):
        return tent("Mooncake", tent_settings)
    return classic("Mooncake", environment, extra)


def _proc_address(text: str, byteorder: str = sys.byteorder):
    """An address as /proc/net/tcp{,6} prints it: each 32-bit word in the
    host's byte order."""
    import ipaddress

    raw = bytes.fromhex(text)
    words = [raw[i:i + 4] for i in range(0, len(raw), 4)]
    if byteorder == "little":
        words = [word[::-1] for word in words]
    return ipaddress.ip_address(b"".join(words))


def _listeners(byteorder: str = sys.byteorder):
    """This network namespace's listening TCP sockets as (family, address,
    port, inode), or None when neither table can be read."""
    found, readable = [], False
    for name, family in (("/proc/self/net/tcp", 4), ("/proc/self/net/tcp6", 6)):
        try:
            with open(name) as table:
                lines = list(table)[1:]
        except OSError:
            continue
        readable = True
        for line in lines:
            fields = line.split()
            if len(fields) < 10 or fields[3] != "0A":
                continue
            address, port = fields[1].rsplit(":", 1)
            found.append((family, _proc_address(address, byteorder), int(port, 16),
                          fields[9]))  # fmt: skip
    return found if readable else None


def _own_socket_inodes():
    inodes = set()
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            target = os.readlink(f"/proc/self/fd/{fd}")
            if target.startswith("socket:["):
                inodes.add(target[8:-1])
    return inodes


def _owned_listener(host: str, port: int) -> bool | None:
    """Whether the listener that serves ``host:port`` in this network namespace
    is this process's: the kernel's precedence, an exact address over a
    v4-mapped one over the IPv4 wildcard. None when it cannot be told (the
    tables unreadable, a host that is not an address, only an IPv6 wildcard,
    whose dual-stack setting is not visible, or listeners of several owners)."""
    import ipaddress

    from .collector import canonical_destination

    # the address connected to: an IPv4-mapped spelling as IPv4, a wildcard
    # as the loopback it reaches (the listeners keep their wildcard meaning)
    address = canonical_destination(host)
    if isinstance(address, str):
        return None
    try:
        listeners = _listeners()
        ours = _own_socket_inodes()
    except OSError:
        return None
    if listeners is None:
        return None
    on_port = [entry for entry in listeners if entry[2] == port]
    if address.version == 4:
        mapped = ipaddress.ip_address(f"::ffff:{address}")
        tiers = [
            [e for e in on_port if e[0] == 4 and e[1] == address],
            [e for e in on_port if e[0] == 6 and e[1] == mapped],
            [e for e in on_port if e[0] == 4 and e[1].is_unspecified],
        ]
    else:
        # an IPv6 destination: the exact address, then the IPv6 wildcard (which
        # serves IPv6 whatever its dual-stack setting)
        tiers = [[e for e in on_port if e[0] == 6 and e[1] == address],
                 [e for e in on_port if e[0] == 6 and e[1].is_unspecified]]
    wildcard6 = [e for e in on_port if e[0] == 6 and e[1].is_unspecified]
    serving = next((tier for tier in tiers if tier), None)
    if serving is None:
        # for an IPv4 destination, an IPv6 wildcard serves it only when dual
        # stack, which /proc does not show
        return None if wildcard6 else False
    owners = {entry[3] in ours for entry in serving}
    return owners.pop() if len(owners) == 1 else None


def tent_metrics_endpoint(environment) -> dict[str, Any]:
    """The metrics endpoint this process's TENT serves, resolved and validated
    as TENT does it (the collector's ``resolve_endpoint``, shared with inferred
    targets) from the live configuration, and whether this process owns the
    listener that serves it (TENT keeps running, without its endpoint, when
    another process holds the port). Unavailable, with the reason, when TENT
    serves no metrics or the configuration cannot be read."""
    from .collector import Target, resolve_endpoint

    env = {key: value for key, value in environment.items()
           if key.startswith("TENT_METRICS_")}  # fmt: skip
    host, port, source = resolve_endpoint(
        Target(id="self", env=env, mc_tent_conf=environment.get("MC_TENT_CONF")))
    if host is None:
        return {"unavailable": _bounded(source)}
    owned = _owned_listener(host, port)
    listener = {True: "owned", False: "not owned", None: "unknown"}[owned]
    return {"host": _bounded(host), "port": port, "source": source,
            "listener": listener}  # fmt: skip


def derive(
    backends, connector, environment=None, tent_settings=None, extra=None
) -> list[dict[str, Any]]:
    """One entry per backend, from this process's configuration as the backend
    starts with it (call after the connector has bound its transport). A TENT
    entry also records the metrics endpoint its TENT serves, the identity the
    summary attributes TENT's byte counters by."""
    environment = os.environ if environment is None else environment
    entries = _derive(backends, connector, environment, tent_settings, extra)
    for entry in entries:
        if entry.get("engine") == "tent":
            entry["metrics_endpoint"] = tent_metrics_endpoint(environment)
    return entries


def _derive(backends, connector, environment, tent_settings, extra):
    if connector == "mooncake":
        return [mooncake_engine(environment, tent_settings, extra)]
    entries = []
    for backend in backends or []:
        if backend == "UCX":
            entries.append(ucx(environment, (extra or {}).get("ucx_engine_config")))
        elif backend == "LIBFABRIC":
            entries.append(libfabric(environment))
        elif backend == "Mooncake" and _uses_tent(environment):
            entries.append(tent("Mooncake", tent_settings))
        elif backend == "Mooncake":
            entries.append(classic(backend, environment))
        else:
            entries.append(_entry(backend, None, "no transport derivation for "
                                  "this backend", None, None))  # fmt: skip
    return entries


def combined(entries) -> str:
    """The recorder's transport kind: a kind only when every entry resolves to
    it (``kind``); entries that resolve to different kinds are ``mixed``."""
    kinds = {entry.get("kind", "unknown") for entry in entries or []}
    if len(kinds) == 1:
        return kinds.pop()
    return "mixed" if len(kinds - {"unknown"}) > 1 else "unknown"
