# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""List, and recover, the rings unsaved captures left in the shared directory.

A capture that was not saved (its writer was killed or failed, the server was
force-killed) keeps its ring so that its records are not lost. This command
writes each one whose recording process has exited to its capture's own output
directory and removes the ring.

    python -m vllm.kv_profiling.recover [--shared-dir /dev/shm] [--list]
"""

import json
import sys
from pathlib import Path

from .sink import ALIVE, EXITED, WriterRefused, producer_state, writer_main

PREFIX = "kvprof-"


def leftover(shared_dir) -> list[dict]:
    """The rings in ``shared_dir``: each one's directory, size, capture
    identity, recorded output directory and its producer's state (``alive``
    is a capture in progress, never a leftover)."""
    found = []
    for directory in sorted(Path(shared_dir).glob(f"{PREFIX}*")):
        entry = {"ring_dir": str(directory), "bytes": None, "state": "unreadable"}
        try:
            metadata = json.loads((directory / "metadata.json").read_text())
            entry["bytes"] = (directory / "ring").stat().st_size
            entry.update(
                run_id=metadata.get("run_id"),
                process_id=metadata.get("process_id"),
                role=(metadata.get("context") or {}).get("role"),
                state=producer_state(metadata),
            )
            entry["output_dir"] = json.loads(
                (directory / "capture.json").read_text()
            ).get("output_dir")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        found.append(entry)
    return found


def stale(shared_dir) -> list[dict]:
    """The leftover rings whose producer has exited."""
    return [entry for entry in leftover(shared_dir) if entry["state"] == EXITED]


def recover(entry: dict, batch_records: int = 256) -> dict:
    """Write one exited producer's ring to its capture's output directory. The
    writer removes the ring once the capture is saved."""
    result = dict(entry)
    if entry["state"] != EXITED or not entry.get("output_dir"):
        result["recovered"] = False
        return result
    try:
        writer_main(entry["ring_dir"], entry["output_dir"], "background", batch_records)
    except WriterRefused as refused:
        result.update(recovered=False, error=str(refused))
        return result
    result["recovered"] = not Path(entry["ring_dir"]).exists()
    return result


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shared-dir", default="/dev/shm")
    parser.add_argument(
        "--list", action="store_true", help="list the rings, recover none"
    )
    args = parser.parse_args(argv)
    left = 0
    for entry in leftover(args.shared_dir):
        if entry["state"] == ALIVE:
            continue  # a capture in progress
        if not args.list:
            entry = recover(entry)
        left += not entry.get("recovered", False)
        print(json.dumps(entry, sort_keys=True))
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
