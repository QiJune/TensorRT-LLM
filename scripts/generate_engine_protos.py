#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate or check the Python bindings of the engine contract.

The bindings of tensorrt_llm/contracts/engine/v1/engine.proto, engine_pb2.py and its stub, are
checked in beside it. They are generated with the protoc toolchain pinned in
requirements-build-openengine.txt; ``--check`` fails when the checked-in files differ from what
that toolchain generates.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Compiled under its repository path, which names it in protobuf's descriptor pool and names the
# generated module: another engine.proto in the same process does not collide with it.
PROTO = Path("tensorrt_llm/contracts/engine/v1/engine.proto")
OUTPUTS = ("engine_pb2.py", "engine_pb2.pyi")
TOOLCHAIN = ROOT / "requirements-build-openengine.txt"
HEADER = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
    "All rights reserved.\n"
    "# SPDX-License-Identifier: Apache-2.0\n\n"
)


def _check_toolchain() -> None:
    pins = {}
    for line in TOOLCHAIN.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([0-9.]+)", line.strip())
        if match:
            pins[match.group(1).lower()] = match.group(2)
    for dist in ("grpcio-tools", "protobuf"):
        installed = importlib.metadata.version(dist)
        if installed != pins[dist]:
            raise SystemExit(
                f"{dist} {installed} is installed; generate with {dist}=={pins[dist]} "
                f"({TOOLCHAIN.name})"
            )


def _generate() -> dict[str, str]:
    """The generated files' contents, by name."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "grpc_tools.protoc",
                f"-I{ROOT}",
                f"--python_out={tmp}",
                f"--pyi_out={tmp}",
                str(ROOT / PROTO),
            ],
            check=True,
        )
        return {
            name: HEADER + (Path(tmp) / PROTO.parent / name).read_text(encoding="utf-8")
            for name in OUTPUTS
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the checked-in bindings differ from freshly generated ones",
    )
    args = parser.parse_args(argv)
    _check_toolchain()
    generated = _generate()
    target = ROOT / PROTO.parent
    if not args.check:
        for name, text in generated.items():
            (target / name).write_text(text, encoding="utf-8")
        return 0
    stale = [
        name
        for name, text in generated.items()
        if not (target / name).is_file() or (target / name).read_text(encoding="utf-8") != text
    ]
    if stale:
        print(
            f"Stale engine contract bindings in {PROTO.parent}: {', '.join(stale)}. "
            f"Run: python {Path(__file__).relative_to(ROOT)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
