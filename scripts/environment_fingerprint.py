"""Emit deterministic build-environment metadata without performance claims."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def require_tool_name(value, label):
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError(f"{label} must be a non-empty executable name")
    return value


def normalize_version(output):
    for line in output.splitlines():
        normalized = " ".join(line.split())
        if normalized:
            return normalized
    return None


def probe_tool(command, arguments, locator=shutil.which, runner=subprocess.run):
    command = require_tool_name(command, "tool")
    resolved = locator(command)
    if resolved is None:
        return {
            "available": False,
            "command": command,
            "probe_succeeded": False,
            "version": None,
        }
    try:
        process = runner([resolved, *arguments], capture_output=True, text=True,
                         timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {
            "available": True,
            "command": command,
            "probe_succeeded": False,
            "version": None,
        }
    output = process.stdout if process.stdout.strip() else process.stderr
    return {
        "available": True,
        "command": command,
        "probe_succeeded": process.returncode == 0,
        "version": normalize_version(output) if process.returncode == 0 else None,
    }


def build_fingerprint(cxx="g++", nvcc="nvcc", system=platform.system,
                      release=platform.release, machine=platform.machine,
                      python_implementation=platform.python_implementation,
                      python_version=platform.python_version, probe=probe_tool):
    return {
        "compilers": {
            "cxx": probe(require_tool_name(cxx, "C++ compiler"), ["--version"]),
            "nvcc": probe(require_tool_name(nvcc, "NVCC compiler"), ["--version"]),
        },
        "operating_system": {
            "architecture": machine(),
            "release": release(),
            "system": system(),
        },
        "python": {
            "implementation": python_implementation(),
            "version": python_version(),
        },
        "schema_version": 1,
        "scope": {
            "hostname_included": False,
            "performance_claim": False,
            "timestamps_included": False,
        },
    }


def encode(document):
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_output(text, output, overwrite=False):
    if output is None:
        sys.stdout.write(text)
        return
    path = Path(output)
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}")
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"),
                        help="C++ compiler executable name (default: CXX or g++)")
    parser.add_argument("--nvcc", default="nvcc", help="NVCC executable name")
    parser.add_argument("--output", type=Path, help="write JSON to a new file")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing output file")
    args = parser.parse_args()
    try:
        document = build_fingerprint(args.cxx, args.nvcc)
        write_output(encode(document), args.output, args.overwrite)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
