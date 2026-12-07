"""Validate the clean-checkout reproducibility receipt."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 64 * 1024
EXPECTED_COMMAND = ["./scripts/verify_showcase.sh"]
EXPECTED_INVENTORY = {
    "cpp_debug_tests": ["matmul", "preallocated"],
    "cpp_release_tests": ["reference", "reduction", "matmul", "benchmark", "preallocated"],
    "cpp_sanitizer_tests": ["reference", "reduction", "matmul", "benchmark", "preallocated"],
    "demo": "examples/cpu_demo.cpp",
    "python_tests": [
        "tests/cpu_benchmark_cli_test.py",
        "tests/cpu_suite_test.py",
        "tests/cpu_suite_artifact_test.py",
        "tests/evidence_manifest_test.py",
        "tests/reproducibility_receipt_test.py",
        "tests/environment_fingerprint_test.py",
        "tests/environment_fingerprint_validation_test.py",
    ],
    "standalone_validators": [
        "benchmarks/validate_cpu_suite.py",
        "benchmarks/validate_evidence_manifest.py",
        "scripts/validate_reproducibility_receipt.py",
        "scripts/validate_environment_fingerprint.py",
    ],
    "metadata_commands": ["scripts/environment_fingerprint.py"],
    "bytecode_roots": ["benchmarks", "scripts", "tests"],
}
EXPECTED_PENDING = [
    "nvcc compilation",
    "compute-sanitizer",
    "actual GPU correctness",
    "GPU performance measurements",
]


class ReceiptError(ValueError):
    """The receipt is malformed, unsafe, stale or inconsistent."""


def require(condition, message):
    if not condition:
        raise ReceiptError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ReceiptError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ReceiptError(f"non-finite JSON number: {value}")


def load_receipt(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(),
            "receipt must be a regular non-symlink file")
    require(0 < path.stat().st_size <= MAX_BYTES, "receipt size is outside the limit")
    try:
        return json.loads(path.read_text(encoding="utf-8"),
                          object_pairs_hook=unique_object,
                          parse_constant=reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ReceiptError(f"invalid JSON receipt: {error}") from error


def exact_keys(value, expected, label):
    require(type(value) is dict and set(value) == set(expected),
            f"{label} has unexpected or missing fields")


def safe_file(value, expected, label):
    require(value == expected, f"{label} must identify {expected}")
    path = PurePosixPath(value)
    require(not path.is_absolute() and ".." not in path.parts and "." not in path.parts,
            f"{label} must be normalized and repository-relative")
    resolved = ROOT.joinpath(*path.parts)
    require(resolved.is_file() and not resolved.is_symlink(), f"{label} is missing")
    return resolved


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid_digest(value, label):
    require(type(value) is str and len(value) == 64 and
            all(character in "0123456789abcdef" for character in value),
            f"{label} must be a lowercase SHA-256 digest")


def validate(document):
    exact_keys(document, ("command", "evidence_manifest", "inventory", "pending",
                          "schema_version", "scope", "verifier"), "receipt")
    require(document["schema_version"] == 1, "receipt schema version must be 1")
    require(document["command"] == EXPECTED_COMMAND, "receipt command is not canonical")
    require(document["scope"] == {
        "benchmark_measurements_included": False,
        "clean_committed_archive": True,
        "repository": "BLANK-2340/cuda-kernel-lab",
        "runtime": "cpu",
    }, "receipt scope is unexpected")
    require(document["inventory"] == EXPECTED_INVENTORY,
            "receipt verification inventory is stale or reordered")
    require(document["pending"] == EXPECTED_PENDING,
            "pending validation list is incomplete or reordered")

    verifier = document["verifier"]
    evidence = document["evidence_manifest"]
    exact_keys(verifier, ("path", "sha256"), "verifier")
    exact_keys(evidence, ("path", "sha256"), "evidence manifest")
    verifier_path = safe_file(verifier["path"], "scripts/verify_showcase.sh", "verifier path")
    evidence_path = safe_file(evidence["path"], "benchmarks/cpu-evidence-manifest.json",
                              "evidence manifest path")
    for item, path, label in ((verifier, verifier_path, "verifier sha256"),
                              (evidence, evidence_path, "evidence manifest sha256")):
        valid_digest(item["sha256"], label)
        require(item["sha256"] == digest(path), f"{label} does not match repository content")

    script = verifier_path.read_text(encoding="utf-8")
    require("test_names=(reference reduction matmul benchmark preallocated)" in script,
            "verifier C++ inventory has drifted")
    require('debug_names=(matmul preallocated)' in script and
            'timeout 10 "$archive_root/build/${name}_debug"' in script,
            "bounded debug regression inventory has drifted")
    require(script.count(EXPECTED_INVENTORY["demo"]) == 1,
            "verifier demo inventory has drifted")
    for path in EXPECTED_INVENTORY["python_tests"]:
        require(script.count(path) == 1, f"verifier must invoke {path} exactly once")
    for path in EXPECTED_INVENTORY["standalone_validators"]:
        require(script.count(path) == 1, f"verifier must invoke {path} exactly once")
    for path in EXPECTED_INVENTORY["metadata_commands"]:
        require(script.count(path) == 2, f"verifier must invoke {path} exactly twice")
    require("python3 -m compileall -q benchmarks scripts tests" in script,
            "verifier bytecode inventory has drifted")
    return {
        "release_cpp_tests": len(EXPECTED_INVENTORY["cpp_release_tests"]),
        "sanitizer_cpp_tests": len(EXPECTED_INVENTORY["cpp_sanitizer_tests"]),
        "python_tests": len(EXPECTED_INVENTORY["python_tests"]),
        "standalone_validators": len(EXPECTED_INVENTORY["standalone_validators"]),
        "metadata_commands": len(EXPECTED_INVENTORY["metadata_commands"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        result = validate(load_receipt(args.receipt))
    except ReceiptError as error:
        parser.exit(1, f"error: {error}\n")
    print("release_cpp_tests={release_cpp_tests} sanitizer_cpp_tests={sanitizer_cpp_tests} "
          "python_tests={python_tests} standalone_validators={standalone_validators} "
          "metadata_commands={metadata_commands}".format(
              **result))


if __name__ == "__main__":
    main()
