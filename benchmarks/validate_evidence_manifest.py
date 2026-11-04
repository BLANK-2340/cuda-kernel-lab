"""Validate the CPU evidence manifest and its referenced benchmark artifact."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 64 * 1024
EXPECTED_COMMAND = [
    "python3", "-W", "error", "benchmarks/validate_cpu_suite.py",
    "benchmarks/cpu-suite-20261020.json",
]
EXPECTED_PENDING = [
    "nvcc compilation",
    "compute-sanitizer",
    "actual GPU correctness",
    "GPU performance measurements",
]


class ManifestError(ValueError):
    """The manifest is unsafe, malformed, stale or internally inconsistent."""


def require(condition, message):
    if not condition:
        raise ManifestError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ManifestError(f"non-finite JSON number: {value}")


def load_manifest(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(),
            "manifest must be a regular non-symlink file")
    require(0 < path.stat().st_size <= MAX_BYTES, "manifest size is outside the limit")
    try:
        return json.loads(path.read_text(encoding="utf-8"),
                          object_pairs_hook=unique_object,
                          parse_constant=reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ManifestError(f"invalid JSON manifest: {error}") from error


def exact_keys(value, expected, label):
    require(type(value) is dict and set(value) == set(expected),
            f"{label} has unexpected or missing fields")


def safe_path(value, expected, label):
    require(value == expected, f"{label} must identify {expected}")
    path = PurePosixPath(value)
    require(not path.is_absolute() and ".." not in path.parts and "." not in path.parts,
            f"{label} must be normalized and repository-relative")
    return ROOT.joinpath(*path.parts)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256(value, label):
    require(type(value) is str and len(value) == 64 and
            all(character in "0123456789abcdef" for character in value),
            f"{label} must be a lowercase SHA-256 digest")


def load_evidence_validator(path):
    spec = importlib.util.spec_from_file_location("manifest_cpu_suite_validator", path)
    require(spec is not None and spec.loader is not None, "evidence validator cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate(document):
    exact_keys(document, ("artifact_revision", "evidence", "pending", "schema_version", "scope"),
               "manifest")
    require(document["schema_version"] == 1, "manifest schema version must be 1")
    revision = document["artifact_revision"]
    require(type(revision) is str and len(revision) == 40 and
            all(character in "0123456789abcdef" for character in revision),
            "artifact revision must be a lowercase commit SHA")

    evidence = document["evidence"]
    exact_keys(evidence, ("artifact_path", "artifact_sha256", "command",
                          "validator_path", "validator_sha256"), "evidence")
    artifact = safe_path(evidence["artifact_path"], "benchmarks/cpu-suite-20261020.json",
                         "artifact path")
    validator = safe_path(evidence["validator_path"], "benchmarks/validate_cpu_suite.py",
                          "validator path")
    require(artifact.is_file() and not artifact.is_symlink(), "evidence artifact is missing")
    require(validator.is_file() and not validator.is_symlink(), "evidence validator is missing")
    for key, path in (("artifact_sha256", artifact), ("validator_sha256", validator)):
        sha256(evidence[key], key)
        require(evidence[key] == digest(path), f"{key} does not match repository content")
    require(evidence["command"] == EXPECTED_COMMAND, "validation command is not canonical")

    scope = document["scope"]
    exact_keys(scope, ("host_specific", "modes", "processes_per_mode", "runtime",
                       "timing_boundaries"), "scope")
    require(scope == {
        "host_specific": True,
        "modes": ["allocating", "preallocated"],
        "processes_per_mode": 3,
        "runtime": "cpu",
        "timing_boundaries": "mode-specific; ratios are not kernel speedups",
    }, "manifest scope does not match the recorded evidence")
    require(document["pending"] == EXPECTED_PENDING,
            "pending validation list is incomplete or reordered")

    module = load_evidence_validator(validator)
    try:
        result = module.validate(module.load_artifact(artifact))
    except (OSError, ValueError) as error:
        raise ManifestError(f"referenced CPU evidence is invalid: {error}") from error
    require(result == {"records": 6, "processes_per_mode": 3, "input_hashes": 4},
            "referenced evidence summary is unexpected")
    return {"revision": revision, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        result = validate(load_manifest(args.manifest))
    except ManifestError as error:
        parser.exit(1, f"error: {error}\n")
    print("artifact_revision={revision} records={records} "
          "processes_per_mode={processes_per_mode} input_hashes={input_hashes}".format(**result))


if __name__ == "__main__":
    main()
