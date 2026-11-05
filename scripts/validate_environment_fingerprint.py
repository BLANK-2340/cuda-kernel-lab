"""Strictly validate a saved environment fingerprint without probing tools."""

import argparse
import json
from pathlib import Path


MAX_BYTES = 64 * 1024
MAX_TEXT = 512


class FingerprintError(ValueError):
    """The fingerprint is malformed, unsafe or internally inconsistent."""


def require(condition, message):
    if not condition:
        raise FingerprintError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FingerprintError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise FingerprintError(f"non-finite JSON number: {value}")


def load_fingerprint(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(),
            "fingerprint must be a regular non-symlink file")
    require(0 < path.stat().st_size <= MAX_BYTES,
            "fingerprint size is outside the limit")
    try:
        return json.loads(path.read_text(encoding="utf-8"),
                          object_pairs_hook=unique_object,
                          parse_constant=reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise FingerprintError(f"invalid JSON fingerprint: {error}") from error


def exact_keys(value, expected, label):
    require(type(value) is dict and set(value) == set(expected),
            f"{label} has unexpected or missing fields")


def normalized_text(value, label):
    require(type(value) is str and 0 < len(value) <= MAX_TEXT,
            f"{label} must be a non-empty bounded string")
    require(" ".join(value.split()) == value,
            f"{label} must use normalized printable whitespace")
    require(all(character.isprintable() for character in value),
            f"{label} contains a control character")


def validate_compiler(value, label):
    exact_keys(value, ("available", "command", "probe_succeeded", "version"), label)
    require(type(value["available"]) is bool, f"{label} available must be boolean")
    require(type(value["probe_succeeded"]) is bool,
            f"{label} probe_succeeded must be boolean")
    normalized_text(value["command"], f"{label} command")
    version = value["version"]
    require(version is None or type(version) is str, f"{label} version must be string or null")
    if version is not None:
        normalized_text(version, f"{label} version")
    if not value["available"]:
        require(not value["probe_succeeded"] and version is None,
                f"{label} unavailable state is inconsistent")
    elif value["probe_succeeded"]:
        require(version is not None, f"{label} successful probe requires a version")
    else:
        require(version is None, f"{label} failed probe cannot report a version")


def validate(document):
    exact_keys(document, ("compilers", "operating_system", "python", "schema_version",
                          "scope"), "fingerprint")
    require(document["schema_version"] == 1, "fingerprint schema version must be 1")
    require(document["scope"] == {
        "hostname_included": False,
        "performance_claim": False,
        "timestamps_included": False,
    }, "fingerprint scope must exclude identity, time and performance claims")

    operating_system = document["operating_system"]
    exact_keys(operating_system, ("architecture", "release", "system"),
               "operating system")
    for key in ("architecture", "release", "system"):
        normalized_text(operating_system[key], f"operating system {key}")

    python = document["python"]
    exact_keys(python, ("implementation", "version"), "python")
    normalized_text(python["implementation"], "python implementation")
    normalized_text(python["version"], "python version")

    compilers = document["compilers"]
    exact_keys(compilers, ("cxx", "nvcc"), "compilers")
    validate_compiler(compilers["cxx"], "C++ compiler")
    validate_compiler(compilers["nvcc"], "NVCC compiler")
    return {
        "cxx_available": compilers["cxx"]["available"],
        "nvcc_available": compilers["nvcc"]["available"],
        "successful_probes": sum(item["probe_succeeded"] for item in compilers.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fingerprint", type=Path)
    args = parser.parse_args()
    try:
        result = validate(load_fingerprint(args.fingerprint))
    except FingerprintError as error:
        parser.exit(1, f"error: {error}\n")
    print("cxx_available={cxx} nvcc_available={nvcc} successful_probes={probes}".format(
        cxx=str(result["cxx_available"]).lower(),
        nvcc=str(result["nvcc_available"]).lower(),
        probes=result["successful_probes"]))


if __name__ == "__main__":
    main()
