"""Adversarial tests for saved environment fingerprint validation."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "scripts/validate_environment_fingerprint.py"
spec = importlib.util.spec_from_file_location("validate_environment_fingerprint", VALIDATOR)
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


def valid_document():
    return {
        "compilers": {
            "cxx": {"available": True, "command": "g++", "probe_succeeded": True,
                    "version": "g++ 13.3.0"},
            "nvcc": {"available": False, "command": "nvcc", "probe_succeeded": False,
                     "version": None},
        },
        "operating_system": {"architecture": "x86_64", "release": "6.18.57",
                             "system": "Linux"},
        "python": {"implementation": "CPython", "version": "3.12.14"},
        "schema_version": 1,
        "scope": {"hostname_included": False, "performance_claim": False,
                  "timestamps_included": False},
    }


class EnvironmentFingerprintValidationTest(unittest.TestCase):
    def test_valid_document_and_cli(self):
        document = valid_document()
        self.assertEqual(validator.validate(document), {
            "cxx_available": True,
            "nvcc_available": False,
            "successful_probes": 1,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fingerprint.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            process = subprocess.run([sys.executable, str(VALIDATOR), str(path)],
                                     check=True, capture_output=True, text=True)
            self.assertEqual(process.stdout.strip(),
                             "cxx_available=true nvcc_available=false successful_probes=1")

    def test_duplicate_nonfinite_oversized_and_symlink_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = {
                "duplicate.json": '{"schema_version":1,"schema_version":1}',
                "nonfinite.json": '{"value":NaN}',
                "oversized.json": " " * (validator.MAX_BYTES + 1),
            }
            for name, content in invalid.items():
                path = root / name
                path.write_text(content, encoding="utf-8")
                with self.subTest(name=name), self.assertRaises(validator.FingerprintError):
                    validator.load_fingerprint(path)
            target = root / "target.json"
            target.write_text(json.dumps(valid_document()), encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(target)
            with self.assertRaises(validator.FingerprintError):
                validator.load_fingerprint(link)

    def test_compiler_state_invariants_are_enforced(self):
        mutations = []
        unavailable_success = valid_document()
        unavailable_success["compilers"]["nvcc"]["probe_succeeded"] = True
        mutations.append(unavailable_success)
        failed_version = valid_document()
        failed_version["compilers"]["nvcc"].update(available=True, version="nvcc 12.1")
        mutations.append(failed_version)
        success_without_version = valid_document()
        success_without_version["compilers"]["cxx"]["version"] = None
        mutations.append(success_without_version)
        for document in mutations:
            with self.assertRaises(validator.FingerprintError):
                validator.validate(document)

    def test_schema_scope_types_and_extra_fields_are_rejected(self):
        mutations = []
        schema = valid_document()
        schema["schema_version"] = 2
        mutations.append(schema)
        scope = valid_document()
        scope["scope"]["performance_claim"] = True
        mutations.append(scope)
        boolean = valid_document()
        boolean["compilers"]["cxx"]["available"] = 1
        mutations.append(boolean)
        extra = valid_document()
        extra["hostname"] = "private-host"
        mutations.append(extra)
        for document in mutations:
            with self.assertRaises(validator.FingerprintError):
                validator.validate(document)

    def test_unbounded_or_non_normalized_text_is_rejected(self):
        mutations = []
        whitespace = valid_document()
        whitespace["python"]["version"] = " 3.12.14"
        mutations.append(whitespace)
        control = valid_document()
        control["operating_system"]["system"] = "Linux\nHost"
        mutations.append(control)
        oversized = valid_document()
        oversized["compilers"]["cxx"]["command"] = "x" * (validator.MAX_TEXT + 1)
        mutations.append(oversized)
        for document in mutations:
            with self.assertRaises(validator.FingerprintError):
                validator.validate(document)


if __name__ == "__main__":
    unittest.main()
