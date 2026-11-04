"""Adversarial checks for the CPU evidence manifest."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/cpu-evidence-manifest.json"
VALIDATOR = ROOT / "benchmarks/validate_evidence_manifest.py"
spec = importlib.util.spec_from_file_location("validate_evidence_manifest", VALIDATOR)
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class EvidenceManifestTest(unittest.TestCase):
    def setUp(self):
        self.document = validator.load_manifest(MANIFEST)

    def test_committed_manifest_and_cli(self):
        result = validator.validate(self.document)
        self.assertEqual(result, {
            "revision": "8bdf0620b85e30d6398a0a64627ce9200c62a611",
            "records": 6,
            "processes_per_mode": 3,
            "input_hashes": 4,
        })
        process = subprocess.run([sys.executable, str(VALIDATOR), str(MANIFEST)],
                                 check=True, capture_output=True, text=True)
        self.assertEqual(process.stdout.strip(),
                         "artifact_revision=8bdf0620b85e30d6398a0a64627ce9200c62a611 "
                         "records=6 processes_per_mode=3 input_hashes=4")

    def test_duplicate_and_nonfinite_json_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, text in (("duplicate.json", '{"schema_version":1,"schema_version":1}'),
                               ("nonfinite.json", '{"value":NaN}')):
                path = Path(directory) / name
                path.write_text(text, encoding="utf-8")
                with self.subTest(name=name), self.assertRaises(validator.ManifestError):
                    validator.load_manifest(path)

    def test_hash_path_revision_and_command_tampering_are_rejected(self):
        mutations = []
        for key in ("artifact_sha256", "validator_sha256"):
            data = copy.deepcopy(self.document)
            data["evidence"][key] = "0" * 64
            mutations.append(data)
        path = copy.deepcopy(self.document)
        path["evidence"]["artifact_path"] = "../cpu-suite-20261020.json"
        mutations.append(path)
        revision = copy.deepcopy(self.document)
        revision["artifact_revision"] = "not-a-commit"
        mutations.append(revision)
        command = copy.deepcopy(self.document)
        command["evidence"]["command"].append("--skip-checks")
        mutations.append(command)
        for data in mutations:
            with self.assertRaises(validator.ManifestError):
                validator.validate(data)

    def test_scope_pending_and_schema_tampering_are_rejected(self):
        mutations = []
        scope = copy.deepcopy(self.document)
        scope["scope"]["host_specific"] = False
        mutations.append(scope)
        pending = copy.deepcopy(self.document)
        pending["pending"].pop()
        mutations.append(pending)
        extra = copy.deepcopy(self.document)
        extra["unverified"] = True
        mutations.append(extra)
        for data in mutations:
            with self.assertRaises(validator.ManifestError):
                validator.validate(data)


if __name__ == "__main__":
    unittest.main()
