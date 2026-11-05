"""Adversarial checks for the reproducibility receipt."""

import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "verification/reproducibility-receipt.json"
VALIDATOR = ROOT / "scripts/validate_reproducibility_receipt.py"
spec = importlib.util.spec_from_file_location("validate_reproducibility_receipt", VALIDATOR)
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class ReproducibilityReceiptTest(unittest.TestCase):
    def setUp(self):
        self.document = validator.load_receipt(RECEIPT)

    def test_committed_receipt_and_cli(self):
        self.assertEqual(validator.validate(self.document), {
            "release_cpp_tests": 5,
            "sanitizer_cpp_tests": 5,
            "python_tests": 7,
            "standalone_validators": 4,
            "metadata_commands": 1,
        })
        process = subprocess.run([sys.executable, str(VALIDATOR), str(RECEIPT)],
                                 check=True, capture_output=True, text=True)
        self.assertEqual(process.stdout.strip(),
                         "release_cpp_tests=5 sanitizer_cpp_tests=5 "
                         "python_tests=7 standalone_validators=4 metadata_commands=1")

    def test_duplicate_and_nonfinite_json_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, text in (("duplicate.json", '{"schema_version":1,"schema_version":1}'),
                               ("nonfinite.json", '{"value":NaN}')):
                path = Path(directory) / name
                path.write_text(text, encoding="utf-8")
                with self.subTest(name=name), self.assertRaises(validator.ReceiptError):
                    validator.load_receipt(path)

    def test_path_hash_and_command_tampering_are_rejected(self):
        mutations = []
        path = copy.deepcopy(self.document)
        path["verifier"]["path"] = "../verify_showcase.sh"
        mutations.append(path)
        for section in ("verifier", "evidence_manifest"):
            data = copy.deepcopy(self.document)
            data[section]["sha256"] = "0" * 64
            mutations.append(data)
        command = copy.deepcopy(self.document)
        command["command"].append("--skip-checks")
        mutations.append(command)
        for data in mutations:
            with self.assertRaises(validator.ReceiptError):
                validator.validate(data)

    def test_inventory_scope_pending_and_schema_tampering_are_rejected(self):
        mutations = []
        inventory = copy.deepcopy(self.document)
        inventory["inventory"]["cpp_release_tests"].pop()
        mutations.append(inventory)
        scope = copy.deepcopy(self.document)
        scope["scope"]["benchmark_measurements_included"] = True
        mutations.append(scope)
        pending = copy.deepcopy(self.document)
        pending["pending"].pop()
        mutations.append(pending)
        extra = copy.deepcopy(self.document)
        extra["unverified"] = True
        mutations.append(extra)
        for data in mutations:
            with self.assertRaises(validator.ReceiptError):
                validator.validate(data)


if __name__ == "__main__":
    unittest.main()
