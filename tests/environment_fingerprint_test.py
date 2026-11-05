"""Tests for deterministic environment fingerprinting."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/environment_fingerprint.py"
spec = importlib.util.spec_from_file_location("environment_fingerprint", SCRIPT)
fingerprint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fingerprint)


class Result:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class EnvironmentFingerprintTest(unittest.TestCase):
    def test_normalized_deterministic_document(self):
        calls = []

        def probe(command, arguments):
            calls.append((command, arguments))
            return {"available": True, "command": command,
                    "probe_succeeded": True, "version": f"{command} 1.2"}

        kwargs = {
            "system": lambda: "TestOS",
            "release": lambda: "1.0",
            "machine": lambda: "test64",
            "python_implementation": lambda: "CPython",
            "python_version": lambda: "3.12.0",
            "probe": probe,
        }
        first = fingerprint.build_fingerprint("c++", "cuda-cc", **kwargs)
        second = fingerprint.build_fingerprint("c++", "cuda-cc", **kwargs)
        self.assertEqual(fingerprint.encode(first), fingerprint.encode(second))
        self.assertEqual(first["scope"], {
            "hostname_included": False,
            "performance_claim": False,
            "timestamps_included": False,
        })
        self.assertEqual(calls[:2], [("c++", ["--version"]),
                                    ("cuda-cc", ["--version"])])

    def test_probe_normalizes_first_nonempty_line_without_exposing_path(self):
        def runner(command, **kwargs):
            self.assertEqual(command, ["/tools/g++", "--version"])
            self.assertEqual(kwargs["timeout"], 5)
            return Result(stdout="\n  GCC   13.3.0  \nCopyright\n")

        result = fingerprint.probe_tool("g++", ["--version"],
                                        locator=lambda _: "/tools/g++", runner=runner)
        self.assertEqual(result, {
            "available": True,
            "command": "g++",
            "probe_succeeded": True,
            "version": "GCC 13.3.0",
        })
        self.assertNotIn("/tools", fingerprint.encode(result))

    def test_missing_failed_and_timed_out_tools_are_explicit(self):
        missing = fingerprint.probe_tool("missing", ["--version"], locator=lambda _: None)
        self.assertEqual(missing, {"available": False, "command": "missing",
                                   "probe_succeeded": False, "version": None})
        failed = fingerprint.probe_tool("bad", ["--version"], locator=lambda _: "/bad",
                                        runner=lambda *args, **kwargs: Result(2, stderr="bad"))
        self.assertTrue(failed["available"])
        self.assertFalse(failed["probe_succeeded"])
        self.assertIsNone(failed["version"])

        def timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 5)

        timed_out = fingerprint.probe_tool("slow", ["--version"],
                                           locator=lambda _: "/slow", runner=timeout)
        self.assertTrue(timed_out["available"])
        self.assertFalse(timed_out["probe_succeeded"])

    def test_cli_is_byte_repeatable_and_schema_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.json"
            second = Path(directory) / "second.json"
            command = [sys.executable, "-W", "error", str(SCRIPT),
                       "--cxx", "g++", "--nvcc", "definitely-missing-nvcc"]
            subprocess.run([*command, "--output", str(first)], check=True)
            subprocess.run([*command, "--output", str(second)], check=True)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            document = json.loads(first.read_text(encoding="utf-8"))
            self.assertEqual(document["schema_version"], 1)
            self.assertFalse(document["scope"]["performance_claim"])
            self.assertFalse(document["compilers"]["nvcc"]["available"])

    def test_cli_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fingerprint.json"
            output.write_text("sentinel", encoding="utf-8")
            process = subprocess.run([sys.executable, str(SCRIPT), "--output", str(output)],
                                     capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), "sentinel")


if __name__ == "__main__":
    unittest.main()
