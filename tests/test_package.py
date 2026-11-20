"""Package metadata and import checks."""

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest

import tilescout


ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_package_version_matches_metadata(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(tilescout.__version__, metadata["project"]["version"])

    def test_import_does_not_require_optional_modules(self):
        code = """
import sys
import tilescout
import tilescout.costmodel
assert not any(name.split('.')[0] in {'torch', 'triton', 'pybind11', 'numpy'}
               for name in sys.modules)
assert 'tilescout.costmodel._native' not in sys.modules
"""
        environment = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_python_files_parse(self):
        for directory in ("src", "scripts", "tests"):
            for path in sorted((ROOT / directory).rglob("*.py")):
                with self.subTest(path=str(path.relative_to(ROOT))):
                    ast.parse(path.read_text(), filename=str(path))

    def test_example_configs_parse_and_leave_coefficients_unknown(self):
        for path in sorted((ROOT / "configs").glob("*.json")):
            with self.subTest(path=path.name):
                self.assertIsInstance(json.loads(path.read_text()), dict)

        hardware = json.loads((ROOT / "configs/hardware.json").read_text())
        self.assertEqual(hardware["scratchpad_budget_bytes"], 48 * 1024)
        for field in (
            "effective_bandwidth_bytes_per_second",
            "effective_compute_flops_per_second",
            "launch_overhead_seconds",
        ):
            self.assertIsNone(hardware[field])

    def test_package_components_exist(self):
        for component in (
            "kernels", "space", "legality", "costmodel", "bench", "cache",
            "integrations", "profiling",
        ):
            with self.subTest(component=component):
                self.assertTrue((ROOT / "src/tilescout" / component / "__init__.py").is_file())


if __name__ == "__main__":
    unittest.main()
