#!/usr/bin/env python3
"""Tests for generated g-xTB Rust reference artifacts."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "generate_gxtb_rust_refs.py"


def load_module():
    spec = importlib.util.spec_from_file_location("generate_gxtb_rust_refs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GenerateGxtbRustRefsTests(unittest.TestCase):
    def test_finds_nested_revng_source_by_slice_label(self) -> None:
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "per_function" / "qvszp_get_qeff.emit-c" / "0x412f10:Code_x86_64.revng.c"
            source.parent.mkdir(parents=True)
            source.write_text("helper_addsd_wrapper();\n", encoding="utf-8")
            json_path = root / "slices" / "qvszp_get_qeff.slice.json"
            json_path.parent.mkdir()
            json_path.write_text("{}", encoding="utf-8")

            self.assertEqual(module.find_source_path(json_path, root / "per_function"), source)


if __name__ == "__main__":
    unittest.main()
