#!/usr/bin/env python3
"""Run the maintained reversed-order PBC protocol with repair-local evidence."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "benchmarks/gpu-pbc-20260911/run.py"


def main():
    spec = importlib.util.spec_from_file_location("pbc_protocol", PROTOCOL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load benchmark protocol: {PROTOCOL}")
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    protocol.HERE = Path(__file__).resolve().parent
    protocol.main()


if __name__ == "__main__":
    main()
