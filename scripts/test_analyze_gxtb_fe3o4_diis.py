import importlib.util
import json
import pathlib
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "scripts" / "analyze_gxtb_fe3o4_diis.py"


def descriptor(values, shape):
    return {"shape": shape, "strides": [], "sha256": "unused", "values": values}


def rust_channels(values, extent):
    width = len(values) // 2
    return [
        {
            "channel": spin,
            "nrows": extent,
            "ncols": max(1, width // extent),
            "values_colmajor": values[spin * width : (spin + 1) * width],
        }
        for spin in range(2)
    ]


def released_cycle(cycle, delta=0.0):
    matrix = [1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0]
    solve = matrix.copy()
    solve[0] += delta
    output = {
        "density": descriptor(matrix, [2, 2, 2]),
        "qat": descriptor([0.1, -0.1, 0.2, -0.2], [2, 2]),
        "qsh": descriptor([0.3, -0.3, 0.4, -0.4], [2, 2]),
        "orbital_energies": descriptor([-0.5, 0.1, -0.4, 0.2], [2, 2]),
        "occupations": descriptor([1.0, 0.0, 1.0, 0.0], [2, 2]),
    }
    return [
        {
            "tag": "O9_CYCLE_CAPTURE",
            "cycle": cycle,
            "label": "post_mixer_source_state",
            "payload": {"density": descriptor(matrix, [2, 2, 2])},
        },
        {
            "tag": "O9_CYCLE_CAPTURE",
            "cycle": cycle,
            "label": "raw_pre_fock_mixer",
            "payload": {"fock": descriptor(matrix, [2, 2, 2])},
        },
        {
            "tag": "O9_CYCLE_CAPTURE",
            "cycle": cycle,
            "label": "solve_input",
            "payload": {"fock": descriptor(solve, [2, 2, 2])},
        },
        {
            "tag": "O9_CYCLE_CAPTURE",
            "cycle": cycle,
            "label": "output_state",
            "payload": output,
        },
    ]


def rust_cycle(cycle):
    matrix = [1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0]
    return {
        "event": "rust_macrocycle_trace",
        "iteration": cycle,
        "source_density": rust_channels(matrix, 2),
        "raw_fock": rust_channels(matrix, 2),
        "diis_fock": rust_channels(matrix, 2),
        "density": rust_channels(matrix, 2),
        "atomic_charges": rust_channels([0.1, -0.1, 0.2, -0.2], 2),
        "shell_charges": rust_channels([0.3, -0.3, 0.4, -0.4], 2),
        "orbital_energies": rust_channels([-0.5, 0.1, -0.4, 0.2], 2),
        "occupations": rust_channels([1.0, 0.0, 1.0, 0.0], 2),
    }


class AnalyzeFe3o4DiisTest(unittest.TestCase):
    def test_reports_first_boundary_crossing_with_channel_order_preserved(self):
        self.assertTrue(ANALYZER.is_file(), f"missing analyzer: {ANALYZER}")
        spec = importlib.util.spec_from_file_location("fe3o4_diis_analyzer", ANALYZER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        released = released_cycle(8) + released_cycle(10, delta=1.0e-4)
        rust = [rust_cycle(8), rust_cycle(10)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            released_path = tmp / "released.jsonl"
            rust_path = tmp / "rust.jsonl"
            released_path.write_text(
                "\n".join(json.dumps(record) for record in released) + "\n"
            )
            rust_path.write_text(
                "\n".join(json.dumps(record) for record in rust) + "\n"
            )
            report = module.analyze(released_path, rust_path, threshold=1.0e-6)

        self.assertEqual(report["cycles"], [8, 10])
        self.assertEqual(
            set(report["comparisons"]["8"]),
            {
                "source_density",
                "raw_fock",
                "solve_fock",
                "output_density",
                "atomic_charges",
                "shell_charges",
                "orbital_energies",
                "occupations",
            },
        )
        self.assertEqual(report["first_crossing"]["cycle"], 10)
        self.assertEqual(report["first_crossing"]["boundary"], "solve_fock")
        self.assertAlmostEqual(report["first_crossing"]["max_abs"], 1.0e-4)
        self.assertAlmostEqual(
            report["comparisons"]["10"]["solve_fock"]["max_abs"], 1.0e-4
        )
        self.assertGreater(
            report["comparisons"]["10"]["solve_fock"]["relative_l2"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
