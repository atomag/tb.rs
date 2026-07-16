import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
CAPTURE = (
    ROOT
    / "var"
    / "gxtb_recovery"
    / "o12_periodic"
    / "capture_fe3o4_diis_A.gdb"
)


class Fe3o4DiisCaptureContractTest(unittest.TestCase):
    def test_released_A_capture_pins_focused_cycle_boundaries(self):
        self.assertTrue(CAPTURE.is_file(), f"missing focused capture: {CAPTURE}")
        source = CAPTURE.read_text()

        required_environment = [
            "O12_FE3O4_CAPTURE_PATH",
            "O12_FE3O4_CAPTURE_CYCLES",
            "O12_FE3O4_CAPTURE_MAX_CYCLES",
        ]
        for name in required_environment:
            self.assertIn(name, source)

        required_boundaries = {
            "source_state": "break *0x1223c30",
            "post_mixer_source_state": "break *0x1224368",
            "raw_pre_fock_mixer": "break *0x1224635",
            "solve_input": "break *0x1212da0",
            "output_state": "break *0x12247b9",
            "convergence_mixer_error": "break *0x1227d73",
            "convergence": "break *0x1227de1",
        }
        for label, boundary in required_boundaries.items():
            self.assertIn(f'emit("{label}"', source)
            self.assertIn(boundary, source)

        self.assertIn("o12postmixersourcestate $r12", source)
        self.assertIn("o12rawprefockmixer $r12", source)
        self.assertIn("o12outputstate $r12", source)
        self.assertIn('parse_and_eval("$r15")', source)
        self.assertIn('emit("diis_gram"', source)
        self.assertIn('emit("diis_factor"', source)
        self.assertIn('emit("diis_solution"', source)
        self.assertIn("break *0x1d5dee2", source)
        self.assertIn("break *0x1d5dee7", source)
        self.assertIn("break *0x1d5df1d", source)
        self.assertIn("$rsp+0x50", source)
        self.assertIn("$rsp+0x100", source)
        self.assertIn("$rsp+0x160", source)
        self.assertNotIn("0x1222a60", source)
        self.assertNotIn("0x1223180", source)
        self.assertNotIn("0x122344f", source)
        self.assertNotIn("0x12235ee", source)


if __name__ == "__main__":
    unittest.main()
