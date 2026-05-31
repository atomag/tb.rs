import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_tblite_fixture_parity import (  # noqa: E402
    CLI_CASES,
    UNSUPPORTED_CLI_CASES,
    fortran_args_for,
    rust_args_for,
)


class TbliteFixtureParityRunnerTest(unittest.TestCase):
    def test_ceh_guess_cli_fixture_is_supported_and_uses_ceh_guess(self) -> None:
        labels = {str(case["label"]) for case in CLI_CASES}
        self.assertIn("cli/02b-gfn2xtb-ceh-guess", labels)
        self.assertNotIn(
            "cli/02b-gfn2xtb-ceh-guess",
            {str(case["label"]) for case in UNSUPPORTED_CLI_CASES},
        )

        case = next(
            case
            for case in CLI_CASES
            if str(case["label"]) == "cli/02b-gfn2xtb-ceh-guess"
        )
        self.assertEqual(case["guess"], "ceh")
        self.assertIn("--guess", rust_args_for(case, 1.0e-3))
        self.assertIn("ceh", rust_args_for(case, 1.0e-3))
        fortran_args = fortran_args_for(
            case,
            pathlib.Path("out.json"),
            pathlib.Path("out.grad"),
            1.0e-3,
        )
        self.assertIn("--guess", fortran_args)
        self.assertIn("ceh", fortran_args)


if __name__ == "__main__":
    unittest.main()
