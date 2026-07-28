import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_cli_parity_perf_matrix import ONE_CORE_ENV, parse_max_rss_mib  # noqa: E402


class CliParityPerfMatrixTest(unittest.TestCase):
    def test_one_core_env_uses_global_tb_threads(self) -> None:
        self.assertEqual(ONE_CORE_ENV["TB_THREADS"], "1")
        self.assertNotIn("TB_H0_THREADS", ONE_CORE_ENV)
        self.assertNotIn("RAYON" + "_NUM_THREADS", ONE_CORE_ENV)

    def test_parse_max_rss_accepts_indented_gnu_time_output(self) -> None:
        stderr = "\tMaximum resident set size (kbytes): 2048\n"

        self.assertEqual(parse_max_rss_mib(stderr), 2.0)


if __name__ == "__main__":
    unittest.main()
