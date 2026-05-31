import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_debug_tb_archive as archive  # noqa: E402


class MakeDebugTbArchiveTest(unittest.TestCase):
    def test_defaults_target_tb_rs_zip_source_package(self) -> None:
        self.assertEqual(archive.DEFAULT_OUTPUT, ROOT / "tb.rs.zip")
        self.assertEqual(archive.DEFAULT_PREFIX, "tb.rs")

    def test_required_entries_do_not_depend_on_generated_release_reports(self) -> None:
        self.assertIn("docs/offline-build.md", archive.REQUIRED_ENTRIES)
        self.assertNotIn(
            "reports/cli_parity_perf_artifacts/manifest.json",
            archive.REQUIRED_ENTRIES,
        )
        self.assertNotIn(
            "reports/perf_investigation/current_1c_diagnosis.md",
            archive.REQUIRED_ENTRIES,
        )


if __name__ == "__main__":
    unittest.main()
