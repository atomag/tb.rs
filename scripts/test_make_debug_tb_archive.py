import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_debug_tb_archive as archive  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "debug-tb-package.yml"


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


class DebugTbPackageWorkflowTest(unittest.TestCase):
    def test_source_package_is_uploaded_before_validation_can_fail(self) -> None:
        workflow = WORKFLOW.read_text()

        first_failure_prone_step = min(
            workflow.index("Validate archive contents"),
            workflow.index("Verify packaged source compiles offline"),
            workflow.index("Run packaged GFN2 convergence regression"),
        )

        self.assertLess(workflow.index("Record checksum"), first_failure_prone_step)
        self.assertLess(
            workflow.index("Upload source package"),
            first_failure_prone_step,
            "tb.rs.zip must be uploaded before offline validation/test steps can fail",
        )

    def test_offline_validation_runs_from_uploaded_artifact(self) -> None:
        workflow = WORKFLOW.read_text()

        self.assertIn("  validate:", workflow)
        self.assertIn("needs: package", workflow)
        self.assertIn("actions/download-artifact@v4", workflow)

        package_start = workflow.index("  package:")
        validate_start = workflow.index("  validate:")
        package_job = workflow[package_start:validate_start]

        self.assertNotIn("cargo build --workspace", package_job)
        self.assertNotIn("cargo test -p tblite", package_job)


if __name__ == "__main__":
    unittest.main()
