import pathlib
import sys
import tempfile
import unittest
from unittest import mock
import zipfile


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_debug_tb_archive as archive  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "debug-tb-package.yml"


class MakeDebugTbArchiveTest(unittest.TestCase):
    def test_defaults_target_tb_rs_zip_source_package(self) -> None:
        self.assertEqual(archive.DEFAULT_OUTPUT, ROOT / "release" / "tb.rs.zip")
        self.assertEqual(archive.DEFAULT_PREFIX, "tb.rs")

    def test_required_entries_do_not_depend_on_non_build_artifacts(self) -> None:
        self.assertNotIn("docs/offline-build.md", archive.REQUIRED_ENTRIES)
        self.assertNotIn("papers/gxtb-paper.pdf", archive.REQUIRED_ENTRIES)
        self.assertNotIn("ref/tblite/README.md", archive.REQUIRED_ENTRIES)
        self.assertNotIn(
            "reports/cli_parity_perf_artifacts/manifest.json",
            archive.REQUIRED_ENTRIES,
        )
        self.assertNotIn(
            "reports/perf_investigation/current_1c_diagnosis.md",
            archive.REQUIRED_ENTRIES,
        )

    def test_minimal_archive_keeps_only_production_build_and_smoke_inputs(self) -> None:
        kept = [
            ".cargo/config.toml",
            "rust-toolchain.toml",
            "Cargo.toml",
            "Cargo.lock",
            "app/Cargo.toml",
            "app/src/main.rs",
            "crates/hdf5-lite/Cargo.toml",
            "crates/hdf5-lite/src/lib.rs",
            "crates/tb/Cargo.toml",
            "crates/tb/src/lib.rs",
            "crates/tb/src/xtb/gxtb.rs",
            "vendor/serde-1.0.228/Cargo.toml",
            "scripts/make_debug_tb_archive.py",
            ".github/workflows/debug-tb-package.yml",
            "tests/parity_systems/NaCoO2_layered.poscar",
            "tests/parity_systems/TiO2_rutile.poscar",
            "tests/parity_systems/CeCl3.xyz",
            "ref/tblite/src/tblite/solvation/data/alpb/param_alpb_water.fh",
        ]
        skipped = [
            "papers/gxtb-paper.pdf",
            "papers/qvszp-supporting-information.zip",
            "reports/cli_parity_perf_artifacts/manifest.json",
            "docs/offline-build.md",
            "bench_data/some_case.dat",
            "app/examples/recovery/gxtb_parity_probe.rs",
            "crates/hdf5-lite/tests/fixtures/simple_dataset.h5",
            "crates/tb/benches/Cargo.toml",
            "crates/tb/tests/fixtures/gxtb/water/solve_fock.json",
            "crates/tb/tests/fixtures/excitations/questdb_small.tsv",
            "plans/current.md",
            "ref/tblite/README.md",
            "ref/tblite/meson.build",
            "ref/tblite/src/tblite/context.f90",
        ]

        for path in kept:
            self.assertFalse(archive.should_skip(path, "tb.rs.zip"), path)
        for path in skipped:
            self.assertTrue(archive.should_skip(path, "tb.rs.zip"), path)

    def test_required_entries_match_minimal_archive_contract(self) -> None:
        self.assertIn("rust-toolchain.toml", archive.REQUIRED_ENTRIES)
        self.assertIn("crates/hdf5-lite/Cargo.toml", archive.REQUIRED_ENTRIES)
        self.assertIn("crates/hdf5-lite/src/lib.rs", archive.REQUIRED_ENTRIES)
        self.assertIn("tests/parity_systems/NaCoO2_layered.poscar", archive.REQUIRED_ENTRIES)
        self.assertIn(
            "ref/tblite/src/tblite/solvation/data/alpb/param_alpb_water.fh",
            archive.REQUIRED_ENTRIES,
        )
        self.assertNotIn("docs/offline-build.md", archive.REQUIRED_ENTRIES)
        self.assertNotIn("ref/tblite/README.md", archive.REQUIRED_ENTRIES)
        self.assertNotIn("ref/tblite/meson.build", archive.REQUIRED_ENTRIES)
        self.assertNotIn("ref/tblite/src/tblite/context.f90", archive.REQUIRED_ENTRIES)
        self.assertFalse(
            any("tests/fixtures/gxtb" in path for path in archive.REQUIRED_ENTRIES)
        )
        self.assertEqual(
            archive.PRODUCTION_CRATES,
            {"algebra", "dftd4", "hdf5-lite", "mctc", "stda", "tb"},
        )

    def test_archive_size_budget_is_small_enough_for_debug_artifacts(self) -> None:
        # Workspace build needs hdf5-lite plus the vendored crates.io inventory.
        self.assertLessEqual(archive.MAX_ARCHIVE_BYTES, 12 * 1024 * 1024)

    def test_validation_allows_only_explicit_extra_archive_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            package = pathlib.Path(tmp) / "tb.rs.zip"
            with zipfile.ZipFile(package, "w") as payload:
                payload.writestr("tb.rs/vendor/example/Cargo.toml", "")
                payload.writestr(
                    "tb.rs/ref/tblite/src/tblite/solvation/data/example.fh", ""
                )
                payload.writestr("tb.rs/EXTRA.txt", "generated\n")

            with mock.patch.object(archive, "REQUIRED_ENTRIES", set()):
                archive.validate_archive(package, "tb.rs", {"EXTRA.txt"})
                with self.assertRaisesRegex(SystemExit, "non-minimal entries"):
                    archive.validate_archive(package, "tb.rs")


class DebugTbPackageWorkflowTest(unittest.TestCase):
    def test_source_package_is_uploaded_before_validation_can_fail(self) -> None:
        workflow = WORKFLOW.read_text()

        first_failure_prone_step = min(
            workflow.index("Validate archive contents"),
            workflow.index("Verify packaged source compiles offline"),
        )

        self.assertLess(workflow.index("Record checksum"), first_failure_prone_step)
        self.assertLess(
            workflow.index("Upload source package"),
            first_failure_prone_step,
            "tb.rs.zip must be uploaded before offline validation can fail",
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
        self.assertNotIn("cargo test", package_job)

    def test_workflow_validates_minimal_archive_contents(self) -> None:
        workflow = WORKFLOW.read_text()

        self.assertIn("tb.rs/rust-toolchain.toml", workflow)
        self.assertIn("tb.rs/crates/tb/src/lib.rs", workflow)
        self.assertIn("tb.rs/crates/tb/src/xtb/gxtb.rs", workflow)
        self.assertIn("tb.rs/vendor/serde-1.0.228/Cargo.toml", workflow)
        self.assertIn(
            "tb.rs/ref/tblite/src/tblite/solvation/data/alpb/param_alpb_water.fh",
            workflow,
        )
        self.assertNotIn("tb.rs/docs/offline-build.md", workflow)
        self.assertNotIn("tb.rs/ref/tblite/README.md", workflow)
        self.assertNotIn("tb.rs/ref/tblite/src/tblite/context.f90", workflow)
        self.assertIn("crates/tb/tests/fixtures/gxtb/", workflow)
        self.assertIn("app/examples/recovery/", workflow)
        self.assertIn("papers/", workflow)
        self.assertIn("reports/", workflow)

    def test_workflow_compiles_offline_without_cargo_test(self) -> None:
        workflow = WORKFLOW.read_text()

        self.assertIn("rustup toolchain install nightly", workflow)
        self.assertIn("cargo +nightly build --workspace --locked --offline", workflow)
        self.assertNotIn("cargo test", workflow)
        self.assertNotIn("Run packaged GFN2", workflow)
        self.assertNotIn("Run packaged g-xTB", workflow)


if __name__ == "__main__":
    unittest.main()
