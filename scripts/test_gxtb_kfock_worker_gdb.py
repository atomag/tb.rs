import copy
import json
import pathlib
import unittest

from scripts.gxtb_kfock_worker_gdb import (
    validate_capture,
    validate_element_domain_capture,
    validate_product_source_capture,
)


ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/tb/tests/fixtures/gxtb/water/exchange_scalar_worker.json"
STORE_LOG = ROOT / "var/gxtb_recovery/o6_exchange_scalar_cache/o6_0e_store_map.gdb.txt"
DESCRIPTOR_LOG = (
    ROOT / "var/gxtb_recovery/o6_exchange_scalar_cache/o6_0e_descriptor_map.gdb.txt"
)
ELEMENT_DOMAIN_FIXTURE = (
    ROOT / "crates/tb/tests/fixtures/gxtb/exchange_element_domain.json"
)
PRODUCT_SOURCE_FIXTURE = (
    ROOT / "crates/tb/tests/fixtures/gxtb/dense_product_source_handoff.json"
)


class GxtbKfockWorkerGdbTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())
        cls.store_log = STORE_LOG.read_text()
        cls.descriptor_log = DESCRIPTOR_LOG.read_text()

    def test_repository_capture_matches_curated_fixture(self):
        validate_capture(
            self.store_log,
            self.descriptor_log,
            self.fixture,
            store_bytes=STORE_LOG.read_bytes(),
            descriptor_bytes=DESCRIPTOR_LOG.read_bytes(),
        )

    def test_missing_store_site_is_rejected(self):
        damaged = self.store_log.replace("STORE_3678", "STORE_MISSING")
        with self.assertRaisesRegex(ValueError, "store PCs"):
            validate_capture(damaged, self.descriptor_log, self.fixture)

    def test_missing_descriptor_section_is_rejected(self):
        damaged = self.descriptor_log.replace(
            "CLOSURE_DESCRIPTOR_8", "CLOSURE_DESCRIPTOR_MISSING"
        )
        with self.assertRaisesRegex(ValueError, "descriptor marker"):
            validate_capture(self.store_log, damaged, self.fixture)

    def test_final_scalar_vector_mismatch_is_rejected(self):
        damaged_fixture = copy.deepcopy(self.fixture)
        damaged_fixture["scalar_output"]["final_values"][0] += 1.0e-3
        with self.assertRaisesRegex(ValueError, "final scalar cache"):
            validate_capture(self.store_log, self.descriptor_log, damaged_fixture)

    def test_all_element_domain_captures_match_curated_fixture(self):
        fixture = json.loads(ELEMENT_DOMAIN_FIXTURE.read_text())
        for case in fixture["cases"]:
            transcript_path = ROOT / case["transcript"]
            transcript_bytes = transcript_path.read_bytes()
            validate_element_domain_capture(
                transcript_bytes.decode(),
                case,
                transcript_bytes=transcript_bytes,
            )

    def test_element_domain_shape_mismatch_is_rejected(self):
        fixture = json.loads(ELEMENT_DOMAIN_FIXTURE.read_text())
        case = copy.deepcopy(fixture["cases"][0])
        transcript = (ROOT / case["transcript"]).read_text()
        case["cache_218_shape"][2] += 1
        with self.assertRaisesRegex(ValueError, "cache_218_shape"):
            validate_element_domain_capture(transcript, case)

    def test_density_matched_product_source_captures_match_fixture(self):
        fixture = json.loads(PRODUCT_SOURCE_FIXTURE.read_text())
        for case in fixture["cases"]:
            transcript_path = ROOT / case["transcript"]
            transcript_bytes = transcript_path.read_bytes()
            validate_product_source_capture(
                transcript_bytes.decode(),
                case,
                transcript_bytes=transcript_bytes,
            )

    def test_product_source_spin_count_mismatch_is_rejected(self):
        fixture = json.loads(PRODUCT_SOURCE_FIXTURE.read_text())
        case = copy.deepcopy(fixture["cases"][0])
        transcript = (ROOT / case["transcript"]).read_text()
        case["nspin"] += 1
        with self.assertRaisesRegex(ValueError, "spin count"):
            validate_product_source_capture(transcript, case)


if __name__ == "__main__":
    unittest.main()
