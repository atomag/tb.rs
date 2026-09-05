//! Integrity and provenance checks for the checked-in simple-dftd3 reference table.

use sha2::{Digest, Sha256};

#[test]
fn checked_in_simple_dftd3_table_has_pinned_provenance_and_digest() {
    const EXPECTED_SHA256: &str =
        "dd12fd2ae0661e8c4586650f3f9df250d782df30f9149d50640481f873399638";
    const SOURCE_COMMIT: &str = "3425201769e7c56e98e3831f9bdb7be71cfaec0d";

    let table = include_bytes!("../../dftd3/src/reference_data.rs");
    let digest = format!("{:x}", Sha256::digest(table));
    assert_eq!(digest, EXPECTED_SHA256);

    let table_text = std::str::from_utf8(table).expect("UTF-8 D3 table source");
    assert!(table_text.contains("simple-dftd3 v1.2.1"));
    assert!(table_text.contains(SOURCE_COMMIT));
    assert!(table_text.contains("pub(super) const MAX_ELEMENT: usize = 103;"));
    assert!(table_text.contains("Stored integers are exact source decimals scaled by 10_000."));

    let implementation = include_str!("../../dftd3/src/lib.rs");
    assert!(implementation.contains("simple-dftd3 v1.2.1"));
    assert!(implementation.contains(SOURCE_COMMIT));
    assert!(!implementation.to_ascii_lowercase().contains("gfn1"));
}
