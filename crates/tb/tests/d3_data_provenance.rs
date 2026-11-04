//! Integrity check for the checked-in simple-dftd3 numerical reference table.

use sha2::{Digest, Sha256};

#[test]
fn checked_in_simple_dftd3_table_matches_pinned_digest() {
    const EXPECTED_SHA256: &str =
        "dd12fd2ae0661e8c4586650f3f9df250d782df30f9149d50640481f873399638";

    let table = include_bytes!("../../dftd3/src/reference_data.rs");
    let digest = format!("{:x}", Sha256::digest(table));
    assert_eq!(digest, EXPECTED_SHA256);
}
