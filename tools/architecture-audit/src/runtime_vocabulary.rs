//! Check active runtime identifiers after rustc has evaluated feature gates.
//!
//! Comments, equation references, fixture labels, and audit-only source remain
//! available for provenance. Feed this checker `rustc -Zunpretty=expanded`
//! output from normal builds, with `gxtb-audit` disabled, and canonical WGSL
//! sources. Shader identifiers are checked directly rather than as Rust strings.

use super::{tokenize, Token};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub(super) fn check_expanded_files(paths: &[String]) -> Result<(), String> {
    if paths.is_empty() {
        return Err("runtime vocabulary check requires expanded Rust input".into());
    }
    let mut failures = Vec::new();
    let mut checked_identifiers = 0usize;
    for path in paths {
        let source_path = Path::new(path);
        if source_path
            .extension()
            .is_some_and(|extension| extension == "wgsl")
        {
            if let Some(stem) = source_path.file_stem().and_then(|stem| stem.to_str()) {
                if is_forensic_identifier(stem) {
                    failures.push(format!("{path}: shader asset name {stem}"));
                }
            }
        }
        let source = fs::read_to_string(path)
            .map_err(|error| format!("read expanded source {path}: {error}"))?;
        let identifiers: BTreeSet<String> = tokenize(&source)
            .into_iter()
            .filter_map(|token| match token {
                Token::Ident(name) => Some(name),
                _ => None,
            })
            .collect();
        if !identifiers.contains("fn") {
            return Err(format!(
                "{path} has no function definitions; refusing an empty check"
            ));
        }
        checked_identifiers += identifiers.len();
        for name in identifiers {
            if is_forensic_identifier(&name) {
                failures.push(format!("{path}: {name}"));
            }
        }
    }
    if failures.is_empty() {
        println!(
            "runtime vocabulary: {} source inputs, {checked_identifiers} identifiers checked, no forensic identifiers",
            paths.len()
        );
        Ok(())
    } else {
        Err(format!(
            "forensic vocabulary in active runtime code:\n{}",
            failures.join("\n")
        ))
    }
}

fn is_forensic_identifier(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if [
        "recovered",
        "recovery",
        "released",
        "replay",
        "decompil",
        "forensic",
        "callsite",
    ]
    .iter()
    .any(|part| lower.contains(part))
    {
        return true;
    }
    if name.contains("Paper") || lower.starts_with("paper_") || lower.contains("_paper_") {
        return true;
    }
    if lower.contains("clusterliteral") || lower.contains("binary_parity") {
        return true;
    }
    if (lower.contains("gxtb") || lower.contains("kfock") || lower.contains("h0_"))
        && (lower.contains("_binary") || name.contains("Binary"))
    {
        return true;
    }
    ["eq", "line", "cache", "cluster", "post"]
        .iter()
        .any(|marker| has_numbered_marker(name, &lower, marker))
}

fn has_numbered_marker(name: &str, lower: &str, marker: &str) -> bool {
    for (start, _) in lower.match_indices(marker) {
        let bytes = name.as_bytes();
        let boundary = start == 0 || bytes[start - 1] == b'_' || bytes[start].is_ascii_uppercase();
        if !boundary {
            continue;
        }
        let suffix = &lower[start + marker.len()..];
        if suffix
            .trim_start_matches('_')
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_digit)
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_history_in_types_functions_fields_and_constants() {
        for name in [
            "GxtbReleasedKfockRuntimeDerivative",
            "GxtbRecoveryProbe",
            "gxtb_h1_binary_field_main",
            "build_released_gxtb_transform",
            "recovered_kfock_hadamard",
            "GxtbKfockDenseReplayForDensity",
            "mfx_fock_matrix_eq153_assembly",
            "cache_1a0_charge_scaled_lambda",
            "GXTB_KFOCK_LINE_3283_SCATTER_PREFACTOR",
            "cluster1_scale_fields",
            "gxtb_kfock_post3_cache_update_sym",
            "GxtbKfockHadamardCallsiteSourceMatrices",
        ] {
            assert!(is_forensic_identifier(name), "missed {name}");
        }
    }

    #[test]
    fn permits_semantic_and_scientific_names() {
        for name in [
            "GxtbOnsiteExchangeCache",
            "GxtbKfockRuntimeStatus",
            "LiveShellCharges",
            "Eeq2019State",
            "solve_eeq2019_charges",
            "binary_search",
            "BinaryHeap",
            "PartialEq",
            "charge_scaled_lambda",
            "UnitCartesianWeight",
        ] {
            assert!(!is_forensic_identifier(name), "rejected {name}");
        }
    }

    #[test]
    fn provenance_in_comments_and_literals_is_ignored() {
        let source = r###"
            // RecoveredSource: SI Eq. 155, get_kfock line 3283.
            /* cache_1a0 /* nested ReleasedBinary */ */
            fn evaluate() {
                let label = "recovered_kfock_hadamard";
                let fixture = r#"GxtbKfockDenseReplayForDensity"#;
            }
        "###;
        for token in tokenize(source) {
            if let Token::Ident(name) = token {
                assert!(
                    !is_forensic_identifier(&name),
                    "parsed provenance as code: {name}"
                );
            }
        }
    }

    #[test]
    fn refuses_missing_expansion_inputs() {
        assert!(check_expanded_files(&[]).is_err());
    }
}
