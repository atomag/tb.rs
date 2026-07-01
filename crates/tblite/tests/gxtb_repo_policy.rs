use std::fs;
use std::path::{Path, PathBuf};

const DENYLIST: &[&str] = &[
    concat!("gxtb_apply_get_kfock_ao_fock_cache_", "fixture_gate"),
    concat!("GxtbKfockAoFockCache", "FixtureGate"),
    concat!("fixture", " correction"),
    concat!("fixture-derived", " correction"),
    concat!("fixture", " repair"),
    concat!("expected-minus-actual", " repair"),
    concat!("expected-minus-actual ", "fixture ", "repair"),
];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("tblite crate should live under workspace/crates/tblite")
        .to_path_buf()
}

fn should_scan(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if matches!(
        name,
        ".git" | "target" | "tmp" | "ref" | "node_modules" | ".cache"
    ) {
        return false;
    }
    true
}

fn scan_dir(path: &Path, hits: &mut Vec<String>) {
    if !should_scan(path) {
        return;
    }
    let entries = fs::read_dir(path).unwrap_or_else(|err| {
        panic!("read repo path {}: {err}", path.display());
    });
    for entry in entries {
        let entry = entry.expect("read repo dir entry");
        let path = entry.path();
        if !should_scan(&path) {
            continue;
        }
        if path.is_dir() {
            scan_dir(&path, hits);
            continue;
        }
        let extension = path.extension().and_then(|ext| ext.to_str());
        if !matches!(extension, Some("rs" | "md")) {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!("read repo source file {}: {err}", path.display());
        });
        for term in DENYLIST {
            if text.contains(term) {
                hits.push(format!("{} contains banned term {term:?}", path.display()));
            }
        }
    }
}

#[test]
fn gxtb_bans_fixture_derived_get_kfock_repairs() {
    let mut hits = Vec::new();
    scan_dir(&workspace_root(), &mut hits);
    assert!(
        hits.is_empty(),
        concat!(
            "g-xTB must recover get_kfock from paper/binary algorithm evidence, not ",
            "expected-minus-actual ",
            "fixture ",
            "repair:\n{}"
        ),
        hits.join("\n")
    );
}
