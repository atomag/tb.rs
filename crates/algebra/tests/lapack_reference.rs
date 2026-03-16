use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate dir has parent")
        .parent()
        .expect("workspace dir has parent")
        .to_path_buf()
}

fn gfortran_path() -> Option<PathBuf> {
    let output = Command::new("which").arg("gfortran").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8(output.stdout).ok()?;
    let trimmed = path.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(PathBuf::from(trimmed))
    }
}

fn build_dlarrc_reference_driver() -> Option<PathBuf> {
    let gfortran = gfortran_path()?;
    let root = repo_root();
    let build_dir = root.join("target/lapack-reference");
    fs::create_dir_all(&build_dir).ok()?;
    let output = build_dir.join("dlarrc_driver");
    let status = Command::new(gfortran)
        .arg("-O0")
        .arg("-std=f2008")
        .arg("-o")
        .arg(&output)
        .arg(root.join("crates/algebra/tests/fortran/dlarrc_driver.f90"))
        .arg(root.join("lapack-3.12.1/SRC/dlarrc.f"))
        .arg(root.join("lapack-3.12.1/BLAS/SRC/lsame.f"))
        .status()
        .ok()?;
    if status.success() {
        Some(output)
    } else {
        None
    }
}

fn run_reference_driver(path: &Path, input: &str) -> Option<String> {
    let output = Command::new(path)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    let mut child = output;
    use std::io::Write;
    child.stdin.as_mut()?.write_all(input.as_bytes()).ok()?;
    let result = child.wait_with_output().ok()?;
    if !result.status.success() {
        return None;
    }
    String::from_utf8(result.stdout).ok()
}

#[test]
fn test_dlarrc_reference_driver_builds_and_runs() {
    let Some(driver) = build_dlarrc_reference_driver() else {
        eprintln!("gfortran-based LAPACK reference harness unavailable");
        return;
    };
    let input = "T 3 1.5 3.5 0.0\n1.0 3.0 2.0\n0.0 0.0 0.0\n";
    let output = run_reference_driver(&driver, input).expect("run dlarrc driver");
    assert_eq!(output.trim(), "2 1 3 0");
}
