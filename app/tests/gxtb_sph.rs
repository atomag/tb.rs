use std::{fs, process::Command};

#[test]
fn water_single_point_hessian() {
    let dir = std::env::temp_dir().join(format!("tb-sph-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("water.xyz"),
        "3\nwater\nO 0 0 0\nH 1.08 0 0\nH -0.24 0.93 0\n",
    )
    .unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_tb"))
            .current_dir(&dir)
            .args([
                "frequencies",
                "-m",
                "gxtb",
                "water.xyz",
                "--output",
                "h.txt",
            ])
            .args(args)
            .output()
            .unwrap()
    };
    assert!(!run(&["--sph-rmsd", "0.04"]).status.success());
    assert!(!run(&["--sph", "--sph-rmsd", "0"]).status.success());
    let free = run(&["--sph"]);
    assert!(free.status.success());
    assert!(String::from_utf8_lossy(&free.stdout).contains("kpush 0.00000000"));
    let biased = run(&["--sph", "--sph-rmsd", "0.04"]);
    assert!(
        biased.status.success(),
        "{}",
        String::from_utf8_lossy(&biased.stderr)
    );
    assert!(String::from_utf8_lossy(&biased.stdout).contains("kpush -0.26250000"));
    let text = fs::read_to_string(dir.join("h.txt")).unwrap();
    fs::remove_dir_all(dir).unwrap();
    let matrix: Vec<Vec<f64>> = text
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| s.split_whitespace().map(|v| v.parse().unwrap()).collect())
        .collect();
    assert_eq!(matrix.len(), 9);
    for (i, row) in matrix.iter().enumerate() {
        assert_eq!(row.len(), 9);
        for (j, value) in row.iter().enumerate() {
            assert!((value - matrix[j][i]).abs() < 1e-8);
        }
    }
    // Bundled xTB 6.7.1 --gxtb --bhess tight, $metadyn rmsd=0.04.
    // Allow for different relaxation algorithms (ANCopt vs L-BFGS).
    assert!((matrix[0][0] - 0.5916897249).abs() < 0.001);
    assert!((matrix[0][3] + 0.4792187373).abs() < 0.001);
}
