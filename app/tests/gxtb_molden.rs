use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, PartialEq)]
struct MoldenAtom {
    symbol: String,
    index: usize,
    charge_field: usize,
    position: [f64; 3],
}

#[derive(Debug, PartialEq)]
struct MoldenShell {
    atom: usize,
    angular: String,
    primitives: Vec<(f64, f64)>,
}

#[derive(Debug, Default)]
struct MoldenOrbital {
    energy: Option<f64>,
    spin: Option<String>,
    occupation: Option<f64>,
    coefficients: Vec<f64>,
}

fn temp_dir() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "ctb-cli-gxtb-molden-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).expect("create Molden test directory");
    path
}

fn fixture_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../crates/tb/tests/fixtures/gxtb/water")
        .join(relative)
}

fn parse_atoms(source: &str) -> Vec<MoldenAtom> {
    source
        .lines()
        .skip_while(|line| *line != "[Atoms] AU")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .map(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            assert_eq!(fields.len(), 6, "malformed Molden atom line: {line}");
            MoldenAtom {
                symbol: fields[0].to_string(),
                index: fields[1].parse().expect("Molden atom index"),
                charge_field: fields[2].parse().expect("Molden atom charge field"),
                position: [
                    fields[3].parse().expect("Molden atom x coordinate"),
                    fields[4].parse().expect("Molden atom y coordinate"),
                    fields[5].parse().expect("Molden atom z coordinate"),
                ],
            }
        })
        .collect()
}

fn parse_shells(source: &str) -> Vec<MoldenShell> {
    let mut lines = source
        .lines()
        .skip_while(|line| *line != "[GTO]")
        .skip(1)
        .peekable();
    let mut atom = None;
    let mut shells = Vec::new();

    while let Some(line) = lines.next() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.is_empty() {
            continue;
        }
        if fields[0].starts_with('[') {
            break;
        }
        if fields.len() == 2 && fields[0].parse::<usize>().is_ok() {
            atom = Some(fields[0].parse().expect("Molden GTO atom index"));
            continue;
        }

        assert!(
            matches!(fields[0], "s" | "p" | "d" | "f" | "g") && fields.len() >= 3,
            "malformed Molden shell line: {line}"
        );
        let primitive_count = fields[1].parse::<usize>().expect("Molden primitive count");
        let mut primitives = Vec::with_capacity(primitive_count);
        for _ in 0..primitive_count {
            let primitive = lines
                .next()
                .expect("Molden shell ended before all primitives were written")
                .split_whitespace()
                .collect::<Vec<_>>();
            assert_eq!(primitive.len(), 2, "malformed Molden primitive line");
            primitives.push((
                primitive[0].parse().expect("Molden primitive exponent"),
                primitive[1]
                    .parse()
                    .expect("Molden contraction coefficient"),
            ));
        }
        shells.push(MoldenShell {
            atom: atom.expect("Molden shell appeared before its atom header"),
            angular: fields[0].to_string(),
            primitives,
        });
    }
    shells
}

fn parse_orbitals(source: &str) -> Vec<MoldenOrbital> {
    let mut orbitals = Vec::new();
    let mut current = None::<MoldenOrbital>;

    for line in source.lines().skip_while(|line| *line != "[MO]").skip(1) {
        if line.starts_with("Sym=") {
            if let Some(orbital) = current.take() {
                orbitals.push(orbital);
            }
            current = Some(MoldenOrbital::default());
        } else if let Some(value) = line.strip_prefix("Ene=") {
            current.as_mut().expect("energy before symmetry").energy =
                Some(value.trim().parse().expect("Molden orbital energy"));
        } else if let Some(value) = line.strip_prefix("Spin=") {
            current.as_mut().expect("spin before symmetry").spin = Some(value.trim().to_string());
        } else if let Some(value) = line.strip_prefix("Occup=") {
            current
                .as_mut()
                .expect("occupation before symmetry")
                .occupation = Some(value.trim().parse().expect("Molden orbital occupation"));
        } else {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            if fields.len() == 2 && fields[0].parse::<usize>().is_ok() {
                current
                    .as_mut()
                    .expect("coefficient before symmetry")
                    .coefficients
                    .push(fields[1].parse().expect("Molden MO coefficient"));
            }
        }
    }
    if let Some(orbital) = current {
        orbitals.push(orbital);
    }
    orbitals
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.1e}"
    );
}

#[test]
fn gxtb_cli_writes_standard_atomic_numbers_and_released_orbital_parity() {
    let directory = temp_dir();
    let output_path = directory.join("water.molden");
    let command = Command::new(env!("CARGO_BIN_EXE_tb"))
        .args([
            "run",
            "--method",
            "gxtb",
            "--molden",
            output_path.to_str().expect("UTF-8 Molden output path"),
            "--silent",
            fixture_path("water.xyz")
                .to_str()
                .expect("UTF-8 g-xTB water fixture path"),
        ])
        .output()
        .expect("run the tb g-xTB CLI");
    assert!(
        command.status.success(),
        "g-xTB Molden CLI failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&command.stdout),
        String::from_utf8_lossy(&command.stderr)
    );

    let generated = fs::read_to_string(&output_path).expect("read generated g-xTB Molden file");
    let released = fs::read_to_string(fixture_path("molden_threshold_export/molden.input"))
        .expect("read released g-xTB Molden fixture");
    assert!(generated.starts_with("[Molden Format]\n"));
    assert!(generated.contains("\n[GTO]\n"));
    assert!(generated.contains("\n[MO]\n"));

    let generated_atoms = parse_atoms(&generated);
    let released_atoms = parse_atoms(&released);
    assert_eq!(generated_atoms.len(), released_atoms.len());
    for (actual, expected) in generated_atoms.iter().zip(&released_atoms) {
        assert_eq!(actual.symbol, expected.symbol);
        assert_eq!(actual.index, expected.index);
        // Molden requires atomic_number, while the preserved released export
        // writes valence charges (O=6). Keep orbital/basis parity independently.
        let atomic_number = match actual.symbol.as_str() {
            "O" => 8,
            "H" => 1,
            _ => panic!("unexpected water element"),
        };
        assert_eq!(actual.charge_field, atomic_number);
        assert_eq!(
            expected.charge_field,
            if actual.symbol == "O" { 6 } else { 1 }
        );
        for axis in 0..3 {
            assert_close(
                actual.position[axis],
                expected.position[axis],
                1.0e-13,
                "Molden atom coordinate",
            );
        }
    }

    let generated_shells = parse_shells(&generated);
    let released_shells = parse_shells(&released);
    assert_eq!(generated_shells.len(), released_shells.len());
    for (actual, expected) in generated_shells.iter().zip(&released_shells) {
        assert_eq!(actual.atom, expected.atom);
        assert_eq!(actual.angular, expected.angular);
        assert_eq!(actual.primitives.len(), expected.primitives.len());
        for (&(actual_exponent, actual_coefficient), &(expected_exponent, expected_coefficient)) in
            actual.primitives.iter().zip(&expected.primitives)
        {
            assert_close(
                actual_exponent,
                expected_exponent,
                1.0e-13,
                "Molden primitive exponent",
            );
            assert_close(
                actual_coefficient,
                expected_coefficient,
                1.0e-12,
                "Molden contraction coefficient",
            );
        }
    }

    let generated_orbitals = parse_orbitals(&generated);
    let released_orbitals = parse_orbitals(&released);
    assert_eq!(
        generated_orbitals.len(),
        generated_orbitals[0].coefficients.len(),
        "g-xTB water should write one MO for every AO"
    );
    for orbital in &generated_orbitals {
        assert!(
            orbital.energy.is_some_and(f64::is_finite),
            "generated Molden orbital is missing a finite energy"
        );
        assert!(
            orbital.occupation.is_some_and(f64::is_finite),
            "generated Molden orbital is missing a finite occupation"
        );
        assert!(
            orbital.coefficients.iter().all(|value| value.is_finite()),
            "generated Molden orbital contains a non-finite coefficient"
        );
    }
    assert!(generated_orbitals.len() >= released_orbitals.len());
    for (orbital_index, (actual, expected)) in generated_orbitals
        .iter()
        .zip(&released_orbitals)
        .enumerate()
    {
        assert_eq!(actual.spin, expected.spin);
        assert_close(
            actual.energy.expect("generated Molden orbital energy"),
            expected.energy.expect("released Molden orbital energy"),
            1.0e-10,
            "Molden orbital energy",
        );
        assert_close(
            actual
                .occupation
                .expect("generated Molden orbital occupation"),
            expected
                .occupation
                .expect("released Molden orbital occupation"),
            1.0e-12,
            "Molden orbital occupation",
        );
        assert_eq!(actual.coefficients.len(), expected.coefficients.len());
        let dot = actual
            .coefficients
            .iter()
            .zip(&expected.coefficients)
            .map(|(left, right)| left * right)
            .sum::<f64>();
        let phase = if dot < 0.0 { -1.0 } else { 1.0 };
        for (coefficient_index, (&actual, &expected)) in actual
            .coefficients
            .iter()
            .zip(&expected.coefficients)
            .enumerate()
        {
            assert_close(
                phase * actual,
                expected,
                1.0e-10,
                &format!("Molden MO {orbital_index} coefficient {coefficient_index}"),
            );
        }
    }

    fs::remove_dir_all(directory).expect("remove Molden test directory");
}
