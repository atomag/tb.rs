#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, Lattice, PeriodicBoundary, Structure};
use nalgebra::{DMatrix, SymmetricEigen};
use ndarray::Array2;
use std::{fs::File, path::PathBuf};
use tb::xtb::gxtb::{CpuDensityRequest, Model};
use tb::xtb::{Gxtb, ScfOptions};

fn fixture(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn repeated(original: &Structure, axis: usize, count: usize) -> Structure {
    assert!(axis < 3 && count >= 2);
    let lattice = original.lattice.as_ref().expect("bulk test needs lattice");
    let mut elements = Vec::with_capacity(original.natoms * count);
    let mut positions = Vec::with_capacity(original.natoms * count);
    for image in 0..count {
        let translation = lattice.vectors.column(axis) * image as f64;
        elements.extend_from_slice(&original.elements);
        positions.extend(original.positions.iter().map(|point| point + translation));
    }
    let mut vectors = lattice.vectors;
    vectors.set_column(axis, &(lattice.vectors.column(axis) * count as f64));
    let mut out = Structure::new(elements, positions).unwrap()
        .with_lattice(Lattice::new(vectors), PeriodicBoundary::Bulk);
    out.total_charge = original.total_charge * count as f64;
    out.num_unpaired = original.num_unpaired * count;
    out
}

fn overlap_population(p: &Array2<f64>, s: &Array2<f64>) -> f64 {
    (p * &s.t()).sum()
}

fn generalized_eigenvalues(h: &Array2<f64>, s: &Array2<f64>) -> Vec<f64> {
    let n = s.nrows();
    let sm = DMatrix::from_fn(n, n, |i, j| s[[i, j]]);
    let hm = DMatrix::from_fn(n, n, |i, j| h[[i, j]]);
    let lower = sm.cholesky().expect("positive k-sector overlap").l();
    let inv = lower.try_inverse().expect("invertible k-sector overlap");
    let whitened = &inv * hm * inv.transpose();
    let symmetric = (&whitened + whitened.transpose()) * 0.5;
    let mut values = SymmetricEigen::new(symmetric).eigenvalues.iter().copied().collect::<Vec<_>>();
    values.sort_by(|a,b| a.total_cmp(b));
    values
}

fn assert_two_cell_bloch(
    name: &str,
    full: &Array2<f64>,
    base_gamma: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>) {
    let n = base_gamma.nrows();
    assert_eq!(full.dim(), (2*n, 2*n));
    let mut plus = Array2::zeros((n,n));
    let mut minus = Array2::zeros((n,n));
    let mut covariance: f64 = 0.0;
    let mut gamma_error: f64 = 0.0;
    let mut odd_strength: f64 = 0.0;
    for i in 0..n { for j in 0..n {
        let a = full[[i,j]];
        let b = full[[i,n+j]];
        let c = full[[n+i,j]];
        let d = full[[n+i,n+j]];
        covariance = covariance.max((a-d).abs()).max((b-c).abs());
        let k0 = a+b;
        let kpi = a-b;
        plus[[i,j]] = k0;
        minus[[i,j]] = kpi;
        gamma_error = gamma_error.max((k0-base_gamma[[i,j]]).abs());
        odd_strength = odd_strength.max(b.abs());
    }}
    println!("BVK_BLOCH matrix={name} covariance={covariance:.4e} \
        primitive_k0_error={gamma_error:.4e} intercell_strength={odd_strength:.4e}");
    assert!(covariance < 2e-10, "{name}: primitive translation covariance broken");
    assert!(gamma_error < 2e-8, "{name}: independent primitive k=0 operator mismatch");
    assert!(odd_strength > 1e-8, "{name}: intercell coupling gate vacuous");
    (plus,minus)
}

#[test]
#[ignore = "explicit finite BvK one-electron k=0/pi representation; full g-xTB Bloch SCF exchange not claimed"]
fn finite_bvk_bloch_one_electron_oracle() {
    let primitive = fixture("liBcc");
    let expanded = repeated(&primitive, 0, 2);
    let p0 = Model::from_gxtb_tables(&primitive).unwrap()
        .prepare_pre_scf_components_with_gxtb_defaults(&primitive, primitive.total_charge).unwrap();
    let big = Model::from_gxtb_tables(&expanded).unwrap()
        .prepare_pre_scf_components_with_gxtb_defaults(&expanded, expanded.total_charge).unwrap();
    let (sp,sm) = assert_two_cell_bloch("S", &big.scf_integrals.overlap, &p0.scf_integrals.overlap);
    let (hp,hm) = assert_two_cell_bloch("H0",&big.one_electron.hamiltonian,&p0.one_electron.hamiltonian);
    let mut sector_eig = generalized_eigenvalues(&hp,&sp);
    sector_eig.extend(generalized_eigenvalues(&hm,&sm));
    sector_eig.sort_by(|a,b| a.total_cmp(b));
    let super_eig = generalized_eigenvalues(&big.one_electron.hamiltonian,&big.scf_integrals.overlap);
    let max_error = super_eig.iter().zip(&sector_eig)
        .map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max);
    println!("BVK_BLOCH spectrum_error={max_error:.4e} kpoint_count=2 basis_per_cell={} note=finite_BvK_one_electron_only", sp.nrows());
    assert!(max_error < 1e-9, "real supercell versus independent Bloch sectors differ: {max_error:e}");

    // Use an exactly number-conserving Slater projector, filled in each
    // sector once. No artificial fractional band filling or charge fitting.
    let n = sp.nrows();
    let nbig = 2*n;
    let a = 1.0/(2.0*sp[[0,0]]).sqrt();
    let b = 1.0/(2.0*sm[[0,0]]).sqrt();
    let mut cp = vec![0.0;nbig];
    let mut cm = vec![0.0;nbig];
    cp[0]=a; cp[n]=a;
    cm[0]=b; cm[n]=-b;
    let p = Array2::from_shape_fn((nbig,nbig),|(i,j)|2.0*(cp[i]*cp[j]+cm[i]*cm[j]));
    let population=overlap_population(&p,&big.scf_integrals.overlap);
    println!("BVK_BLOCH projected_electrons={population:.14e}");
    assert!((population-4.0).abs()<1e-10); // primitive bcc has 2 Li atoms
    let calc = Gxtb::default().prepare(expanded).unwrap();
    let physical = calc.evaluate_cpu_density(&[p], &ScfOptions::default(),CpuDensityRequest::EnergyAndFock).unwrap();
    let f = &physical.fock.unwrap()[0];
    let mut violation: f64 = 0.0;
    for i in 0..n {for j in 0..n {
        violation=violation.max((f[[i,j]]-f[[n+i,n+j]]).abs())
            .max((f[[i,n+j]]-f[[n+i,j]]).abs());
    }}
    println!("BVK_BLOCH full_fock_covariance={violation:.4e} frozen_total_energy={:.14e}",physical.total_energy);
    assert!(violation < 1e-8, "same-density periodic physical Fock breaks BvK translation covariance: {violation:e}");
}
