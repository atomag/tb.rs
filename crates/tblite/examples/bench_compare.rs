//! Compare fused vs separate implementations

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use std::time::Instant;
use tblite::basis::r#type::BasisSet;
use tblite::integral::dipole::{self, Basis as DipoleBasis};
use tblite::integral::multipole::{compute_multipole_fused, MultipoleIntegrals};
use tblite::integral::overlap::{self, Basis as OverlapBasis};
use tblite::integral::quadrupole;

struct BasisAdapter<'a> {
    basis: &'a BasisSet,
}

impl<'a> BasisAdapter<'a> {
    fn new(basis: &'a BasisSet) -> Self {
        Self { basis }
    }
}

impl<'a> OverlapBasis for BasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }
    fn nsh_at(&self, iat: usize) -> usize {
        self.basis.nsh_at[iat]
    }
    fn nsh_id(&self, izp: usize) -> usize {
        self.basis.nsh_id[izp]
    }
    fn sh2type(&self, ish: usize) -> usize {
        self.basis.sh2type[ish]
    }
    fn ish_at(&self, iat: usize) -> usize {
        self.basis.ish_at[iat]
    }
    fn iao_sh(&self, ish: usize) -> usize {
        self.basis.iao_sh[ish]
    }
    fn cgto(&self, ish: usize, izp: usize) -> &tblite::basis::r#type::Cgto {
        &self.basis.cgtos[ish * self.basis.nsh_id.len() + izp][0]
    }
    fn intcut(&self) -> f64 {
        self.basis.intcut
    }
    fn cutoff(&self) -> f64 {
        self.basis.realspace_cutoff(None)
    }
}

impl<'a> DipoleBasis for BasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }
    fn nsh_at(&self, iat: usize) -> usize {
        self.basis.nsh_at[iat]
    }
    fn nsh_id(&self, izp: usize) -> usize {
        self.basis.nsh_id[izp]
    }
    fn sh2type(&self, ish: usize) -> usize {
        self.basis.sh2type[ish]
    }
    fn ish_at(&self, iat: usize) -> usize {
        self.basis.ish_at[iat]
    }
    fn iao_sh(&self, ish: usize) -> usize {
        self.basis.iao_sh[ish]
    }
    fn cgto(&self, ish: usize, izp: usize) -> &tblite::basis::r#type::Cgto {
        &self.basis.cgtos[ish * self.basis.nsh_id.len() + izp][0]
    }
    fn intcut(&self) -> f64 {
        self.basis.intcut
    }
    fn cutoff(&self) -> f64 {
        self.basis.realspace_cutoff(None)
    }
}

/// Compute using separate builders (old approach - 3 traversals)
fn compute_multipole_separate(basis: &BasisSet, structure: &Structure) -> MultipoleIntegrals {
    let adapter = BasisAdapter::new(basis);
    let overlap = overlap::compute_overlap(&adapter, structure, None).unwrap();
    let dipole = dipole::compute_dipole(&adapter, structure, None).unwrap();
    let quadrupole = quadrupole::compute_quadrupole(basis, structure, None).unwrap();

    MultipoleIntegrals {
        overlap,
        dipole,
        quadrupole,
    }
}

fn main() {
    println!("==================================================================");
    println!("     FUSED vs SEPARATE Implementation Comparison                  ");
    println!("==================================================================");

    // Caffeine-like structure (largest test)
    let caffeine_elements = vec![
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Oxygen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let caffeine_positions = vec![
        Point3::new(0.000, 0.000, 0.000),
        Point3::new(1.400, 0.000, 0.000),
        Point3::new(2.100, 1.200, 0.000),
        Point3::new(1.400, 2.400, 0.000),
        Point3::new(0.000, 2.400, 0.000),
        Point3::new(-0.700, 1.200, 0.000),
        Point3::new(2.800, 0.000, 1.200),
        Point3::new(3.500, 1.200, 1.800),
        Point3::new(2.100, -1.200, 0.000),
        Point3::new(3.500, 2.400, 0.600),
        Point3::new(-0.700, 3.600, 0.000),
        Point3::new(-2.100, 1.200, 0.000),
        Point3::new(2.800, 0.000, -1.200),
        Point3::new(-2.800, 0.000, 0.000),
        Point3::new(-0.500, -0.900, 0.500),
        Point3::new(-0.500, -0.900, -0.500),
        Point3::new(-0.500, 0.900, 0.500),
        Point3::new(4.200, 0.000, 1.800),
        Point3::new(2.800, -1.200, 2.400),
        Point3::new(4.200, 3.000, 0.600),
        Point3::new(-0.200, 4.200, 0.500),
        Point3::new(-0.200, 4.200, -0.500),
        Point3::new(-2.800, 2.100, 0.000),
        Point3::new(-3.500, -0.600, 0.000),
    ];
    let structure = Structure::new(caffeine_elements, caffeine_positions).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();

    let iterations = 100;

    println!("\nMolecule: Caffeine-like (C8H10N4O2)");
    println!("Atoms: {}, AOs: {}", structure.natoms, basis.nao());
    println!("Iterations: {}", iterations);
    println!("------------------------------------------------------------");

    // Warmup
    let _ = compute_multipole_fused(&basis, &structure, None).unwrap();
    let _ = compute_multipole_separate(&basis, &structure);

    // Benchmark FUSED
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = compute_multipole_fused(&basis, &structure, None).unwrap();
    }
    let fused_time = start.elapsed().as_secs_f64() / iterations as f64;

    // Benchmark SEPARATE
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = compute_multipole_separate(&basis, &structure);
    }
    let separate_time = start.elapsed().as_secs_f64() / iterations as f64;

    let speedup = separate_time / fused_time;

    println!(
        "  FUSED (single traversal):     {:.6} ms/iter",
        fused_time * 1000.0
    );
    println!(
        "  SEPARATE (3 traversals):      {:.6} ms/iter",
        separate_time * 1000.0
    );
    println!("  ------------------------------------------------------------");
    println!("  Speedup:                      {:.2}x", speedup);
    println!(
        "  Time saved per call:          {:.6} ms",
        (separate_time - fused_time) * 1000.0
    );

    // Algorithm complexity analysis
    println!("\n==================================================================");
    println!("  Algorithm Analysis                                             ");
    println!("==================================================================");
    println!("  Separate (old):");
    println!("    - Pass 1: overlap integrals (shell-pair loop)");
    println!("    - Pass 2: dipole integrals (shell-pair loop)");
    println!("    - Pass 3: quadrupole integrals (shell-pair loop)");
    println!("    Total: 3x shell-pair traversals + 3x Cartesian transforms");
    println!("");
    println!("  Fused (new, matches Fortran):");
    println!("    - Single pass: all integrals together");
    println!("    - Shared: primitive-pair setup, moment ladders");
    println!("    - Single: Cartesian-to-spherical transform");
    println!("    Total: 1x shell-pair traversal + 1x Cartesian transform");
    println!("");
    println!("  Complexity: O(N^2) shell pairs, O(L^4) angular momentum");
    println!("  Speedup theoretical: 2.5-3x (observed: {:.2}x)", speedup);
    println!("==================================================================");
}
