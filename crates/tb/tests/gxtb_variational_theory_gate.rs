//! Theory-scoped g-xTB implementation gates.
//!
//! The released g-xTB is a finite-system semiempirical approximation; the
//! physical bulk extension and self-consistent k-space exchange are separate
//! modeling hypotheses. These tests therefore keep both questions distinct:
//! (1) exact-particle-number Slater densities, fixed geometry, and complete
//! CPU energy/physical Fock/orbital Hessian; (2) the existing *finite* Born-
//! von-Karman real-AO operator and its k=0/pi representation. Bloch folding
//! of the same BvK operator is an algebraic equivalence, and by itself is NOT
//! an independently implemented self-consistent periodic g-xTB functional.
//! No SCF root, battery voltage, or theory transfer is certified here.
#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{DMatrix, Point3, SymmetricEigen};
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

fn metric_coefficients(s: &Array2<f64>) -> Array2<f64> {
    let n = s.nrows();
    assert_eq!(s.ncols(), n);
    let overlap = DMatrix::from_fn(n, n, |i, j| s[[i, j]]);
    let lower = overlap.cholesky().expect("positive physical AO metric").l();
    let c = lower.transpose().try_inverse().expect("nonsingular AO overlap");
    let coeff = Array2::from_shape_fn((n, n), |(i, j)| c[(i, j)]);
    let error = (coeff.t().dot(s).dot(&coeff) - Array2::<f64>::eye(n))
        .iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    assert!(error < 1e-10, "AO metric basis error {error:e}");
    coeff
}

fn slater_density(coeff: &Array2<f64>, occupations: &[f64]) -> Array2<f64> {
    let n = coeff.nrows();
    assert_eq!(coeff.ncols(), n);
    assert_eq!(occupations.len(), n);
    let mut weighted = coeff.clone();
    for (col, &f) in occupations.iter().enumerate() {
        for i in 0..n {
            weighted[[i, col]] *= f;
        }
    }
    weighted.dot(&coeff.t())
}

fn rotate(coeff: &Array2<f64>, i: usize, j: usize, angle: f64) -> Array2<f64> {
    let mut result = coeff.clone();
    let (sin, cos) = angle.sin_cos();
    for a in 0..coeff.nrows() {
        let ci = coeff[[a, i]];
        let cj = coeff[[a, j]];
        result[[a, i]] = cos * ci + sin * cj;
        result[[a, j]] = -sin * ci + cos * cj;
    }
    result
}

fn overlap_population(p: &Array2<f64>, s: &Array2<f64>) -> f64 {
    (p * &s.t()).sum()
}

fn matrix_element(c: &Array2<f64>, f: &Array2<f64>, i: usize, j: usize) -> f64 {
    let n = c.nrows();
    let mut value = 0.0;
    for a in 0..n {
        for b in 0..n {
            value += c[[a, i]] * f[[a, b]] * c[[b, j]];
        }
    }
    value
}

#[test]
#[ignore = "explicit complete fixed-density physical g-xTB E/F/Hessian oracle; no root or voltage admission"]
fn complete_gxtb_energy_fock_orbital_variation() {
    let lih = Structure::new(
        vec![Element::Lithium, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.0, 0.1, 0.0)],
    ).unwrap();
    let mut lic = Structure::new(
        vec![Element::Lithium, Element::Carbon],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.7, 0.2, -0.1)],
    ).unwrap();
    lic.num_unpaired = 1;
    let mut lic6 = fixture("lic6");
    lic6.num_unpaired = 1;
    let mut lic12 = fixture("lic12");
    lic12.num_unpaired = 1;
    for (name, structure, occupations) in [
        ("LiH_finite", lih, vec![1usize, 1usize]),
        ("LiC_UHF_finite", lic, vec![3usize, 2usize]),
        ("Li_bcc_Gamma", fixture("liBcc"), vec![1usize, 1usize]),
        ("LiC6_primitive_UHF", lic6, vec![13usize, 12usize]),
        ("LiC12_primitive_UHF", lic12, vec![25usize, 24usize]),
        ("LiC12_2cell_balanced_UHF", repeated(&fixture("lic12"), 2, 2),
             vec![49usize, 49usize]),
        ("graphite_primitive_balanced_UHF", fixture("graphite"),
             vec![8usize, 8usize]),
    ] {
        let unrestricted = name.contains("UHF");
        let method = if unrestricted {
            Gxtb::default().with_spin_polarization()
        } else {
            Gxtb::default()
        };
        let calc = method.prepare(structure.clone()).unwrap();
        let s = calc.overlap().unwrap().clone();
        let c = metric_coefficients(&s);
        let n = c.nrows();
        assert!(occupations[0] + 1 < n);
        let populations = if unrestricted {
            vec![occupations[0] as f64, occupations[1] as f64]
        } else {
            vec![(occupations[0] + occupations[1]) as f64]
        };
        // Constrain every test density to the exact model-valence electron
        // count, fixed charge and declared collinear spin sector.
        let valence: usize = structure.elements.iter().map(|element| match element {
            Element::Lithium | Element::Hydrogen => 1,
            Element::Carbon => 4,
            _ => panic!("unsupported test valence element"),
        }).sum();
        assert_eq!(populations.iter().sum::<f64>(),
            valence as f64 - structure.total_charge);
        if unrestricted {
            assert_eq!(populations[0] - populations[1], structure.num_unpaired as f64);
        }
        let focc: Vec<Vec<f64>> = if unrestricted {
            occupations.iter().map(|&occupied| {
                (0..n).map(|index| if index < occupied { 1.0 } else { 0.0 }).collect()
            }).collect()
        } else {
            vec![(0..n).map(|index| if index < occupations[0] { 2.0 } else { 0.0 }).collect()]
        };
        let p0: Vec<Array2<f64>> = focc.iter().map(|f| slater_density(&c, f)).collect();
        for (p, &ne) in p0.iter().zip(&populations) {
            assert!((overlap_population(p, &s) - ne).abs() < 1e-10);
        }
        let controls = ScfOptions::default();
        let center = calc.evaluate_cpu_density(&p0, &controls, CpuDensityRequest::EnergyAndFock)
            .unwrap();
        let fock = center.fock.as_ref().unwrap();
        // Explore more than one occupied/virtual direction. The two-spin
        // sums/differences expose mixed-spin Hessian response missing from a
        // spin-diagonal-only variation.
        let directions: Vec<Vec<(usize,usize,usize,f64)>> = if unrestricted {
            vec![
                vec![(0,occupations[0]-1,occupations[0],1.0)],
                vec![(1,occupations[1]-1,occupations[1],1.0)],
                vec![(0,occupations[0]-1,occupations[0],1.0),
                     (1,occupations[1]-1,occupations[1],1.0)],
                vec![(0,occupations[0]-1,occupations[0],1.0),
                     (1,occupations[1]-1,occupations[1],-1.0)],
                // Transfer one occupied orbital into the last AO of a
                // different atom; the resulting Slater path stays pure and
                // number-conserving but changes atomic partial charges.
                vec![(0,0,n-1,1.0)],
            ]
        } else {
            vec![vec![(0,0,1,1.0)], vec![(0,0,n-1,1.0)]]
        };
        for (direction_id, direction) in directions.iter().enumerate() {
            let mut gradient = 0.0;
            let mut orbital_gap = 0.0;
            for &(spin,i,j,weight) in direction {
                let delta_f = focc[spin][i] - focc[spin][j];
                assert!(delta_f > 0.0);
                gradient += 2.0 * delta_f * weight
                    * matrix_element(&c,&fock[spin],j,i);
                orbital_gap += 2.0 * delta_f * weight * weight
                    * (matrix_element(&c,&fock[spin],j,j) -
                       matrix_element(&c,&fock[spin],i,i));
            }
            let mut coarse_gradient: Option<f64> = None;
            let mut coarse_curvature: Option<(f64, f64)> = None;
            for h in [0.005_f64, 0.0025] {
                let mut plus = p0.clone();
                let mut minus = p0.clone();
                for &(spin,i,j,weight) in direction {
                    plus[spin] = slater_density(&rotate(&c,i,j,h*weight),&focc[spin]);
                    minus[spin] = slater_density(&rotate(&c,i,j,-h*weight),&focc[spin]);
                }
                for trial in [&plus, &minus] {
                    for (p, &ne) in trial.iter().zip(&populations) {
                        assert!((overlap_population(p, &s) - ne).abs() < 1e-10);
                    }
                }
                let ep = calc.evaluate_cpu_density(&plus,&controls,CpuDensityRequest::EnergyAndFock)
                    .unwrap();
                let em = calc.evaluate_cpu_density(&minus,&controls,CpuDensityRequest::EnergyAndFock)
                    .unwrap();
                let fd_g = (ep.total_energy-em.total_energy)/(2.0*h);
                let fd_h = (ep.total_energy+em.total_energy-2.0*center.total_energy)/(h*h);
                let mut response_curvature = orbital_gap;
                for &(spin,i,j,weight) in direction {
                    let df = (&ep.fock.as_ref().unwrap()[spin]
                        - &em.fock.as_ref().unwrap()[spin])/(2.0*h);
                    response_curvature += 2.0*(focc[spin][i]-focc[spin][j])*weight
                        * matrix_element(&c,&df,j,i);
                }
                let tangent_contraction: f64 = plus.iter().zip(&minus)
                    .zip(fock).map(|((p,m),f)| (f*((p-m)/(2.0*h))).sum()).sum();
                let grad_error = (fd_g-gradient).abs();
                let hess_error = (fd_h-response_curvature).abs();
                if h == 0.005 &&
                    (direction_id == 0 || direction_id == if unrestricted {4} else {1}) {
                    // The separate MFX/OFX bookkeeping entries are diagnostic,
                    // and must not be summed again with combined_exchange.
                    for component in ["acp","tb2","aes","combined_exchange",
                        "current_charge_repulsion","d4_pair"] {
                        let epiece = ep.energy_terms.get(component).expect("component energy");
                        let mpiece = em.energy_terms.get(component).expect("component energy");
                        let directional_derivative = (epiece-mpiece)/(2.0*h);
                        println!("THEORY_EFH_SOURCE case={name} term={component} directional_gradient={directional_derivative:.12e}");
                        let charge_transfer = direction_id == if unrestricted {4}else{1};
                        if charge_transfer && name != "Li_bcc_Gamma"
                            && !name.starts_with("graphite") {
                            if component == "current_charge_repulsion" {
                                assert!(directional_derivative.abs() > 1e-5,
                                    "{name}: no nonvacuous native repulsion response");
                            }
                            if component == "d4_pair" {
                                assert!(directional_derivative.abs() > 5e-6,
                                    "{name}: no nonvacuous native revD4 response");
                            }
                        }
                    }
                }
                println!(
                    "THEORY_EFH case={name} dir={direction_id} h={h:e} nspin={} \
                     electrons={populations:?} E={:.14e} \
                     gradient_fd={fd_g:.12e} gradient_fock={gradient:.12e} \
                     tangent_error={:.4e} grad_error={grad_error:.4e} \
                     curvature_fd={fd_h:.12e} curvature_fock={response_curvature:.12e} \
                     hessian_error={hess_error:.4e}",
                    p0.len(),center.total_energy,(tangent_contraction-fd_g).abs()
                );
                let truncation_bound=(8.0+response_curvature.abs())*h*h;
                if grad_error >= 2.0*h*h || hess_error >= truncation_bound {
                    for (term,value) in &center.energy_terms {
                        let plus_term=ep.energy_terms.get(term).copied().unwrap_or(0.0);
                        let minus_term=em.energy_terms.get(term).copied().unwrap_or(0.0);
                        println!("THEORY_EFH_COMPONENT case={name} dir={direction_id} term={term} E0={value:.14e} dE={:.10e}",
                            (plus_term-minus_term)/(2.0*h));
                    }
                }
                // Central differences have a physical O(h^2) bias for a
                // nonlinear orbitally rotated Slater density. Extrapolate
                // after both independent steps to reject a persistent E/F
                // inconsistency without requiring h->0 raw equality.
                if let Some(coarse) = coarse_gradient {
                    let extrapolated = (4.0*fd_g - coarse)/3.0;
                    let error = (extrapolated-gradient).abs();
                    println!("THEORY_EFH_RICHARDSON case={name} dir={direction_id} gradient_error={error:.4e}");
                    assert!(error < 2e-6,
                        "{name} direction {direction_id}: Richardson physical E/F mismatch {error:e}");
                } else {
                    coarse_gradient = Some(fd_g);
                }
                assert!(grad_error < 2.0*h*h,
                    "{name} direction {direction_id}: physical E/F error exceeds O(h^2), {grad_error:e}");
                if let Some((fd_coarse,response_coarse)) = coarse_curvature {
                    let scalar_r=(4.0*fd_h-fd_coarse)/3.0;
                    let response_r=(4.0*response_curvature-response_coarse)/3.0;
                    let error=(scalar_r-response_r).abs();
                    println!("THEORY_EFH_HESSIAN_RICHARDSON case={name} dir={direction_id} curvature_error={error:.4e}");
                    assert!(error < 2e-6,
                        "{name} direction {direction_id}: extrapolated orbital Hessian disagrees with scalar E'', error {error:e}");
                } else {
                    coarse_curvature=Some((fd_h,response_curvature));
                }
                assert!(hess_error < truncation_bound,
                    "{name} direction {direction_id}: physical Hessian/scalar E'' error exceeds curvature-scaled O(h^2), {hess_error:e}");
            }
        }
    }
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
