// Storage provenance: ref/tblite/src/tblite/coulomb/multipole.f90:535--695.
// Pair inversion makes SD odd and DD/SQ even; DD is Cartesian-symmetric.
// Each canonical (iat >= jat) record stores SD[3], DD[6], SQ[6], with self
// corrections included. No Ewald image, reciprocal mode or damping is dropped.
#[derive(Debug, Clone)]
struct Multipole3dPairOperator {
    nat: usize,
    pairs: Vec<[f64; 15]>,
}
const DD_COMPONENT: [[usize; 3]; 3] = [[0, 1, 3], [1, 2, 4], [3, 4, 5]];
const DD_AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];
impl Multipole3dPairOperator {
    fn build(
        structure: &Structure,
        rad: &[f64],
        kdmp3: f64,
        kdmp5: f64,
        geometry: &MultipolePeriodicGeometry,
    ) -> Result<Self> {
        let nat = structure.natoms;
        let volume = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("periodic AES needs lattice".into()))?
            .vectors
            .determinant()
            .abs();
        if rad.len() != nat || !volume.is_finite() || volume <= EPS {
            return Err(Error::InvalidInput(
                "invalid periodic AES shape or volume".into(),
            ));
        }
        let count = nat
            .checked_add(1)
            .and_then(|next| nat.checked_mul(next))
            .map(|v| v / 2)
            .ok_or_else(|| {
                Error::InvalidInput("periodic AES pair extent overflows usize".into())
            })?;
        let mut pairs = vec![[0.0; 15]; count];
        let alpha = geometry.alpha;
        let wsc = &geometry.wsc;
        let rr_dd = -2.0 / 3.0 * alpha * alpha * alpha / SQRT_PI;
        let rr_sq = 4.0 / 9.0 * alpha * alpha * alpha / SQRT_PI;
        for iat in 0..nat {
            let start = iat * (iat + 1) / 2;
            for (jat, record) in pairs[start..start + iat + 1].iter_mut().enumerate() {
                let nimg = wsc.nimg[[iat, jat]];
                if nimg != 0 {
                    let wsw = 1.0 / nimg as f64;
                    for img in 0..nimg {
                        let tr = wsc.tridx[[img, iat, jat]];
                        let vec = [
                            structure.positions[iat].x
                                - structure.positions[jat].x
                                - wsc.trans[[0, tr]],
                            structure.positions[iat].y
                                - structure.positions[jat].y
                                - wsc.trans[[1, tr]],
                            structure.positions[iat].z
                                - structure.positions[jat].z
                                - wsc.trans[[2, tr]],
                        ];
                        let rr = 0.5 * (rad[jat] + rad[iat]);
                        let (r_sd, r_dd, r_sq) =
                            amat_sdq_rec_3d(vec, volume, alpha, &geometry.rtrans);
                        let (d_sd, d_dd, d_sq) =
                            amat_sdq_dir_3d(vec, rr, kdmp3, kdmp5, alpha, &geometry.dtrans);
                        for k in 0..3 {
                            record[k] += wsw * (d_sd[k] + r_sd[k]);
                        }
                        for (m, &(k, l)) in DD_AXES.iter().enumerate() {
                            record[3 + m] += wsw * (d_dd[k][l] + r_dd[k][l]);
                        }
                        for m in 0..6 {
                            record[9 + m] += wsw * (d_sq[m] + r_sq[m]);
                        }
                    }
                }
                if iat == jat {
                    for m in [0, 2, 5] {
                        record[3 + m] += 2.0 * rr_dd;
                        record[9 + m] += rr_sq;
                    }
                }
            }
        }
        Ok(Self { nat, pairs })
    }
    #[inline(always)]
    fn pair(&self, j: usize, i: usize) -> &[f64; 15] {
        let high = i.max(j);
        let low = i.min(j);
        &self.pairs[high * (high + 1) / 2 + low]
    }
    #[inline(always)]
    fn sd(&self, k: usize, j: usize, i: usize) -> f64 {
        let value = self.pair(j, i)[k];
        if i >= j {
            value
        } else {
            -value
        }
    }
    #[inline(always)]
    fn dd(&self, k: usize, j: usize, l: usize, i: usize) -> f64 {
        self.pair(j, i)[3 + DD_COMPONENT[k][l]]
    }
    #[inline(always)]
    fn sq(&self, m: usize, j: usize, i: usize) -> f64 {
        self.pair(j, i)[9 + m]
    }
    fn payload_bytes(&self) -> usize {
        self.pairs.len() * size_of::<[f64; 15]>()
    }
    fn norms(&self) -> [f64; 3] {
        let mut sum = [0.0; 3];
        for i in 0..self.nat {
            for j in 0..=i {
                let r = self.pair(j, i);
                let mult = if i == j { 1.0 } else { 2.0 };
                for k in 0..3 {
                    sum[0] += mult * r[k] * r[k];
                }
                for m in 0..6 {
                    let weight = if [1, 3, 4].contains(&m) { 2.0 } else { 1.0 };
                    sum[1] += mult * weight * r[3 + m] * r[3 + m];
                    sum[2] += mult * r[9 + m] * r[9 + m];
                }
            }
        }
        sum.map(f64::sqrt)
    }
}

#[cfg(test)]
mod periodic_packed_tests {
    use super::*;
    use mctc::io::Element;
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn packed_periodic_aes_matches_dense_channels_energy_potential_and_update() {
        let nat = 5;
        let structure = Structure::new(
            vec![Element::Carbon; nat],
            (0..nat)
                .map(|i| {
                    Point3::new(
                        0.51 + i as f64 * 0.91,
                        0.3 + (i * 7 % 5) as f64 * 0.47,
                        0.17 + (i * 3 % 7) as f64 * 0.29,
                    )
                })
                .collect(),
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(7.5, 0.7, 0.2, 0.0, 8.0, 0.4, 0.0, 0.0, 8.5)),
            PeriodicBoundary::Bulk,
        );
        let cn = vec![1.2, 2.3, 0.9, 1.8, 2.7];
        let mut packed = Multipole::from_gfn2(&structure, Some(&cn)).unwrap();
        let mut dense = packed.clone();
        dense.pair3d = None;
        dense.ensure_dense_storage(nat);
        build_multipole_matrix_3d(
            &structure,
            &dense.mrad,
            GFN2_MP_DMP3,
            GFN2_MP_DMP5,
            packed.periodic_geometry.borrow().as_ref(),
            &mut dense.amat_sd,
            &mut dense.amat_dd,
            &mut dense.amat_sq,
        )
        .unwrap();
        let (sd, dd, sq) = packed.materialize_channel_matrices().unwrap();
        for (label, a, b) in [
            (
                "SD",
                sd.as_slice().unwrap(),
                dense.amat_sd.as_slice().unwrap(),
            ),
            (
                "DD",
                dd.as_slice().unwrap(),
                dense.amat_dd.as_slice().unwrap(),
            ),
            (
                "SQ",
                sq.as_slice().unwrap(),
                dense.amat_sq.as_slice().unwrap(),
            ),
        ] {
            let err = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 2e-14, "{label} error {err}");
            assert!(a.iter().any(|v| v.abs() > 1e-6), "{label} vacuous oracle");
        }
        let charges: Vec<_> = (0..nat).map(|i| 0.07 * (i as f64 - 2.0)).collect();
        let dipole =
            Array2::from_shape_fn((3, nat), |(k, i)| 0.11 * ((k * 11 + i * 7) as f64).sin());
        let quadrupole =
            Array2::from_shape_fn((6, nat), |(k, i)| 0.03 * ((k * 3 + i * 5) as f64).cos());
        assert!(
            (packed.energy_total_fortran(&charges, &dipole, &quadrupole)
                - dense.energy_total_fortran(&charges, &dipole, &quadrupole))
            .abs()
                < 2e-14
        );
        let mut roundtrip = dense.clone();
        roundtrip.amat_sd = sd;
        roundtrip.amat_dd = dd;
        roundtrip.amat_sq = sq;
        let mut outputs = Vec::new();
        for model in [&dense, &packed, &roundtrip] {
            let mut vat = vec![0.0; nat];
            let mut vdp = Array2::zeros((3, nat));
            let mut vqp = Array2::zeros((6, nat));
            model.accumulate_potential(
                &charges,
                &dipole,
                &quadrupole,
                &mut vat,
                &mut vdp,
                &mut vqp,
            );
            outputs.push(vat.into_iter().chain(vdp).chain(vqp).collect::<Vec<_>>());
        }
        assert!(outputs[0]
            .iter()
            .zip(&outputs[1])
            .all(|(a, b)| (a - b).abs() < 2e-14));
        assert_eq!(
            outputs[1], outputs[2],
            "fused contraction preserves each output reduction order"
        );
        assert_eq!(packed.channel_payload_bytes(), 60 * nat * (nat + 1));
        assert!(
            packed.amat_sd.is_empty() && packed.amat_dd.is_empty() && packed.amat_sq.is_empty()
        );
        assert!(!packed.update(&structure, Some(&cn)).unwrap());
        let before = packed.pair3d.as_ref().unwrap().pairs.clone();
        let mut moved = structure.clone();
        moved.positions[1].x += 0.12;
        assert!(packed.update(&moved, Some(&cn)).unwrap());
        assert_ne!(packed.pair3d.as_ref().unwrap().pairs, before);
        let fresh = Multipole::from_gfn2(&moved, Some(&cn)).unwrap();
        assert_eq!(
            packed.pair3d.as_ref().unwrap().pairs,
            fresh.pair3d.as_ref().unwrap().pairs
        );
        assert!(packed.update(&moved, Some(&[1.1; 5])).unwrap());
        let isolated = Structure::new(moved.elements.clone(), moved.positions.clone()).unwrap();
        assert!(packed.update(&isolated, Some(&[1.1; 5])).unwrap());
        assert!(packed.pair0d.is_some() && packed.pair3d.is_none());
        println!(
            "MEMORY345 {}",
            serde_json::json!({"phase":"5a","nat":nat,
            "dense_bytes":144*nat*nat,"packed_bytes":60*nat*(nat+1),"parity":true})
        );
    }
}

#[cfg(test)]
#[test]
#[ignore = "opt-in isolated periodic channel allocation measurement"]
fn memory345_phase5a_periodic() {
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    let n = crate::test_memory::dimension();
    let dense = std::env::var("TB_MEMORY_LAYOUT").is_ok_and(|x| x == "dense");
    let side = (n as f64).cbrt().ceil() as usize;
    let length = (side + 1) as f64 * 3.7;
    let structure = Structure::new(
        vec![Element::Carbon; n],
        (0..n)
            .map(|i| {
                Point3::new(
                    (i % side) as f64 * 3.7 + 0.1,
                    (i / side % side) as f64 * 3.7 + 0.2,
                    (i / (side * side)) as f64 * 3.7 + 0.3,
                )
            })
            .collect(),
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(
            length, 0.3, 0.2, 0.0, length, 0.4, 0.0, 0.0, length,
        )),
        PeriodicBoundary::Bulk,
    );
    let geometry = Multipole::build_periodic_geometry(&structure)
        .unwrap()
        .unwrap();
    let rad = vec![3.1; n];
    let started = std::time::Instant::now();
    let (stats, (payload, checksum)) = crate::test_memory::measure(8 * n * n, || {
        if dense {
            let mut sd = Array3::zeros((3, n, n));
            let mut dd = Array4::zeros((3, n, 3, n));
            let mut sq = Array3::zeros((6, n, n));
            build_multipole_matrix_3d(
                &structure,
                &rad,
                GFN2_MP_DMP3,
                GFN2_MP_DMP5,
                Some(&geometry),
                &mut sd,
                &mut dd,
                &mut sq,
            )
            .unwrap();
            let checksum = sd
                .iter()
                .chain(dd.iter())
                .chain(sq.iter())
                .map(|x| x * x)
                .sum::<f64>();
            (8 * (sd.len() + dd.len() + sq.len()), checksum)
        } else {
            let packed = Multipole3dPairOperator::build(
                &structure,
                &rad,
                GFN2_MP_DMP3,
                GFN2_MP_DMP5,
                &geometry,
            )
            .unwrap();
            let norms = packed.norms();
            (
                packed.payload_bytes(),
                norms.iter().map(|x| x * x).sum::<f64>(),
            )
        }
    });
    assert!(checksum.is_finite() && checksum > 1e-8);
    println!(
        "MEMORY345 {}",
        serde_json::json!({"phase":"5a","n":n,"dense":dense,"payload_bytes":payload,
        "peak_delta_bytes":stats.peak_delta,"allocated_bytes":stats.allocated,"checksum":checksum,"elapsed_s":started.elapsed().as_secs_f64()})
    );
}

// Thread-local diagnostic substitution leaves release constructors unchanged.
#[cfg(test)]
thread_local! {
    static DENSE_PERIODIC_REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn periodic_reference_for_test(mut model: Multipole, structure: &Structure) -> Result<Multipole> {
    if DENSE_PERIODIC_REFERENCE.with(std::cell::Cell::get) && model.pair3d.is_some() {
        model.ensure_dense_storage(structure.natoms);
        build_multipole_matrix_3d(
            structure, &model.mrad, GFN2_MP_DMP3, GFN2_MP_DMP5,
            model.periodic_geometry.borrow().as_ref(),
            &mut model.amat_sd, &mut model.amat_dd, &mut model.amat_sq,
        )?;
        model.pair3d = None;
    }
    Ok(model)
}

#[cfg(test)]
#[test]
#[ignore = "opt-in end-to-end periodic force convergence sensitivity"]
fn phase5_periodic_force_difference_contracts_with_scf_tolerance() {
    use crate::{xtb::Gfn2, ScfOptions};
    use mctc::io::{read_structure, CoordinateUnit};
    use std::path::Path;
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) { DENSE_PERIODIC_REFERENCE.with(|flag| flag.set(false)); }
    }
    let _reset = Reset;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench_data/pbc_supercells/Fe3O4_1x1x2.poscar");
    let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    structure.total_charge = 0.0;
    structure.num_unpaired = 8;
    let mut differences = Vec::new();
    for (label, energy_threshold, density_threshold) in
        [("default", 1e-6, 2e-5), ("tight", 1e-10, 2e-8)]
    {
        let options = ScfOptions { energy_threshold, density_threshold, max_iterations: 400,
            ..ScfOptions::default() };
        let mut outputs = Vec::new();
        for dense in [true, false] {
            DENSE_PERIODIC_REFERENCE.with(|flag| flag.set(dense));
            let mut calculation = Gfn2::default().with_spin_polarization()
                .prepare(structure.clone()).unwrap();
            let result = calculation.gradient(&options).unwrap();
            assert!(result.energy.convergence.converged, "{label} dense={dense}");
            outputs.push(result);
        }
        let force_error = outputs[0].gradient.iter().zip(outputs[1].gradient.iter())
            .map(|(a,b)| (a-b).abs()).fold(0.0, f64::max);
        let energy_error = (outputs[0].energy.total-outputs[1].energy.total).abs();
        assert!(force_error.is_finite() && energy_error.is_finite());
        println!("MEMORY345 {}", serde_json::json!({"phase":"5a-force-convergence",
            "setting":label,"energy_threshold":energy_threshold,"density_threshold":density_threshold,
            "force_error":force_error,"energy_error":energy_error,
            "iterations":[outputs[0].energy.convergence.iterations,outputs[1].energy.convergence.iterations]}));
        differences.push(force_error);
    }
    assert!(differences[1] < 1e-7, "tight SCF force discrepancy {}", differences[1]);
    assert!(differences[1] < differences[0], "tightening SCF must reduce layout sensitivity");
}
