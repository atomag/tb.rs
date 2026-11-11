use std::borrow::Cow;

use mctc::env::Real;
use ndarray::Array2;

use crate::electronic::ElectronicState;
use crate::error::{Error, Result};

pub use tblite_impl::Multipole;
#[cfg(feature = "webgpu")]
pub(crate) use tblite_impl::{
    periodic_multipole_geometry_f32, periodic_multipole_response_coefficients,
};
#[cfg(all(feature = "webgpu", test))]
pub(crate) use tblite_impl::periodic_multipole_geometry_f32_with_convention;
pub(crate) use tblite_impl::{
    build_periodic_multipole_matrices_with_damping,
    periodic_multipole_gradient_sigma_with_pair_damping,
    periodic_multipole_rank_derivatives_with_pair_damping,
    GxtbPeriodicMultipoleDerivativeConvention, PeriodicMultipoleMatrices,
    PeriodicMultipoleRankDerivatives,
};

const FORTRAN_TO_INTERNAL_QPAT_INDEX: [usize; 6] = [0, 1, 3, 2, 4, 5];
const IDENTITY_QPAT_INDEX: [usize; 6] = [0, 1, 2, 3, 4, 5];

#[derive(Debug, Clone)]
pub struct PreparedMultipoleInputs<'a> {
    pub charges: Cow<'a, [Real]>,
    pub dipoles: &'a Array2<Real>,
    pub quadrupoles_fortran: &'a Array2<Real>,
}

#[derive(Debug, Clone, Default)]
pub struct MultipoleInputScratch {}

impl MultipoleInputScratch {
    pub fn prepare<'a>(
        &'a mut self,
        wfn: &'a ElectronicState,
        nat: usize,
        ispin: usize,
    ) -> Result<PreparedMultipoleInputs<'a>> {
        let qat = wfn.qat.get(ispin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "multipole input has no atomic-charge spin channel {ispin}"
            ))
        })?;
        if qat.len() != nat {
            return Err(Error::InvalidInput(format!(
                "multipole input needs {nat} atomic charges, got {}",
                qat.len()
            )));
        }
        let charges = if let Some(slice) = qat.as_slice_memory_order() {
            Cow::Borrowed(slice)
        } else {
            Cow::Owned(qat.iter().copied().collect())
        };

        let dipoles = wfn.dpat.get(ispin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "multipole input has no dipole spin channel {ispin}"
            ))
        })?;
        if dipoles.dim() != (3, nat) {
            return Err(Error::InvalidInput(format!(
                "multipole input needs dipole shape (3,{nat}), got {:?}",
                dipoles.dim()
            )));
        }

        let quadrupoles = wfn.qpat.get(ispin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "multipole input has no quadrupole spin channel {ispin}"
            ))
        })?;
        if quadrupoles.dim() != (6, nat) {
            return Err(Error::InvalidInput(format!(
                "multipole input needs quadrupole shape (6,{nat}), got {:?}",
                quadrupoles.dim()
            )));
        }

        Ok(PreparedMultipoleInputs {
            charges,
            dipoles,
            quadrupoles_fortran: quadrupoles,
        })
    }
}

mod tblite_impl {
    //! Faithful tblite GFN2 multipole (AES/AXC) matrix implementation.
    //!
    //! Reference:
    //! - tblite/src/tblite/coulomb/multipole.f90
    //! - tblite/src/tblite/coulomb/ewald.f90

    use std::cell::{Ref, RefCell};
    use std::collections::hash_map::DefaultHasher;
    use std::f64::consts::PI;
    use std::hash::{Hash, Hasher};
    use std::ops::Range;

    use mctc::io::{PeriodicBoundary, Structure};
    use nalgebra::Matrix3;
    use ndarray::{s, Array2, Array3, Array4, ArrayBase, DataMut, Ix2};

    use crate::error::{Error, Result};
    use crate::pairwise::{unordered_pair_count, upper_triangle_row_start};
    use crate::parallel::{balanced_ranges, thread_count};
    use crate::scf::potential::{Potential, ScfPotentialScratch};
    use crate::wignerseitz::WignerSeitzCell;
    use crate::xtb::gfn2::parameters::coulomb::{
        GFN2_MP_DKERNEL, GFN2_MP_DMP3, GFN2_MP_DMP5, GFN2_MP_KEXP, GFN2_MP_QKERNEL, GFN2_MP_RAD,
        GFN2_MP_RMAX, GFN2_MP_SHIFT, GFN2_MP_VCN,
    };
    use mctc::lattice::get_lattice_points_cutoff;

    const EPS: f64 = 1.490_116_119_384_765_6e-8;
    const MULTIPOLE_COULOMB_GRADIENT_MIN_WORK_PER_THREAD: usize = 2_000;
    const CONV: f64 = 100.0 * EPS;
    const SQRT_PI: f64 = 1.772_453_850_905_516_1;
    const TWO_PI: f64 = 2.0 * PI;
    const MPSCALE_Q: [f64; 6] = [1.0, 2.0, 1.0, 2.0, 2.0, 1.0];

    #[derive(Debug, Clone, Copy, Default)]
    struct Multipole0dPairRecord {
        rx: f64,
        ry: f64,
        rz: f64,
        sd: f64,
        q5: f64,
    }

    impl Multipole0dPairRecord {
        #[inline(always)]
        fn new(rx: f64, ry: f64, rz: f64, radius: f64, kdmp3: f64, kdmp5: f64) -> Self {
            let r2 = rx * rx + ry * ry + rz * rz;
            if r2 <= EPS * EPS {
                return Self::default();
            }

            let g1 = r2.sqrt().recip();
            let g2 = g1 * g1;
            let g3 = g1 * g2;
            let g5 = g3 * g2;
            let rr = radius * g1;
            let fdmp3 = (1.0 + 6.0 * rr.powf(kdmp3)).recip();
            let fdmp5 = (1.0 + 6.0 * rr.powf(kdmp5)).recip();

            Self {
                rx,
                ry,
                rz,
                sd: g3 * fdmp3,
                q5: g5 * fdmp5,
            }
        }

        #[inline(always)]
        fn r2(self) -> f64 {
            self.rx * self.rx + self.ry * self.ry + self.rz * self.rz
        }

        #[inline(always)]
        fn dot(self, mu: [f64; 3]) -> f64 {
            self.rx * mu[0] + self.ry * mu[1] + self.rz * mu[2]
        }

        #[inline(always)]
        fn sd_vec(self) -> [f64; 3] {
            [self.rx * self.sd, self.ry * self.sd, self.rz * self.sd]
        }

        #[inline(always)]
        fn qshape(self) -> [f64; 6] {
            let x = self.rx;
            let y = self.ry;
            let z = self.rz;
            let q5 = self.q5;
            [
                x * x * q5,
                2.0 * x * y * q5,
                y * y * q5,
                2.0 * x * z * q5,
                2.0 * y * z * q5,
                z * z * q5,
            ]
        }

        #[inline(always)]
        fn dd_apply(self, mu: [f64; 3]) -> [f64; 3] {
            let diag = self.r2() * self.q5;
            let rank = 3.0 * self.q5 * self.dot(mu);
            [
                diag * mu[0] - rank * self.rx,
                diag * mu[1] - rank * self.ry,
                diag * mu[2] - rank * self.rz,
            ]
        }
    }

    #[derive(Debug, Clone)]
    pub struct Multipole0dPairOperator {
        nat: usize,
        pairs: Box<[Multipole0dPairRecord]>,
    }

    impl Multipole0dPairOperator {
        pub fn from_structure(structure: &Structure, rad: &[f64], kdmp3: f64, kdmp5: f64) -> Self {
            let nat = structure.natoms;
            assert_eq!(
                rad.len(),
                nat,
                "0D multipole operator needs one damping radius per atom"
            );
            let mut pairs = Vec::with_capacity(unordered_pair_count(nat));
            for a in 0..nat {
                let pa = structure.positions[a];
                let ra = rad[a];
                for b in (a + 1)..nat {
                    let pb = structure.positions[b];
                    pairs.push(Multipole0dPairRecord::new(
                        pb.x - pa.x,
                        pb.y - pa.y,
                        pb.z - pa.z,
                        0.5 * (ra + rad[b]),
                        kdmp3,
                        kdmp5,
                    ));
                }
            }
            Self {
                nat,
                pairs: pairs.into_boxed_slice(),
            }
        }

        #[inline(always)]
        pub fn natoms(&self) -> usize {
            self.nat
        }

        #[inline(always)]
        fn row_start(&self, a: usize) -> usize {
            upper_triangle_row_start(self.nat, a)
        }

        pub fn storage_entries(&self) -> usize {
            5 * self.pairs.len()
        }

        pub fn dense_equivalent_entries(&self) -> usize {
            18 * self.nat * self.nat
        }

        pub fn payload_bytes(&self) -> usize {
            std::mem::size_of_val(self.pairs.as_ref())
        }

        #[inline(always)]
        fn assert_input_shapes(&self, charges: &[f64], dpat: &Array2<f64>, qpat: &Array2<f64>) {
            assert_eq!(
                charges.len(),
                self.nat,
                "0D multipole operator needs one charge per atom"
            );
            assert_eq!(
                dpat.dim(),
                (3, self.nat),
                "0D multipole dipoles have the wrong shape"
            );
            assert_eq!(
                qpat.dim(),
                (6, self.nat),
                "0D multipole quadrupoles have the wrong shape"
            );
        }

        pub fn energy_aes(&self, charges: &[f64], dpat: &Array2<f64>, qpat: &Array2<f64>) -> f64 {
            self.assert_input_shapes(charges, dpat, qpat);
            let nat = self.nat;
            if nat == 0 {
                return 0.0;
            }

            if dpat.is_standard_layout() && qpat.is_standard_layout() {
                if let (Some(d), Some(q)) =
                    (dpat.as_slice_memory_order(), qpat.as_slice_memory_order())
                {
                    return self.energy_aes_slices(charges, d, q, nat);
                }
            }

            let mut energy = 0.0;
            for a in 0..nat {
                let start = self.row_start(a);
                let row = &self.pairs[start..start + nat - a - 1];
                for (off, &pair) in row.iter().enumerate() {
                    let b = a + 1 + off;
                    let da = [dpat[[0, a]], dpat[[1, a]], dpat[[2, a]]];
                    let db = [dpat[[0, b]], dpat[[1, b]], dpat[[2, b]]];
                    let r_da = pair.dot(da);
                    let r_db = pair.dot(db);

                    energy += pair.sd * (charges[b] * r_da - charges[a] * r_db);
                    energy += pair.q5 * (pair.r2() * dot3(da, db) - 3.0 * r_da * r_db);

                    let qshape = pair.qshape();
                    let mut qa = 0.0;
                    let mut qb = 0.0;
                    for (m, qm) in qshape.into_iter().enumerate() {
                        qa += qpat[[m, a]] * qm;
                        qb += qpat[[m, b]] * qm;
                    }
                    energy += charges[b] * qa + charges[a] * qb;
                }
            }
            energy
        }

        #[inline(always)]
        fn energy_aes_slices(&self, charges: &[f64], d: &[f64], qpat: &[f64], nat: usize) -> f64 {
            if nat == 0 {
                return 0.0;
            }
            // Split the flat `[component][atom]` buffers into per-component
            // slices of exactly `nat` atoms once, so every atom lookup below is
            // an index into a slice whose length is `nat`.
            let charges = &charges[..nat];
            let d = split_atom_components::<3>(d, nat);
            let q = split_atom_components::<6>(qpat, nat);
            let mut energy = 0.0;
            for a in 0..nat {
                let start = self.row_start(a);
                let row = &self.pairs[start..start + nat - a - 1];
                let da0 = d[0][a];
                let da1 = d[1][a];
                let da2 = d[2][a];
                for (off, &pair) in row.iter().enumerate() {
                    debug_assert!(a + 1 + off < nat);
                    let b = a + 1 + off;
                    let db0 = d[0][b];
                    let db1 = d[1][b];
                    let db2 = d[2][b];
                    let r_da = pair.rx * da0 + pair.ry * da1 + pair.rz * da2;
                    let r_db = pair.rx * db0 + pair.ry * db1 + pair.rz * db2;
                    let r2 = pair.rx * pair.rx + pair.ry * pair.ry + pair.rz * pair.rz;

                    energy += pair.sd * (charges[b] * r_da - charges[a] * r_db);
                    energy +=
                        pair.q5 * (r2 * (da0 * db0 + da1 * db1 + da2 * db2) - 3.0 * r_da * r_db);

                    let q0 = pair.rx * pair.rx * pair.q5;
                    let q1 = 2.0 * pair.rx * pair.ry * pair.q5;
                    let q2 = pair.ry * pair.ry * pair.q5;
                    let q3 = 2.0 * pair.rx * pair.rz * pair.q5;
                    let q4 = 2.0 * pair.ry * pair.rz * pair.q5;
                    let q5 = pair.rz * pair.rz * pair.q5;

                    let qa = q[0][a] * q0
                        + q[1][a] * q1
                        + q[2][a] * q2
                        + q[3][a] * q3
                        + q[4][a] * q4
                        + q[5][a] * q5;
                    let qb = q[0][b] * q0
                        + q[1][b] * q1
                        + q[2][b] * q2
                        + q[3][b] * q3
                        + q[4][b] * q4
                        + q[5][b] * q5;
                    energy += charges[b] * qa + charges[a] * qb;
                }
            }
            energy
        }

        pub fn accumulate_aes_energy_by_atom(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            energies: &mut [f64],
        ) {
            self.assert_input_shapes(charges, dpat, qpat);
            assert_eq!(
                energies.len(),
                self.nat,
                "0D multipole atomwise energy output has the wrong length"
            );
            let nat = self.nat;
            if nat == 0 {
                return;
            }

            if dpat.is_standard_layout() && qpat.is_standard_layout() {
                if let (Some(d), Some(q)) =
                    (dpat.as_slice_memory_order(), qpat.as_slice_memory_order())
                {
                    self.accumulate_aes_energy_by_atom_slices(charges, d, q, nat, energies);
                    return;
                }
            }

            for a in 0..nat {
                let start = self.row_start(a);
                let row = &self.pairs[start..start + nat - a - 1];
                for (off, &pair) in row.iter().enumerate() {
                    let b = a + 1 + off;
                    let da = [dpat[[0, a]], dpat[[1, a]], dpat[[2, a]]];
                    let db = [dpat[[0, b]], dpat[[1, b]], dpat[[2, b]]];
                    let r_da = pair.dot(da);
                    let r_db = pair.dot(db);

                    energies[a] += pair.sd * charges[b] * r_da;
                    energies[b] -= pair.sd * charges[a] * r_db;

                    let dd = 0.5 * pair.q5 * (pair.r2() * dot3(da, db) - 3.0 * r_da * r_db);
                    energies[a] += dd;
                    energies[b] += dd;

                    let qshape = pair.qshape();
                    let mut qa = 0.0;
                    let mut qb = 0.0;
                    for (m, qm) in qshape.into_iter().enumerate() {
                        qa += qpat[[m, a]] * qm;
                        qb += qpat[[m, b]] * qm;
                    }
                    energies[a] += charges[b] * qa;
                    energies[b] += charges[a] * qb;
                }
            }
        }

        #[inline(always)]
        fn accumulate_aes_energy_by_atom_slices(
            &self,
            charges: &[f64],
            d: &[f64],
            qpat: &[f64],
            nat: usize,
            energies: &mut [f64],
        ) {
            if nat == 0 {
                return;
            }
            // Same per-component split as `energy_aes_slices`: every atom lookup
            // becomes an index into a slice of length `nat`.
            let charges = &charges[..nat];
            let energies = &mut energies[..nat];
            let d = split_atom_components::<3>(d, nat);
            let q = split_atom_components::<6>(qpat, nat);
            for a in 0..nat {
                let start = self.row_start(a);
                let row = &self.pairs[start..start + nat - a - 1];
                let da0 = d[0][a];
                let da1 = d[1][a];
                let da2 = d[2][a];
                for (off, &pair) in row.iter().enumerate() {
                    debug_assert!(a + 1 + off < nat);
                    let b = a + 1 + off;
                    let db0 = d[0][b];
                    let db1 = d[1][b];
                    let db2 = d[2][b];
                    let r_da = pair.rx * da0 + pair.ry * da1 + pair.rz * da2;
                    let r_db = pair.rx * db0 + pair.ry * db1 + pair.rz * db2;
                    let r2 = pair.rx * pair.rx + pair.ry * pair.ry + pair.rz * pair.rz;

                    energies[a] += pair.sd * charges[b] * r_da;
                    energies[b] -= pair.sd * charges[a] * r_db;

                    let dd = 0.5
                        * pair.q5
                        * (r2 * (da0 * db0 + da1 * db1 + da2 * db2) - 3.0 * r_da * r_db);
                    energies[a] += dd;
                    energies[b] += dd;

                    let q0 = pair.rx * pair.rx * pair.q5;
                    let q1 = 2.0 * pair.rx * pair.ry * pair.q5;
                    let q2 = pair.ry * pair.ry * pair.q5;
                    let q3 = 2.0 * pair.rx * pair.rz * pair.q5;
                    let q4 = 2.0 * pair.ry * pair.rz * pair.q5;
                    let q5 = pair.rz * pair.rz * pair.q5;

                    let qa = q[0][a] * q0
                        + q[1][a] * q1
                        + q[2][a] * q2
                        + q[3][a] * q3
                        + q[4][a] * q4
                        + q[5][a] * q5;
                    let qb = q[0][b] * q0
                        + q[1][b] * q1
                        + q[2][b] * q2
                        + q[3][b] * q3
                        + q[4][b] * q4
                        + q[5][b] * q5;
                    energies[a] += charges[b] * qa;
                    energies[b] += charges[a] * qb;
                }
            }
        }

        #[inline(always)]
        fn compute_contractions_kernel_mapped<FVat, SVdp, SVqp>(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            nat: usize,
            mut add_vat: FVat,
            write_vat: bool,
            mut vdp: Option<&mut ArrayBase<SVdp, Ix2>>,
            mut vqp: Option<&mut ArrayBase<SVqp, Ix2>>,
            alpha_sd: f64,
            alpha_sd_trans: f64,
            alpha_dd: f64,
            alpha_sq: f64,
            alpha_sq_trans: f64,
            quadrupole_component_map: &[usize; 6],
        ) where
            FVat: FnMut(usize, f64),
            SVdp: DataMut<Elem = f64>,
            SVqp: DataMut<Elem = f64>,
        {
            assert_eq!(
                nat, self.nat,
                "0D multipole contraction atom count does not match the operator"
            );
            let do_sd = alpha_sd != 0.0;
            let do_sd_trans = alpha_sd_trans != 0.0;
            let do_dd = alpha_dd != 0.0;
            let do_sq = alpha_sq != 0.0;
            let do_sq_trans = alpha_sq_trans != 0.0;

            if *quadrupole_component_map == crate::coulomb::multipole::IDENTITY_QPAT_INDEX
                && dpat.is_standard_layout()
                && qpat.is_standard_layout()
                && vdp.as_ref().map_or(true, |out| out.is_standard_layout())
                && vqp.as_ref().map_or(true, |out| out.is_standard_layout())
            {
                if let (Some(d), Some(q)) =
                    (dpat.as_slice_memory_order(), qpat.as_slice_memory_order())
                {
                    let vdp_slice = vdp
                        .as_deref_mut()
                        .map(|out| out.as_slice_memory_order_mut().expect("standard vdp slice"));
                    let vqp_slice = vqp
                        .as_deref_mut()
                        .map(|out| out.as_slice_memory_order_mut().expect("standard vqp slice"));
                    self.compute_contractions_kernel_slices(
                        charges,
                        d,
                        q,
                        nat,
                        &mut add_vat,
                        write_vat,
                        vdp_slice,
                        vqp_slice,
                        alpha_sd,
                        alpha_sd_trans,
                        alpha_dd,
                        alpha_sq,
                        alpha_sq_trans,
                        do_sd,
                        do_sd_trans,
                        do_dd,
                        do_sq,
                        do_sq_trans,
                    );
                    return;
                }
            }

            for a in 0..nat {
                let start = self.row_start(a);
                let row = &self.pairs[start..start + nat - a - 1];
                for (off, &pair) in row.iter().enumerate() {
                    let b = a + 1 + off;
                    let sd_vec = pair.sd_vec();
                    if let Some(ref mut out_vdp) = vdp {
                        if do_sd {
                            let qb = alpha_sd * charges[b];
                            let qa = alpha_sd * charges[a];
                            out_vdp[[0, a]] += sd_vec[0] * qb;
                            out_vdp[[1, a]] += sd_vec[1] * qb;
                            out_vdp[[2, a]] += sd_vec[2] * qb;
                            out_vdp[[0, b]] -= sd_vec[0] * qa;
                            out_vdp[[1, b]] -= sd_vec[1] * qa;
                            out_vdp[[2, b]] -= sd_vec[2] * qa;
                        }
                        if do_dd {
                            let da = [dpat[[0, a]], dpat[[1, a]], dpat[[2, a]]];
                            let db = [dpat[[0, b]], dpat[[1, b]], dpat[[2, b]]];
                            let adb = pair.dd_apply(db);
                            let ada = pair.dd_apply(da);
                            out_vdp[[0, a]] += alpha_dd * adb[0];
                            out_vdp[[1, a]] += alpha_dd * adb[1];
                            out_vdp[[2, a]] += alpha_dd * adb[2];
                            out_vdp[[0, b]] += alpha_dd * ada[0];
                            out_vdp[[1, b]] += alpha_dd * ada[1];
                            out_vdp[[2, b]] += alpha_dd * ada[2];
                        }
                    }

                    if write_vat && do_sd_trans {
                        let da = [dpat[[0, a]], dpat[[1, a]], dpat[[2, a]]];
                        let db = [dpat[[0, b]], dpat[[1, b]], dpat[[2, b]]];
                        add_vat(b, alpha_sd_trans * dot3(sd_vec, da));
                        add_vat(a, -alpha_sd_trans * dot3(sd_vec, db));
                    }

                    if do_sq || do_sq_trans {
                        let qshape = pair.qshape();
                        if let Some(ref mut out_vqp) = vqp {
                            if do_sq {
                                let qb = alpha_sq * charges[b];
                                let qa = alpha_sq * charges[a];
                                for (m, qm) in qshape.into_iter().enumerate() {
                                    let row = quadrupole_component_map[m];
                                    out_vqp[[row, a]] += qm * qb;
                                    out_vqp[[row, b]] += qm * qa;
                                }
                            }
                        }
                        if write_vat && do_sq_trans {
                            let mut qa = 0.0;
                            let mut qb = 0.0;
                            for (m, qm) in qshape.into_iter().enumerate() {
                                qa += qm * qpat[[m, a]];
                                qb += qm * qpat[[m, b]];
                            }
                            add_vat(b, alpha_sq_trans * qa);
                            add_vat(a, alpha_sq_trans * qb);
                        }
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn compute_contractions_kernel_slices<FVat>(
            &self,
            charges: &[f64],
            d: &[f64],
            qpat: &[f64],
            nat: usize,
            add_vat: &mut FVat,
            write_vat: bool,
            vdp: Option<&mut [f64]>,
            vqp: Option<&mut [f64]>,
            alpha_sd: f64,
            alpha_sd_trans: f64,
            alpha_dd: f64,
            alpha_sq: f64,
            alpha_sq_trans: f64,
            do_sd: bool,
            do_sd_trans: bool,
            do_dd: bool,
            do_sq: bool,
            do_sq_trans: bool,
        ) where
            FVat: FnMut(usize, f64),
        {
            if nat == 0 {
                return;
            }
            // Same per-component split as `energy_aes_slices`: every atom lookup
            // becomes an index into a slice of length `nat`.
            let charges = &charges[..nat];
            let d = split_atom_components::<3>(d, nat);
            let qpat = split_atom_components::<6>(qpat, nat);
            let mut vdp = vdp.map(|out| split_atom_components_mut::<3>(out, nat));
            let mut vqp = vqp.map(|out| split_atom_components_mut::<6>(out, nat));
            for a in 0..nat {
                let start = self.row_start(a);
                let row = &self.pairs[start..start + nat - a - 1];
                let da0 = d[0][a];
                let da1 = d[1][a];
                let da2 = d[2][a];
                for (off, &pair) in row.iter().enumerate() {
                    debug_assert!(a + 1 + off < nat);
                    let b = a + 1 + off;
                    let rxsd = pair.rx * pair.sd;
                    let rysd = pair.ry * pair.sd;
                    let rzsd = pair.rz * pair.sd;

                    if let Some(out) = vdp.as_mut() {
                        if do_sd {
                            let qb = alpha_sd * charges[b];
                            let qa = alpha_sd * charges[a];
                            out[0][a] += rxsd * qb;
                            out[1][a] += rysd * qb;
                            out[2][a] += rzsd * qb;
                            out[0][b] -= rxsd * qa;
                            out[1][b] -= rysd * qa;
                            out[2][b] -= rzsd * qa;
                        }

                        if do_dd {
                            let db0 = d[0][b];
                            let db1 = d[1][b];
                            let db2 = d[2][b];
                            let r2 = pair.rx * pair.rx + pair.ry * pair.ry + pair.rz * pair.rz;
                            let diag = r2 * pair.q5;
                            let rank_a =
                                3.0 * pair.q5 * (pair.rx * da0 + pair.ry * da1 + pair.rz * da2);
                            let rank_b =
                                3.0 * pair.q5 * (pair.rx * db0 + pair.ry * db1 + pair.rz * db2);
                            out[0][a] += alpha_dd * (diag * db0 - rank_b * pair.rx);
                            out[1][a] += alpha_dd * (diag * db1 - rank_b * pair.ry);
                            out[2][a] += alpha_dd * (diag * db2 - rank_b * pair.rz);
                            out[0][b] += alpha_dd * (diag * da0 - rank_a * pair.rx);
                            out[1][b] += alpha_dd * (diag * da1 - rank_a * pair.ry);
                            out[2][b] += alpha_dd * (diag * da2 - rank_a * pair.rz);
                        }
                    }

                    if write_vat && do_sd_trans {
                        let db0 = d[0][b];
                        let db1 = d[1][b];
                        let db2 = d[2][b];
                        add_vat(b, alpha_sd_trans * (rxsd * da0 + rysd * da1 + rzsd * da2));
                        add_vat(a, -alpha_sd_trans * (rxsd * db0 + rysd * db1 + rzsd * db2));
                    }

                    if do_sq || do_sq_trans {
                        let q0 = pair.rx * pair.rx * pair.q5;
                        let q1 = 2.0 * pair.rx * pair.ry * pair.q5;
                        let q2 = pair.ry * pair.ry * pair.q5;
                        let q3 = 2.0 * pair.rx * pair.rz * pair.q5;
                        let q4 = 2.0 * pair.ry * pair.rz * pair.q5;
                        let q5 = pair.rz * pair.rz * pair.q5;

                        if do_sq {
                            if let Some(out) = vqp.as_mut() {
                                let qb = alpha_sq * charges[b];
                                let qa = alpha_sq * charges[a];
                                out[0][a] += q0 * qb;
                                out[1][a] += q1 * qb;
                                out[2][a] += q2 * qb;
                                out[3][a] += q3 * qb;
                                out[4][a] += q4 * qb;
                                out[5][a] += q5 * qb;
                                out[0][b] += q0 * qa;
                                out[1][b] += q1 * qa;
                                out[2][b] += q2 * qa;
                                out[3][b] += q3 * qa;
                                out[4][b] += q4 * qa;
                                out[5][b] += q5 * qa;
                            }
                        }

                        if write_vat && do_sq_trans {
                            let qa = q0 * qpat[0][a]
                                + q1 * qpat[1][a]
                                + q2 * qpat[2][a]
                                + q3 * qpat[3][a]
                                + q4 * qpat[4][a]
                                + q5 * qpat[5][a];
                            let qb = q0 * qpat[0][b]
                                + q1 * qpat[1][b]
                                + q2 * qpat[2][b]
                                + q3 * qpat[3][b]
                                + q4 * qpat[4][b]
                                + q5 * qpat[5][b];
                            add_vat(b, alpha_sq_trans * qa);
                            add_vat(a, alpha_sq_trans * qb);
                        }
                    }
                }
            }
        }
    }

    #[derive(Debug, Clone)]
    struct MultipolePeriodicGeometry {
        signature: u64,
        alpha: f64,
        dtrans: Array2<f64>,
        rtrans: Array2<f64>,
        wsc: WignerSeitzCell,
    }

    /// Three periodic multipole matrices used by g-xTB AES.
    ///
    /// The higher dipole-quadrupole and quadrupole-quadrupole matrices are
    /// exact zeros in the released 3D dispatcher and therefore are not stored.
    #[derive(Debug, Clone, PartialEq)]
    pub(crate) struct PeriodicMultipoleMatrices {
        pub amat_sd: Array3<f64>,
        pub amat_dd: Array4<f64>,
        pub amat_sq: Array3<f64>,
    }

    /// Compact geometry payload for resident periodic multipole/AES kernels.
    ///
    /// Dense `nat x nat` Ewald matrices are intentionally absent. Pair image
    /// topology, direct/reciprocal translations, and atomic positions are the
    /// only geometry-dependent payloads crossing the host/device boundary.
    #[derive(Debug, Clone)]
    pub(crate) struct PeriodicMultipoleGeometryF32 {
        pub alpha: f32,
        pub volume: f32,
        pub positions: Vec<[f32; 4]>,
        pub direct_translations: Vec<[f32; 4]>,
        pub reciprocal_translations: Vec<[f32; 4]>,
        pub ws_translations: Vec<[f32; 4]>,
        pub pair_offsets: Vec<u32>,
        pub image_indices: Vec<u32>,
    }

    pub(crate) fn periodic_multipole_geometry_f32(
        structure: &Structure,
    ) -> Result<PeriodicMultipoleGeometryF32> {
        periodic_multipole_geometry_f32_with_convention(
            structure, GxtbPeriodicMultipoleDerivativeConvention::Variational,
        )
    }

    pub(crate) fn periodic_multipole_geometry_f32_with_convention(
        structure: &Structure,
        convention: GxtbPeriodicMultipoleDerivativeConvention,
    ) -> Result<PeriodicMultipoleGeometryF32> {
        let nat = structure.natoms;
        let geometry = Multipole::build_gxtb_periodic_geometry(
            structure, convention,
        )?.ok_or_else(|| {
            Error::InvalidInput("resident periodic multipole geometry requires bulk PBC".into())
        })?;
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("periodic multipole requires a lattice".into()))?
            .vectors;
        let volume = lattice.determinant().abs();
        if nat == 0 || !volume.is_finite() || volume <= EPS || !geometry.alpha.is_finite() {
            return Err(Error::InvalidInput(
                "resident periodic multipole geometry has invalid extent or Ewald parameters"
                    .into(),
            ));
        }
        let pack_columns = |matrix: &Array2<f64>, label: &str| -> Result<Vec<[f32; 4]>> {
            if matrix.nrows() != 3 {
                return Err(Error::InvalidInput(format!(
                    "resident periodic {label} needs three Cartesian rows"
                )));
            }
            matrix
                .columns()
                .into_iter()
                .map(|column| {
                    let value = [column[0] as f32, column[1] as f32, column[2] as f32, 0.0];
                    if value[..3].iter().all(|component| component.is_finite()) {
                        Ok(value)
                    } else {
                        Err(Error::InvalidInput(format!(
                            "resident periodic {label} exceeds finite f32 range"
                        )))
                    }
                })
                .collect()
        };
        let positions = structure
            .positions
            .iter()
            .map(|position| {
                let value = [position.x as f32, position.y as f32, position.z as f32, 0.0];
                if value[..3].iter().all(|component| component.is_finite()) {
                    Ok(value)
                } else {
                    Err(Error::InvalidInput(
                        "resident periodic position exceeds finite f32 range".into(),
                    ))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let direct_translations = pack_columns(&geometry.dtrans, "direct translation")?;
        let reciprocal_translations = pack_columns(&geometry.rtrans, "reciprocal translation")?;
        let ws_translations = pack_columns(&geometry.wsc.trans, "Wigner-Seitz translation")?;
        let pair_count = nat.checked_mul(nat).ok_or_else(|| {
            Error::InvalidInput("periodic multipole pair extent overflows usize".into())
        })?;
        let mut pair_offsets = Vec::with_capacity(pair_count + 1);
        let mut image_indices = Vec::new();
        pair_offsets.push(0);
        for source in 0..nat {
            for target in 0..nat {
                let nimg = geometry.wsc.nimg[[source, target]];
                for image in 0..nimg {
                    image_indices.push(
                        u32::try_from(geometry.wsc.tridx[[image, source, target]]).map_err(
                            |_| {
                                Error::InvalidInput(
                                    "periodic multipole translation index exceeds u32".into(),
                                )
                            },
                        )?,
                    );
                }
                pair_offsets.push(u32::try_from(image_indices.len()).map_err(|_| {
                    Error::InvalidInput("periodic multipole image list exceeds u32".into())
                })?);
            }
        }
        Ok(PeriodicMultipoleGeometryF32 {
            alpha: geometry.alpha as f32,
            volume: volume as f32,
            positions,
            direct_translations,
            reciprocal_translations,
            ws_translations,
            pair_offsets,
            image_indices,
        })
    }

    /// Select the documented derivative owner for the periodic g-xTB AES
    /// kernel. The released branch is pinned by the checked-in
    /// `crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/aes_derivative_boundary.json`
    /// capture; the paper branch differentiates the SI Eq. 116/117 energy
    /// represented by the matrix builder.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum GxtbPeriodicMultipoleDerivativeConvention {
        Variational,
        UnscaledFirstDipoleNoTrace,
    }

    /// Build the three-matrix periodic Ewald operator with a caller-owned pair
    /// damping law and explicit long-range limits.
    ///
    /// This shares the lattice, Wigner-Seitz, reciprocal, and self-term
    /// implementation with the translated tblite multipole path.  g-xTB owns
    /// a different pair damping callback and atom-wise dipole response scale,
    /// but the 3D Ewald topology is identical. For g-xTB, SI Eq. 117 supplies
    /// `ewald_asymptote_sd = k3` and `ewald_asymptote_d2 = k5`; every
    /// reciprocal, self, and surface contribution must carry that limit.
    pub(crate) fn build_periodic_multipole_matrices_with_damping<F>(
        structure: &Structure,
        reference_distances: &Array2<f64>,
        dipole_response_scale: &[f64],
        ewald_asymptote_sd: f64,
        ewald_asymptote_d2: f64,
        convention: GxtbPeriodicMultipoleDerivativeConvention,
        mut damping: F,
    ) -> Result<PeriodicMultipoleMatrices>
    where
        F: FnMut(f64, f64) -> (f64, f64),
    {
        let nat = structure.natoms;
        if reference_distances.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "periodic multipole reference distances have shape {:?}, expected ({nat}, {nat})",
                reference_distances.dim()
            )));
        }
        if dipole_response_scale.len() != nat {
            return Err(Error::InvalidInput(format!(
                "periodic multipole needs {nat} dipole response scales, got {}",
                dipole_response_scale.len()
            )));
        }
        let mut matrices = PeriodicMultipoleMatrices {
            amat_sd: Array3::zeros((3, nat, nat)),
            amat_dd: Array4::zeros((3, nat, 3, nat)),
            amat_sq: Array3::zeros((6, nat, nat)),
        };
        if nat == 0 {
            return Ok(matrices);
        }
        let geometry = Multipole::build_gxtb_periodic_geometry(structure, convention)?.ok_or_else(|| {
            mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
        })?;
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| {
                mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
            })?
            .vectors;
        let volume = lattice.determinant().abs();
        if volume <= EPS {
            return Err(Error::InvalidInput(
                "periodic multipole lattice has zero volume".to_string(),
            ));
        }

        for iat in 0..nat {
            for jat in 0..nat {
                let nimg = geometry.wsc.nimg[[iat, jat]];
                if nimg == 0 {
                    continue;
                }
                let wsw = 1.0 / nimg as f64;
                let sd_scale = dipole_response_scale[jat];
                let dd_scale = dipole_response_scale[iat] * dipole_response_scale[jat];
                for img in 0..nimg {
                    let tr = geometry.wsc.tridx[[img, iat, jat]];
                    let vec = [
                        structure.positions[iat].x
                            - structure.positions[jat].x
                            - geometry.wsc.trans[[0, tr]],
                        structure.positions[iat].y
                            - structure.positions[jat].y
                            - geometry.wsc.trans[[1, tr]],
                        structure.positions[iat].z
                            - structure.positions[jat].z
                            - geometry.wsc.trans[[2, tr]],
                    ];
                    let reference_distance = reference_distances[[iat, jat]];
                    let (r_sd, r_dd, r_sq) = gxtb_amat_sdq_rec_3d(
                        vec, volume, geometry.alpha, &geometry.rtrans, convention,
                    );
                    let (d_sd, d_dd, d_sq) = amat_sdq_dir_3d_with_pair_damping(
                        vec,
                        reference_distance,
                        geometry.alpha,
                        &geometry.dtrans,
                        ewald_asymptote_sd,
                        ewald_asymptote_d2,
                        &mut damping,
                    );
                    for k in 0..3 {
                        matrices.amat_sd[[k, jat, iat]] +=
                            wsw * sd_scale * (d_sd[k] + ewald_asymptote_sd * r_sd[k]);
                        for l in 0..3 {
                            matrices.amat_dd[[k, jat, l, iat]] +=
                                wsw * dd_scale * (d_dd[k][l] + ewald_asymptote_d2 * r_dd[k][l]);
                        }
                    }
                    for m in 0..6 {
                        matrices.amat_sq[[m, jat, iat]] +=
                            wsw * (d_sq[m] + ewald_asymptote_d2 * r_sq[m]);
                    }
                }
            }
        }

        let rr_dd = -2.0 / 3.0 * geometry.alpha.powi(3) / SQRT_PI;
        let rr_sq = 4.0 / 9.0 * geometry.alpha.powi(3) / SQRT_PI;
        for iat in 0..nat {
            let scale2 = dipole_response_scale[iat] * dipole_response_scale[iat];
            for k in 0..3 {
                matrices.amat_dd[[k, iat, k, iat]] += 2.0 * ewald_asymptote_d2 * rr_dd * scale2;
            }
            matrices.amat_sq[[0, iat, iat]] += ewald_asymptote_d2 * rr_sq;
            matrices.amat_sq[[2, iat, iat]] += ewald_asymptote_d2 * rr_sq;
            matrices.amat_sq[[5, iat, iat]] += ewald_asymptote_d2 * rr_sq;
        }

        // Dipole surface term: the plain (tinfoil) Ewald summed above rewards
        // a uniformly polarized lattice with the Lorentz local-field energy
        // -(2π/3V)|Σ_A s_A μ_A|², so any SCF whose electronic polarization
        // cost is soft enough collapses into an unphysical ferroelectric
        // state (observed on rocksalt MgO: ~6 a.u. atomic dipoles, inverted
        // charges, uniform per-sublattice eV/Å forces). The vacuum
        // (spherical) boundary convention adds +(2π/3V)|Σ_A s_A μ_A|²,
        // exactly cancelling the uniform-mode attraction; it depends only on
        // the atomic dipoles, so it is translation invariant, has zero
        // position gradient, vanishes for molecules, and vanishes for any
        // configuration whose scaled atomic dipoles sum to zero.
        let surface = 4.0 * std::f64::consts::PI / (3.0 * volume);
        for iat in 0..nat {
            for jat in 0..nat {
                let scale = dipole_response_scale[iat] * dipole_response_scale[jat];
                for k in 0..3 {
                    matrices.amat_dd[[k, iat, k, jat]] += ewald_asymptote_d2 * surface * scale;
                }
            }
        }
        Ok(matrices)
    }

    /// Accumulate the derivative of the three-matrix periodic Ewald operator
    /// built by [`build_periodic_multipole_matrices_with_damping`] and return
    /// the worker's atom-wise dipole-response-scale adjoint.
    ///
    /// `damping` returns `(f3, df3/dr, f5, df5/dr)` for the caller-owned pair
    /// damping law.  Dipole response scales are applied to the SD target and
    /// both DD endpoints exactly as in the matrix builder.  The three weights
    /// select the SD, DD, and SQ channels; periodic DQ/QQ are absent.
    ///
    /// The x86 worker's scale adjoint is intentionally not the derivative of
    /// the complete Ewald matrix. It accumulates the two direct-space endpoint
    /// outputs and the analytic DD self correction, but the reciprocal helper
    /// has no endpoint outputs. The paper caller ignores this partial adjoint
    /// and contracts the complete cached matrices; the named released caller
    /// preserves it as part of the captured binary boundary.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn periodic_multipole_gradient_sigma_with_pair_damping<F>(
        structure: &Structure,
        reference_distances: &Array2<f64>,
        dipole_response_scale: &[f64],
        charges: &[f64],
        dpat: &Array2<f64>,
        qpat: &Array2<f64>,
        alpha_sd: f64,
        alpha_dd: f64,
        alpha_sq: f64,
        ewald_asymptote_sd: f64,
        ewald_asymptote_d2: f64,
        derivative_convention: GxtbPeriodicMultipoleDerivativeConvention,
        mut damping: F,
        gradient: &mut Array2<f64>,
        sigma: &mut Array2<f64>,
    ) -> Result<Vec<f64>>
    where
        F: FnMut(f64, f64) -> (f64, f64, f64, f64),
    {
        let nat = structure.natoms;
        if reference_distances.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "periodic multipole derivative reference distances have shape {:?}, expected ({nat}, {nat})",
                reference_distances.dim()
            )));
        }
        if dipole_response_scale.len() != nat
            || charges.len() != nat
            || dpat.dim() != (3, nat)
            || qpat.dim() != (6, nat)
        {
            return Err(Error::InvalidInput(
                "periodic multipole derivative inputs do not match the structure".to_string(),
            ));
        }
        if gradient.dim() != (nat, 3) || sigma.dim() != (3, 3) {
            return Err(Error::InvalidInput(
                "periodic multipole derivative outputs have the wrong shape".to_string(),
            ));
        }
        if nat == 0 {
            return Ok(vec![0.0; nat]);
        }
        let geometry = Multipole::build_gxtb_periodic_geometry(structure, derivative_convention)?.ok_or_else(|| {
            mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
        })?;
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| {
                mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
            })?
            .vectors;
        let volume = lattice.determinant().abs();
        if volume <= EPS {
            return Err(Error::InvalidInput(
                "periodic multipole lattice has zero volume".to_string(),
            ));
        }

        let mut scale_adjoint = vec![0.0; nat];

        for iat in 0..nat {
            for jat in 0..iat {
                let nimg = geometry.wsc.nimg[[iat, jat]];
                if nimg == 0 {
                    continue;
                }
                let wsw = 1.0 / nimg as f64;
                let qi = charges[iat];
                let qj = charges[jat];
                let si = dipole_response_scale[iat];
                let sj = dipole_response_scale[jat];
                let mi = [
                    si * dpat[[0, iat]],
                    si * dpat[[1, iat]],
                    si * dpat[[2, iat]],
                ];
                let mj = [
                    sj * dpat[[0, jat]],
                    sj * dpat[[1, jat]],
                    sj * dpat[[2, jat]],
                ];
                let ri = [dpat[[0, iat]], dpat[[1, iat]], dpat[[2, iat]]];
                let rj = [dpat[[0, jat]], dpat[[1, jat]], dpat[[2, jat]]];
                let ti = [
                    qpat[[0, iat]],
                    qpat[[1, iat]],
                    qpat[[2, iat]],
                    qpat[[3, iat]],
                    qpat[[4, iat]],
                    qpat[[5, iat]],
                ];
                let tj = [
                    qpat[[0, jat]],
                    qpat[[1, jat]],
                    qpat[[2, jat]],
                    qpat[[3, jat]],
                    qpat[[4, jat]],
                    qpat[[5, jat]],
                ];
                let mut pair_dg = [0.0; 3];
                let mut pair_ds = [[0.0; 3]; 3];
                for img in 0..nimg {
                    let tr = geometry.wsc.tridx[[img, iat, jat]];
                    let vec = [
                        structure.positions[jat].x - structure.positions[iat].x
                            + geometry.wsc.trans[[0, tr]],
                        structure.positions[jat].y - structure.positions[iat].y
                            + geometry.wsc.trans[[1, tr]],
                        structure.positions[jat].z - structure.positions[iat].z
                            + geometry.wsc.trans[[2, tr]],
                    ];
                    let (dgr, dsr) = get_damat_sdq_rec_gradient_3d_weighted(
                        vec,
                        qi,
                        qj,
                        mi,
                        mj,
                        ti,
                        tj,
                        volume,
                        geometry.alpha,
                        &geometry.rtrans,
                        alpha_sd * ewald_asymptote_sd,
                        alpha_dd * ewald_asymptote_d2,
                        alpha_sq * ewald_asymptote_d2,
                        derivative_convention,
                    );
                    let (dgd, dsd, endpoint_i, endpoint_j) =
                        get_damat_sdq_dir_gradient_3d_with_pair_damping(
                            vec,
                            qi,
                            qj,
                            mi,
                            mj,
                            ri,
                            rj,
                            ti,
                            tj,
                            reference_distances[[iat, jat]],
                            geometry.alpha,
                            &geometry.dtrans,
                            alpha_sd,
                            alpha_dd,
                            alpha_sq,
                            ewald_asymptote_sd,
                            ewald_asymptote_d2,
                            derivative_convention,
                            &mut damping,
                        );
                    scale_adjoint[iat] += wsw * endpoint_i;
                    scale_adjoint[jat] += wsw * endpoint_j;
                    for k in 0..3 {
                        pair_dg[k] += wsw * (dgd[k] + dgr[k]);
                    }
                    add_scaled_sigma_to_array(&mut pair_ds, &dsd, wsw);
                    add_scaled_sigma_to_array(&mut pair_ds, &dsr, wsw);
                }
                accumulate_gradient_pair(iat, jat, &pair_dg, gradient);
                accumulate_sigma_matrix(&pair_ds, sigma, 1.0);
            }
        }

        for iat in 0..nat {
            let nimg = geometry.wsc.nimg[[iat, iat]];
            if nimg == 0 {
                continue;
            }
            let wsw = 1.0 / nimg as f64;
            let qi = charges[iat];
            let scale = dipole_response_scale[iat];
            let mi = [
                scale * dpat[[0, iat]],
                scale * dpat[[1, iat]],
                scale * dpat[[2, iat]],
            ];
            let ri = [dpat[[0, iat]], dpat[[1, iat]], dpat[[2, iat]]];
            let ti = [
                qpat[[0, iat]],
                qpat[[1, iat]],
                qpat[[2, iat]],
                qpat[[3, iat]],
                qpat[[4, iat]],
                qpat[[5, iat]],
            ];
            let mut self_ds = [[0.0; 3]; 3];
            for img in 0..nimg {
                let tr = geometry.wsc.tridx[[img, iat, iat]];
                let vec = [
                    geometry.wsc.trans[[0, tr]],
                    geometry.wsc.trans[[1, tr]],
                    geometry.wsc.trans[[2, tr]],
                ];
                let (_, dsr) = get_damat_sdq_rec_gradient_3d_weighted(
                    vec,
                    qi,
                    qi,
                    mi,
                    mi,
                    ti,
                    ti,
                    volume,
                    geometry.alpha,
                    &geometry.rtrans,
                    alpha_sd * ewald_asymptote_sd,
                    alpha_dd * ewald_asymptote_d2,
                    alpha_sq * ewald_asymptote_d2,
                    derivative_convention,
                );
                let (_, dsd, endpoint_i, _) = get_damat_sdq_dir_gradient_3d_with_pair_damping(
                    vec,
                    qi,
                    qi,
                    mi,
                    mi,
                    ri,
                    ri,
                    ti,
                    ti,
                    reference_distances[[iat, iat]],
                    geometry.alpha,
                    &geometry.dtrans,
                    alpha_sd,
                    alpha_dd,
                    alpha_sq,
                    ewald_asymptote_sd,
                    ewald_asymptote_d2,
                    derivative_convention,
                    &mut damping,
                );
                // For a self pair the two endpoint derivatives are equal;
                // the released worker consumes one of them, which is exactly
                // the derivative of the half-weighted self-pair energy.
                scale_adjoint[iat] += wsw * endpoint_i;
                add_scaled_sigma_to_array(&mut self_ds, &dsr, wsw);
                add_scaled_sigma_to_array(&mut self_ds, &dsd, wsw);
            }
            accumulate_sigma_matrix(&self_ds, sigma, 0.5);
        }

        let rr_dd = -2.0 / 3.0 * geometry.alpha.powi(3) / SQRT_PI;
        if alpha_dd != 0.0 {
            for iat in 0..nat {
                let raw_norm2 = (0..3)
                    .map(|axis| dpat[[axis, iat]] * dpat[[axis, iat]])
                    .sum::<f64>();
                scale_adjoint[iat] += alpha_dd
                    * ewald_asymptote_d2
                    * 2.0
                    * rr_dd
                    * dipole_response_scale[iat]
                    * raw_norm2;
            }
        }
        if matches!(derivative_convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) {
            let (dd, sq) = periodic_multipole_volume_energies(volume,
                ewald_asymptote_d2, dipole_response_scale, charges, dpat, qpat);
            for axis in 0..3 {
                sigma[[axis, axis]] -= alpha_dd * dd + alpha_sq * sq;
            }
        }
        Ok(scale_adjoint)
    }

    // Differentiate the forward reciprocal k=0 constants and the explicit
    // vacuum surface term, all proportional to V^{-1}. The DD coefficient
    // is 4pi/V * (1/12 + 1/6): half the reciprocal matrix plus half the
    // vacuum matrix. SQ contracts the complete charge/quadrupole matrix.
    fn periodic_multipole_volume_energies(
        volume: f64, asymptote: f64, scales: &[f64], charges: &[f64],
        dipoles: &Array2<f64>, quadrupoles: &Array2<f64>,
    ) -> (f64, f64) {
        let mut total_dipole = [0.0; 3];
        let mut total_charge = 0.0;
        let mut total_trace = 0.0;
        for atom in 0..charges.len() {
            total_charge += charges[atom];
            total_trace += quadrupoles[[0,atom]] + quadrupoles[[2,atom]] + quadrupoles[[5,atom]];
            for axis in 0..3 {
                total_dipole[axis] += scales[atom] * dipoles[[axis,atom]];
            }
        }
        let factor = asymptote * 4.0 * PI / volume;
        (factor * dot3(total_dipole, total_dipole) / 4.0,
            -factor * total_charge * total_trace / 9.0)
    }

    pub(crate) struct PeriodicMultipoleRankDerivatives {
        pub gradient: [Array2<f64>; 3],
        pub sigma: [Array2<f64>; 3],
        pub scale_adjoint: [Vec<f64>; 3],
    }

    /// Evaluate the three active periodic SD/DD/SQ derivative ranks in one
    /// Ewald direct/reciprocal traversal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn periodic_multipole_rank_derivatives_with_pair_damping<F>(
        structure: &Structure,
        reference_distances: &Array2<f64>,
        dipole_response_scale: &[f64],
        charges: &[f64],
        dpat: &Array2<f64>,
        qpat: &Array2<f64>,
        ewald_asymptote_sd: f64,
        ewald_asymptote_d2: f64,
        derivative_convention: GxtbPeriodicMultipoleDerivativeConvention,
        mut damping: F,
    ) -> Result<PeriodicMultipoleRankDerivatives>
    where
        F: FnMut(f64, f64) -> (f64, f64, f64, f64),
    {
        let nat = structure.natoms;
        if reference_distances.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "periodic multipole rank derivative reference distances have shape {:?}, expected ({nat}, {nat})",
                reference_distances.dim()
            )));
        }
        if dipole_response_scale.len() != nat
            || charges.len() != nat
            || dpat.dim() != (3, nat)
            || qpat.dim() != (6, nat)
        {
            return Err(Error::InvalidInput(
                "periodic multipole rank derivative inputs do not match the structure".to_string(),
            ));
        }
        let mut output = PeriodicMultipoleRankDerivatives {
            gradient: std::array::from_fn(|_| Array2::zeros((nat, 3))),
            sigma: std::array::from_fn(|_| Array2::zeros((3, 3))),
            scale_adjoint: std::array::from_fn(|_| vec![0.0; nat]),
        };
        if nat == 0 {
            return Ok(output);
        }
        let geometry = Multipole::build_gxtb_periodic_geometry(structure, derivative_convention)?.ok_or_else(|| {
            mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
        })?;
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| {
                mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
            })?
            .vectors;
        let volume = lattice.determinant().abs();
        if volume <= EPS {
            return Err(Error::InvalidInput(
                "periodic multipole lattice has zero volume".to_string(),
            ));
        }

        for iat in 0..nat {
            for jat in 0..iat {
                let nimg = geometry.wsc.nimg[[iat, jat]];
                if nimg == 0 {
                    continue;
                }
                let wsw = 1.0 / nimg as f64;
                let qi = charges[iat];
                let qj = charges[jat];
                let si = dipole_response_scale[iat];
                let sj = dipole_response_scale[jat];
                let mi = [
                    si * dpat[[0, iat]],
                    si * dpat[[1, iat]],
                    si * dpat[[2, iat]],
                ];
                let mj = [
                    sj * dpat[[0, jat]],
                    sj * dpat[[1, jat]],
                    sj * dpat[[2, jat]],
                ];
                let ri = [dpat[[0, iat]], dpat[[1, iat]], dpat[[2, iat]]];
                let rj = [dpat[[0, jat]], dpat[[1, jat]], dpat[[2, jat]]];
                let ti = [
                    qpat[[0, iat]],
                    qpat[[1, iat]],
                    qpat[[2, iat]],
                    qpat[[3, iat]],
                    qpat[[4, iat]],
                    qpat[[5, iat]],
                ];
                let tj = [
                    qpat[[0, jat]],
                    qpat[[1, jat]],
                    qpat[[2, jat]],
                    qpat[[3, jat]],
                    qpat[[4, jat]],
                    qpat[[5, jat]],
                ];
                let mut pair_dg = [[0.0; 3]; 3];
                let mut pair_ds = [[[0.0; 3]; 3]; 3];
                for img in 0..nimg {
                    let tr = geometry.wsc.tridx[[img, iat, jat]];
                    let vec = [
                        structure.positions[jat].x - structure.positions[iat].x
                            + geometry.wsc.trans[[0, tr]],
                        structure.positions[jat].y - structure.positions[iat].y
                            + geometry.wsc.trans[[1, tr]],
                        structure.positions[jat].z - structure.positions[iat].z
                            + geometry.wsc.trans[[2, tr]],
                    ];
                    let (dgr, dsr) = get_damat_sdq_rec_gradient_3d_ranks(
                        vec,
                        qi,
                        qj,
                        mi,
                        mj,
                        ti,
                        tj,
                        volume,
                        geometry.alpha,
                        &geometry.rtrans,
                        ewald_asymptote_sd,
                        ewald_asymptote_d2,
                        derivative_convention,
                    );
                    let (dgd, dsd, endpoints) =
                        get_damat_sdq_dir_gradient_3d_ranks_with_pair_damping(
                            vec,
                            qi,
                            qj,
                            mi,
                            mj,
                            ri,
                            rj,
                            ti,
                            tj,
                            reference_distances[[iat, jat]],
                            geometry.alpha,
                            &geometry.dtrans,
                            ewald_asymptote_sd,
                            ewald_asymptote_d2,
                            derivative_convention,
                            &mut damping,
                        );
                    for rank in 0..3 {
                        output.scale_adjoint[rank][iat] += wsw * endpoints[rank][0];
                        output.scale_adjoint[rank][jat] += wsw * endpoints[rank][1];
                        for axis in 0..3 {
                            pair_dg[rank][axis] += wsw * (dgd[rank][axis] + dgr[rank][axis]);
                        }
                        add_scaled_sigma_to_array(&mut pair_ds[rank], &dsd[rank], wsw);
                        add_scaled_sigma_to_array(&mut pair_ds[rank], &dsr[rank], wsw);
                    }
                }
                for rank in 0..3 {
                    accumulate_gradient_pair(iat, jat, &pair_dg[rank], &mut output.gradient[rank]);
                    accumulate_sigma_matrix(&pair_ds[rank], &mut output.sigma[rank], 1.0);
                }
            }
        }

        for iat in 0..nat {
            let nimg = geometry.wsc.nimg[[iat, iat]];
            if nimg == 0 {
                continue;
            }
            let wsw = 1.0 / nimg as f64;
            let qi = charges[iat];
            let scale = dipole_response_scale[iat];
            let mi = [
                scale * dpat[[0, iat]],
                scale * dpat[[1, iat]],
                scale * dpat[[2, iat]],
            ];
            let ri = [dpat[[0, iat]], dpat[[1, iat]], dpat[[2, iat]]];
            let ti = [
                qpat[[0, iat]],
                qpat[[1, iat]],
                qpat[[2, iat]],
                qpat[[3, iat]],
                qpat[[4, iat]],
                qpat[[5, iat]],
            ];
            let mut self_ds = [[[0.0; 3]; 3]; 3];
            for img in 0..nimg {
                let tr = geometry.wsc.tridx[[img, iat, iat]];
                let vec = [
                    geometry.wsc.trans[[0, tr]],
                    geometry.wsc.trans[[1, tr]],
                    geometry.wsc.trans[[2, tr]],
                ];
                let (_, dsr) = get_damat_sdq_rec_gradient_3d_ranks(
                    vec,
                    qi,
                    qi,
                    mi,
                    mi,
                    ti,
                    ti,
                    volume,
                    geometry.alpha,
                    &geometry.rtrans,
                    ewald_asymptote_sd,
                    ewald_asymptote_d2,
                    derivative_convention,
                );
                let (_, dsd, endpoints) = get_damat_sdq_dir_gradient_3d_ranks_with_pair_damping(
                    vec,
                    qi,
                    qi,
                    mi,
                    mi,
                    ri,
                    ri,
                    ti,
                    ti,
                    reference_distances[[iat, iat]],
                    geometry.alpha,
                    &geometry.dtrans,
                    ewald_asymptote_sd,
                    ewald_asymptote_d2,
                    derivative_convention,
                    &mut damping,
                );
                for rank in 0..3 {
                    output.scale_adjoint[rank][iat] += wsw * endpoints[rank][0];
                    add_scaled_sigma_to_array(&mut self_ds[rank], &dsr[rank], wsw);
                    add_scaled_sigma_to_array(&mut self_ds[rank], &dsd[rank], wsw);
                }
            }
            for rank in 0..3 {
                accumulate_sigma_matrix(&self_ds[rank], &mut output.sigma[rank], 0.5);
            }
        }

        let rr_dd = -2.0 / 3.0 * geometry.alpha.powi(3) / SQRT_PI;
        for iat in 0..nat {
            let raw_norm2 = (0..3)
                .map(|axis| dpat[[axis, iat]] * dpat[[axis, iat]])
                .sum::<f64>();
            output.scale_adjoint[1][iat] +=
                ewald_asymptote_d2 * 2.0 * rr_dd * dipole_response_scale[iat] * raw_norm2;
        }
        if matches!(derivative_convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) {
            let (dd, sq) = periodic_multipole_volume_energies(volume,
                ewald_asymptote_d2, dipole_response_scale, charges, dpat, qpat);
            for axis in 0..3 {
                output.sigma[1][[axis, axis]] -= dd;
                output.sigma[2][[axis, axis]] -= sq;
            }
        }
        Ok(output)
    }

    #[cfg(feature = "webgpu")]
    include!("multipole_resident_response.rs");

    include!("multipole_periodic_packed.rs");

    /// Direct tblite multipole matrix model used for GFN2 AES/AXC.
    ///
    /// Tensor shapes follow Fortran layout semantics:
    /// - `amat_sd(k, jat, iat)`     -> `amat_sd[[k, jat, iat]]`
    /// - `amat_dd(k, jat, l, iat)`  -> `amat_dd[[k, jat, l, iat]]`
    /// - `amat_sq(m, jat, iat)`     -> `amat_sq[[m, jat, iat]]`
    ///
    /// Quadrupoles are in Fortran order: `(xx, xy, yy, xz, yz, zz)`.
    #[derive(Debug, Clone)]
    pub struct Multipole {
        pub dkernel: Vec<f64>,
        pub qkernel: Vec<f64>,
        pub mrad: Vec<f64>,
        pub dmrdcn: Vec<f64>,
        pub amat_sd: Array3<f64>,
        pub amat_dd: Array4<f64>,
        pub amat_sq: Array3<f64>,
        /// Optional exact packed pair representation for non-periodic 0D AES.
        /// Stores one five-scalar record per unordered atom pair instead of
        /// dense 3 + 9 + 6 scalar channel matrices.
        pub pair0d: Option<Multipole0dPairOperator>,
        /// Periodic channel tensors use packed records; dense arrays are empty.
        /// Explicit diagnostic consumers can materialize the channel matrices.
        pair3d: Option<Multipole3dPairOperator>,
        geometry_signature: u64,
        /// Hash of coordination numbers used to build this multipole.
        /// Used to detect when matrices need to be rebuilt.
        pub cn_hash: u64,
        periodic_geometry: RefCell<Option<MultipolePeriodicGeometry>>,
    }

    impl Multipole {
        #[inline(always)]
        fn sd_value(&self, k: usize, j: usize, i: usize) -> f64 {
            self.pair3d
                .as_ref()
                .map_or_else(|| self.amat_sd[[k, j, i]], |p| p.sd(k, j, i))
        }
        #[inline(always)]
        fn dd_value(&self, k: usize, j: usize, l: usize, i: usize) -> f64 {
            self.pair3d
                .as_ref()
                .map_or_else(|| self.amat_dd[[k, j, l, i]], |p| p.dd(k, j, l, i))
        }
        #[inline(always)]
        fn sq_value(&self, m: usize, j: usize, i: usize) -> f64 {
            self.pair3d
                .as_ref()
                .map_or_else(|| self.amat_sq[[m, j, i]], |p| p.sq(m, j, i))
        }
        /// Allocated channel payload, excluding geometry and local parameters.
        pub fn channel_payload_bytes(&self) -> usize {
            self.pair0d.as_ref().map_or(0, |p| p.payload_bytes())
                + self.pair3d.as_ref().map_or(0, |p| p.payload_bytes())
                + 8 * (self.amat_sd.len() + self.amat_dd.len() + self.amat_sq.len())
        }
        /// Explicit periodic or dense channel materialization for diagnostics.
        /// Production energy and potential evaluation directly read packed data.
        pub fn materialize_channel_matrices(
            &self,
        ) -> Result<(Array3<f64>, Array4<f64>, Array3<f64>)> {
            if self.pair0d.is_some() {
                return Err(Error::InvalidInput(
                    "0D pair materialization requires the original geometry".into(),
                ));
            }
            let n = self.channel_natoms();
            Ok((
                Array3::from_shape_fn((3, n, n), |(k, j, i)| self.sd_value(k, j, i)),
                Array4::from_shape_fn((3, n, 3, n), |(k, j, l, i)| self.dd_value(k, j, l, i)),
                Array3::from_shape_fn((6, n, n), |(m, j, i)| self.sq_value(m, j, i)),
            ))
        }

        /// Compute a hash of the CN values for change detection.
        fn compute_cn_hash(cn: Option<&[f64]>) -> u64 {
            let mut hasher = DefaultHasher::new();
            if let Some(cn_vals) = cn {
                for &v in cn_vals {
                    v.to_bits().hash(&mut hasher);
                }
            }
            hasher.finish()
        }

        fn structure_signature(structure: &Structure) -> u64 {
            let mut hasher = DefaultHasher::new();
            structure.natoms.hash(&mut hasher);
            match structure.periodic {
                PeriodicBoundary::None => 0_u8,
                PeriodicBoundary::Chain => 1_u8,
                PeriodicBoundary::Slab => 2_u8,
                PeriodicBoundary::Bulk => 3_u8,
            }
            .hash(&mut hasher);
            for element in &structure.elements {
                element.atomic_number().hash(&mut hasher);
            }
            for position in &structure.positions {
                position.x.to_bits().hash(&mut hasher);
                position.y.to_bits().hash(&mut hasher);
                position.z.to_bits().hash(&mut hasher);
            }
            if let Some(lattice) = structure.lattice.as_ref() {
                for row in 0..3 {
                    for col in 0..3 {
                        lattice.vectors[(row, col)].to_bits().hash(&mut hasher);
                    }
                }
            }
            hasher.finish()
        }

        #[inline(always)]
        fn channel_natoms(&self) -> usize {
            if let Some(pair0d) = self.pair0d.as_ref() {
                pair0d.natoms()
            } else if let Some(pair3d) = self.pair3d.as_ref() {
                pair3d.nat
            } else {
                self.amat_sd.shape()[1]
            }
        }

        #[inline(always)]
        fn assert_input_shapes(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
        ) -> usize {
            let nat = self.channel_natoms();
            assert_eq!(
                charges.len(),
                nat,
                "GFN2 multipole needs one charge per atom"
            );
            assert_eq!(
                dpat.dim(),
                (3, nat),
                "GFN2 multipole dipoles have the wrong shape"
            );
            assert_eq!(
                qpat.dim(),
                (6, nat),
                "GFN2 multipole quadrupoles have the wrong shape"
            );
            nat
        }

        #[inline(always)]
        fn assert_local_kernel_shapes(&self, nat: usize) {
            assert_eq!(
                self.dkernel.len(),
                nat,
                "GFN2 dipole kernel does not match the multipole atom count"
            );
            assert_eq!(
                self.qkernel.len(),
                nat,
                "GFN2 quadrupole kernel does not match the multipole atom count"
            );
        }

        #[inline(always)]
        fn set_dense_0d_storage_empty(&mut self) {
            self.amat_sd = Array3::zeros((3, 0, 0));
            self.amat_dd = Array4::zeros((3, 0, 3, 0));
            self.amat_sq = Array3::zeros((6, 0, 0));
        }

        #[inline(always)]
        #[cfg(test)]
        fn ensure_dense_storage(&mut self, nat: usize) {
            if self.amat_sd.shape() != [3, nat, nat] {
                self.amat_sd = Array3::zeros((3, nat, nat));
            } else {
                self.amat_sd.fill(0.0);
            }
            if self.amat_dd.shape() != [3, nat, 3, nat] {
                self.amat_dd = Array4::zeros((3, nat, 3, nat));
            } else {
                self.amat_dd.fill(0.0);
            }
            if self.amat_sq.shape() != [6, nat, nat] {
                self.amat_sq = Array3::zeros((6, nat, nat));
            } else {
                self.amat_sq.fill(0.0);
            }
        }

        #[cfg(test)]
        fn rebuild_dense_0d_for_test(&mut self, structure: &Structure) {
            debug_assert!(!is_periodic_3d(structure));
            let nat = structure.natoms;
            assert_eq!(self.mrad.len(), nat);
            self.pair0d = None;
            self.ensure_dense_storage(nat);
            build_multipole_matrix_0d(
                structure,
                &self.mrad,
                GFN2_MP_DMP3,
                GFN2_MP_DMP5,
                &mut self.amat_sd,
                &mut self.amat_dd,
                &mut self.amat_sq,
            );
        }

        #[cfg(test)]
        fn rebuild_pair_0d_for_test(&mut self, structure: &Structure) {
            debug_assert!(!is_periodic_3d(structure));
            self.set_dense_0d_storage_empty();
            self.pair0d = Some(Multipole0dPairOperator::from_structure(
                structure,
                &self.mrad,
                GFN2_MP_DMP3,
                GFN2_MP_DMP5,
            ));
        }

        fn build_periodic_geometry(
            structure: &Structure,
        ) -> Result<Option<MultipolePeriodicGeometry>> {
            Self::build_periodic_geometry_with_convergence(structure, CONV)
        }

        fn build_gxtb_periodic_geometry(
            structure: &Structure,
            convention: GxtbPeriodicMultipoleDerivativeConvention,
        ) -> Result<Option<MultipolePeriodicGeometry>> {
            let convergence = match convention {
                GxtbPeriodicMultipoleDerivativeConvention::Variational => 1.0e-12,
                GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace => CONV,
            };
            Self::build_periodic_geometry_with_convergence(structure, convergence)
        }

        fn build_periodic_geometry_with_convergence(
            structure: &Structure,
            convergence: f64,
        ) -> Result<Option<MultipolePeriodicGeometry>> {
            if !is_periodic_3d(structure) {
                return Ok(None);
            }

            let lattice = structure
                .lattice
                .as_ref()
                .ok_or_else(|| {
                    mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
                })?
                .vectors;
            let lattice_arr = matrix3_to_array2(&lattice);
            let volume = lattice.determinant().abs();
            if volume <= EPS {
                return Err(Error::InvalidInput(
                    "periodic multipole lattice has zero volume".to_string(),
                ));
            }

            let alpha = search_alpha_charge(&lattice_arr, volume).ok_or_else(|| {
                Error::Numerical(
                    "failed to determine periodic multipole Ewald splitting parameter".to_string(),
                )
            })?;
            let dtrans = get_dir_trans(&lattice_arr, alpha, convergence)?;
            let rtrans = get_rec_trans(&lattice, alpha, volume, convergence)?;
            let wsc = WignerSeitzCell::new(structure)?;
            Ok(Some(MultipolePeriodicGeometry {
                signature: Self::structure_signature(structure),
                alpha,
                dtrans,
                rtrans,
                wsc,
            }))
        }

        fn periodic_geometry(
            &self,
            structure: &Structure,
        ) -> Result<Option<Ref<'_, MultipolePeriodicGeometry>>> {
            if !is_periodic_3d(structure) {
                self.periodic_geometry.borrow_mut().take();
                return Ok(None);
            }

            let signature = Self::structure_signature(structure);
            let rebuild = self
                .periodic_geometry
                .borrow()
                .as_ref()
                .map(|geometry| geometry.signature != signature)
                .unwrap_or(true);
            if rebuild {
                *self.periodic_geometry.borrow_mut() = Self::build_periodic_geometry(structure)?;
            }
            Ok(Some(Ref::map(
                self.periodic_geometry.borrow(),
                |geometry| geometry.as_ref().expect("periodic geometry must exist"),
            )))
        }

        /// Build GFN2 multipole matrices for a structure and optional CN values.
        ///
        /// If `cn` is `None`, the GFN2 reference valence CN is used per element.
        pub fn from_gfn2(structure: &Structure, cn: Option<&[f64]>) -> Result<Self> {
            let nat = structure.natoms;
            if let Some(cn) = cn {
                if cn.len() != nat {
                    return Err(Error::InvalidInput(format!(
                        "GFN2 multipole needs {nat} coordination numbers, got {}",
                        cn.len()
                    )));
                }
            }
            let mut dkernel = vec![0.0; nat];
            let mut qkernel = vec![0.0; nat];
            let mut mrad = vec![0.0; nat];
            let mut dmrdcn = vec![0.0; nat];

            for iat in 0..nat {
                let z = structure.elements[iat].atomic_number() as usize;
                if z >= GFN2_MP_RAD.len() {
                    return Err(Error::InvalidInput(format!(
                        "GFN2 multipole has no parameters for atomic number {z}"
                    )));
                }
                let iz = z;

                dkernel[iat] = GFN2_MP_DKERNEL[iz];
                qkernel[iat] = GFN2_MP_QKERNEL[iz];

                let cn_i = cn.map(|vals| vals[iat]).unwrap_or(GFN2_MP_VCN[iz]);
                let arg = cn_i - GFN2_MP_VCN[iz] - GFN2_MP_SHIFT;
                let t1 = (-GFN2_MP_KEXP * arg).exp();
                let t2 = (GFN2_MP_RMAX - GFN2_MP_RAD[iz]) / (1.0 + t1);
                mrad[iat] = GFN2_MP_RAD[iz] + t2;
                dmrdcn[iat] = -t2 * GFN2_MP_KEXP * t1 / (1.0 + t1);
            }

            let periodic = is_periodic_3d(structure);
            let periodic_geometry = Self::build_periodic_geometry(structure)?;

            let amat_sd = Array3::zeros((3, 0, 0));
            let amat_dd = Array4::zeros((3, 0, 3, 0));
            let amat_sq = Array3::zeros((6, 0, 0));
            let pair3d = periodic_geometry
                .as_ref()
                .map(|geometry| {
                    Multipole3dPairOperator::build(
                        structure,
                        &mrad,
                        GFN2_MP_DMP3,
                        GFN2_MP_DMP5,
                        geometry,
                    )
                })
                .transpose()?;

            let pair0d = if periodic {
                None
            } else {
                Some(Multipole0dPairOperator::from_structure(
                    structure,
                    &mrad,
                    GFN2_MP_DMP3,
                    GFN2_MP_DMP5,
                ))
            };

            let cn_hash = Self::compute_cn_hash(cn);

            if diagnostic_env_var!("TB_DEBUG_MPMAT").is_ok() {
                let mrad_norm = mrad.iter().map(|v| v * v).sum::<f64>().sqrt();
                let [sd_norm, dd_norm, sq_norm] = pair3d
                    .as_ref()
                    .map_or([0.0; 3], Multipole3dPairOperator::norms);
                let cn_norm = cn
                    .map(|vals| vals.iter().map(|v| v * v).sum::<f64>().sqrt())
                    .unwrap_or(0.0);
                eprintln!(
                    "DBG_MPMAT_META mrad_norm={:.12} mrad1={:.12} mrad2={:.12}",
                    mrad_norm,
                    mrad.first().copied().unwrap_or(0.0),
                    mrad.get(1).copied().unwrap_or(0.0)
                );
                eprint!("DBG_MPMAT_CN cn_norm={:.12}", cn_norm);
                if let Some(vals) = cn {
                    for value in vals.iter().take(nat) {
                        eprint!(" {:.12}", value);
                    }
                }
                eprintln!();
                eprint!("DBG_MPMAT_MRAD");
                for value in mrad.iter().take(nat) {
                    eprint!(" {:.12}", value);
                }
                eprintln!();
                eprintln!(
                    "DBG_MPMAT_NORMS {:.12} {:.12} {:.12}",
                    sd_norm, dd_norm, sq_norm
                );
                if let Some(pair) = pair3d.as_ref().filter(|p| p.nat > 0) {
                    eprintln!(
                        "DBG_MPMAT_A11_SD {:.12} {:.12} {:.12}",
                        pair.sd(0, 0, 0),
                        pair.sd(1, 0, 0),
                        amat_sd[[2, 0, 0]]
                    );
                    eprintln!(
                        "DBG_MPMAT_A11_SQ {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
                        pair.sq(0, 0, 0),
                        pair.sq(1, 0, 0),
                        pair.sq(2, 0, 0),
                        pair.sq(3, 0, 0),
                        pair.sq(4, 0, 0),
                        pair.sq(5, 0, 0)
                    );
                } else if let Some(pair0d) = pair0d.as_ref() {
                    eprintln!(
                        "DBG_MPMAT_PAIR0D nat={} payload_bytes={} storage_entries={}",
                        pair0d.natoms(),
                        pair0d.payload_bytes(),
                        pair0d.storage_entries()
                    );
                }
                eprintln!("DBG_MPMAT_BUILT cn_hash={}", cn_hash);
            }

            let model = Self {
                dkernel,
                qkernel,
                mrad,
                dmrdcn,
                amat_sd,
                amat_dd,
                amat_sq,
                pair0d,
                pair3d,
                geometry_signature: Self::structure_signature(structure),
                cn_hash,
                periodic_geometry: RefCell::new(periodic_geometry),
            };
            #[cfg(test)]
            let model = periodic_reference_for_test(model, structure)?;
            Ok(model)
        }

        /// Update multipole matrices for new CN values.
        ///
        /// Returns `true` if matrices were rebuilt (CN changed), `false` otherwise.
        /// This follows the Fortran pattern where `update()` builds matrices once per
        /// iteration, and both `get_energy()` and `get_potential()` use the cached matrices.
        pub fn update(&mut self, structure: &Structure, cn: Option<&[f64]>) -> Result<bool> {
            let nat = structure.natoms;
            if self.mrad.len() != nat {
                return Err(Error::InvalidInput(format!(
                    "GFN2 multipole was built for {} atoms but update received {nat}",
                    self.mrad.len()
                )));
            }
            if let Some(cn) = cn {
                if cn.len() != nat {
                    return Err(Error::InvalidInput(format!(
                        "GFN2 multipole needs {nat} coordination numbers, got {}",
                        cn.len()
                    )));
                }
            }
            let new_hash = Self::compute_cn_hash(cn);

            let geometry_signature = Self::structure_signature(structure);
            if new_hash == self.cn_hash && geometry_signature == self.geometry_signature {
                return Ok(false); // No change, matrices are still valid
            }

            // Recompute mrad and dmrdcn based on new CN values
            for iat in 0..nat {
                let z = structure.elements[iat].atomic_number() as usize;
                if z >= GFN2_MP_RAD.len() {
                    return Err(Error::InvalidInput(format!(
                        "GFN2 multipole has no parameters for atomic number {z}"
                    )));
                }
                let iz = z;

                let cn_i = cn.map(|vals| vals[iat]).unwrap_or(GFN2_MP_VCN[iz]);
                let arg = cn_i - GFN2_MP_VCN[iz] - GFN2_MP_SHIFT;
                let t1 = (-GFN2_MP_KEXP * arg).exp();
                let t2 = (GFN2_MP_RMAX - GFN2_MP_RAD[iz]) / (1.0 + t1);
                self.mrad[iat] = GFN2_MP_RAD[iz] + t2;
                self.dmrdcn[iat] = -t2 * GFN2_MP_KEXP * t1 / (1.0 + t1);
            }

            let periodic = is_periodic_3d(structure);

            if periodic {
                self.pair0d = None;
                self.set_dense_0d_storage_empty();
                let signature = Self::structure_signature(structure);
                let rebuild = self
                    .periodic_geometry
                    .borrow()
                    .as_ref()
                    .map(|geometry| geometry.signature != signature)
                    .unwrap_or(true);
                if rebuild {
                    *self.periodic_geometry.borrow_mut() =
                        Self::build_periodic_geometry(structure)?;
                }
                self.pair3d = Some(Multipole3dPairOperator::build(
                    structure,
                    &self.mrad,
                    GFN2_MP_DMP3,
                    GFN2_MP_DMP5,
                    self.periodic_geometry
                        .borrow()
                        .as_ref()
                        .expect("prepared periodic geometry"),
                )?);
            } else {
                self.periodic_geometry.borrow_mut().take();
                self.pair3d = None;
                self.set_dense_0d_storage_empty();
                self.pair0d = Some(Multipole0dPairOperator::from_structure(
                    structure,
                    &self.mrad,
                    GFN2_MP_DMP3,
                    GFN2_MP_DMP5,
                ));
            }

            self.cn_hash = new_hash;
            self.geometry_signature = geometry_signature;

            if diagnostic_env_var!("TB_DEBUG_MPMAT").is_ok() {
                eprintln!("DBG_MPMAT_REBUILT cn_hash={}", self.cn_hash);
            }

            Ok(true)
        }

        /// AXC contribution from on-site multipole kernels.
        ///
        /// `dpat`: `[3, nat]`, `qpat`: `[6, nat]` in Fortran quadrupole order.
        pub fn energy_axc(&self, dpat: &Array2<f64>, qpat: &Array2<f64>) -> f64 {
            let nat = self.channel_natoms();
            self.assert_local_kernel_shapes(nat);
            assert_eq!(
                dpat.dim(),
                (3, nat),
                "GFN2 multipole dipoles have the wrong shape"
            );
            assert_eq!(
                qpat.dim(),
                (6, nat),
                "GFN2 multipole quadrupoles have the wrong shape"
            );

            let mut energy = 0.0;
            for iat in 0..nat {
                let d2 = dpat[[0, iat]] * dpat[[0, iat]]
                    + dpat[[1, iat]] * dpat[[1, iat]]
                    + dpat[[2, iat]] * dpat[[2, iat]];
                energy += self.dkernel[iat] * d2;

                let mut q2 = 0.0;
                for m in 0..6 {
                    q2 += MPSCALE_Q[m] * qpat[[m, iat]] * qpat[[m, iat]];
                }
                energy += self.qkernel[iat] * q2;
            }

            energy
        }

        /// AES contribution from tblite multipole matrices.
        ///
        /// `charges`: `[nat]`, `dpat`: `[3, nat]`, `qpat`: `[6, nat]` in Fortran order.
        pub fn energy_aes(&self, charges: &[f64], dpat: &Array2<f64>, qpat: &Array2<f64>) -> f64 {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            if nat == 0 {
                return 0.0;
            }
            if let Some(pair0d) = self.pair0d.as_ref() {
                return pair0d.energy_aes(charges, dpat, qpat);
            }

            // Note: This function uses the original implementation rather than the
            // unified kernel because it needs to reset `vd` between the sd and dd
            // contractions to compute the energy terms correctly.

            // gemv(amat_sd, q, vd)
            let mut vd = Array2::zeros((3, nat));
            self.contract_sd_with_charges(charges, nat, &mut vd, 1.0);

            // mur = sum_i gemv(amat_sd(i,:,:), d_i, trans="T")
            let mut mur = vec![0.0; nat];
            for k in 0..3 {
                for iat in 0..nat {
                    let mut sum = 0.0;
                    for jat in 0..nat {
                        sum += self.sd_value(k, jat, iat) * dpat[[k, jat]];
                    }
                    mur[iat] += sum;
                }
            }

            let mut e01 = 0.0;
            for iat in 0..nat {
                let mut d_dot_vd = 0.0;
                for k in 0..3 {
                    d_dot_vd += dpat[[k, iat]] * vd[[k, iat]];
                }
                e01 += mur[iat] * charges[iat] + d_dot_vd;
            }

            // vd = 0; gemv(amat_dd, dpat, vd, alpha=0.5)
            vd.fill(0.0);
            self.contract_dd_with_dipoles(dpat, nat, &mut vd, 0.5);

            let mut e11 = 0.0;
            for iat in 0..nat {
                for k in 0..3 {
                    e11 += dpat[[k, iat]] * vd[[k, iat]];
                }
            }

            // gemv(amat_sq, q, vq)
            let mut vq = Array2::zeros((6, nat));
            self.contract_sq_with_charges(charges, nat, &mut vq, 1.0);

            // t1 = sum_i gemv(amat_sq(i,:,:), qpat_i, trans="T")
            let mut t1 = vec![0.0; nat];
            for m in 0..6 {
                for iat in 0..nat {
                    let mut sum = 0.0;
                    for jat in 0..nat {
                        sum += self.sq_value(m, jat, iat) * qpat[[m, jat]];
                    }
                    t1[iat] += sum;
                }
            }

            let mut e02 = 0.0;
            for iat in 0..nat {
                let mut q_dot_vq = 0.0;
                for m in 0..6 {
                    q_dot_vq += qpat[[m, iat]] * vq[[m, iat]];
                }
                e02 += t1[iat] * charges[iat] + q_dot_vq;
            }

            0.5 * e01 + e11 + 0.5 * e02
        }

        /// AES energy from the potential-form contraction.
        ///
        /// For symmetric 0D/3D AES operators, this is algebraically identical to the
        /// legacy `0.5 * (forward + transposed)` energy expression, but it avoids the
        /// extra dense transposed sweeps. The packed pair backend keeps its direct
        /// energy path because it does not materialize dense tensors.
        fn energy_aes_fused_dense(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
        ) -> f64 {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            if nat == 0 {
                return 0.0;
            }

            let mut vd = Array2::zeros((3, nat));
            let mut vq = Array2::zeros((6, nat));
            self.compute_contractions_kernel(
                charges,
                dpat,
                qpat,
                None,
                Some(&mut vd),
                Some(&mut vq),
                1.0,
                0.0,
                0.5,
                1.0,
                0.0,
            );

            let mut energy = 0.0;
            for iat in 0..nat {
                for k in 0..3 {
                    energy += dpat[[k, iat]] * vd[[k, iat]];
                }
                for m in 0..6 {
                    energy += qpat[[m, iat]] * vq[[m, iat]];
                }
            }
            energy
        }

        #[inline(always)]
        fn energy_aes_active_backend(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
        ) -> f64 {
            if self.pair0d.is_some() {
                self.energy_aes(charges, dpat, qpat)
            } else {
                self.energy_aes_fused_dense(charges, dpat, qpat)
            }
        }

        /// Add AES and AXC atomwise using the active backend.
        pub fn accumulate_energy_by_atom(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            energies: &mut [f64],
        ) {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            self.assert_local_kernel_shapes(nat);
            assert_eq!(
                energies.len(),
                nat,
                "GFN2 multipole atomwise energy output has the wrong length"
            );
            if nat == 0 {
                return;
            }

            if let Some(pair0d) = self.pair0d.as_ref() {
                pair0d.accumulate_aes_energy_by_atom(charges, dpat, qpat, &mut energies[..nat]);
                for iat in 0..nat {
                    let d2 = dpat[[0, iat]] * dpat[[0, iat]]
                        + dpat[[1, iat]] * dpat[[1, iat]]
                        + dpat[[2, iat]] * dpat[[2, iat]];
                    energies[iat] += self.dkernel[iat] * d2;

                    let mut q2 = 0.0;
                    for m in 0..6 {
                        q2 += MPSCALE_Q[m] * qpat[[m, iat]] * qpat[[m, iat]];
                    }
                    energies[iat] += self.qkernel[iat] * q2;
                }
                return;
            }

            let mut vd = Array2::zeros((3, nat));
            let mut vq = Array2::zeros((6, nat));
            self.compute_contractions_kernel(
                charges,
                dpat,
                qpat,
                None,
                Some(&mut vd),
                Some(&mut vq),
                1.0,
                0.0,
                0.5,
                1.0,
                0.0,
            );

            for iat in 0..nat {
                for k in 0..3 {
                    energies[iat] += dpat[[k, iat]] * vd[[k, iat]];
                }
                for m in 0..6 {
                    energies[iat] += qpat[[m, iat]] * vq[[m, iat]];
                }

                let d2 = dpat[[0, iat]] * dpat[[0, iat]]
                    + dpat[[1, iat]] * dpat[[1, iat]]
                    + dpat[[2, iat]] * dpat[[2, iat]];
                energies[iat] += self.dkernel[iat] * d2;

                let mut q2 = 0.0;
                for m in 0..6 {
                    q2 += MPSCALE_Q[m] * qpat[[m, iat]] * qpat[[m, iat]];
                }
                energies[iat] += self.qkernel[iat] * q2;
            }
        }

        /// Combined `(E_AES, E_AXC)` terms.
        pub fn energy_terms(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
        ) -> (f64, f64) {
            let e_aes = self.energy_aes_active_backend(charges, dpat, qpat);
            let e_axc = self.energy_axc(dpat, qpat);
            (e_aes, e_axc)
        }

        /// Total multipole contribution as evaluated in tblite's `get_energy`:
        /// `d·(A_sd q + 0.5 A_dd d) + q·(A_sq q) + E_kernel`.
        pub fn energy_total_fortran(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
        ) -> f64 {
            self.energy_aes_active_backend(charges, dpat, qpat) + self.energy_axc(dpat, qpat)
        }

        /// Accumulate tblite multipole potential shifts.
        ///
        /// Inputs are in Fortran multipole order:
        /// - `dpat`: `[3, nat]`
        /// - `qpat`: `[6, nat]` as `(xx, xy, yy, xz, yz, zz)`.
        ///
        /// Outputs:
        /// - `vat`: `[nat]`
        /// - `vdp`: `[3, nat]`
        /// - `vqp`: `[6, nat]` in Fortran order.
        pub fn accumulate_potential(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            vat: &mut [f64],
            vdp: &mut Array2<f64>,
            vqp: &mut Array2<f64>,
        ) {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            self.assert_local_kernel_shapes(nat);
            assert_eq!(
                vat.len(),
                nat,
                "GFN2 multipole atomic potential has the wrong length"
            );
            assert_eq!(
                vdp.dim(),
                (3, nat),
                "GFN2 multipole dipole potential has the wrong shape"
            );
            assert_eq!(
                vqp.dim(),
                (6, nat),
                "GFN2 multipole quadrupole potential has the wrong shape"
            );

            // Use the unified kernel with all alphas = 1.0 for full potential accumulation.
            // All five contractions are computed:
            // - amat_sd × charges -> vdp
            // - amat_sd^T × dpat -> vat
            // - amat_dd × dpat -> vdp
            // - amat_sq × charges -> vqp
            // - amat_sq^T × qpat -> vat
            self.compute_contractions_kernel(
                charges,
                dpat,
                qpat,
                Some(vat),
                Some(vdp),
                Some(vqp),
                1.0, // alpha_sd
                1.0, // alpha_sd_trans
                1.0, // alpha_dd
                1.0, // alpha_sq
                1.0, // alpha_sq_trans
            );

            self.accumulate_local_kernel_terms_mapped(
                dpat,
                qpat,
                nat,
                vdp,
                vqp,
                &crate::coulomb::multipole::IDENTITY_QPAT_INDEX,
            );
        }

        /// Accumulate tblite multipole potential shifts directly into a target potential.
        ///
        /// Inputs are in Fortran multipole order:
        /// - `dpat`: `[3, nat]`
        /// - `qpat`: `[6, nat]` as `(xx, xy, yy, xz, yz, zz)`.
        pub fn accumulate_potential_into(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            potential: &mut ScfPotentialScratch,
            ispin: usize,
        ) {
            let nat = self.compute_contractions_kernel_into_scf_scratch(
                charges, dpat, qpat, potential, ispin, 1.0, 1.0, 1.0, 1.0, 1.0,
            );
            self.assert_local_kernel_shapes(nat);

            let mut vdp_spin = potential.vdp.slice_mut(s![.., ..nat, ispin]);
            let mut vqp_spin = potential.vqp.slice_mut(s![.., ..nat, ispin]);
            self.accumulate_local_kernel_terms_mapped(
                dpat,
                qpat,
                nat,
                &mut vdp_spin,
                &mut vqp_spin,
                &crate::coulomb::multipole::FORTRAN_TO_INTERNAL_QPAT_INDEX,
            );
        }

        /// Accumulate tblite multipole potential shifts directly into a finalized potential.
        ///
        /// Inputs are in Fortran multipole order:
        /// - `dpat`: `[3, nat]`
        /// - `qpat`: `[6, nat]` as `(xx, xy, yy, xz, yz, zz)`.
        pub fn accumulate_potential_into_potential(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            potential: &mut Potential,
            ispin: usize,
        ) {
            let nat = self.compute_contractions_kernel_into_potential(
                charges, dpat, qpat, potential, ispin, 1.0, 1.0, 1.0, 1.0, 1.0,
            );
            self.assert_local_kernel_shapes(nat);

            let mut vdp_spin = potential.vdp.slice_mut(s![.., ..nat, ispin]);
            let mut vqp_spin = potential.vqp.slice_mut(s![.., ..nat, ispin]);
            self.accumulate_local_kernel_terms_mapped(
                dpat,
                qpat,
                nat,
                &mut vdp_spin,
                &mut vqp_spin,
                &crate::coulomb::multipole::FORTRAN_TO_INTERNAL_QPAT_INDEX,
            );
        }

        /// Accumulate only the atomic charge-channel multipole potential into `vat`.
        pub fn accumulate_atomic_potential(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            vat: &mut [f64],
        ) {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            assert_eq!(
                vat.len(),
                nat,
                "GFN2 multipole atomic potential has the wrong length"
            );

            let mut add_vat = |iat: usize, delta: f64| {
                vat[iat] += delta;
            };
            self.compute_contractions_kernel_mapped(
                charges,
                dpat,
                qpat,
                nat,
                &mut add_vat,
                true,
                None::<&mut Array2<f64>>,
                None::<&mut Array2<f64>>,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                &crate::coulomb::multipole::IDENTITY_QPAT_INDEX,
            );
        }

        /// tblite-equivalent AES2 derivative contribution.
        ///
        /// Inputs use tblite/Fortran multipole order:
        /// - `charges`: `[nat]`
        /// - `dpat`: `[3, nat]`
        /// - `qpat`: `[6, nat]` as `(xx, xy, yy, xz, yz, zz)`
        ///
        /// `dcndr` and `dcnd_l` are optional CN-derivative tensors used to
        /// propagate the damping-radius derivative through coordination numbers.
        pub fn gradient_sigma(
            &self,
            structure: &Structure,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            dcndr: Option<&Array3<f64>>,
            dcnd_l: Option<&Array3<f64>>,
        ) -> Result<(Array2<f64>, Array2<f64>)> {
            let mut gradient = Array2::zeros((structure.natoms, 3));
            let mut sigma = Array2::zeros((3, 3));
            self.gradient_sigma_into(
                structure,
                charges,
                dpat,
                qpat,
                dcndr,
                dcnd_l,
                &mut gradient,
                &mut sigma,
            )?;
            Ok((gradient, sigma))
        }

        pub fn gradient_sigma_into(
            &self,
            structure: &Structure,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            dcndr: Option<&Array3<f64>>,
            dcnd_l: Option<&Array3<f64>>,
            gradient: &mut Array2<f64>,
            sigma: &mut Array2<f64>,
        ) -> Result<()> {
            let nat = structure.natoms;
            if charges.len() != nat
                || dpat.dim() != (3, nat)
                || qpat.dim() != (6, nat)
                || self.mrad.len() != nat
                || self.dmrdcn.len() != nat
            {
                return Err(Error::InvalidInput(
                    "GFN2 multipole gradient inputs do not match the structure".to_string(),
                ));
            }
            if gradient.dim() != (nat, 3) || sigma.dim() != (3, 3) {
                return Err(Error::InvalidInput(
                    "GFN2 multipole gradient outputs have the wrong shape".to_string(),
                ));
            }
            if let Some(dcndr) = dcndr {
                if dcndr.dim() != (3, nat, nat) {
                    return Err(Error::InvalidInput(
                        "GFN2 multipole coordination gradient has the wrong shape".to_string(),
                    ));
                }
            }
            if let Some(dcnd_l) = dcnd_l {
                if dcnd_l.dim() != (3, 3, nat) {
                    return Err(Error::InvalidInput(
                        "GFN2 multipole coordination strain has the wrong shape".to_string(),
                    ));
                }
            }
            if nat == 0 {
                return Ok(());
            }

            let mut d_edr = vec![0.0; nat];
            if is_periodic_3d(structure) {
                self.accumulate_gradient_3d(
                    structure, nat, charges, dpat, qpat, &mut d_edr, gradient, sigma,
                )?;
            } else {
                self.accumulate_gradient_0d(
                    structure, nat, charges, dpat, qpat, &mut d_edr, gradient, sigma,
                );
            }

            for iat in 0..nat {
                d_edr[iat] *= self.dmrdcn[iat];
            }
            if let Some(dcndr) = dcndr {
                for iat in 0..nat {
                    for jat in 0..nat {
                        let d = d_edr[jat];
                        if d.abs() < 1.0e-18 {
                            continue;
                        }
                        for cart in 0..3 {
                            gradient[[iat, cart]] += dcndr[[cart, iat, jat]] * d;
                        }
                    }
                }
            }
            if let Some(dcnd_l) = dcnd_l {
                for iat in 0..nat {
                    let d = d_edr[iat];
                    if d.abs() < 1.0e-18 {
                        continue;
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            sigma[[row, col]] += dcnd_l[[row, col, iat]] * d;
                        }
                    }
                }
            }

            Ok(())
        }

        fn accumulate_gradient_0d(
            &self,
            structure: &Structure,
            nat: usize,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            d_edr: &mut [f64],
            gradient: &mut Array2<f64>,
            sigma: &mut Array2<f64>,
        ) {
            if self.try_accumulate_gradient_0d_parallel(
                structure, nat, charges, dpat, qpat, d_edr, gradient, sigma,
            ) {
                return;
            }

            accumulate_multipole_gradient_0d_range(
                0..nat,
                structure,
                &self.mrad,
                charges,
                dpat,
                qpat,
                d_edr,
                gradient,
                sigma,
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn try_accumulate_gradient_0d_parallel(
            &self,
            structure: &Structure,
            nat: usize,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            d_edr: &mut [f64],
            gradient: &mut Array2<f64>,
            sigma: &mut Array2<f64>,
        ) -> bool {
            let atom_work = multipole_0d_atom_work(nat);
            let total_work = atom_work.iter().sum::<usize>();
            let thread_count = thread_count(
                nat,
                total_work,
                MULTIPOLE_COULOMB_GRADIENT_MIN_WORK_PER_THREAD,
            );
            if thread_count <= 1 {
                return false;
            }
            let ranges = balanced_ranges(&atom_work, thread_count);
            if ranges.len() <= 1 {
                return false;
            }

            let mrad = self.mrad.as_slice();
            let partials = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(ranges.len());
                for range in ranges {
                    handles.push(scope.spawn(move || {
                        let mut local_d_edr = vec![0.0; nat];
                        let mut local_gradient = Array2::zeros((structure.natoms, 3));
                        let mut local_sigma = Array2::zeros((3, 3));
                        accumulate_multipole_gradient_0d_range(
                            range,
                            structure,
                            mrad,
                            charges,
                            dpat,
                            qpat,
                            &mut local_d_edr,
                            &mut local_gradient,
                            &mut local_sigma,
                        );
                        (local_d_edr, local_gradient, local_sigma)
                    }));
                }
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .expect("parallel multipole Coulomb gradient worker panicked")
                    })
                    .collect::<Vec<_>>()
            });

            for (local_d_edr, local_gradient, local_sigma) in partials {
                add_slice_in_place(d_edr, &local_d_edr);
                add_array2_in_place(gradient, &local_gradient);
                add_array2_in_place(sigma, &local_sigma);
            }
            true
        }

        fn accumulate_gradient_3d(
            &self,
            structure: &Structure,
            nat: usize,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            d_edr: &mut [f64],
            gradient: &mut Array2<f64>,
            sigma: &mut Array2<f64>,
        ) -> Result<()> {
            let geometry = self.periodic_geometry(structure)?.ok_or_else(|| {
                mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
            })?;
            let lattice = structure
                .lattice
                .as_ref()
                .ok_or_else(|| {
                    mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
                })?
                .vectors;
            let volume = lattice.determinant().abs();
            if volume <= EPS {
                return Ok(());
            }
            let alpha = geometry.alpha;
            let dtrans = &geometry.dtrans;
            let rtrans = &geometry.rtrans;
            let wsc = &geometry.wsc;

            for iat in 0..nat {
                for jat in 0..iat {
                    let nimg = wsc.nimg[[iat, jat]];
                    if nimg == 0 {
                        continue;
                    }
                    let wsw = 1.0 / nimg as f64;
                    let qi = charges[iat];
                    let qj = charges[jat];
                    let mi = [dpat[[0, iat]], dpat[[1, iat]], dpat[[2, iat]]];
                    let mj = [dpat[[0, jat]], dpat[[1, jat]], dpat[[2, jat]]];
                    let ti = [
                        qpat[[0, iat]],
                        qpat[[1, iat]],
                        qpat[[2, iat]],
                        qpat[[3, iat]],
                        qpat[[4, iat]],
                        qpat[[5, iat]],
                    ];
                    let tj = [
                        qpat[[0, jat]],
                        qpat[[1, jat]],
                        qpat[[2, jat]],
                        qpat[[3, jat]],
                        qpat[[4, jat]],
                        qpat[[5, jat]],
                    ];
                    let mut pair_de = 0.0;
                    let mut pair_dg = [0.0; 3];
                    let mut pair_ds = [[0.0; 3]; 3];
                    for img in 0..nimg {
                        let tr = wsc.tridx[[img, iat, jat]];
                        let vec = [
                            structure.positions[jat].x - structure.positions[iat].x
                                + wsc.trans[[0, tr]],
                            structure.positions[jat].y - structure.positions[iat].y
                                + wsc.trans[[1, tr]],
                            structure.positions[jat].z - structure.positions[iat].z
                                + wsc.trans[[2, tr]],
                        ];
                        let rr = 0.5 * (self.mrad[jat] + self.mrad[iat]);
                        let (dgr, dsr) = get_damat_sdq_rec_gradient_3d(
                            vec, qi, qj, mi, mj, ti, tj, volume, alpha, &rtrans,
                        );
                        let (ded, dgd, dsd) = get_damat_sdq_dir_gradient_3d(
                            vec,
                            qi,
                            qj,
                            mi,
                            mj,
                            ti,
                            tj,
                            rr,
                            GFN2_MP_DMP3,
                            GFN2_MP_DMP5,
                            alpha,
                            &dtrans,
                        );
                        pair_de += ded * wsw;
                        for k in 0..3 {
                            pair_dg[k] += (dgd[k] + dgr[k]) * wsw;
                        }
                        add_scaled_sigma_to_array(&mut pair_ds, &dsd, wsw);
                        add_scaled_sigma_to_array(&mut pair_ds, &dsr, wsw);
                    }
                    d_edr[iat] += pair_de;
                    d_edr[jat] += pair_de;
                    accumulate_gradient_pair(iat, jat, &pair_dg, gradient);
                    accumulate_sigma_matrix(&pair_ds, sigma, 1.0);
                }
            }

            for iat in 0..nat {
                let nimg = wsc.nimg[[iat, iat]];
                if nimg == 0 {
                    continue;
                }
                let wsw = 1.0 / nimg as f64;
                let qi = charges[iat];
                let mi = [dpat[[0, iat]], dpat[[1, iat]], dpat[[2, iat]]];
                let ti = [
                    qpat[[0, iat]],
                    qpat[[1, iat]],
                    qpat[[2, iat]],
                    qpat[[3, iat]],
                    qpat[[4, iat]],
                    qpat[[5, iat]],
                ];
                let mut self_de = 0.0;
                let mut self_ds = [[0.0; 3]; 3];
                for img in 0..nimg {
                    let tr = wsc.tridx[[img, iat, iat]];
                    let vec = [wsc.trans[[0, tr]], wsc.trans[[1, tr]], wsc.trans[[2, tr]]];
                    let rr = self.mrad[iat];
                    let (dgr, dsr) = get_damat_sdq_rec_gradient_3d(
                        vec, qi, qi, mi, mi, ti, ti, volume, alpha, &rtrans,
                    );
                    let (ded, dgd, dsd) = get_damat_sdq_dir_gradient_3d(
                        vec,
                        qi,
                        qi,
                        mi,
                        mi,
                        ti,
                        ti,
                        rr,
                        GFN2_MP_DMP3,
                        GFN2_MP_DMP5,
                        alpha,
                        &dtrans,
                    );
                    let _ = dgr;
                    let _ = dgd;
                    self_de += ded * wsw;
                    add_scaled_sigma_to_array(&mut self_ds, &dsr, wsw);
                    add_scaled_sigma_to_array(&mut self_ds, &dsd, wsw);
                }
                d_edr[iat] += self_de;
                accumulate_sigma_matrix(&self_ds, sigma, 0.5);
            }

            // `amat_sdq_rec_3d` contains the reciprocal k=0 constants
            //   A_dd = (4π/V) I / 6,
            //   A_sq = -(4π/V) I / 9.
            // They have no Cartesian force, but their explicit V^{-1} factor
            // contributes to the deformation derivative.  The nonzero-k helper
            // above cannot carry this term because k=0 is deliberately omitted
            // from `rtrans`.
            let fac = 4.0 * PI / volume;
            let mut total_dipole = [0.0; 3];
            let mut total_charge = 0.0;
            let mut total_quadrupole_trace = 0.0;
            for iat in 0..nat {
                total_charge += charges[iat];
                total_dipole[0] += dpat[[0, iat]];
                total_dipole[1] += dpat[[1, iat]];
                total_dipole[2] += dpat[[2, iat]];
                total_quadrupole_trace += qpat[[0, iat]] + qpat[[2, iat]] + qpat[[5, iat]];
            }
            let zero_mode_energy = fac / 12.0 * dot3(total_dipole, total_dipole)
                - fac / 9.0 * total_charge * total_quadrupole_trace;
            for axis in 0..3 {
                sigma[[axis, axis]] -= zero_mode_energy;
            }

            Ok(())
        }

        /// tblite `wrap_dgemv312` flattens `(k, jat, iat)` to `(k*jat, iat)` in the
        /// non-transposed case, so the output atom lives on `jat` and the input
        /// charge lives on `iat`.
        fn contract_sd_with_charges(
            &self,
            charges: &[f64],
            nat: usize,
            out_vdp: &mut Array2<f64>,
            alpha: f64,
        ) {
            for jat in 0..nat {
                for k in 0..3 {
                    let mut sum = 0.0;
                    for iat in 0..nat {
                        sum += self.sd_value(k, jat, iat) * charges[iat];
                    }
                    out_vdp[[k, jat]] += alpha * sum;
                }
            }
        }

        /// tblite `wrap_dgemv321(..., trans="T")` keeps the same `(k, jat, iat)`
        /// storage, but the transposed multiply returns an output over `iat`.
        #[cfg(test)]
        fn contract_sd_trans_with_dipoles(
            &self,
            dpat: &Array2<f64>,
            nat: usize,
            out_vat: &mut [f64],
            alpha: f64,
        ) {
            for iat in 0..nat {
                let mut sum = 0.0;
                for jat in 0..nat {
                    for k in 0..3 {
                        sum += self.sd_value(k, jat, iat) * dpat[[k, jat]];
                    }
                }
                out_vat[iat] += alpha * sum;
            }
        }

        /// tblite `wrap_dgemv422` flattens `(k, jat, l, iat)` to
        /// `(k*jat, l*iat)` in the non-transposed case.
        fn contract_dd_with_dipoles(
            &self,
            dpat: &Array2<f64>,
            nat: usize,
            out_vdp: &mut Array2<f64>,
            alpha: f64,
        ) {
            for jat in 0..nat {
                for k in 0..3 {
                    let mut sum = 0.0;
                    for iat in 0..nat {
                        for l in 0..3 {
                            sum += self.dd_value(k, jat, l, iat) * dpat[[l, iat]];
                        }
                    }
                    out_vdp[[k, jat]] += alpha * sum;
                }
            }
        }

        /// tblite `wrap_dgemv312` flattens `(m, jat, iat)` to `(m*jat, iat)` in the
        /// non-transposed case, so the output atom lives on `jat` and the input
        /// charge lives on `iat`.
        fn contract_sq_with_charges(
            &self,
            charges: &[f64],
            nat: usize,
            out_vqp: &mut Array2<f64>,
            alpha: f64,
        ) {
            for jat in 0..nat {
                for m in 0..6 {
                    let mut sum = 0.0;
                    for iat in 0..nat {
                        sum += self.sq_value(m, jat, iat) * charges[iat];
                    }
                    out_vqp[[m, jat]] += alpha * sum;
                }
            }
        }

        /// tblite `wrap_dgemv321(..., trans="T")` keeps the same `(m, jat, iat)`
        /// storage, but the transposed multiply returns an output over `iat`.
        #[cfg(test)]
        fn contract_sq_trans_with_quadrupoles(
            &self,
            qpat: &Array2<f64>,
            nat: usize,
            out_vat: &mut [f64],
            alpha: f64,
        ) {
            for iat in 0..nat {
                let mut sum = 0.0;
                for jat in 0..nat {
                    for m in 0..6 {
                        sum += self.sq_value(m, jat, iat) * qpat[[m, jat]];
                    }
                }
                out_vat[iat] += alpha * sum;
            }
        }

        #[inline(always)]
        fn compute_contractions_kernel_mapped<FVat, SVdp, SVqp>(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            nat: usize,
            mut add_vat: FVat,
            write_vat: bool,
            mut vdp: Option<&mut ArrayBase<SVdp, Ix2>>,
            mut vqp: Option<&mut ArrayBase<SVqp, Ix2>>,
            alpha_sd: f64,
            alpha_sd_trans: f64,
            alpha_dd: f64,
            alpha_sq: f64,
            alpha_sq_trans: f64,
            quadrupole_component_map: &[usize; 6],
        ) where
            FVat: FnMut(usize, f64),
            SVdp: DataMut<Elem = f64>,
            SVqp: DataMut<Elem = f64>,
        {
            let do_sd = alpha_sd != 0.0;
            let do_sd_trans = alpha_sd_trans != 0.0;
            let do_dd = alpha_dd != 0.0;
            let do_sq = alpha_sq != 0.0;
            let do_sq_trans = alpha_sq_trans != 0.0;

            if let Some(pair0d) = self.pair0d.as_ref() {
                pair0d.compute_contractions_kernel_mapped(
                    charges,
                    dpat,
                    qpat,
                    nat,
                    add_vat,
                    write_vat,
                    vdp,
                    vqp,
                    alpha_sd,
                    alpha_sd_trans,
                    alpha_dd,
                    alpha_sq,
                    alpha_sq_trans,
                    quadrupole_component_map,
                );
                return;
            }

            if let Some(pairs) = self.pair3d.as_ref() {
                // Gather each canonical record once. Each output retains the
                // source-atom order and SD-before-DD accumulation of the dense kernel.
                let write_dp = vdp.is_some() && (do_sd || do_dd);
                let write_qp = vqp.is_some() && do_sq;
                let write_scalar = write_vat && (do_sd_trans || do_sq_trans);
                for target in 0..nat {
                    let mut scalar = 0.0;
                    let mut dipole = [0.0; 3];
                    let mut quadrupole = [0.0; 6];
                    for source in 0..nat {
                        let record = pairs.pair(source, target);
                        if write_dp {
                            for k in 0..3 {
                                if do_sd {
                                    let sd = if source >= target {
                                        record[k]
                                    } else {
                                        -record[k]
                                    };
                                    dipole[k] += alpha_sd * sd * charges[source];
                                }
                                if do_dd {
                                    for l in 0..3 {
                                        dipole[k] += alpha_dd
                                            * record[3 + DD_COMPONENT[k][l]]
                                            * dpat[[l, source]];
                                    }
                                }
                            }
                        }
                        if write_scalar {
                            if do_sd_trans {
                                for k in 0..3 {
                                    let sd = if target >= source {
                                        record[k]
                                    } else {
                                        -record[k]
                                    };
                                    scalar += alpha_sd_trans * sd * dpat[[k, source]];
                                }
                            }
                            if do_sq_trans {
                                for m in 0..6 {
                                    scalar += alpha_sq_trans * record[9 + m] * qpat[[m, source]];
                                }
                            }
                        }
                        if write_qp {
                            for m in 0..6 {
                                quadrupole[m] += record[9 + m] * charges[source];
                            }
                        }
                    }
                    if write_scalar {
                        add_vat(target, scalar);
                    }
                    if write_dp {
                        let out = vdp.as_mut().unwrap();
                        for k in 0..3 {
                            out[[k, target]] += dipole[k];
                        }
                    }
                    if write_qp {
                        let out = vqp.as_mut().unwrap();
                        for m in 0..6 {
                            out[[quadrupole_component_map[m], target]] += alpha_sq * quadrupole[m];
                        }
                    }
                }
                return;
            }

            if let Some(ref mut out_vdp) = vdp {
                if do_sd || do_dd {
                    for jat in 0..nat {
                        for k in 0..3 {
                            let mut sum = 0.0;
                            for iat in 0..nat {
                                if do_sd {
                                    sum += alpha_sd * self.sd_value(k, jat, iat) * charges[iat];
                                }
                                if do_dd {
                                    for l in 0..3 {
                                        sum += alpha_dd
                                            * self.dd_value(k, jat, l, iat)
                                            * dpat[[l, iat]];
                                    }
                                }
                            }
                            out_vdp[[k, jat]] += sum;
                        }
                    }
                }
            }

            if write_vat && (do_sd_trans || do_sq_trans) {
                for iat in 0..nat {
                    let mut sum = 0.0;
                    for jat in 0..nat {
                        if do_sd_trans {
                            for k in 0..3 {
                                sum += alpha_sd_trans * self.sd_value(k, jat, iat) * dpat[[k, jat]];
                            }
                        }
                        if do_sq_trans {
                            for m in 0..6 {
                                sum += alpha_sq_trans * self.sq_value(m, jat, iat) * qpat[[m, jat]];
                            }
                        }
                    }
                    add_vat(iat, sum);
                }
            }

            if let Some(ref mut out_vqp) = vqp {
                if do_sq {
                    for jat in 0..nat {
                        for m in 0..6 {
                            let mut sum = 0.0;
                            for iat in 0..nat {
                                sum += self.sq_value(m, jat, iat) * charges[iat];
                            }
                            out_vqp[[quadrupole_component_map[m], jat]] += alpha_sq * sum;
                        }
                    }
                }
            }
        }

        #[inline(always)]
        fn accumulate_local_kernel_terms_mapped<SVdp, SVqp>(
            &self,
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            nat: usize,
            vdp: &mut ArrayBase<SVdp, Ix2>,
            vqp: &mut ArrayBase<SVqp, Ix2>,
            quadrupole_component_map: &[usize; 6],
        ) where
            SVdp: DataMut<Elem = f64>,
            SVqp: DataMut<Elem = f64>,
        {
            for iat in 0..nat {
                let kd = 2.0 * self.dkernel[iat];
                vdp[[0, iat]] += kd * dpat[[0, iat]];
                vdp[[1, iat]] += kd * dpat[[1, iat]];
                vdp[[2, iat]] += kd * dpat[[2, iat]];

                let kq = 2.0 * self.qkernel[iat];
                for m in 0..6 {
                    vqp[[quadrupole_component_map[m], iat]] += kq * MPSCALE_Q[m] * qpat[[m, iat]];
                }
            }
        }

        fn compute_contractions_kernel_into_scf_scratch(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            potential: &mut ScfPotentialScratch,
            ispin: usize,
            alpha_sd: f64,
            alpha_sd_trans: f64,
            alpha_dd: f64,
            alpha_sq: f64,
            alpha_sq_trans: f64,
        ) -> usize {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            assert_eq!(
                potential.vat.nrows(),
                nat,
                "SCF multipole atomic potential has the wrong atom count"
            );
            assert_eq!(
                potential.nat, nat,
                "SCF multipole potential metadata has the wrong atom count"
            );
            assert_eq!(
                potential.vat.ncols(),
                potential.nspin,
                "SCF multipole atomic potential has the wrong spin count"
            );
            assert_eq!(
                &potential.vdp.shape()[..2],
                &[3, nat],
                "SCF multipole dipole potential has the wrong shape"
            );
            assert_eq!(
                &potential.vqp.shape()[..2],
                &[6, nat],
                "SCF multipole quadrupole potential has the wrong shape"
            );
            assert_eq!(potential.vdp.shape()[2], potential.nspin);
            assert_eq!(potential.vqp.shape()[2], potential.nspin);
            assert!(
                ispin < potential.vat.ncols()
                    && ispin < potential.vdp.shape()[2]
                    && ispin < potential.vqp.shape()[2],
                "SCF multipole potential is missing the requested spin channel"
            );

            let vat = &mut potential.vat;
            let vdp = &mut potential.vdp;
            let vqp = &mut potential.vqp;

            let mut vat_spin = vat.column_mut(ispin);
            let mut vdp_spin = vdp.slice_mut(s![.., ..nat, ispin]);
            let mut vqp_spin = vqp.slice_mut(s![.., ..nat, ispin]);
            let mut add_vat = |iat: usize, delta: f64| {
                vat_spin[iat] += delta;
            };
            self.compute_contractions_kernel_mapped(
                charges,
                dpat,
                qpat,
                nat,
                &mut add_vat,
                true,
                Some(&mut vdp_spin),
                Some(&mut vqp_spin),
                alpha_sd,
                alpha_sd_trans,
                alpha_dd,
                alpha_sq,
                alpha_sq_trans,
                &crate::coulomb::multipole::FORTRAN_TO_INTERNAL_QPAT_INDEX,
            );
            nat
        }

        fn compute_contractions_kernel_into_potential(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            potential: &mut Potential,
            ispin: usize,
            alpha_sd: f64,
            alpha_sd_trans: f64,
            alpha_dd: f64,
            alpha_sq: f64,
            alpha_sq_trans: f64,
        ) -> usize {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            assert_eq!(
                potential.vat.nrows(),
                nat,
                "multipole atomic potential has the wrong atom count"
            );
            assert_eq!(
                potential.nat, nat,
                "multipole potential metadata has the wrong atom count"
            );
            assert_eq!(
                potential.vat.ncols(),
                potential.nspin,
                "multipole atomic potential has the wrong spin count"
            );
            assert_eq!(
                &potential.vdp.shape()[..2],
                &[3, nat],
                "multipole dipole potential has the wrong shape"
            );
            assert_eq!(
                &potential.vqp.shape()[..2],
                &[6, nat],
                "multipole quadrupole potential has the wrong shape"
            );
            assert_eq!(potential.vdp.shape()[2], potential.nspin);
            assert_eq!(potential.vqp.shape()[2], potential.nspin);
            assert!(
                ispin < potential.vat.ncols()
                    && ispin < potential.vdp.shape()[2]
                    && ispin < potential.vqp.shape()[2],
                "multipole potential is missing the requested spin channel"
            );

            let vat = &mut potential.vat;
            let vdp = &mut potential.vdp;
            let vqp = &mut potential.vqp;

            let mut vat_spin = vat.column_mut(ispin);
            let mut vdp_spin = vdp.slice_mut(s![.., ..nat, ispin]);
            let mut vqp_spin = vqp.slice_mut(s![.., ..nat, ispin]);
            let mut add_vat = |iat: usize, delta: f64| {
                vat_spin[iat] += delta;
            };
            self.compute_contractions_kernel_mapped(
                charges,
                dpat,
                qpat,
                nat,
                &mut add_vat,
                true,
                Some(&mut vdp_spin),
                Some(&mut vqp_spin),
                alpha_sd,
                alpha_sd_trans,
                alpha_dd,
                alpha_sq,
                alpha_sq_trans,
                &crate::coulomb::multipole::FORTRAN_TO_INTERNAL_QPAT_INDEX,
            );
            nat
        }

        /// Core kernel for multipole matrix contractions.
        ///
        /// Computes the five fundamental contractions:
        /// 1. vdp += alpha_sd * amat_sd × charges     (dipole potential from charges)
        /// 2. vat += alpha_sd_trans * amat_sd^T × dpat  (charge potential from dipoles)
        /// 3. vdp += alpha_dd * amat_dd × dpat      (dipole potential from dipoles)
        /// 4. vqp += alpha_sq * amat_sq × charges   (quadrupole potential from charges)
        /// 5. vat += alpha_sq_trans * amat_sq^T × qpat  (charge potential from quadrupoles)
        ///
        /// The scaling factors allow the same kernel to be used for both energy
        /// calculations (which use 0.5 and 1.0 factors) and potential accumulation
        /// (which use 1.0 factors).
        ///
        /// Returns the energy contributions (e01, e11, e02) if vdp and vqp outputs
        /// are provided. These can be combined as: 0.5*e01 + e11 + 0.5*e02
        fn compute_contractions_kernel(
            &self,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
            mut vat: Option<&mut [f64]>,
            mut vdp: Option<&mut Array2<f64>>,
            mut vqp: Option<&mut Array2<f64>>,
            alpha_sd: f64,
            alpha_sd_trans: f64,
            alpha_dd: f64,
            alpha_sq: f64,
            alpha_sq_trans: f64,
        ) -> Option<(f64, f64, f64)> {
            let nat = self.assert_input_shapes(charges, dpat, qpat);
            if nat == 0 {
                return Some((0.0, 0.0, 0.0));
            }

            // Validate output buffers if provided
            if let Some(ref v) = vat {
                assert_eq!(
                    v.len(),
                    nat,
                    "GFN2 multipole atomic potential has the wrong length"
                );
            }
            if let Some(ref v) = vdp {
                assert_eq!(
                    v.dim(),
                    (3, nat),
                    "GFN2 multipole dipole potential has the wrong shape"
                );
            }
            if let Some(ref v) = vqp {
                assert_eq!(
                    v.dim(),
                    (6, nat),
                    "GFN2 multipole quadrupole potential has the wrong shape"
                );
            }

            let write_vat = vat.is_some();
            {
                let mut add_vat = |iat: usize, delta: f64| {
                    if let Some(ref mut out_vat) = vat {
                        out_vat[iat] += delta;
                    }
                };
                self.compute_contractions_kernel_mapped(
                    charges,
                    dpat,
                    qpat,
                    nat,
                    &mut add_vat,
                    write_vat,
                    vdp.as_deref_mut(),
                    vqp.as_deref_mut(),
                    alpha_sd,
                    alpha_sd_trans,
                    alpha_dd,
                    alpha_sq,
                    alpha_sq_trans,
                    &crate::coulomb::multipole::IDENTITY_QPAT_INDEX,
                );
            }

            // Compute energy contributions if outputs were provided
            // We use take() to avoid borrowing issues
            let vdp_taken = vdp.take();
            let vqp_taken = vqp.take();

            if let (Some(vdp_ref), Some(vqp_ref)) = (vdp_taken, vqp_taken) {
                // e01 = sum_iat [mur[iat] * charges[iat] + d_dot_vd]
                // where mur comes from amat_sd^T × dpat and d_dot_vd from dpat · (amat_sd × charges)
                // For the kernel, we compute the total from the accumulated potentials
                let mut e01 = 0.0;
                for iat in 0..nat {
                    let mut d_dot_vd = 0.0;
                    for k in 0..3 {
                        d_dot_vd += dpat[[k, iat]] * vdp_ref[[k, iat]];
                    }
                    // Add the transposed contribution if vat was computed
                    if let Some(ref v) = vat {
                        e01 += v[iat] * charges[iat] + d_dot_vd;
                    } else {
                        e01 += d_dot_vd;
                    }
                }

                // e11 = sum of dpat · (amat_dd × dpat)
                let mut e11 = 0.0;
                for iat in 0..nat {
                    for k in 0..3 {
                        e11 += dpat[[k, iat]] * vdp_ref[[k, iat]];
                    }
                }

                // e02 = sum_iat [t1[iat] * charges[iat] + q_dot_vq]
                // where t1 comes from amat_sq^T × qpat and q_dot_vq from qpat · (amat_sq × charges)
                let mut e02 = 0.0;
                for iat in 0..nat {
                    let mut q_dot_vq = 0.0;
                    for m in 0..6 {
                        q_dot_vq += qpat[[m, iat]] * vqp_ref[[m, iat]];
                    }
                    // Add the transposed contribution if vat was computed
                    if let Some(ref v) = vat {
                        e02 += v[iat] * charges[iat] + q_dot_vq;
                    } else {
                        e02 += q_dot_vq;
                    }
                }

                Some((e01, e11, e02))
            } else {
                None
            }
        }
    }

    fn is_periodic_3d(structure: &Structure) -> bool {
        structure.periodic != PeriodicBoundary::None && structure.lattice.is_some()
    }

    #[cfg(test)]
    fn build_multipole_matrix_0d(
        structure: &Structure,
        rad: &[f64],
        kdmp3: f64,
        kdmp5: f64,
        amat_sd: &mut Array3<f64>,
        amat_dd: &mut Array4<f64>,
        amat_sq: &mut Array3<f64>,
    ) {
        let nat = structure.natoms;
        assert_eq!(rad.len(), nat);
        assert_eq!(amat_sd.shape(), &[3, nat, nat]);
        assert_eq!(amat_dd.shape(), &[3, nat, 3, nat]);
        assert_eq!(amat_sq.shape(), &[6, nat, nat]);

        for iat in 0..nat {
            for jat in 0..nat {
                if iat == jat {
                    continue;
                }
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x,
                    structure.positions[iat].y - structure.positions[jat].y,
                    structure.positions[iat].z - structure.positions[jat].z,
                ];
                let r1 = norm3(vec);
                if r1 < EPS {
                    continue;
                }

                let g1 = 1.0 / r1;
                let g3 = g1 * g1 * g1;
                let g5 = g3 * g1 * g1;

                let rr = 0.5 * (rad[jat] + rad[iat]) * g1;
                let fdmp3 = 1.0 / (1.0 + 6.0 * rr.powf(kdmp3));
                let fdmp5 = 1.0 / (1.0 + 6.0 * rr.powf(kdmp5));

                for k in 0..3 {
                    amat_sd[[k, jat, iat]] += vec[k] * g3 * fdmp3;
                }

                for k in 0..3 {
                    for l in 0..3 {
                        let delta = if k == l { 1.0 } else { 0.0 };
                        amat_dd[[k, jat, l, iat]] +=
                            delta * g3 * fdmp5 - vec[k] * vec[l] * 3.0 * g5 * fdmp5;
                    }
                }

                let x = vec[0];
                let y = vec[1];
                let z = vec[2];
                amat_sq[[0, jat, iat]] += x * x * g5 * fdmp5;
                amat_sq[[1, jat, iat]] += 2.0 * x * y * g5 * fdmp5;
                amat_sq[[2, jat, iat]] += y * y * g5 * fdmp5;
                amat_sq[[3, jat, iat]] += 2.0 * x * z * g5 * fdmp5;
                amat_sq[[4, jat, iat]] += 2.0 * y * z * g5 * fdmp5;
                amat_sq[[5, jat, iat]] += z * z * g5 * fdmp5;
            }
        }
    }

    #[cfg(test)]
    fn build_multipole_matrix_3d(
        structure: &Structure,
        rad: &[f64],
        kdmp3: f64,
        kdmp5: f64,
        periodic_geometry: Option<&MultipolePeriodicGeometry>,
        amat_sd: &mut Array3<f64>,
        amat_dd: &mut Array4<f64>,
        amat_sq: &mut Array3<f64>,
    ) -> Result<()> {
        let geometry_storage;
        let geometry = if let Some(periodic_geometry) = periodic_geometry {
            periodic_geometry
        } else {
            geometry_storage = Multipole::build_periodic_geometry(structure)?.ok_or_else(|| {
                mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
            })?;
            &geometry_storage
        };
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| {
                mctc::Error::InvalidInput("missing lattice for periodic multipole".to_string())
            })?
            .vectors;
        let volume = lattice.determinant().abs();
        if volume <= EPS {
            return Err(Error::InvalidInput(
                "periodic multipole lattice has zero volume".to_string(),
            ));
        }
        let alpha = geometry.alpha;
        let dtrans = &geometry.dtrans;
        let rtrans = &geometry.rtrans;
        let wsc = &geometry.wsc;
        if diagnostic_env_var!("TB_DEBUG_MPMAT").is_ok() {
            eprintln!(
                "DBG_MPMAT_EWALD alpha={:.12} dtrans={} rtrans={} wsc_nimg11={} wsc_nimg12={}",
                alpha,
                dtrans.ncols(),
                rtrans.ncols(),
                wsc.nimg.get((0, 0)).copied().unwrap_or(0),
                wsc.nimg.get((0, 1)).copied().unwrap_or(0)
            );
        }

        let nat = structure.natoms;
        if rad.len() != nat
            || amat_sd.shape() != [3, nat, nat]
            || amat_dd.shape() != [3, nat, 3, nat]
            || amat_sq.shape() != [6, nat, nat]
        {
            return Err(Error::InvalidInput(
                "periodic GFN2 multipole storage does not match the structure".to_string(),
            ));
        }
        for iat in 0..nat {
            for jat in 0..nat {
                let nimg = wsc.nimg[[iat, jat]];
                if nimg == 0 {
                    continue;
                }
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
                    let (r_sd, r_dd, r_sq) = amat_sdq_rec_3d(vec, volume, alpha, &rtrans);
                    let (d_sd, d_dd, d_sq) = amat_sdq_dir_3d(vec, rr, kdmp3, kdmp5, alpha, &dtrans);

                    for k in 0..3 {
                        amat_sd[[k, jat, iat]] += wsw * (d_sd[k] + r_sd[k]);
                    }
                    for k in 0..3 {
                        for l in 0..3 {
                            amat_dd[[k, jat, l, iat]] += wsw * (d_dd[k][l] + r_dd[k][l]);
                        }
                    }
                    for m in 0..6 {
                        amat_sq[[m, jat, iat]] += wsw * (d_sq[m] + r_sq[m]);
                    }
                }
            }
        }

        // dipole-dipole self energy
        let rr_dd = -2.0 / 3.0 * alpha * alpha * alpha / SQRT_PI;
        // charge-quadrupole (traceless) diagonal shift
        let rr_sq = 4.0 / 9.0 * alpha * alpha * alpha / SQRT_PI;
        for iat in 0..nat {
            for k in 0..3 {
                amat_dd[[k, iat, k, iat]] += 2.0 * rr_dd;
            }
            amat_sq[[0, iat, iat]] += rr_sq;
            amat_sq[[2, iat, iat]] += rr_sq;
            amat_sq[[5, iat, iat]] += rr_sq;
        }

        Ok(())
    }

    /// Physical g-xTB Fourier ranks, separate from the historical tblite kernel.
    ///
    /// Stamm et al., arXiv:1805.10363v2, rendered Eqs. (6)-(7), give the
    /// nonzero-G scalar K=(4*pi/V) sum exp(-G^2/(4*alpha^2))*cos(G.r)/G^2.
    /// The checked-in direct kernels (ref/tblite .../multipole.f90:646-695)
    /// define SD=-grad B, DD=-Hess B and SQ=Hess B/3, B=erfc(alpha*r)/r.
    /// Hence their reciprocal coefficients are +G*sin, +GG*cos and
    /// -GG*cos/3. The full +/-G grid needs no additional factor of two.
    /// Preserve the separately owned alpha-independent zero-mode constants.
    fn gxtb_amat_sdq_rec_3d(
        rij: [f64; 3],
        volume: f64,
        alpha: f64,
        trans: &Array2<f64>,
        convention: GxtbPeriodicMultipoleDerivativeConvention,
    ) -> ([f64; 3], [[f64; 3]; 3], [f64; 6]) {
        let (mut sd, dd, mut sq) = amat_sdq_rec_3d(rij, volume, alpha, trans);
        if matches!(convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) {
            for value in &mut sd { *value *= 0.5; }
            let diagonal_shift = -(4.0 * PI / volume) / 9.0;
            for (index, value) in sq.iter_mut().enumerate() {
                let shift = if matches!(index, 0 | 2 | 5) { diagonal_shift } else { 0.0 };
                *value = shift - (*value - shift) / 3.0;
            }
        }
        (sd, dd, sq)
    }

    fn amat_sdq_rec_3d(
        rij: [f64; 3],
        volume: f64,
        alpha: f64,
        trans: &Array2<f64>,
    ) -> ([f64; 3], [[f64; 3]; 3], [f64; 6]) {
        let mut amat_sd = [0.0; 3];
        let mut amat_dd = [[0.0; 3]; 3];
        let mut amat_sq = [0.0; 6];

        let fac = 4.0 * PI / volume;
        amat_dd[0][0] = fac / 6.0;
        amat_dd[1][1] = fac / 6.0;
        amat_dd[2][2] = fac / 6.0;
        amat_sq[0] = -fac / 9.0;
        amat_sq[2] = -fac / 9.0;
        amat_sq[5] = -fac / 9.0;

        let alpha2 = alpha * alpha;
        for itr in 0..trans.ncols() {
            let vec = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
            let g2 = dot3(vec, vec);
            if g2 < EPS {
                continue;
            }
            let gv = dot3(rij, vec);
            let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
            let sink = gv.sin() * expk;
            let cosk = gv.cos() * expk;

            for k in 0..3 {
                amat_sd[k] += 2.0 * vec[k] * sink;
            }
            for k in 0..3 {
                for l in 0..3 {
                    amat_dd[k][l] += vec[k] * vec[l] * cosk;
                }
            }

            let x = vec[0];
            let y = vec[1];
            let z = vec[2];
            amat_sq[0] += x * x * cosk;
            amat_sq[1] += 2.0 * x * y * cosk;
            amat_sq[2] += y * y * cosk;
            amat_sq[3] += 2.0 * x * z * cosk;
            amat_sq[4] += 2.0 * y * z * cosk;
            amat_sq[5] += z * z * cosk;
        }

        (amat_sd, amat_dd, amat_sq)
    }

    fn amat_sdq_dir_3d(
        rij: [f64; 3],
        rr: f64,
        kdmp3: f64,
        kdmp5: f64,
        alpha: f64,
        trans: &Array2<f64>,
    ) -> ([f64; 3], [[f64; 3]; 3], [f64; 6]) {
        let mut amat_sd = [0.0; 3];
        let mut amat_dd = [[0.0; 3]; 3];
        let mut amat_sq = [0.0; 6];
        let alpha2 = alpha * alpha;

        for itr in 0..trans.ncols() {
            let vec = [
                rij[0] + trans[[0, itr]],
                rij[1] + trans[[1, itr]],
                rij[2] + trans[[2, itr]],
            ];
            let r1 = norm3(vec);
            if r1 < EPS {
                continue;
            }
            let g1 = 1.0 / r1;
            let g3 = g1 * g1 * g1;
            let g5 = g3 * g1 * g1;

            let fdmp3 = 1.0 / (1.0 + 6.0 * (rr / r1).powf(kdmp3));
            let fdmp5 = 1.0 / (1.0 + 6.0 * (rr / r1).powf(kdmp5));

            let arg = r1 * alpha;
            let arg2 = arg * arg;
            let expt = (-arg2).exp() / SQRT_PI;
            let erft = -libm::erf(arg) * g1;
            let e1 = g1 * g1 * (erft + 2.0 * expt * alpha);
            let e2 = g1 * g1 * (e1 + 4.0 * expt * alpha2 * alpha / 3.0);

            let tmp = fdmp3 * g3 + e1;
            for k in 0..3 {
                amat_sd[k] += vec[k] * tmp;
            }

            let diag_base = fdmp5 * g3 + e1;
            let term = g5 * fdmp5 + e2;
            for k in 0..3 {
                for l in 0..3 {
                    let delta = if k == l { 1.0 } else { 0.0 };
                    amat_dd[k][l] += delta * diag_base - vec[k] * vec[l] * (3.0 * term);
                }
            }

            let x = vec[0];
            let y = vec[1];
            let z = vec[2];
            let diag = diag_base / 3.0;
            amat_sq[0] += x * x * term - diag;
            amat_sq[1] += 2.0 * x * y * term;
            amat_sq[2] += y * y * term - diag;
            amat_sq[3] += 2.0 * x * z * term;
            amat_sq[4] += 2.0 * y * z * term;
            amat_sq[5] += z * z * term - diag;
        }

        (amat_sd, amat_dd, amat_sq)
    }

    fn amat_sdq_dir_3d_with_pair_damping<F>(
        rij: [f64; 3],
        reference_distance: f64,
        alpha: f64,
        trans: &Array2<f64>,
        ewald_asymptote_sd: f64,
        ewald_asymptote_d2: f64,
        damping: &mut F,
    ) -> ([f64; 3], [[f64; 3]; 3], [f64; 6])
    where
        F: FnMut(f64, f64) -> (f64, f64),
    {
        let mut amat_sd = [0.0; 3];
        let mut amat_dd = [[0.0; 3]; 3];
        let mut amat_sq = [0.0; 6];
        let alpha2 = alpha * alpha;

        for itr in 0..trans.ncols() {
            let vec = [
                rij[0] + trans[[0, itr]],
                rij[1] + trans[[1, itr]],
                rij[2] + trans[[2, itr]],
            ];
            let r1 = norm3(vec);
            if r1 < EPS {
                continue;
            }
            let g1 = 1.0 / r1;
            let g3 = g1 * g1 * g1;
            let g5 = g3 * g1 * g1;
            let (fdmp3, fdmp5) = damping(r1, reference_distance);

            let arg = r1 * alpha;
            let expt = (-(arg * arg)).exp() / SQRT_PI;
            let erft = -libm::erf(arg) * g1;
            let e1 = g1 * g1 * (erft + 2.0 * expt * alpha);
            let e2 = g1 * g1 * (e1 + 4.0 * expt * alpha2 * alpha / 3.0);

            // For a damping law with asymptote c_n, split
            // f_n K_n = c_n K_n + (f_n-c_n) K_n.  The Ewald
            // complement belongs to the long-range c_n K_n part.
            let sd_term = fdmp3 * g3 + ewald_asymptote_sd * e1;
            let diag_base = fdmp5 * g3 + ewald_asymptote_d2 * e1;
            let rank_term = fdmp5 * g5 + ewald_asymptote_d2 * e2;
            for k in 0..3 {
                amat_sd[k] += vec[k] * sd_term;
                for l in 0..3 {
                    let delta = if k == l { 1.0 } else { 0.0 };
                    amat_dd[k][l] += delta * diag_base - 3.0 * vec[k] * vec[l] * rank_term;
                }
            }

            let x = vec[0];
            let y = vec[1];
            let z = vec[2];
            let trace = diag_base / 3.0;
            amat_sq[0] += x * x * rank_term - trace;
            amat_sq[1] += 2.0 * x * y * rank_term;
            amat_sq[2] += y * y * rank_term - trace;
            amat_sq[3] += 2.0 * x * z * rank_term;
            amat_sq[4] += 2.0 * y * z * rank_term;
            amat_sq[5] += z * z * rank_term - trace;
        }

        (amat_sd, amat_dd, amat_sq)
    }

    fn get_dir_trans(lattice: &Array2<f64>, alpha: f64, convergence: f64) -> Result<Array2<f64>> {
        let periodic = [true, true, true];
        let cutoff = get_dir_cutoff_charge(alpha, convergence);
        Ok(get_lattice_points_cutoff(
            &periodic,
            lattice.view(),
            cutoff,
        )?)
    }

    fn get_rec_trans(lattice: &Matrix3<f64>, alpha: f64, volume: f64, convergence: f64) -> Result<Array2<f64>> {
        let inv = lattice
            .try_inverse()
            .ok_or_else(|| mctc::Error::InvalidInput("singular lattice".to_string()))?;
        let rec = TWO_PI * inv.transpose();
        let rec_arr = matrix3_to_array2(&rec);
        let periodic = [true, true, true];
        let cutoff = get_rec_cutoff_charge(alpha, volume, convergence);
        let full = get_lattice_points_cutoff(&periodic, rec_arr.view(), cutoff)?;
        if full.ncols() > 1 {
            Ok(full.slice(s![.., 1..]).to_owned())
        } else {
            Ok(Array2::zeros((3, 0)))
        }
    }

    // For alpha in multipole.f90 cache%update:
    // get_alpha(lattice, alpha, multipole=.false.)
    fn search_alpha_charge(lattice: &Array2<f64>, volume: f64) -> Option<f64> {
        if lattice.shape() != [3, 3] {
            return None;
        }

        let lat = Matrix3::new(
            lattice[[0, 0]],
            lattice[[0, 1]],
            lattice[[0, 2]],
            lattice[[1, 0]],
            lattice[[1, 1]],
            lattice[[1, 2]],
            lattice[[2, 0]],
            lattice[[2, 1]],
            lattice[[2, 2]],
        );
        let inv = lat.try_inverse()?;
        let rec = matrix3_to_array2(&(TWO_PI * inv.transpose()));

        let rlen = min_column_norm(&rec)?;
        let dlen = min_column_norm(lattice)?;

        let alpha0 = EPS;
        let mut alpha = alpha0;
        let mut diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);

        let mut stat = 0;
        while diff < -EPS && alpha <= f64::MAX / 2.0 {
            alpha *= 2.0;
            diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
        }
        if alpha > f64::MAX / 2.0 {
            stat = 1;
        } else if (alpha - alpha0).abs() < f64::EPSILON {
            stat = 2;
        }

        let mut alpl = 0.5 * alpha;
        let mut alpr = alpha;

        if stat == 0 {
            while diff < EPS && alpha <= f64::MAX / 2.0 {
                alpha *= 2.0;
                diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
            }
            if alpha > f64::MAX / 2.0 {
                stat = 3;
            } else {
                alpr = alpha;
            }
        }

        if stat == 0 {
            alpha = 0.5 * (alpl + alpr);
            diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
            let mut ibs = 0;
            while diff.abs() > EPS && ibs <= 30 {
                if diff < 0.0 {
                    alpl = alpha;
                } else {
                    alpr = alpha;
                }
                alpha = 0.5 * (alpl + alpr);
                diff = rec_dir_diff_charge(alpha, rlen, dlen, volume);
                ibs += 1;
            }
            if ibs > 30 {
                stat = 4;
            }
        }

        if stat == 0 {
            Some(alpha)
        } else {
            Some(0.25)
        }
    }

    fn get_dir_cutoff_charge(alpha: f64, conv: f64) -> f64 {
        search_cutoff(alpha, 0.0, conv, |dist, alp, _| {
            libm::erfc(alp * dist) / dist
        })
    }

    fn get_rec_cutoff_charge(alpha: f64, volume: f64, conv: f64) -> f64 {
        search_cutoff(alpha, volume, conv, |dist, alp, vol| {
            let g2 = dist * dist;
            4.0 * PI * (-0.25 * g2 / (alp * alp)).exp() / (vol * g2)
        })
    }

    fn search_cutoff<F>(alpha: f64, volume: f64, conv: f64, value_fn: F) -> f64
    where
        F: Fn(f64, f64, f64) -> f64,
    {
        let mut x = EPS;
        let mut y = value_fn(x, alpha, volume);
        while y > conv && x <= f64::MAX / 2.0 {
            x *= 2.0;
            y = value_fn(x, alpha, volume);
        }

        let mut xl = 0.5 * x;
        let mut yl = value_fn(xl, alpha, volume);
        let mut xr = x;
        let mut yr = y;

        for _ in 0..30 {
            if yl - yr <= conv {
                break;
            }
            x = 0.5 * (xl + xr);
            y = value_fn(x, alpha, volume);
            if y >= conv {
                xl = x;
                yl = y;
            } else {
                xr = x;
                yr = y;
            }
        }

        x
    }

    fn rec_dir_diff_charge(alpha: f64, rlen: f64, dlen: f64, volume: f64) -> f64 {
        let rec = |dist: f64| {
            let g2 = dist * dist;
            4.0 * PI * (-0.25 * g2 / (alpha * alpha)).exp() / (volume * g2)
        };
        let dir = |dist: f64| libm::erfc(alpha * dist) / dist;
        (rec(4.0 * rlen) - rec(5.0 * rlen)) - (dir(2.0 * dlen) - dir(3.0 * dlen))
    }

    fn matrix3_to_array2(mat: &Matrix3<f64>) -> Array2<f64> {
        let mut arr = Array2::zeros((3, 3));
        for i in 0..3 {
            for j in 0..3 {
                arr[[i, j]] = mat[(i, j)];
            }
        }
        arr
    }

    fn min_column_norm(mat: &Array2<f64>) -> Option<f64> {
        if mat.shape() != [3, 3] {
            return None;
        }
        let mut min_norm2 = f64::MAX;
        for col in 0..3 {
            let n2 = mat[[0, col]] * mat[[0, col]]
                + mat[[1, col]] * mat[[1, col]]
                + mat[[2, col]] * mat[[2, col]];
            min_norm2 = min_norm2.min(n2);
        }
        if min_norm2 <= 0.0 {
            None
        } else {
            Some(min_norm2.sqrt())
        }
    }

    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    /// Split a flat `[component][atom]` buffer into `N` per-component slices of
    /// exactly `nat` atoms.
    ///
    /// The pair kernels below read the same atom column many times per pair, and
    /// indexing the flat buffer as `component * nat + atom` gives the optimizer no
    /// way to relate the offset to the buffer length. One split up front turns
    /// every read into an index into a slice of length `nat`, which the atom loops
    /// can be shown to respect.
    #[inline(always)]
    fn split_atom_components<const N: usize>(flat: &[f64], nat: usize) -> [&[f64]; N] {
        let mut rest = &flat[..N * nat];
        std::array::from_fn(|_| {
            let (head, tail) = rest.split_at(nat);
            rest = tail;
            head
        })
    }

    /// Mutable counterpart of [`split_atom_components`].
    #[inline(always)]
    fn split_atom_components_mut<const N: usize>(flat: &mut [f64], nat: usize) -> [&mut [f64]; N] {
        let mut rest = &mut flat[..N * nat];
        std::array::from_fn(|_| {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(nat);
            rest = tail;
            head
        })
    }

    fn quadrupole_vector_contract(q: &[f64; 6], vec: &[f64; 3]) -> [f64; 3] {
        [
            vec[0] * q[0] + vec[1] * q[1] + vec[2] * q[3],
            vec[0] * q[1] + vec[1] * q[2] + vec[2] * q[4],
            vec[0] * q[3] + vec[1] * q[4] + vec[2] * q[5],
        ]
    }

    fn quadrupole_scalar_and_vector(q: &[f64; 6], vec: &[f64; 3]) -> (f64, [f64; 3]) {
        let qv = quadrupole_vector_contract(q, vec);
        let scalar = q[0] * vec[0] * vec[0]
            + q[2] * vec[1] * vec[1]
            + q[5] * vec[2] * vec[2]
            + 2.0 * q[1] * vec[0] * vec[1]
            + 2.0 * q[3] * vec[0] * vec[2]
            + 2.0 * q[4] * vec[1] * vec[2];
        (scalar, qv)
    }

    fn sym_outer_sigma(vec: &[f64; 3], dg: &[f64; 3]) -> [[f64; 3]; 3] {
        let mut ds = [[0.0; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                ds[row][col] = -0.5 * (vec[row] * dg[col] + dg[row] * vec[col]);
            }
        }
        ds
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_multipole_gradient_0d_range(
        atom_range: Range<usize>,
        structure: &Structure,
        mrad: &[f64],
        charges: &[f64],
        dpat: &Array2<f64>,
        qpat: &Array2<f64>,
        d_edr: &mut [f64],
        gradient: &mut Array2<f64>,
        sigma: &mut Array2<f64>,
    ) {
        for iat in atom_range {
            for jat in 0..iat {
                let rr = 0.5 * (mrad[iat] + mrad[jat]);
                let vec = [
                    structure.positions[jat].x - structure.positions[iat].x,
                    structure.positions[jat].y - structure.positions[iat].y,
                    structure.positions[jat].z - structure.positions[iat].z,
                ];
                let r1 = norm3(vec);
                if r1 < EPS {
                    continue;
                }
                let r2 = r1 * r1;
                let g1 = 1.0 / r1;
                let g3 = g1 * g1 * g1;
                let g5 = g3 * g1 * g1;
                let g7 = g5 * g1 * g1;

                let fdmp3 = 1.0 / (1.0 + 6.0 * (rr * g1).powf(GFN2_MP_DMP3));
                let ddmp3 = -3.0 * g5 * fdmp3 - GFN2_MP_DMP3 * fdmp3 * (fdmp3 - 1.0) * g5;
                let fdmp5 = 1.0 / (1.0 + 6.0 * (rr * g1).powf(GFN2_MP_DMP5));
                let ddmp5 = -5.0 * fdmp5 - GFN2_MP_DMP5 * (fdmp5 * fdmp5 - fdmp5);

                let qi = charges[iat];
                let qj = charges[jat];
                let mi = [dpat[[0, iat]], dpat[[1, iat]], dpat[[2, iat]]];
                let mj = [dpat[[0, jat]], dpat[[1, jat]], dpat[[2, jat]]];
                let ti = [
                    qpat[[0, iat]],
                    qpat[[1, iat]],
                    qpat[[2, iat]],
                    qpat[[3, iat]],
                    qpat[[4, iat]],
                    qpat[[5, iat]],
                ];
                let tj = [
                    qpat[[0, jat]],
                    qpat[[1, jat]],
                    qpat[[2, jat]],
                    qpat[[3, jat]],
                    qpat[[4, jat]],
                    qpat[[5, jat]],
                ];

                let dpiqj = dot3(vec, mi) * qj;
                let qidpj = dot3(vec, mj) * qi;
                let mut fddr = 3.0
                    * (dpiqj - qidpj)
                    * GFN2_MP_DMP3
                    * fdmp3
                    * g3
                    * (fdmp3 / rr)
                    * (rr * g1).powf(GFN2_MP_DMP3);
                let mut dg = [
                    -ddmp3 * vec[0] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[0] - qj * mi[0]),
                    -ddmp3 * vec[1] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[1] - qj * mi[1]),
                    -ddmp3 * vec[2] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[2] - qj * mi[2]),
                ];
                let ds = sym_outer_sigma(&vec, &dg);
                d_edr[iat] += fddr;
                d_edr[jat] += fddr;
                accumulate_gradient_pair(iat, jat, &dg, gradient);
                accumulate_sigma_matrix(&ds, sigma, 1.0);

                let dpidpj = dot3(mj, mi);
                let dpiv = dot3(mi, vec);
                let dpjv = dot3(mj, vec);
                let edd = dpidpj * r2 - 3.0 * dpjv * dpiv;
                fddr = 3.0
                    * edd
                    * GFN2_MP_DMP5
                    * fdmp5
                    * g5
                    * (fdmp5 / rr)
                    * (rr * g1).powf(GFN2_MP_DMP5);
                dg = [
                    -2.0 * fdmp5 * g5 * dpidpj * vec[0]
                        + 3.0 * fdmp5 * g5 * (dpiv * mj[0] + dpjv * mi[0])
                        - edd * ddmp5 * g7 * vec[0],
                    -2.0 * fdmp5 * g5 * dpidpj * vec[1]
                        + 3.0 * fdmp5 * g5 * (dpiv * mj[1] + dpjv * mi[1])
                        - edd * ddmp5 * g7 * vec[1],
                    -2.0 * fdmp5 * g5 * dpidpj * vec[2]
                        + 3.0 * fdmp5 * g5 * (dpiv * mj[2] + dpjv * mi[2])
                        - edd * ddmp5 * g7 * vec[2],
                ];
                let ds = sym_outer_sigma(&vec, &dg);
                d_edr[iat] += fddr;
                d_edr[jat] += fddr;
                accumulate_gradient_pair(iat, jat, &dg, gradient);
                accumulate_sigma_matrix(&ds, sigma, 1.0);

                let (ti_scalar, ti_vec) = quadrupole_scalar_and_vector(&ti, &vec);
                let (tj_scalar, tj_vec) = quadrupole_scalar_and_vector(&tj, &vec);
                let eq = qj * ti_scalar + qi * tj_scalar;
                fddr = eq * 3.0 * GFN2_MP_DMP5 * fdmp5 * g5 * fdmp5 / rr
                    * (rr * g1).powf(GFN2_MP_DMP5);
                dg = [
                    -eq * ddmp5 * g7 * vec[0]
                        - 2.0 * fdmp5 * g5 * qi * tj_vec[0]
                        - 2.0 * fdmp5 * g5 * qj * ti_vec[0],
                    -eq * ddmp5 * g7 * vec[1]
                        - 2.0 * fdmp5 * g5 * qi * tj_vec[1]
                        - 2.0 * fdmp5 * g5 * qj * ti_vec[1],
                    -eq * ddmp5 * g7 * vec[2]
                        - 2.0 * fdmp5 * g5 * qi * tj_vec[2]
                        - 2.0 * fdmp5 * g5 * qj * ti_vec[2],
                ];
                let ds = sym_outer_sigma(&vec, &dg);
                d_edr[iat] += fddr;
                d_edr[jat] += fddr;
                accumulate_gradient_pair(iat, jat, &dg, gradient);
                accumulate_sigma_matrix(&ds, sigma, 1.0);
            }
        }
    }

    fn multipole_0d_atom_work(nat: usize) -> Vec<usize> {
        (0..nat).map(|iat| iat.max(1)).collect()
    }

    fn add_slice_in_place(dst: &mut [f64], src: &[f64]) {
        debug_assert_eq!(dst.len(), src.len());
        for (lhs, rhs) in dst.iter_mut().zip(src.iter()) {
            *lhs += *rhs;
        }
    }

    fn add_array2_in_place(dst: &mut Array2<f64>, src: &Array2<f64>) {
        debug_assert_eq!(dst.dim(), src.dim());
        for (lhs, rhs) in dst.iter_mut().zip(src.iter()) {
            *lhs += *rhs;
        }
    }

    fn accumulate_gradient_pair(iat: usize, jat: usize, dg: &[f64; 3], gradient: &mut Array2<f64>) {
        for cart in 0..3 {
            gradient[[iat, cart]] += dg[cart];
            gradient[[jat, cart]] -= dg[cart];
        }
    }

    fn accumulate_sigma_matrix(ds: &[[f64; 3]; 3], sigma: &mut Array2<f64>, scale: f64) {
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += scale * ds[row][col];
            }
        }
    }

    fn add_scaled_sigma_to_array(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3], scale: f64) {
        for row in 0..3 {
            for col in 0..3 {
                dst[row][col] += scale * src[row][col];
            }
        }
    }

    fn norm3(a: [f64; 3]) -> f64 {
        dot3(a, a).sqrt()
    }

    fn get_damat_sdq_rec_gradient_3d(
        rij: [f64; 3],
        qi: f64,
        qj: f64,
        mi: [f64; 3],
        mj: [f64; 3],
        ti: [f64; 6],
        tj: [f64; 6],
        volume: f64,
        alpha: f64,
        trans: &Array2<f64>,
    ) -> ([f64; 3], [[f64; 3]; 3]) {
        let mut dg = [0.0; 3];
        let mut ds = [[0.0; 3]; 3];
        let fac = 4.0 * PI / volume;
        let alpha2 = alpha * alpha;

        for itr in 0..trans.ncols() {
            let vec = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
            let g2 = dot3(vec, vec);
            if g2 < EPS {
                continue;
            }
            let gv = dot3(rij, vec);
            let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
            let cosk = gv.cos() * expk;
            let sink = gv.sin() * expk;
            let dpiqj = dot3(vec, mi) * qj;
            let qidpj = dot3(vec, mj) * qi;
            let factor = 2.0 / g2 + 0.5 / alpha2;
            let sd_vector = [
                mi[0] * qj - mj[0] * qi,
                mi[1] * qj - mj[1] * qi,
                mi[2] * qj - mj[2] * qi,
            ];

            for k in 0..3 {
                dg[k] -= 2.0 * vec[k] * cosk * (dpiqj - qidpj);
            }
            for row in 0..3 {
                for col in 0..3 {
                    let delta = if row == col { 1.0 } else { 0.0 };
                    ds[row][col] +=
                        2.0 * sink * (dpiqj - qidpj) * (factor * vec[row] * vec[col] - delta)
                            - sink * (vec[row] * sd_vector[col] + sd_vector[row] * vec[col]);
                }
            }

            let dpiv = dot3(mi, vec);
            let dpjv = dot3(mj, vec);
            let dd_vector = [
                mi[0] * dpjv + mj[0] * dpiv,
                mi[1] * dpjv + mj[1] * dpiv,
                mi[2] * dpjv + mj[2] * dpiv,
            ];
            for k in 0..3 {
                dg[k] += vec[k] * sink * dpiv * dpjv;
            }
            for row in 0..3 {
                for col in 0..3 {
                    let delta = if row == col { 1.0 } else { 0.0 };
                    ds[row][col] += cosk
                        * (dpiv * dpjv * (factor * vec[row] * vec[col] - delta)
                            - 0.5 * (vec[row] * dd_vector[col] + dd_vector[row] * vec[col]));
                }
            }

            let (ti_scalar, ti_vector) = quadrupole_scalar_and_vector(&ti, &vec);
            let (tj_scalar, tj_vector) = quadrupole_scalar_and_vector(&tj, &vec);
            let qiqpj = qi * tj_scalar;
            let qpiqj = qj * ti_scalar;
            let sq_vector = [
                qi * tj_vector[0] + qj * ti_vector[0],
                qi * tj_vector[1] + qj * ti_vector[1],
                qi * tj_vector[2] + qj * ti_vector[2],
            ];
            for k in 0..3 {
                dg[k] += vec[k] * sink * (qiqpj + qpiqj);
            }
            for row in 0..3 {
                for col in 0..3 {
                    let delta = if row == col { 1.0 } else { 0.0 };
                    ds[row][col] += cosk
                        * ((qiqpj + qpiqj) * (factor * vec[row] * vec[col] - delta)
                            - (vec[row] * sq_vector[col] + sq_vector[row] * vec[col]));
                }
            }
        }

        (dg, ds)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_damat_sdq_rec_gradient_3d_weighted(
        rij: [f64; 3],
        qi: f64,
        qj: f64,
        mi: [f64; 3],
        mj: [f64; 3],
        ti: [f64; 6],
        tj: [f64; 6],
        volume: f64,
        alpha: f64,
        trans: &Array2<f64>,
        alpha_sd: f64,
        alpha_dd: f64,
        alpha_sq: f64,
        convention: GxtbPeriodicMultipoleDerivativeConvention,
    ) -> ([f64; 3], [[f64; 3]; 3]) {
        // The variational reciprocal ranks differentiate the same scalar as
        // the direct kernels. Historical released weights remain explicit.
        let alpha_sd = if matches!(convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) { 0.5 * alpha_sd } else { alpha_sd };
        let alpha_sq = if matches!(convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) { -alpha_sq / 3.0 } else { alpha_sq };
        let mut dg = [0.0; 3];
        let mut ds = [[0.0; 3]; 3];
        let fac = 4.0 * PI / volume;
        let alpha2 = alpha * alpha;
        let projection = if matches!(convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) { 1.0 } else { 0.0 };

        for itr in 0..trans.ncols() {
            let vec = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
            let g2 = dot3(vec, vec);
            if g2 < EPS {
                continue;
            }
            let gv = dot3(rij, vec);
            let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
            let cosk = gv.cos() * expk;
            let sink = gv.sin() * expk;
            let factor = 2.0 / g2 + 0.5 / alpha2;

            if alpha_sd != 0.0 {
                let value = alpha_sd * (dot3(vec, mi) * qj - dot3(vec, mj) * qi);
                for k in 0..3 {
                    dg[k] -= 2.0 * vec[k] * cosk * value;
                }
                for row in 0..3 {
                    for col in 0..3 {
                        let delta = if row == col { 1.0 } else { 0.0 };
                        let sd_row = mi[row] * qj - mj[row] * qi;
                        let sd_col = mi[col] * qj - mj[col] * qi;
                        ds[row][col] += 2.0 * sink * value * (factor * vec[row] * vec[col] - delta)
                            - projection * alpha_sd * sink * (vec[row] * sd_col + sd_row * vec[col]);
                    }
                }
            }

            if alpha_dd != 0.0 {
                let value = alpha_dd * dot3(mi, vec) * dot3(mj, vec);
                for k in 0..3 {
                    dg[k] += vec[k] * sink * value;
                }
                for row in 0..3 {
                    for col in 0..3 {
                        let delta = if row == col { 1.0 } else { 0.0 };
                        let dd_row = mi[row] * dot3(mj, vec) + mj[row] * dot3(mi, vec);
                        let dd_col = mi[col] * dot3(mj, vec) + mj[col] * dot3(mi, vec);
                        ds[row][col] += cosk * (value * (factor * vec[row] * vec[col] - delta)
                            - projection * 0.5 * alpha_dd * (vec[row] * dd_col + dd_row * vec[col]));
                    }
                }
            }

            if alpha_sq != 0.0 {
                let (ti_scalar, ti_vector) = quadrupole_scalar_and_vector(&ti, &vec);
                let (tj_scalar, tj_vector) = quadrupole_scalar_and_vector(&tj, &vec);
                let value = alpha_sq * (qi * tj_scalar + qj * ti_scalar);
                for k in 0..3 {
                    dg[k] += vec[k] * sink * value;
                }
                for row in 0..3 {
                    for col in 0..3 {
                        let delta = if row == col { 1.0 } else { 0.0 };
                        let sq_row = qi * tj_vector[row] + qj * ti_vector[row];
                        let sq_col = qi * tj_vector[col] + qj * ti_vector[col];
                        ds[row][col] += cosk * (value * (factor * vec[row] * vec[col] - delta)
                            - projection * alpha_sq * (vec[row] * sq_col + sq_row * vec[col]));
                    }
                }
            }
        }
        (dg, ds)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_damat_sdq_rec_gradient_3d_ranks(
        rij: [f64; 3],
        qi: f64,
        qj: f64,
        mi: [f64; 3],
        mj: [f64; 3],
        ti: [f64; 6],
        tj: [f64; 6],
        volume: f64,
        alpha: f64,
        trans: &Array2<f64>,
        ewald_asymptote_sd: f64,
        ewald_asymptote_d2: f64,
        convention: GxtbPeriodicMultipoleDerivativeConvention,
    ) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
        let mut dg = [[0.0; 3]; 3];
        let mut ds = [[[0.0; 3]; 3]; 3];
        let fac = 4.0 * PI / volume;
        let alpha2 = alpha * alpha;
        let projection = if matches!(convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) { 1.0 } else { 0.0 };

        for itr in 0..trans.ncols() {
            let vec = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
            let g2 = dot3(vec, vec);
            if g2 < EPS {
                continue;
            }
            let gv = dot3(rij, vec);
            let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
            let cosk = gv.cos() * expk;
            let sink = gv.sin() * expk;
            let factor = 2.0 / g2 + 0.5 / alpha2;

            let sd_value = ewald_asymptote_sd * (dot3(vec, mi) * qj - dot3(vec, mj) * qi);
            for k in 0..3 {
                dg[0][k] -= 2.0 * vec[k] * cosk * sd_value;
            }
            for row in 0..3 {
                for col in 0..3 {
                    let delta = if row == col { 1.0 } else { 0.0 };
                    // At fixed fractional coordinates k -> F^{-T} k.
                    // Differentiate the multipole projections as well as
                    // exp(-k^2/4alpha^2)/(V k^2), as in the unweighted owner.
                    let sd_row = mi[row] * qj - mj[row] * qi;
                    let sd_col = mi[col] * qj - mj[col] * qi;
                    ds[0][row][col] +=
                        2.0 * sink * sd_value * (factor * vec[row] * vec[col] - delta)
                            - projection * ewald_asymptote_sd * sink
                                * (vec[row] * sd_col + sd_row * vec[col]);
                }
            }

            let dd_value = ewald_asymptote_d2 * dot3(mi, vec) * dot3(mj, vec);
            for k in 0..3 {
                dg[1][k] += vec[k] * sink * dd_value;
            }
            for row in 0..3 {
                for col in 0..3 {
                    let delta = if row == col { 1.0 } else { 0.0 };
                    let dd_row = mi[row] * dot3(mj, vec) + mj[row] * dot3(mi, vec);
                    let dd_col = mi[col] * dot3(mj, vec) + mj[col] * dot3(mi, vec);
                    ds[1][row][col] += cosk
                        * (dd_value * (factor * vec[row] * vec[col] - delta)
                            - projection * 0.5 * ewald_asymptote_d2
                                * (vec[row] * dd_col + dd_row * vec[col]));
                }
            }

            let (ti_scalar, ti_vector) = quadrupole_scalar_and_vector(&ti, &vec);
            let (tj_scalar, tj_vector) = quadrupole_scalar_and_vector(&tj, &vec);
            let sq_value = ewald_asymptote_d2 * (qi * tj_scalar + qj * ti_scalar);
            for k in 0..3 {
                dg[2][k] += vec[k] * sink * sq_value;
            }
            for row in 0..3 {
                for col in 0..3 {
                    let delta = if row == col { 1.0 } else { 0.0 };
                    let sq_row = qi * tj_vector[row] + qj * ti_vector[row];
                    let sq_col = qi * tj_vector[col] + qj * ti_vector[col];
                    ds[2][row][col] += cosk
                        * (sq_value * (factor * vec[row] * vec[col] - delta)
                            - projection * ewald_asymptote_d2
                                * (vec[row] * sq_col + sq_row * vec[col]));
                }
            }
        }
        if matches!(convention, GxtbPeriodicMultipoleDerivativeConvention::Variational) {
            for (rank, scale) in [(0, 0.5), (2, -1.0 / 3.0)] {
                for axis in 0..3 {
                    dg[rank][axis] *= scale;
                    for col in 0..3 {
                        ds[rank][axis][col] *= scale;
                    }
                }
            }
        }
        (dg, ds)
    }

    fn get_damat_sdq_dir_gradient_3d(
        rij: [f64; 3],
        qi: f64,
        qj: f64,
        mi: [f64; 3],
        mj: [f64; 3],
        ti: [f64; 6],
        tj: [f64; 6],
        rr: f64,
        kdmp3: f64,
        kdmp5: f64,
        alpha: f64,
        trans: &Array2<f64>,
    ) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let mut de = 0.0;
        let mut dg = [0.0; 3];
        let mut ds = [[0.0; 3]; 3];
        let alpha2 = alpha * alpha;

        for itr in 0..trans.ncols() {
            let vec = [
                rij[0] + trans[[0, itr]],
                rij[1] + trans[[1, itr]],
                rij[2] + trans[[2, itr]],
            ];
            let r1 = norm3(vec);
            if r1 < EPS {
                continue;
            }
            let r2 = r1 * r1;
            let g1 = 1.0 / r1;
            let g3 = g1 * g1 * g1;
            let g5 = g3 * g1 * g1;
            let g7 = g5 * g1 * g1;

            let arg = r1 * alpha;
            let arg2 = arg * arg;
            let erft = -libm::erf(arg) * g1;
            let expt = (-arg2).exp() / SQRT_PI;
            let e1 = g1 * g1 * (erft + expt * (2.0 * alpha2) / alpha);
            let e2 = g1 * g1 * (e1 + expt * (2.0 * alpha2).powi(2) / (3.0 * alpha));
            let e3 = g1 * g1 * (e2 + expt * (2.0 * alpha2).powi(3) / (15.0 * alpha));

            let fdmp3 = 1.0 / (1.0 + 6.0 * (rr * g1).powf(kdmp3));
            let ddmp3 = -3.0 * fdmp3 - kdmp3 * fdmp3 * (fdmp3 - 1.0);
            let fdmp5 = 1.0 / (1.0 + 6.0 * (rr * g1).powf(kdmp5));
            let ddmp5 = -5.0 * fdmp5 - kdmp5 * (fdmp5 * fdmp5 - fdmp5);

            let dpiqj = dot3(vec, mi) * qj;
            let qidpj = dot3(vec, mj) * qi;
            let dpidpj = dot3(mj, mi);
            let dpiv = dot3(mi, vec);
            let dpjv = dot3(mj, vec);
            let edd = dpidpj * r2 - 3.0 * dpjv * dpiv;

            let mut g_sd = [
                -(ddmp3 * g5) * vec[0] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[0] - qj * mi[0]),
                -(ddmp3 * g5) * vec[1] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[1] - qj * mi[1]),
                -(ddmp3 * g5) * vec[2] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[2] - qj * mi[2]),
            ];
            let mut tab = [[0.0; 3]; 3];
            for b in 0..3 {
                for a in 0..3 {
                    tab[a][b] = 3.0 * vec[a] * vec[b] * e2;
                }
                tab[b][b] -= e1;
            }
            for k in 0..3 {
                g_sd[k] += qj * (tab[0][k] * mi[0] + tab[1][k] * mi[1] + tab[2][k] * mi[2])
                    - qi * (tab[0][k] * mj[0] + tab[1][k] * mj[1] + tab[2][k] * mj[2]);
            }
            de += 3.0 * (dpiqj - qidpj) * kdmp3 * fdmp3 * g3 * (fdmp3 / rr) * (rr * g1).powf(kdmp3);
            for k in 0..3 {
                dg[k] += g_sd[k];
            }
            let ds_sd = sym_outer_sigma(&vec, &g_sd);
            add_scaled_sigma_to_array(&mut ds, &ds_sd, 1.0);

            let mut g_dd = [
                -2.0 * fdmp5 * g5 * dpidpj * vec[0]
                    + 3.0 * fdmp5 * g5 * (dpiv * mj[0] + dpjv * mi[0])
                    - edd * ddmp5 * g7 * vec[0],
                -2.0 * fdmp5 * g5 * dpidpj * vec[1]
                    + 3.0 * fdmp5 * g5 * (dpiv * mj[1] + dpjv * mi[1])
                    - edd * ddmp5 * g7 * vec[1],
                -2.0 * fdmp5 * g5 * dpidpj * vec[2]
                    + 3.0 * fdmp5 * g5 * (dpiv * mj[2] + dpjv * mi[2])
                    - edd * ddmp5 * g7 * vec[2],
            ];
            let mut tabc = [[[0.0; 3]; 3]; 3];
            for c in 0..3 {
                for b in 0..3 {
                    for a in 0..3 {
                        tabc[a][b][c] = -15.0 * vec[a] * vec[b] * vec[c] * e3;
                    }
                }
                for a in 0..3 {
                    tabc[a][a][c] += 3.0 * e2 * vec[c];
                    tabc[c][a][c] += 3.0 * e2 * vec[a];
                    tabc[a][c][c] += 3.0 * e2 * vec[a];
                }
            }
            for k in 0..3 {
                g_dd[k] += mi[0]
                    * (tabc[0][0][k] * mj[0] + tabc[1][0][k] * mj[1] + tabc[2][0][k] * mj[2])
                    + mi[1]
                        * (tabc[0][1][k] * mj[0] + tabc[1][1][k] * mj[1] + tabc[2][1][k] * mj[2])
                    + mi[2]
                        * (tabc[0][2][k] * mj[0] + tabc[1][2][k] * mj[1] + tabc[2][2][k] * mj[2]);
            }
            de += 3.0 * edd * kdmp5 * fdmp5 * g5 * (fdmp5 / rr) * (rr * g1).powf(kdmp5);
            for k in 0..3 {
                dg[k] += g_dd[k];
            }
            let ds_dd = sym_outer_sigma(&vec, &g_dd);
            add_scaled_sigma_to_array(&mut ds, &ds_dd, 1.0);

            let (ti_scalar, ti_vec) = quadrupole_scalar_and_vector(&ti, &vec);
            let (tj_scalar, tj_vec) = quadrupole_scalar_and_vector(&tj, &vec);
            let eq = qj * ti_scalar + qi * tj_scalar;
            let mut g_sq = [
                -eq * ddmp5 * g7 * vec[0]
                    - 2.0 * fdmp5 * g5 * qi * tj_vec[0]
                    - 2.0 * fdmp5 * g5 * qj * ti_vec[0],
                -eq * ddmp5 * g7 * vec[1]
                    - 2.0 * fdmp5 * g5 * qi * tj_vec[1]
                    - 2.0 * fdmp5 * g5 * qj * ti_vec[1],
                -eq * ddmp5 * g7 * vec[2]
                    - 2.0 * fdmp5 * g5 * qi * tj_vec[2]
                    - 2.0 * fdmp5 * g5 * qj * ti_vec[2],
            ];
            for k in 0..3 {
                g_sq[k] += (-qi
                    * (tabc[0][0][k] * tj[0]
                        + 2.0 * tabc[1][0][k] * tj[1]
                        + 2.0 * tabc[2][0][k] * tj[3]
                        + tabc[1][1][k] * tj[2]
                        + 2.0 * tabc[2][1][k] * tj[4]
                        + tabc[2][2][k] * tj[5])
                    - qj * (tabc[0][0][k] * ti[0]
                        + 2.0 * tabc[1][0][k] * ti[1]
                        + 2.0 * tabc[2][0][k] * ti[3]
                        + tabc[1][1][k] * ti[2]
                        + 2.0 * tabc[2][1][k] * ti[4]
                        + tabc[2][2][k] * ti[5]))
                    / 3.0;
            }
            de += eq * 3.0 * kdmp5 * fdmp5 * g5 * fdmp5 / rr * (rr * g1).powf(kdmp5);
            for k in 0..3 {
                dg[k] += g_sq[k];
            }
            let ds_sq = sym_outer_sigma(&vec, &g_sq);
            add_scaled_sigma_to_array(&mut ds, &ds_sq, 1.0);
        }

        (de, dg, ds)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_damat_sdq_dir_gradient_3d_with_pair_damping<F>(
        rij: [f64; 3],
        qi: f64,
        qj: f64,
        mi: [f64; 3],
        mj: [f64; 3],
        ri: [f64; 3],
        rj: [f64; 3],
        ti: [f64; 6],
        tj: [f64; 6],
        reference_distance: f64,
        alpha: f64,
        trans: &Array2<f64>,
        alpha_sd: f64,
        alpha_dd: f64,
        alpha_sq: f64,
        ewald_asymptote_sd: f64,
        ewald_asymptote_d2: f64,
        derivative_convention: GxtbPeriodicMultipoleDerivativeConvention,
        damping: &mut F,
    ) -> ([f64; 3], [[f64; 3]; 3], f64, f64)
    where
        F: FnMut(f64, f64) -> (f64, f64, f64, f64),
    {
        let mut dg = [0.0; 3];
        let mut ds = [[0.0; 3]; 3];
        let mut endpoint_i = 0.0;
        let mut endpoint_j = 0.0;
        let alpha2 = alpha * alpha;

        for itr in 0..trans.ncols() {
            let vec = [
                rij[0] + trans[[0, itr]],
                rij[1] + trans[[1, itr]],
                rij[2] + trans[[2, itr]],
            ];
            let r1 = norm3(vec);
            if r1 < EPS {
                continue;
            }
            let r2 = r1 * r1;
            let g1 = 1.0 / r1;
            let g3 = g1 * g1 * g1;
            let g5 = g3 * g1 * g1;
            let g7 = g5 * g1 * g1;
            let (fdmp3, dfdmp3_dr, fdmp5, dfdmp5_dr) = damping(r1, reference_distance);
            let ddmp3 = r1 * dfdmp3_dr - 3.0 * fdmp3;
            let ddmp5 = r1 * dfdmp5_dr - 5.0 * fdmp5;

            let arg = r1 * alpha;
            let arg2 = arg * arg;
            let erft = -libm::erf(arg) * g1;
            let expt = (-arg2).exp() / SQRT_PI;
            let e1 = g1 * g1 * (erft + expt * (2.0 * alpha2) / alpha);
            let e2 = g1 * g1 * (e1 + expt * (2.0 * alpha2).powi(2) / (3.0 * alpha));
            let e3 = g1 * g1 * (e2 + expt * (2.0 * alpha2).powi(3) / (15.0 * alpha));

            let dpiqj = dot3(vec, mi) * qj;
            let qidpj = dot3(vec, mj) * qi;
            let dpidpj = dot3(mj, mi);
            let dpiv = dot3(mi, vec);
            let dpjv = dot3(mj, vec);
            let edd = dpidpj * r2 - 3.0 * dpiv * dpjv;

            if alpha_sd != 0.0 {
                let sd_kernel = fdmp3 * g3 + ewald_asymptote_sd * e1;
                endpoint_i += alpha_sd * dot3(vec, ri) * qj * sd_kernel;
                endpoint_j -= alpha_sd * dot3(vec, rj) * qi * sd_kernel;
                let mut g_sd = [
                    -(ddmp3 * g5) * vec[0] * (dpiqj - qidpj)
                        + fdmp3 * g3 * (qi * mj[0] - qj * mi[0]),
                    -(ddmp3 * g5) * vec[1] * (dpiqj - qidpj)
                        + fdmp3 * g3 * (qi * mj[1] - qj * mi[1]),
                    -(ddmp3 * g5) * vec[2] * (dpiqj - qidpj)
                        + fdmp3 * g3 * (qi * mj[2] - qj * mi[2]),
                ];
                let mut tab = [[0.0; 3]; 3];
                for b in 0..3 {
                    for a in 0..3 {
                        tab[a][b] = 3.0 * vec[a] * vec[b] * ewald_asymptote_sd * e2;
                    }
                    tab[b][b] -= ewald_asymptote_sd * e1;
                }
                for k in 0..3 {
                    g_sd[k] += qj * (tab[0][k] * mi[0] + tab[1][k] * mi[1] + tab[2][k] * mi[2])
                        - qi * (tab[0][k] * mj[0] + tab[1][k] * mj[1] + tab[2][k] * mj[2]);
                    dg[k] += alpha_sd * g_sd[k];
                }
                let g_sd = [alpha_sd * g_sd[0], alpha_sd * g_sd[1], alpha_sd * g_sd[2]];
                let ds_sd = sym_outer_sigma(&vec, &g_sd);
                add_scaled_sigma_to_array(&mut ds, &ds_sd, 1.0);
            }

            let mut tabc = [[[0.0; 3]; 3]; 3];
            for c in 0..3 {
                for b in 0..3 {
                    for a in 0..3 {
                        tabc[a][b][c] = -15.0 * vec[a] * vec[b] * vec[c] * ewald_asymptote_d2 * e3;
                    }
                }
                for a in 0..3 {
                    tabc[a][a][c] += 3.0 * ewald_asymptote_d2 * e2 * vec[c];
                    tabc[c][a][c] += 3.0 * ewald_asymptote_d2 * e2 * vec[a];
                    tabc[a][c][c] += 3.0 * ewald_asymptote_d2 * e2 * vec[a];
                }
            }

            if alpha_dd != 0.0 {
                // The released g-xTB derivative has two distinct dipole roles.
                // Its radial/damping terms consume the screened energy pair
                // `(mi, mj)`, while the oriented Ewald third-derivative tensor
                // contracts the raw response dipole `ri` against screened
                // `mj`. The two scalar outputs below are the separate endpoint
                // response-scale adjoints consumed by the outer worker.
                let dd_diag = fdmp5 * g3 + ewald_asymptote_d2 * e1;
                let dd_rank = fdmp5 * g5 + ewald_asymptote_d2 * e2;
                endpoint_i += alpha_dd
                    * (dot3(ri, mj) * dd_diag - 3.0 * dot3(ri, vec) * dot3(mj, vec) * dd_rank);
                endpoint_j += alpha_dd
                    * (dot3(mi, rj) * dd_diag - 3.0 * dot3(mi, vec) * dot3(rj, vec) * dd_rank);
                let mut g_dd = [
                    -2.0 * fdmp5 * g5 * dpidpj * vec[0]
                        + 3.0 * fdmp5 * g5 * (dpiv * mj[0] + dpjv * mi[0])
                        - edd * ddmp5 * g7 * vec[0],
                    -2.0 * fdmp5 * g5 * dpidpj * vec[1]
                        + 3.0 * fdmp5 * g5 * (dpiv * mj[1] + dpjv * mi[1])
                        - edd * ddmp5 * g7 * vec[1],
                    -2.0 * fdmp5 * g5 * dpidpj * vec[2]
                        + 3.0 * fdmp5 * g5 * (dpiv * mj[2] + dpjv * mi[2])
                        - edd * ddmp5 * g7 * vec[2],
                ];
                for k in 0..3 {
                    let contract = |left: [f64; 3], right: [f64; 3]| {
                        left[0]
                            * (tabc[0][0][k] * right[0]
                                + tabc[1][0][k] * right[1]
                                + tabc[2][0][k] * right[2])
                            + left[1]
                                * (tabc[0][1][k] * right[0]
                                    + tabc[1][1][k] * right[1]
                                    + tabc[2][1][k] * right[2])
                            + left[2]
                                * (tabc[0][2][k] * right[0]
                                    + tabc[1][2][k] * right[1]
                                    + tabc[2][2][k] * right[2])
                    };
                    let left = match derivative_convention {
                        GxtbPeriodicMultipoleDerivativeConvention::Variational => mi,
                        GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace => ri,
                    };
                    // The paper route differentiates the same DD energy matrix
                    // built above, so both endpoints carry their response
                    // scales. The named released route preserves the captured
                    // x86 helper's raw first endpoint.
                    g_dd[k] += contract(left, mj);
                    g_dd[k] *= alpha_dd;
                    dg[k] += g_dd[k];
                }
                add_scaled_sigma_to_array(&mut ds, &sym_outer_sigma(&vec, &g_dd), 1.0);
            }

            if alpha_sq != 0.0 {
                let (ti_scalar, ti_vec) = quadrupole_scalar_and_vector(&ti, &vec);
                let (tj_scalar, tj_vec) = quadrupole_scalar_and_vector(&tj, &vec);
                let eq = qj * ti_scalar + qi * tj_scalar;
                let trace_weight = qj * (ti[0] + ti[2] + ti[5]) + qi * (tj[0] + tj[2] + tj[5]);
                // The SQ matrix is
                //
                //   A_sq = (f5/r^5 + c5 e2) rr - I (f5/r^3 + c5 e1)/3.
                //
                // The historical derivative included the rank-two part but
                // omitted the derivative of the finite-damping trace term
                // -I f5/(3 r^3).  Keep its radial derivative explicitly.
                let ddmp5_diag = r1 * dfdmp5_dr - 3.0 * fdmp5;
                let trace_gradient_scale = match derivative_convention {
                    GxtbPeriodicMultipoleDerivativeConvention::Variational => 1.0,
                    GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace => 0.0,
                };
                let mut g_sq = [
                    -eq * ddmp5 * g7 * vec[0]
                        - 2.0 * fdmp5 * g5 * (qi * tj_vec[0] + qj * ti_vec[0])
                        + trace_gradient_scale * trace_weight * ddmp5_diag * g5 * vec[0] / 3.0,
                    -eq * ddmp5 * g7 * vec[1]
                        - 2.0 * fdmp5 * g5 * (qi * tj_vec[1] + qj * ti_vec[1])
                        + trace_gradient_scale * trace_weight * ddmp5_diag * g5 * vec[1] / 3.0,
                    -eq * ddmp5 * g7 * vec[2]
                        - 2.0 * fdmp5 * g5 * (qi * tj_vec[2] + qj * ti_vec[2])
                        + trace_gradient_scale * trace_weight * ddmp5_diag * g5 * vec[2] / 3.0,
                ];
                for k in 0..3 {
                    g_sq[k] += (-qi
                        * (tabc[0][0][k] * tj[0]
                            + 2.0 * tabc[1][0][k] * tj[1]
                            + 2.0 * tabc[2][0][k] * tj[3]
                            + tabc[1][1][k] * tj[2]
                            + 2.0 * tabc[2][1][k] * tj[4]
                            + tabc[2][2][k] * tj[5])
                        - qj * (tabc[0][0][k] * ti[0]
                            + 2.0 * tabc[1][0][k] * ti[1]
                            + 2.0 * tabc[2][0][k] * ti[3]
                            + tabc[1][1][k] * ti[2]
                            + 2.0 * tabc[2][1][k] * ti[4]
                            + tabc[2][2][k] * ti[5]))
                        / 3.0;
                    g_sq[k] *= alpha_sq;
                    dg[k] += g_sq[k];
                }
                add_scaled_sigma_to_array(&mut ds, &sym_outer_sigma(&vec, &g_sq), 1.0);
            }
        }
        (dg, ds, endpoint_i, endpoint_j)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_damat_sdq_dir_gradient_3d_ranks_with_pair_damping<F>(
        rij: [f64; 3],
        qi: f64,
        qj: f64,
        mi: [f64; 3],
        mj: [f64; 3],
        ri: [f64; 3],
        rj: [f64; 3],
        ti: [f64; 6],
        tj: [f64; 6],
        reference_distance: f64,
        alpha: f64,
        trans: &Array2<f64>,
        ewald_asymptote_sd: f64,
        ewald_asymptote_d2: f64,
        derivative_convention: GxtbPeriodicMultipoleDerivativeConvention,
        damping: &mut F,
    ) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3], [[f64; 2]; 3])
    where
        F: FnMut(f64, f64) -> (f64, f64, f64, f64),
    {
        let mut dg = [[0.0; 3]; 3];
        let mut ds = [[[0.0; 3]; 3]; 3];
        let mut endpoints = [[0.0; 2]; 3];
        let alpha2 = alpha * alpha;

        for itr in 0..trans.ncols() {
            let vec = [
                rij[0] + trans[[0, itr]],
                rij[1] + trans[[1, itr]],
                rij[2] + trans[[2, itr]],
            ];
            let r1 = norm3(vec);
            if r1 < EPS {
                continue;
            }
            let r2 = r1 * r1;
            let g1 = 1.0 / r1;
            let g3 = g1 * g1 * g1;
            let g5 = g3 * g1 * g1;
            let g7 = g5 * g1 * g1;
            let (fdmp3, dfdmp3_dr, fdmp5, dfdmp5_dr) = damping(r1, reference_distance);
            let ddmp3 = r1 * dfdmp3_dr - 3.0 * fdmp3;
            let ddmp5 = r1 * dfdmp5_dr - 5.0 * fdmp5;

            let arg = r1 * alpha;
            let arg2 = arg * arg;
            let erft = -libm::erf(arg) * g1;
            let expt = (-arg2).exp() / SQRT_PI;
            let e1 = g1 * g1 * (erft + expt * (2.0 * alpha2) / alpha);
            let e2 = g1 * g1 * (e1 + expt * (2.0 * alpha2).powi(2) / (3.0 * alpha));
            let e3 = g1 * g1 * (e2 + expt * (2.0 * alpha2).powi(3) / (15.0 * alpha));

            let dpiqj = dot3(vec, mi) * qj;
            let qidpj = dot3(vec, mj) * qi;
            let dpidpj = dot3(mj, mi);
            let dpiv = dot3(mi, vec);
            let dpjv = dot3(mj, vec);
            let edd = dpidpj * r2 - 3.0 * dpiv * dpjv;

            let sd_kernel = fdmp3 * g3 + ewald_asymptote_sd * e1;
            endpoints[0][0] += dot3(vec, ri) * qj * sd_kernel;
            endpoints[0][1] -= dot3(vec, rj) * qi * sd_kernel;
            let mut g_sd = [
                -(ddmp3 * g5) * vec[0] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[0] - qj * mi[0]),
                -(ddmp3 * g5) * vec[1] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[1] - qj * mi[1]),
                -(ddmp3 * g5) * vec[2] * (dpiqj - qidpj) + fdmp3 * g3 * (qi * mj[2] - qj * mi[2]),
            ];
            let mut tab = [[0.0; 3]; 3];
            for b in 0..3 {
                for a in 0..3 {
                    tab[a][b] = 3.0 * vec[a] * vec[b] * ewald_asymptote_sd * e2;
                }
                tab[b][b] -= ewald_asymptote_sd * e1;
            }
            for k in 0..3 {
                g_sd[k] += qj * (tab[0][k] * mi[0] + tab[1][k] * mi[1] + tab[2][k] * mi[2])
                    - qi * (tab[0][k] * mj[0] + tab[1][k] * mj[1] + tab[2][k] * mj[2]);
                dg[0][k] += g_sd[k];
            }
            add_scaled_sigma_to_array(&mut ds[0], &sym_outer_sigma(&vec, &g_sd), 1.0);

            let mut tabc = [[[0.0; 3]; 3]; 3];
            for c in 0..3 {
                for b in 0..3 {
                    for a in 0..3 {
                        tabc[a][b][c] = -15.0 * vec[a] * vec[b] * vec[c] * ewald_asymptote_d2 * e3;
                    }
                }
                for a in 0..3 {
                    tabc[a][a][c] += 3.0 * ewald_asymptote_d2 * e2 * vec[c];
                    tabc[c][a][c] += 3.0 * ewald_asymptote_d2 * e2 * vec[a];
                    tabc[a][c][c] += 3.0 * ewald_asymptote_d2 * e2 * vec[a];
                }
            }

            let dd_diag = fdmp5 * g3 + ewald_asymptote_d2 * e1;
            let dd_rank = fdmp5 * g5 + ewald_asymptote_d2 * e2;
            endpoints[1][0] +=
                dot3(ri, mj) * dd_diag - 3.0 * dot3(ri, vec) * dot3(mj, vec) * dd_rank;
            endpoints[1][1] +=
                dot3(mi, rj) * dd_diag - 3.0 * dot3(mi, vec) * dot3(rj, vec) * dd_rank;
            let mut g_dd = [
                -2.0 * fdmp5 * g5 * dpidpj * vec[0]
                    + 3.0 * fdmp5 * g5 * (dpiv * mj[0] + dpjv * mi[0])
                    - edd * ddmp5 * g7 * vec[0],
                -2.0 * fdmp5 * g5 * dpidpj * vec[1]
                    + 3.0 * fdmp5 * g5 * (dpiv * mj[1] + dpjv * mi[1])
                    - edd * ddmp5 * g7 * vec[1],
                -2.0 * fdmp5 * g5 * dpidpj * vec[2]
                    + 3.0 * fdmp5 * g5 * (dpiv * mj[2] + dpjv * mi[2])
                    - edd * ddmp5 * g7 * vec[2],
            ];
            for k in 0..3 {
                let contract = |left: [f64; 3], right: [f64; 3]| {
                    left[0]
                        * (tabc[0][0][k] * right[0]
                            + tabc[1][0][k] * right[1]
                            + tabc[2][0][k] * right[2])
                        + left[1]
                            * (tabc[0][1][k] * right[0]
                                + tabc[1][1][k] * right[1]
                                + tabc[2][1][k] * right[2])
                        + left[2]
                            * (tabc[0][2][k] * right[0]
                                + tabc[1][2][k] * right[1]
                                + tabc[2][2][k] * right[2])
                };
                let left = match derivative_convention {
                    GxtbPeriodicMultipoleDerivativeConvention::Variational => mi,
                    GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace => ri,
                };
                g_dd[k] += contract(left, mj);
                dg[1][k] += g_dd[k];
            }
            add_scaled_sigma_to_array(&mut ds[1], &sym_outer_sigma(&vec, &g_dd), 1.0);

            let (ti_scalar, ti_vec) = quadrupole_scalar_and_vector(&ti, &vec);
            let (tj_scalar, tj_vec) = quadrupole_scalar_and_vector(&tj, &vec);
            let eq = qj * ti_scalar + qi * tj_scalar;
            let trace_weight = qj * (ti[0] + ti[2] + ti[5]) + qi * (tj[0] + tj[2] + tj[5]);
            let ddmp5_diag = r1 * dfdmp5_dr - 3.0 * fdmp5;
            let trace_gradient_scale = match derivative_convention {
                GxtbPeriodicMultipoleDerivativeConvention::Variational => 1.0,
                GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace => 0.0,
            };
            let mut g_sq = [
                -eq * ddmp5 * g7 * vec[0] - 2.0 * fdmp5 * g5 * (qi * tj_vec[0] + qj * ti_vec[0])
                    + trace_gradient_scale * trace_weight * ddmp5_diag * g5 * vec[0] / 3.0,
                -eq * ddmp5 * g7 * vec[1] - 2.0 * fdmp5 * g5 * (qi * tj_vec[1] + qj * ti_vec[1])
                    + trace_gradient_scale * trace_weight * ddmp5_diag * g5 * vec[1] / 3.0,
                -eq * ddmp5 * g7 * vec[2] - 2.0 * fdmp5 * g5 * (qi * tj_vec[2] + qj * ti_vec[2])
                    + trace_gradient_scale * trace_weight * ddmp5_diag * g5 * vec[2] / 3.0,
            ];
            for k in 0..3 {
                g_sq[k] += (-qi
                    * (tabc[0][0][k] * tj[0]
                        + 2.0 * tabc[1][0][k] * tj[1]
                        + 2.0 * tabc[2][0][k] * tj[3]
                        + tabc[1][1][k] * tj[2]
                        + 2.0 * tabc[2][1][k] * tj[4]
                        + tabc[2][2][k] * tj[5])
                    - qj * (tabc[0][0][k] * ti[0]
                        + 2.0 * tabc[1][0][k] * ti[1]
                        + 2.0 * tabc[2][0][k] * ti[3]
                        + tabc[1][1][k] * ti[2]
                        + 2.0 * tabc[2][1][k] * ti[4]
                        + tabc[2][2][k] * ti[5]))
                    / 3.0;
                dg[2][k] += g_sq[k];
            }
            add_scaled_sigma_to_array(&mut ds[2], &sym_outer_sigma(&vec, &g_sq), 1.0);
        }
        (dg, ds, endpoints)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        include!("multipole_alpha_tests.rs");
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        /// Pins the invariant the pair kernels' partner-index narrowing relies on:
        /// row `a` of the upper-triangle pair list holds exactly `nat - a - 1`
        /// entries, so `a + 1 + off` never reaches `nat` and the `min(nat - 1)`
        /// clamp is a no-op.
        #[test]
        fn upper_triangle_partner_indices_stay_below_nat() {
            for nat in 1..24usize {
                let mut expected = 0usize;
                for a in 0..nat {
                    assert_eq!(upper_triangle_row_start(nat, a), expected);
                    let row_len = nat - a - 1;
                    for off in 0..row_len {
                        let b = a + 1 + off;
                        assert!(b < nat, "nat={nat} a={a} off={off} b={b}");
                        assert_eq!(b.min(nat - 1), b);
                    }
                    expected += row_len;
                }
                assert_eq!(expected, unordered_pair_count(nat));
            }
        }

        /// `split_atom_components` must reproduce the flat `component * nat + atom`
        /// addressing the kernels used before, for both the shared and mutable form.
        #[test]
        fn split_atom_components_matches_flat_addressing() {
            let nat = 5usize;
            let flat: Vec<f64> = (0..6 * nat).map(|i| i as f64).collect();
            let split = split_atom_components::<6>(&flat, nat);
            for component in 0..6 {
                for atom in 0..nat {
                    assert_eq!(split[component][atom], flat[component * nat + atom]);
                }
            }

            let mut flat_mut = flat.clone();
            let split_mut = split_atom_components_mut::<3>(&mut flat_mut, nat);
            for (component, slice) in split_mut.into_iter().enumerate() {
                assert_eq!(slice.len(), nat);
                for (atom, value) in slice.iter_mut().enumerate() {
                    assert_eq!(*value, flat[component * nat + atom]);
                    *value = -*value;
                }
            }
            for component in 0..3 {
                for atom in 0..nat {
                    assert_eq!(
                        flat_mut[component * nat + atom],
                        -flat[component * nat + atom]
                    );
                }
            }
        }

        use mctc::io::{Element, Lattice, PeriodicBoundary};
        use nalgebra::{Matrix3, Point3};
        use ndarray::{Array2, Array3, Array4};

        struct CountingAllocator;

        std::thread_local! {
            static ALLOCATION_COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
            static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
        }

        #[global_allocator]
        static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

        unsafe impl GlobalAlloc for CountingAllocator {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                ALLOCATION_COUNTING_ENABLED.with(|enabled| {
                    if enabled.get() {
                        ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                    }
                });
                unsafe { System.alloc(layout) }
            }

            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                unsafe { System.dealloc(ptr, layout) }
            }

            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
                ALLOCATION_COUNTING_ENABLED.with(|enabled| {
                    if enabled.get() {
                        ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                    }
                });
                unsafe { System.realloc(ptr, layout, new_size) }
            }

            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                ALLOCATION_COUNTING_ENABLED.with(|enabled| {
                    if enabled.get() {
                        ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                    }
                });
                unsafe { System.alloc_zeroed(layout) }
            }
        }

        fn count_allocations<F, R>(f: F) -> (usize, R)
        where
            F: FnOnce() -> R,
        {
            ALLOCATION_COUNT.with(|count| count.set(0));
            ALLOCATION_COUNTING_ENABLED.with(|enabled| enabled.set(true));
            let result = f();
            ALLOCATION_COUNTING_ENABLED.with(|enabled| enabled.set(false));
            let allocations = ALLOCATION_COUNT.with(|count| {
                let value = count.get();
                count.set(0);
                value
            });
            (allocations, result)
        }

        fn zero_test_model(nat: usize) -> Multipole {
            Multipole {
                dkernel: vec![0.0; nat],
                qkernel: vec![0.0; nat],
                mrad: vec![0.0; nat],
                dmrdcn: vec![0.0; nat],
                amat_sd: Array3::zeros((3, nat, nat)),
                amat_dd: Array4::zeros((3, nat, 3, nat)),
                amat_sq: Array3::zeros((6, nat, nat)),
                pair0d: None,
                pair3d: None,
                geometry_signature: 0,
                cn_hash: 0,
                periodic_geometry: std::cell::RefCell::new(None),
            }
        }

        #[test]
        fn test_multipole_0d_pair_operator_matches_dense() {
            let nat = 36;
            let elements = (0..nat)
                .map(|i| match i % 4 {
                    0 => Element::Carbon,
                    1 => Element::Nitrogen,
                    2 => Element::Oxygen,
                    _ => Element::Hydrogen,
                })
                .collect::<Vec<_>>();
            let positions = (0..nat)
                .map(|i| {
                    let x = (i % 9) as f64 * 1.41 + 0.07 * ((i * 3) as f64).sin();
                    let y = (i / 9) as f64 * 1.27 + 0.05 * ((i * 5) as f64).cos();
                    let z = ((i * 7) % 11) as f64 * 0.31 + 0.03 * ((i * 2) as f64).sin();
                    Point3::new(x, y, z)
                })
                .collect::<Vec<_>>();
            let structure = Structure::new(elements, positions).unwrap();
            let mut dense = Multipole::from_gfn2(&structure, None).unwrap();
            dense.rebuild_dense_0d_for_test(&structure);

            let mut pair = dense.clone();
            pair.rebuild_pair_0d_for_test(&structure);

            let charges: Vec<f64> = (0..nat).map(|i| ((i as f64) * 0.17).sin() * 0.1).collect();
            let mut dpat = Array2::zeros((3, nat));
            let mut qpat = Array2::zeros((6, nat));
            for i in 0..nat {
                for k in 0..3 {
                    dpat[[k, i]] = ((i + 3 * k) as f64 * 0.11).cos() * 0.03;
                }
                for m in 0..6 {
                    qpat[[m, i]] = ((i + 5 * m) as f64 * 0.07).sin() * 0.02;
                }
            }

            let mut vat_dense = vec![0.0; nat];
            let mut vdp_dense = Array2::zeros((3, nat));
            let mut vqp_dense = Array2::zeros((6, nat));
            dense.compute_contractions_kernel_mapped(
                &charges,
                &dpat,
                &qpat,
                nat,
                |iat, delta| vat_dense[iat] += delta,
                true,
                Some(&mut vdp_dense),
                Some(&mut vqp_dense),
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                &crate::coulomb::multipole::IDENTITY_QPAT_INDEX,
            );

            let mut vat_pair = vec![0.0; nat];
            let mut vdp_pair = Array2::zeros((3, nat));
            let mut vqp_pair = Array2::zeros((6, nat));
            pair.compute_contractions_kernel_mapped(
                &charges,
                &dpat,
                &qpat,
                nat,
                |iat, delta| vat_pair[iat] += delta,
                true,
                Some(&mut vdp_pair),
                Some(&mut vqp_pair),
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                &crate::coulomb::multipole::IDENTITY_QPAT_INDEX,
            );

            let max_vat = vat_dense
                .iter()
                .zip(&vat_pair)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_vdp = vdp_dense
                .iter()
                .zip(vdp_pair.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_vqp = vqp_dense
                .iter()
                .zip(vqp_pair.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let e_dense = dense.energy_aes(&charges, &dpat, &qpat);
            let e_pair = pair.energy_aes(&charges, &dpat, &qpat);
            assert!(max_vat < 1.0e-14, "max_vat={:e}", max_vat);
            assert!(max_vdp < 1.0e-14, "max_vdp={:e}", max_vdp);
            assert!(max_vqp < 1.0e-14, "max_vqp={:e}", max_vqp);
            assert!(
                (e_dense - e_pair).abs() < 1.0e-14,
                "energy diff={:e}",
                e_dense - e_pair
            );
            let op = pair.pair0d.as_ref().unwrap();
            assert_eq!(op.natoms(), nat);
            assert!(op.storage_entries() < op.dense_equivalent_entries());
        }

        #[test]
        fn test_multipole_pair_storage_omits_dense_0d_matrices() {
            let structure = Structure::new(
                vec![
                    Element::Carbon,
                    Element::Oxygen,
                    Element::Hydrogen,
                    Element::Hydrogen,
                ],
                vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(1.2, 0.0, 0.0),
                    Point3::new(-0.5, 0.8, 0.1),
                    Point3::new(-0.4, -0.7, 0.2),
                ],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();
            assert!(model.pair0d.is_some());
            assert_eq!(model.amat_sd.shape(), &[3, 0, 0]);
            assert_eq!(model.amat_dd.shape(), &[3, 0, 3, 0]);
            assert_eq!(model.amat_sq.shape(), &[6, 0, 0]);
            assert_eq!(model.channel_natoms(), structure.natoms);
        }

        #[test]
        fn test_periodic_geometry_cache_reuses_for_same_structure() {
            let structure = Structure::new(
                vec![Element::Hydrogen, Element::Hydrogen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.2, -0.3, 0.4)],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(7.5, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.5)),
                PeriodicBoundary::Bulk,
            );
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let first = model.periodic_geometry(&structure).unwrap().unwrap();
            let first_signature = first.signature;
            let first_dtrans_ptr = first.dtrans.as_ptr();
            let first_rtrans_ptr = first.rtrans.as_ptr();
            drop(first);

            let second = model.periodic_geometry(&structure).unwrap().unwrap();
            assert_eq!(second.signature, first_signature);
            assert_eq!(second.dtrans.as_ptr(), first_dtrans_ptr);
            assert_eq!(second.rtrans.as_ptr(), first_rtrans_ptr);
            drop(second);

            let strained = structure.clone().with_lattice(
                Lattice::new(Matrix3::new(7.55, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.5)),
                PeriodicBoundary::Bulk,
            );
            let strained_geometry = model.periodic_geometry(&strained).unwrap().unwrap();
            assert_ne!(strained_geometry.signature, first_signature);
        }

        #[test]
        fn test_update_reuses_periodic_geometry_when_only_cn_changes() {
            let structure = Structure::new(
                vec![Element::Hydrogen, Element::Hydrogen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.2, -0.3, 0.4)],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(7.5, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.5)),
                PeriodicBoundary::Bulk,
            );
            let mut model = Multipole::from_gfn2(&structure, None).unwrap();

            let first = model.periodic_geometry(&structure).unwrap().unwrap();
            let first_signature = first.signature;
            let first_dtrans_ptr = first.dtrans.as_ptr();
            let first_rtrans_ptr = first.rtrans.as_ptr();
            drop(first);

            let rebuilt = model.update(&structure, Some(&[1.4, 1.8])).unwrap();
            assert!(rebuilt);

            let second = model.periodic_geometry(&structure).unwrap().unwrap();
            assert_eq!(second.signature, first_signature);
            assert_eq!(second.dtrans.as_ptr(), first_dtrans_ptr);
            assert_eq!(second.rtrans.as_ptr(), first_rtrans_ptr);
        }

        #[test]
        fn test_sd_and_sq_contractions_follow_tblite_blas_axes() {
            let mut model = zero_test_model(2);
            model.amat_sd[[1, 0, 1]] = 7.0;
            model.amat_sd[[2, 1, 0]] = -3.0;
            model.amat_sq[[4, 0, 1]] = 2.0;
            model.amat_sq[[0, 1, 0]] = -5.0;

            let charges = vec![11.0, 13.0];
            let mut dpat = Array2::zeros((3, 2));
            dpat[[1, 0]] = 5.0;
            dpat[[2, 1]] = -2.0;
            let mut qpat = Array2::zeros((6, 2));
            qpat[[0, 1]] = -19.0;
            qpat[[4, 0]] = 17.0;

            let mut vdp = Array2::zeros((3, 2));
            model.contract_sd_with_charges(&charges, 2, &mut vdp, 1.0);
            assert_eq!(vdp[[1, 0]], 91.0);
            assert_eq!(vdp[[2, 1]], -33.0);
            assert_eq!(vdp[[1, 1]], 0.0);
            assert_eq!(vdp[[2, 0]], 0.0);

            let mut vat = vec![0.0; 2];
            model.contract_sd_trans_with_dipoles(&dpat, 2, &mut vat, 1.0);
            assert_eq!(vat[0], 6.0);
            assert_eq!(vat[1], 35.0);

            let mut vqp = Array2::zeros((6, 2));
            model.contract_sq_with_charges(&charges, 2, &mut vqp, 1.0);
            assert_eq!(vqp[[4, 0]], 26.0);
            assert_eq!(vqp[[0, 1]], -55.0);
            assert_eq!(vqp[[4, 1]], 0.0);
            assert_eq!(vqp[[0, 0]], 0.0);

            vat.fill(0.0);
            model.contract_sq_trans_with_quadrupoles(&qpat, 2, &mut vat, 1.0);
            assert_eq!(vat[0], 95.0);
            assert_eq!(vat[1], 34.0);
        }

        #[test]
        fn test_dd_contraction_follows_tblite_blas_axes() {
            let mut model = zero_test_model(2);
            model.amat_dd[[2, 0, 1, 1]] = 4.0;
            model.amat_dd[[0, 1, 2, 0]] = -6.0;

            let dpat = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 0.0, 3.0, -2.0, 0.0]).unwrap();
            let mut vdp = Array2::zeros((3, 2));
            model.contract_dd_with_dipoles(&dpat, 2, &mut vdp, 1.0);

            assert_eq!(vdp[[2, 0]], 12.0);
            assert_eq!(vdp[[0, 1]], 12.0);
            assert_eq!(vdp[[2, 1]], 0.0);
            assert_eq!(vdp[[0, 0]], 0.0);
        }

        #[test]
        fn test_gradient_sigma_into_matches_wrapper() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.21, -0.16, 0.04, 0.03, -0.02, 0.11, -0.09, 0.06, -0.05, 0.08, 0.07, -0.13,
                ],
            )
            .unwrap();

            let (expected_gradient, expected_sigma) = model
                .gradient_sigma(&structure, &charges, &dpat, &qpat, None, None)
                .unwrap();

            let mut actual_gradient = Array2::zeros((structure.natoms, 3));
            let mut actual_sigma = Array2::zeros((3, 3));
            model
                .gradient_sigma_into(
                    &structure,
                    &charges,
                    &dpat,
                    &qpat,
                    None,
                    None,
                    &mut actual_gradient,
                    &mut actual_sigma,
                )
                .unwrap();

            assert_eq!(actual_gradient, expected_gradient);
            assert_eq!(actual_sigma, expected_sigma);
        }

        fn isotropically_strained_structure(structure: &Structure, strain: f64) -> Structure {
            let scale = 1.0 + strain;
            let deformation = Matrix3::new(scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale);
            let positions = structure
                .positions
                .iter()
                .map(|point| {
                    let vector = deformation * point.coords;
                    Point3::from(vector)
                })
                .collect();
            let lattice = structure
                .lattice
                .as_ref()
                .map(|lattice| Lattice::new(deformation * lattice.vectors));
            Structure {
                natoms: structure.natoms,
                elements: structure.elements.clone(),
                positions,
                lattice,
                periodic: structure.periodic,
                charges: structure.charges.clone(),
                total_charge: structure.total_charge,
                num_unpaired: structure.num_unpaired,
            }
        }

        fn aes_trace_and_fd(
            structure: &Structure,
            charges: &[f64],
            dpat: &Array2<f64>,
            qpat: &Array2<f64>,
        ) -> (f64, f64) {
            let model = Multipole::from_gfn2(structure, None).unwrap();
            let (_gradient, sigma) = model
                .gradient_sigma(structure, charges, dpat, qpat, None, None)
                .unwrap();
            let analytic = sigma[[0, 0]] + sigma[[1, 1]] + sigma[[2, 2]];
            let step = 1.0e-6;
            let plus = isotropically_strained_structure(structure, step);
            let minus = isotropically_strained_structure(structure, -step);
            let plus_model = Multipole::from_gfn2(&plus, None).unwrap();
            let minus_model = Multipole::from_gfn2(&minus, None).unwrap();
            let e_plus = plus_model.energy_aes(charges, dpat, qpat);
            let e_minus = minus_model.energy_aes(charges, dpat, qpat);
            (analytic, (e_plus - e_minus) / (2.0 * step))
        }

        #[test]
        fn test_periodic_aes_sigma_matches_isotropic_strain_finite_difference() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.7, 1.1, 0.4), Point3::new(3.2, 2.0, 1.6)],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(8.0, 0.0, 0.0, 0.0, 8.5, 0.0, 0.0, 0.0, 9.0)),
                PeriodicBoundary::Bulk,
            );
            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.09, -0.04, 0.02, 0.03, -0.05, 0.06, -0.01, 0.08, 0.07, -0.02, -0.04, -0.02,
                ],
            )
            .unwrap();
            let zero_charge = vec![0.0; 2];
            let zero_dipole = Array2::zeros((3, 2));
            let zero_quadrupole = Array2::zeros((6, 2));

            let (dd_analytic, dd_fd) =
                aes_trace_and_fd(&structure, &zero_charge, &dpat, &zero_quadrupole);
            let (sq_analytic, sq_fd) = aes_trace_and_fd(&structure, &charges, &zero_dipole, &qpat);
            let (sd_dd_analytic, sd_dd_fd) =
                aes_trace_and_fd(&structure, &charges, &dpat, &zero_quadrupole);
            let sd_analytic = sd_dd_analytic - dd_analytic;
            let sd_fd = sd_dd_fd - dd_fd;
            let (analytic, finite_difference) =
                aes_trace_and_fd(&structure, &charges, &dpat, &qpat);

            assert!(
                (sd_analytic - sd_fd).abs() < 2.0e-5,
                "periodic AES charge-dipole deformation mismatch: analytic={sd_analytic:.12e}, finite_difference={sd_fd:.12e}"
            );
            assert!(
                (dd_analytic - dd_fd).abs() < 2.0e-5,
                "periodic AES dipole-dipole deformation mismatch: analytic={dd_analytic:.12e}, finite_difference={dd_fd:.12e}"
            );
            assert!(
                (sq_analytic - sq_fd).abs() < 2.0e-5,
                "periodic AES charge-quadrupole deformation mismatch: analytic={sq_analytic:.12e}, finite_difference={sq_fd:.12e}"
            );
            assert!(
                (analytic - finite_difference).abs() < 2.0e-5,
                "periodic AES deformation derivative mismatch: analytic_trace={analytic:.12e}, finite_difference={finite_difference:.12e}"
            );
        }

        #[test]
        fn test_direct_periodic_sd_contributes_sigma() {
            let mut trans = Array2::zeros((3, 1));
            trans[[0, 0]] = 1.2;
            trans[[1, 0]] = -0.4;
            trans[[2, 0]] = 0.7;

            let (_de, dg, ds) = get_damat_sdq_dir_gradient_3d(
                [0.3, -0.2, 0.1],
                0.8,
                -0.6,
                [0.5, -0.1, 0.2],
                [0.0, 0.0, 0.0],
                [0.0; 6],
                [0.0; 6],
                1.7,
                GFN2_MP_DMP3,
                GFN2_MP_DMP5,
                0.375,
                &trans,
            );

            assert!(dg.iter().any(|value| value.abs() > 1.0e-12));
            let expected = sym_outer_sigma(&[1.5, -0.6, 0.8], &dg);
            for row in 0..3 {
                for col in 0..3 {
                    assert!(
                        (ds[row][col] - expected[row][col]).abs() < 1.0e-12,
                        "charge-dipole sigma mismatch ({row},{col}): got={} expected={}",
                        ds[row][col],
                        expected[row][col]
                    );
                }
            }
        }

        #[test]
        fn test_single_atom_has_zero_aes_and_kernel_potential_scaling() {
            let structure =
                Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let charges = vec![0.3];
            let dpat = Array2::from_shape_vec((3, 1), vec![0.2, -0.1, 0.05]).unwrap();
            // Fortran order (xx,xy,yy,xz,yz,zz)
            let qpat =
                Array2::from_shape_vec((6, 1), vec![0.3, -0.2, 0.1, 0.05, -0.07, 0.02]).unwrap();

            let e_aes = model.energy_aes(&charges, &dpat, &qpat);
            assert!(e_aes.abs() < 1.0e-14);

            let mut vat = vec![0.0];
            let mut vdp = Array2::zeros((3, 1));
            let mut vqp = Array2::zeros((6, 1));
            model.accumulate_potential(&charges, &dpat, &qpat, &mut vat, &mut vdp, &mut vqp);

            assert!(vat[0].abs() < 1.0e-14);
            assert!((vdp[[0, 0]] - 2.0 * model.dkernel[0] * dpat[[0, 0]]).abs() < 1.0e-12);
            assert!((vdp[[1, 0]] - 2.0 * model.dkernel[0] * dpat[[1, 0]]).abs() < 1.0e-12);
            assert!((vdp[[2, 0]] - 2.0 * model.dkernel[0] * dpat[[2, 0]]).abs() < 1.0e-12);

            let kq = 2.0 * model.qkernel[0];
            assert!((vqp[[0, 0]] - kq * 1.0 * qpat[[0, 0]]).abs() < 1.0e-12);
            assert!((vqp[[1, 0]] - kq * 2.0 * qpat[[1, 0]]).abs() < 1.0e-12);
            assert!((vqp[[2, 0]] - kq * 1.0 * qpat[[2, 0]]).abs() < 1.0e-12);
            assert!((vqp[[3, 0]] - kq * 2.0 * qpat[[3, 0]]).abs() < 1.0e-12);
            assert!((vqp[[4, 0]] - kq * 2.0 * qpat[[4, 0]]).abs() < 1.0e-12);
            assert!((vqp[[5, 0]] - kq * 1.0 * qpat[[5, 0]]).abs() < 1.0e-12);
        }

        #[test]
        fn test_accumulate_potential_into_matches_buffered_path() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.09, -0.04, 0.02, 0.03, -0.05, 0.06, -0.01, 0.08, 0.07, -0.02, 0.04, -0.03,
                ],
            )
            .unwrap();

            let mut vat = vec![0.0; structure.natoms];
            let mut vdp = Array2::zeros((3, structure.natoms));
            let mut vqp = Array2::zeros((6, structure.natoms));
            model.accumulate_potential(&charges, &dpat, &qpat, &mut vat, &mut vdp, &mut vqp);

            let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
            let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
            model.accumulate_potential_into(&charges, &dpat, &qpat, &mut potential, 0);

            for iat in 0..structure.natoms {
                assert!((potential.vat[[iat, 0]] - vat[iat]).abs() < 1.0e-12);
                for ic in 0..3 {
                    assert!(
                        (potential.vdp[[ic, iat, 0]] - vdp[[ic, iat]]).abs() < 1.0e-12,
                        "vdp mismatch ic={} iat={} scratch={} ref={}",
                        ic,
                        iat,
                        potential.vdp[[ic, iat, 0]],
                        vdp[[ic, iat]]
                    );
                }
                assert!((potential.vqp[[0, iat, 0]] - vqp[[0, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[1, iat, 0]] - vqp[[1, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[2, iat, 0]] - vqp[[3, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[3, iat, 0]] - vqp[[2, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[4, iat, 0]] - vqp[[4, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[5, iat, 0]] - vqp[[5, iat]]).abs() < 1.0e-12);
            }
        }

        #[test]
        fn test_scratch_contractions_kernel_matches_buffered_path() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.09, -0.04, 0.02, 0.03, -0.05, 0.06, -0.01, 0.08, 0.07, -0.02, 0.04, -0.03,
                ],
            )
            .unwrap();

            let mut vat = vec![0.0; structure.natoms];
            let mut vdp = Array2::zeros((3, structure.natoms));
            let mut vqp = Array2::zeros((6, structure.natoms));
            model.compute_contractions_kernel(
                &charges,
                &dpat,
                &qpat,
                Some(&mut vat),
                Some(&mut vdp),
                Some(&mut vqp),
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            );

            let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
            let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
            model.compute_contractions_kernel_into_scf_scratch(
                &charges,
                &dpat,
                &qpat,
                &mut potential,
                0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            );

            for iat in 0..structure.natoms {
                assert!((potential.vat[[iat, 0]] - vat[iat]).abs() < 1.0e-12);
                for ic in 0..3 {
                    assert!(
                        (potential.vdp[[ic, iat, 0]] - vdp[[ic, iat]]).abs() < 1.0e-12,
                        "vdp mismatch ic={} iat={} scratch={} ref={}",
                        ic,
                        iat,
                        potential.vdp[[ic, iat, 0]],
                        vdp[[ic, iat]]
                    );
                }
                assert!((potential.vqp[[0, iat, 0]] - vqp[[0, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[1, iat, 0]] - vqp[[1, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[2, iat, 0]] - vqp[[3, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[3, iat, 0]] - vqp[[2, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[4, iat, 0]] - vqp[[4, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[5, iat, 0]] - vqp[[5, iat]]).abs() < 1.0e-12);
            }
        }

        #[test]
        fn test_accumulate_potential_into_potential_matches_buffered_path() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.09, -0.04, 0.02, 0.03, -0.05, 0.06, -0.01, 0.08, 0.07, -0.02, 0.04, -0.03,
                ],
            )
            .unwrap();

            let mut vat = vec![0.0; structure.natoms];
            let mut vdp = Array2::zeros((3, structure.natoms));
            let mut vqp = Array2::zeros((6, structure.natoms));
            model.accumulate_potential(&charges, &dpat, &qpat, &mut vat, &mut vdp, &mut vqp);

            let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
            let mut potential = crate::scf::potential::Potential::new(&structure, &basis, 1, false);
            model.accumulate_potential_into_potential(&charges, &dpat, &qpat, &mut potential, 0);

            for iat in 0..structure.natoms {
                assert!((potential.vat[[iat, 0]] - vat[iat]).abs() < 1.0e-12);
                for ic in 0..3 {
                    assert!((potential.vdp[[ic, iat, 0]] - vdp[[ic, iat]]).abs() < 1.0e-12);
                }
                assert!((potential.vqp[[0, iat, 0]] - vqp[[0, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[1, iat, 0]] - vqp[[1, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[2, iat, 0]] - vqp[[3, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[3, iat, 0]] - vqp[[2, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[4, iat, 0]] - vqp[[4, iat]]).abs() < 1.0e-12);
                assert!((potential.vqp[[5, iat, 0]] - vqp[[5, iat]]).abs() < 1.0e-12);
            }
        }

        #[test]
        fn test_accumulate_atomic_potential_matches_buffered_vat_path() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.09, -0.04, 0.02, 0.03, -0.05, 0.06, -0.01, 0.08, 0.07, -0.02, 0.04, -0.03,
                ],
            )
            .unwrap();

            let mut vat = vec![0.0; structure.natoms];
            let mut vdp = Array2::zeros((3, structure.natoms));
            let mut vqp = Array2::zeros((6, structure.natoms));
            model.accumulate_potential(&charges, &dpat, &qpat, &mut vat, &mut vdp, &mut vqp);

            let mut atomic = vec![0.0; structure.natoms];
            model.accumulate_atomic_potential(&charges, &dpat, &qpat, &mut atomic);

            for iat in 0..structure.natoms {
                assert!((atomic[iat] - vat[iat]).abs() < 1.0e-12);
            }
        }

        #[test]
        fn test_accumulate_potential_into_does_not_allocate() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.09, -0.04, 0.02, 0.03, -0.05, 0.06, -0.01, 0.08, 0.07, -0.02, 0.04, -0.03,
                ],
            )
            .unwrap();

            let basis = crate::basis::BasisSet::new_gfn2(&structure).unwrap();
            let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);

            let (allocations, ()) = count_allocations(|| {
                model.accumulate_potential_into(&charges, &dpat, &qpat, &mut potential, 0);
            });

            assert_eq!(
                allocations, 0,
                "accumulate_potential_into should not allocate scratch buffers"
            );
        }

        #[test]
        fn test_two_atom_matrix_build_is_finite() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.0, 0.0)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();
            assert!(model.pair0d.is_some());
            assert!(model.amat_sd.iter().all(|v| v.is_finite()));
            assert!(model.amat_dd.iter().all(|v| v.is_finite()));
            assert!(model.amat_sq.iter().all(|v| v.is_finite()));
        }

        #[test]
        fn test_energy_terms_match_fortran_total_formula() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let mut model = Multipole::from_gfn2(&structure, None).unwrap();
            model.rebuild_dense_0d_for_test(&structure);

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            // Fortran order (xx, xy, yy, xz, yz, zz)
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.21, -0.16, 0.04, 0.03, -0.02, 0.11, -0.09, 0.06, -0.05, 0.08, 0.07, -0.13,
                ],
            )
            .unwrap();

            let (e_aes, e_axc) = model.energy_terms(&charges, &dpat, &qpat);
            let e_total = model.energy_total_fortran(&charges, &dpat, &qpat);

            assert!(
                ((e_aes + e_axc) - e_total).abs() < 1.0e-12,
                "energy_terms={} energy_total_fortran={} diff={}",
                e_aes + e_axc,
                e_total,
                (e_aes + e_axc) - e_total
            );
        }

        #[test]
        fn test_atomwise_multipole_energy_matches_dense_and_total() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let mut dense = Multipole::from_gfn2(&structure, None).unwrap();
            dense.rebuild_dense_0d_for_test(&structure);
            let pair = Multipole::from_gfn2(&structure, None).unwrap();
            assert!(pair.pair0d.is_some());

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.21, -0.16, 0.04, 0.03, -0.02, 0.11, -0.09, 0.06, -0.05, 0.08, 0.07, -0.13,
                ],
            )
            .unwrap();

            let mut dense_atoms = vec![0.0; structure.natoms];
            dense.accumulate_energy_by_atom(&charges, &dpat, &qpat, &mut dense_atoms);
            let mut pair_atoms = vec![0.0; structure.natoms];
            pair.accumulate_energy_by_atom(&charges, &dpat, &qpat, &mut pair_atoms);

            for iat in 0..structure.natoms {
                assert!(
                    (dense_atoms[iat] - pair_atoms[iat]).abs() < 1.0e-12,
                    "atom {iat} dense={} pair={}",
                    dense_atoms[iat],
                    pair_atoms[iat]
                );
            }

            let atom_sum = pair_atoms.iter().sum::<f64>();
            let total = pair.energy_total_fortran(&charges, &dpat, &qpat);
            assert!(
                (atom_sum - total).abs() < 1.0e-12,
                "atom_sum={atom_sum} total={total}"
            );
        }

        #[test]
        fn test_pair_atomwise_energy_does_not_allocate_dense_channels() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let model = Multipole::from_gfn2(&structure, None).unwrap();
            assert!(model.pair0d.is_some());

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.21, -0.16, 0.04, 0.03, -0.02, 0.11, -0.09, 0.06, -0.05, 0.08, 0.07, -0.13,
                ],
            )
            .unwrap();
            let mut atoms = vec![0.0; structure.natoms];

            let (allocations, ()) = count_allocations(|| {
                model.accumulate_energy_by_atom(&charges, &dpat, &qpat, &mut atoms);
            });

            assert_eq!(
                allocations, 0,
                "pair atomwise energy should not allocate dense channel buffers"
            );
        }

        #[test]
        fn test_unified_kernel_matches_individual_methods() {
            let structure = Structure::new(
                vec![Element::Titanium, Element::Oxygen],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.2, 0.8, -0.4)],
            )
            .unwrap();
            let mut model = Multipole::from_gfn2(&structure, None).unwrap();
            model.rebuild_dense_0d_for_test(&structure);

            let charges = vec![0.35, -0.27];
            let dpat = Array2::from_shape_vec((3, 2), vec![0.12, -0.07, -0.03, 0.05, 0.08, -0.11])
                .unwrap();
            // Fortran order (xx, xy, yy, xz, yz, zz)
            let qpat = Array2::from_shape_vec(
                (6, 2),
                vec![
                    0.21, -0.16, 0.04, 0.03, -0.02, 0.11, -0.09, 0.06, -0.05, 0.08, 0.07, -0.13,
                ],
            )
            .unwrap();

            // Test kernel with different alpha combinations
            let nat = 2;

            // Test 1: All alphas = 1.0 should match accumulate_potential output
            let mut vat_kernel = vec![0.0; nat];
            let mut vdp_kernel = Array2::zeros((3, nat));
            let mut vqp_kernel = Array2::zeros((6, nat));

            model.compute_contractions_kernel(
                &charges,
                &dpat,
                &qpat,
                Some(&mut vat_kernel),
                Some(&mut vdp_kernel),
                Some(&mut vqp_kernel),
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            );

            let mut vat_ref = vec![0.0; nat];
            let mut vdp_ref = Array2::zeros((3, nat));
            let mut vqp_ref = Array2::zeros((6, nat));

            // Compute using individual helper methods
            model.contract_sd_with_charges(&charges, nat, &mut vdp_ref, 1.0);
            model.contract_sd_trans_with_dipoles(&dpat, nat, &mut vat_ref, 1.0);
            model.contract_dd_with_dipoles(&dpat, nat, &mut vdp_ref, 1.0);
            model.contract_sq_with_charges(&charges, nat, &mut vqp_ref, 1.0);
            model.contract_sq_trans_with_quadrupoles(&qpat, nat, &mut vat_ref, 1.0);

            for iat in 0..nat {
                assert!(
                    (vat_kernel[iat] - vat_ref[iat]).abs() < 1.0e-12,
                    "vat mismatch at iat={}: kernel={} ref={}",
                    iat,
                    vat_kernel[iat],
                    vat_ref[iat]
                );
                for k in 0..3 {
                    assert!(
                        (vdp_kernel[[k, iat]] - vdp_ref[[k, iat]]).abs() < 1.0e-12,
                        "vdp mismatch at k={}, iat={}: kernel={} ref={}",
                        k,
                        iat,
                        vdp_kernel[[k, iat]],
                        vdp_ref[[k, iat]]
                    );
                }
                for m in 0..6 {
                    assert!(
                        (vqp_kernel[[m, iat]] - vqp_ref[[m, iat]]).abs() < 1.0e-12,
                        "vqp mismatch at m={}, iat={}: kernel={} ref={}",
                        m,
                        iat,
                        vqp_kernel[[m, iat]],
                        vqp_ref[[m, iat]]
                    );
                }
            }

            // Test 2: Verify kernel with energy_total_fortran alphas produces
            // consistent energy (kernel accumulates, energy_total_fortran uses combined potential)
            let mut vd = Array2::zeros((3, nat));
            let mut vq = Array2::zeros((6, nat));

            model.compute_contractions_kernel(
                &charges,
                &dpat,
                &qpat,
                None, // vat not needed for energy_total formula
                Some(&mut vd),
                Some(&mut vq),
                1.0, // alpha_sd
                0.0, // alpha_sd_trans (not needed for energy_total)
                0.5, // alpha_dd
                1.0, // alpha_sq
                0.0, // alpha_sq_trans (not needed for energy_total)
            );

            // Compute energy from the accumulated potentials (same as energy_total_fortran does)
            let mut kernel_energy = 0.0;
            for iat in 0..nat {
                for k in 0..3 {
                    kernel_energy += dpat[[k, iat]] * vd[[k, iat]];
                }
                for m in 0..6 {
                    kernel_energy += qpat[[m, iat]] * vq[[m, iat]];
                }
            }

            // Compare against energy_total_fortran (without the kernel term)
            let e_total = model.energy_total_fortran(&charges, &dpat, &qpat);
            let e_axc = model.energy_axc(&dpat, &qpat);
            let e_total_without_kernel = e_total - e_axc;

            assert!(
                (kernel_energy - e_total_without_kernel).abs() < 1.0e-12,
                "kernel_energy={} e_total_without_kernel={} diff={}",
                kernel_energy,
                e_total_without_kernel,
                kernel_energy - e_total_without_kernel
            );
        }

        #[test]
        fn test_periodic_damped_ewald_scales_with_nonunit_asymptote() {
            // A constant damping f_n(R)=c_n must produce exactly c_n times
            // the unit-kernel Ewald matrix.  This exercises direct-space
            // complement, reciprocal-space, and self terms simultaneously.
            let structure = Structure::new(
                vec![Element::Sodium, Element::Chlorine],
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.1, 1.3, -0.7)],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(7.4, 0.2, 0.1, 0.0, 7.9, 0.3, 0.0, 0.0, 8.3)),
                PeriodicBoundary::Bulk,
            );
            let reference_distances = Array2::from_elem((2, 2), 3.5);
            let dipole_response_scale = vec![1.0, 0.73];

            let unit = build_periodic_multipole_matrices_with_damping(
                &structure,
                &reference_distances,
                &dipole_response_scale,
                1.0,
                1.0,
                GxtbPeriodicMultipoleDerivativeConvention::Variational,
                |_r, _r0| (1.0, 1.0),
            )
            .unwrap();

            let c3 = 0.340_591_019_1;
            let c5 = 0.169_131_061_4;
            let scaled = build_periodic_multipole_matrices_with_damping(
                &structure,
                &reference_distances,
                &dipole_response_scale,
                c3,
                c5,
                GxtbPeriodicMultipoleDerivativeConvention::Variational,
                |_r, _r0| (c3, c5),
            )
            .unwrap();

            let max_sd = scaled
                .amat_sd
                .iter()
                .zip(unit.amat_sd.iter())
                .map(|(actual, reference)| (actual - c3 * reference).abs())
                .fold(0.0_f64, f64::max);
            let max_dd = scaled
                .amat_dd
                .iter()
                .zip(unit.amat_dd.iter())
                .map(|(actual, reference)| (actual - c5 * reference).abs())
                .fold(0.0_f64, f64::max);
            let max_sq = scaled
                .amat_sq
                .iter()
                .zip(unit.amat_sq.iter())
                .map(|(actual, reference)| (actual - c5 * reference).abs())
                .fold(0.0_f64, f64::max);

            assert!(max_sd < 2.0e-12, "SD scaling residual = {max_sd:e}");
            assert!(max_dd < 2.0e-12, "DD scaling residual = {max_dd:e}");
            assert!(max_sq < 2.0e-12, "SQ scaling residual = {max_sq:e}");

            // Reproduce the old unit-asymptote split and verify that it is not
            // the requested f_n=c_n physical kernel.
            let released_split = build_periodic_multipole_matrices_with_damping(
                &structure,
                &reference_distances,
                &dipole_response_scale,
                1.0,
                1.0,
                GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace,
                |_r, _r0| (c3, c5),
            )
            .unwrap();
            let old_dd_error = released_split
                .amat_dd
                .iter()
                .zip(scaled.amat_dd.iter())
                .map(|(old, corrected)| (old - corrected).abs())
                .fold(0.0_f64, f64::max);
            let old_sq_error = released_split
                .amat_sq
                .iter()
                .zip(scaled.amat_sq.iter())
                .map(|(old, corrected)| (old - corrected).abs())
                .fold(0.0_f64, f64::max);

            assert!(
                old_dd_error > 1.0e-4 || old_sq_error > 1.0e-4,
                "unit-asymptote regression unexpectedly matched the nonunit kernel"
            );
        }
    }
}
