//! Terminal materialization for explicit CC and host-controlled response APIs.
use super::*;
use crate::scf::f32_native::{CcFragment, ResidentCcInput};
use crate::xtb::revgxtb::{RccsdAmplitudes, RccsdEris, RccsdOptions, RccsdResult};
use ndarray::{Array1, Array4};

impl MatchedExternalWb97mV<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn evaluate_subspace_cc_webgpu(
        &self,
        gpu: &RevgxtbGpu,
        frame: &DMatrix<f64>,
        ref_occ: &DMatrix<f64>,
        retained: &PreparedRetainedWb97mV,
        full_occ: &DMatrix<f64>,
        cayley: &BipartiteCayleyOcc,
        occ: &[usize],
        vp: &[usize],
        vq: &[usize],
    ) -> Result<(RccsdResult, RccsdEris, Array2<f64>, f64, f64)> {
        let n = self.physical.dimension();
        let n0 = self.native_coeff.nrows();
        let nq = frame.ncols() - n0;
        let fragment = CcFragment {
            occupied: occ.to_vec(),
            native_virtual: vp.to_vec(),
            external: vq.to_vec(),
        };
        let spectra: Vec<_> = retained
            .f_nat_diag
            .iter()
            .chain(&retained.eps_occ_phys)
            .chain(&retained.eps_ext_phys)
            .copied()
            .collect();
        let options = RccsdOptions {
            max_cycles: 4,
            conv_tol: 2e-4,
            conv_tol_normt: 5e-3,
            iterative_damping: 0.85,
            level_shift: 0.08,
            compute_diagnostics: false,
            ..Default::default()
        };
        let actual = gpu.evaluate_resident_cc(
            &ResidentCcInput {
                nocc: self.nocc,
                native: n0,
                nq,
                fragment: &fragment,
                periodic: !matches!(self.physical.structure.periodic, PeriodicBoundary::None),
                ao_eri: &self.physical.eri,
                frame: frame.as_slice(),
                reference_occ: ref_occ.as_slice(),
                full_occ: full_occ.as_slice(),
                rotation: cayley.b.as_slice(),
                spectra: &spectra,
            },
            &options,
        )?;
        if actual.state[9] != 0.0 {
            return Err(invalid("resident coupled-cluster calculation failed"));
        }
        let o = occ.len().min(6);
        let v = vp.len().min(8) + vq.len().min(10);
        let m = o + v;
        let mut values = actual.eris.into_iter();
        let mut take = |n| values.by_ref().take(n).collect::<Vec<_>>();
        let shape_error = |_| invalid("resident CC terminal tensor layout");
        let eris = RccsdEris {
            fock: Array2::from_shape_vec((m, m), take(m * m)).map_err(shape_error)?,
            mo_energy: Array1::from_vec(take(m)),
            e_hf: retained.native_energy,
            nocc: o,
            nvir: v,
            oooo: Array4::from_shape_vec((o, o, o, o), take(o.pow(4))).map_err(shape_error)?,
            ovoo: Array4::from_shape_vec((o, v, o, o), take(o.pow(3) * v)).map_err(shape_error)?,
            ovov: Array4::from_shape_vec((o, v, o, v), take(o * o * v * v)).map_err(shape_error)?,
            oovv: Array4::from_shape_vec((o, o, v, v), take(o * o * v * v)).map_err(shape_error)?,
            ovvo: Array4::from_shape_vec((o, v, v, o), take(o * o * v * v)).map_err(shape_error)?,
            ovvv: Array4::from_shape_vec((o, v, v, v), take(o * v.pow(3))).map_err(shape_error)?,
            vvvv: Array4::from_shape_vec((v, v, v, v), take(v.pow(4))).map_err(shape_error)?,
        };
        let mut values = actual.amplitudes.into_iter();
        let amplitudes = RccsdAmplitudes {
            t1: Array2::from_shape_vec((o, v), values.by_ref().take(o * v).collect())
                .map_err(shape_error)?,
            t2: Array4::from_shape_vec((o, o, v, v), values.collect()).map_err(shape_error)?,
        };
        let state = actual.state;
        let result = RccsdResult {
            converged: state[4] != 0.0,
            cycles: state[5] as usize,
            e_hf: retained.native_energy,
            e_mp2: state[0],
            e_corr: state[1],
            e_tot: retained.native_energy + state[1],
            e_t: Some(state[6]),
            amplitudes,
            norm_t: state[2],
            energy_delta: state[3],
            t1_diagnostic: 0.0,
            d1_diagnostic: 0.0,
            d2_diagnostic: 0.0,
        };
        Ok((
            result,
            eris,
            Array2::from_shape_vec((n, n), actual.density).map_err(shape_error)?,
            state[7],
            state[8],
        ))
    }
}
