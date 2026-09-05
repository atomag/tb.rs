use crate::scf::potential::ScfPotentialScratch;
use crate::electronic::ElectronicState;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

pub(crate) type ReducedDebugSolution = (Array2<f64>, Array1<f64>, Array2<f64>);

fn format_array1_csv(values: &Array1<f64>) -> String {
    let mut out = String::new();
    for (idx, value) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!("{value:.16e}"));
    }
    out
}

fn format_array2_csv(values: &Array2<f64>) -> String {
    let mut out = String::new();
    let mut first = true;
    for row in 0..values.nrows() {
        for col in 0..values.ncols() {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(&format!("{:.16e}", values[[row, col]]));
        }
    }
    out
}

pub(crate) fn debug_print_wavefunction_arrays_if_requested(iter: usize, wfn: &ElectronicState) {
    if diagnostic_env_var_os!("TB_DEBUG_WFN_ARRAYS").is_none() {
        return;
    }

    let nspin = wfn.nspin.max(1);
    for ispin in 0..nspin {
        let Some(emo) = wfn.emo.get(ispin) else {
            continue;
        };
        let Some(focc) = wfn.logical_occupation(ispin) else {
            continue;
        };
        let density = wfn.density.get(ispin).unwrap_or_else(|| &wfn.density[0]);

        eprintln!(
            "DBG_SCF_EMO_FULL iter={} spin={} n={} data={}",
            iter,
            ispin,
            emo.len(),
            format_array1_csv(emo)
        );
        eprintln!(
            "DBG_SCF_FOCC_FULL iter={} spin={} n={} data={}",
            iter,
            ispin,
            focc.len(),
            format_array1_csv(&focc)
        );
        eprintln!(
            "DBG_SCF_DENSITY_FULL iter={} spin={} rows={} cols={} data={}",
            iter,
            ispin,
            density.nrows(),
            density.ncols(),
            format_array2_csv(density)
        );
    }
}

pub(crate) fn debug_print_coeff_array_if_requested(iter: usize, spin: usize, coeff: &Array2<f64>) {
    if diagnostic_env_var_os!("TB_DEBUG_COEFF_ARRAYS").is_none() {
        return;
    }

    eprintln!(
        "DBG_SCF_COEFF_FULL iter={} spin={} rows={} cols={} data={}",
        iter,
        spin,
        coeff.nrows(),
        coeff.ncols(),
        format_array2_csv(coeff)
    );
}

pub(crate) fn debug_print_projectors_if_requested(
    iter: usize,
    wfn: &ElectronicState,
    reduced_debug_solutions: &[Option<ReducedDebugSolution>],
) {
    if diagnostic_env_var!("TB_DEBUG_PROJECTOR").is_err() {
        return;
    }

    let nspin = wfn.nspin.max(1);
    for ispin in 0..nspin {
        let Some((reduced_matrix, reduced_eigenvalues, reduced_vectors)) = reduced_debug_solutions
            .get(ispin)
            .and_then(|entry| entry.as_ref())
        else {
            continue;
        };
        let Some(focc) = wfn.logical_occupation(ispin) else {
            continue;
        };
        let ao_density = wfn.density.get(ispin).unwrap_or_else(|| &wfn.density[0]);

        let mut reduced_vectors_dbg = reduced_vectors.clone();
        canonicalize_vector_signs_debug(&mut reduced_vectors_dbg);

        let (e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo) =
            reduced_eigenvalue_snapshot(reduced_eigenvalues, &focc);
        let (y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l) =
            reduced_vector_snapshot(&reduced_vectors_dbg, &focc);
        let (hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll) =
            reduced_matrix_snapshot(reduced_matrix, &focc);
        let reduced_projector = build_projector_matrix(&reduced_vectors_dbg, &focc);
        let (reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22) =
            matrix_snapshot(&reduced_projector);
        let (ao_norm, ao_trace, ao_p11, ao_p12, ao_p22) = matrix_snapshot(ao_density);

        if nspin == 1 {
            eprintln!(
                "DBG_SCF_REDUCED_MATRIX iter={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e} hhh={:.16e} hhl={:.16e} hll={:.16e}",
                iter, hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll
            );
            eprintln!(
                "DBG_SCF_REDUCED_EVAL iter={} e1={:.16e} e2={:.16e} e3={:.16e} e4={:.16e} homo_idx={:.1} lumo_idx={:.1} ehomo={:.16e} elumo={:.16e}",
                iter, e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo
            );
            eprintln!(
                "DBG_SCF_REDUCED_Y iter={} y11={:.16e} y21={:.16e} y31={:.16e} y12={:.16e} y22={:.16e} y32={:.16e} y1h={:.16e} y2h={:.16e} y3h={:.16e} y1l={:.16e} y2l={:.16e} y3l={:.16e}",
                iter, y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l
            );
            eprintln!(
                "DBG_SCF_REDUCED_PROJECTOR iter={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22
            );
            eprintln!(
                "DBG_SCF_AO_PROJECTOR iter={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, ao_norm, ao_trace, ao_p11, ao_p12, ao_p22
            );
        } else {
            eprintln!(
                "DBG_SCF_REDUCED_MATRIX iter={} spin={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e} hhh={:.16e} hhl={:.16e} hll={:.16e}",
                iter, ispin, hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll
            );
            eprintln!(
                "DBG_SCF_REDUCED_EVAL iter={} spin={} e1={:.16e} e2={:.16e} e3={:.16e} e4={:.16e} homo_idx={:.1} lumo_idx={:.1} ehomo={:.16e} elumo={:.16e}",
                iter, ispin, e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo
            );
            eprintln!(
                "DBG_SCF_REDUCED_Y iter={} spin={} y11={:.16e} y21={:.16e} y31={:.16e} y12={:.16e} y22={:.16e} y32={:.16e} y1h={:.16e} y2h={:.16e} y3h={:.16e} y1l={:.16e} y2l={:.16e} y3l={:.16e}",
                iter, ispin, y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l
            );
            eprintln!(
                "DBG_SCF_REDUCED_PROJECTOR iter={} spin={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, ispin, reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22
            );
            eprintln!(
                "DBG_SCF_AO_PROJECTOR iter={} spin={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, ispin, ao_norm, ao_trace, ao_p11, ao_p12, ao_p22
            );
        }
    }
}

pub(crate) fn debug_print_fock_if_requested(iter: usize, fock: &Array2<f64>) {
    if diagnostic_env_var!("TB_DEBUG_FOCK").is_err() {
        return;
    }

    let (fro, trace, h11, h12, h22) = symmetric_upper_matrix_snapshot(fock);
    eprintln!(
        "DBG_SCF_FOCK iter={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e}",
        iter, fro, trace, h11, h12, h22
    );
    eprintln!(
        "DBG_SCF_FOCK_META iter={} repr=updown_pre_diag stage=pre_solver",
        iter
    );
}

pub(crate) fn debug_print_fock_array_if_requested(iter: usize, spin: usize, fock: &Array2<f64>) {
    if diagnostic_env_var_os!("TB_DEBUG_FOCK_ARRAYS").is_none() {
        return;
    }

    eprintln!(
        "DBG_SCF_FOCK_FULL iter={} spin={} rows={} cols={} data={}",
        iter,
        spin,
        fock.nrows(),
        fock.ncols(),
        format_symmetric_upper_array2_csv(fock)
    );
}

pub(crate) fn debug_print_potential_if_requested(iter: usize, potential: &ScfPotentialScratch) {
    if diagnostic_env_var!("TB_DEBUG_POT").is_err() {
        return;
    }

    let vat_norm = potential
        .vat
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vat1 = potential.vat.get((0, 0)).copied().unwrap_or(0.0);
    let vat2 = potential.vat.get((1, 0)).copied().unwrap_or(0.0);
    let vsh_norm = potential
        .vsh
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vsh1 = potential.vsh.get((0, 0)).copied().unwrap_or(0.0);
    let vsh2 = potential.vsh.get((1, 0)).copied().unwrap_or(0.0);
    let vdp_norm = potential
        .vdp
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vdp_x = potential.vdp.get((0, 0, 0)).copied().unwrap_or(0.0);
    let vdp_y = potential.vdp.get((1, 0, 0)).copied().unwrap_or(0.0);
    let vdp_z = potential.vdp.get((2, 0, 0)).copied().unwrap_or(0.0);
    let vqp_norm = potential
        .vqp
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vqp_xx = potential.vqp.get((0, 0, 0)).copied().unwrap_or(0.0);
    let vqp_xy = potential.vqp.get((1, 0, 0)).copied().unwrap_or(0.0);

    eprintln!(
        "DBG_SCF_POT iter={} vat_norm={:.16e} vat1={:.16e} vat2={:.16e} vsh_norm={:.16e} vsh1={:.16e} vsh2={:.16e} vdp_norm={:.16e} vdp_x={:.16e} vdp_y={:.16e} vdp_z={:.16e} vqp_norm={:.16e} vqp_xx={:.16e} vqp_xy={:.16e}",
        iter,
        vat_norm,
        vat1,
        vat2,
        vsh_norm,
        vsh1,
        vsh2,
        vdp_norm,
        vdp_x,
        vdp_y,
        vdp_z,
        vqp_norm,
        vqp_xx,
        vqp_xy
    );
    eprintln!(
        "DBG_SCF_POT_META iter={} repr=charge_magnetization shell_expanded=1 ao_materialized=0",
        iter
    );
}

pub(crate) fn debug_print_atomic_multipoles_if_requested(
    wfn: &ElectronicState,
    structure: &Structure,
    label: &str,
    iter: Option<usize>,
    phase: &str,
) {
    let debug_full = diagnostic_env_var!("TB_DEBUG_MULTIPOLE").is_ok();
    let debug_iter = diagnostic_env_var!("TB_DEBUG_MULTIPOLE_ITER").is_ok();
    let debug_state_full = diagnostic_env_var!("TB_DEBUG_SCF_STATE_FULL").is_ok();
    if !debug_full && !debug_iter {
        return;
    }

    let nat = structure
        .natoms
        .min(wfn.dpat.first().map(|d| d.ncols()).unwrap_or(0))
        .min(wfn.qpat.first().map(|q| q.ncols()).unwrap_or(0))
        .min(wfn.qat.first().map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return;
    }

    let mut qnorm2 = 0.0_f64;
    let mut dnorm2 = 0.0_f64;
    let mut qpnorm2 = 0.0_f64;
    for iat in 0..nat {
        let q = wfn
            .qat
            .first()
            .and_then(|v| v.get(iat))
            .copied()
            .unwrap_or(0.0);
        qnorm2 += q * q;

        let dx = wfn
            .dpat
            .first()
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .first()
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .first()
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        dnorm2 += dx * dx + dy * dy + dz * dz;

        let q_xx = wfn
            .qpat
            .first()
            .and_then(|m| m.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .first()
            .and_then(|m| m.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yy = wfn
            .qpat
            .first()
            .and_then(|m| m.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xz = wfn
            .qpat
            .first()
            .and_then(|m| m.get((3, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yz = wfn
            .qpat
            .first()
            .and_then(|m| m.get((4, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_zz = wfn
            .qpat
            .first()
            .and_then(|m| m.get((5, iat)))
            .copied()
            .unwrap_or(0.0);
        qpnorm2 +=
            q_xx * q_xx + q_xy * q_xy + q_xz * q_xz + q_yy * q_yy + q_yz * q_yz + q_zz * q_zz;
    }
    eprintln!(
        "DBG_MPSTATE_NORMS {:.12} {:.12} {:.12}",
        qnorm2.sqrt(),
        dnorm2.sqrt(),
        qpnorm2.sqrt()
    );
    if nat > 0 {
        let q = wfn
            .qat
            .first()
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let dx = wfn
            .dpat
            .first()
            .and_then(|d| d.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .first()
            .and_then(|d| d.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .first()
            .and_then(|d| d.get((2, 0)))
            .copied()
            .unwrap_or(0.0);
        let q_xx = wfn
            .qpat
            .first()
            .and_then(|m| m.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .first()
            .and_then(|m| m.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        eprintln!(
            "DBG_MPSTATE_A1 {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
            q, dx, dy, dz, q_xx, q_xy
        );
    }

    if let Some(iter) = iter {
        let (qsh_norm, qsh1, qsh2) = shell_charge_debug_summary(wfn, 0);
        let (qsh_mag_norm, qsh_mag1, qsh_mag2) = shell_charge_debug_summary(wfn, 1);
        let qat_norm = qnorm2.sqrt();
        let qat_mag_norm = wfn
            .qat
            .get(1)
            .map(|q| q.iter().map(|v| v * v).sum::<f64>().sqrt())
            .unwrap_or(0.0);
        let qat1 = wfn
            .qat
            .first()
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let qat2 = wfn
            .qat
            .first()
            .and_then(|v| v.get(1))
            .copied()
            .unwrap_or(0.0);
        let qat_mag1 = wfn
            .qat
            .get(1)
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let qat_mag2 = wfn
            .qat
            .get(1)
            .and_then(|v| v.get(1))
            .copied()
            .unwrap_or(0.0);
        let dpat_x = wfn
            .dpat
            .first()
            .and_then(|d| d.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let dpat_y = wfn
            .dpat
            .first()
            .and_then(|d| d.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        let dpat_z = wfn
            .dpat
            .first()
            .and_then(|d| d.get((2, 0)))
            .copied()
            .unwrap_or(0.0);
        let qpat_xx = wfn
            .qpat
            .first()
            .and_then(|m| m.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let qpat_xy = wfn
            .qpat
            .first()
            .and_then(|m| m.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        eprintln!(
            "DBG_SCF_STATE iter={} phase={} qsh_norm={:.16e} qsh1={:.16e} qsh2={:.16e} qsh_mag_norm={:.16e} qsh_mag1={:.16e} qsh_mag2={:.16e} qat_norm={:.16e} qat1={:.16e} qat2={:.16e} qat_mag_norm={:.16e} qat_mag1={:.16e} qat_mag2={:.16e} dpat_norm={:.16e} dpat_x={:.16e} dpat_y={:.16e} dpat_z={:.16e} qpat_norm={:.16e} qpat_xx={:.16e} qpat_xy={:.16e}",
            iter,
            phase,
            qsh_norm,
            qsh1,
            qsh2,
            qsh_mag_norm,
            qsh_mag1,
            qsh_mag2,
            qat_norm,
            qat1,
            qat2,
            qat_mag_norm,
            qat_mag1,
            qat_mag2,
            dnorm2.sqrt(),
            dpat_x,
            dpat_y,
            dpat_z,
            qpnorm2.sqrt(),
            qpat_xx,
            qpat_xy
        );

        if debug_state_full {
            for (ispin, qsh) in wfn.qsh.iter().enumerate() {
                for (idx, value) in qsh.iter().enumerate() {
                    eprintln!(
                        "DBG_SCF_QSH iter={} phase={} spin={} idx={} val={:.16e}",
                        iter, phase, ispin, idx, value
                    );
                }
            }
            for (ispin, qat) in wfn.qat.iter().enumerate() {
                for (idx, value) in qat.iter().enumerate() {
                    eprintln!(
                        "DBG_SCF_QAT iter={} phase={} spin={} idx={} val={:.16e}",
                        iter, phase, ispin, idx, value
                    );
                }
            }
            for (ispin, dpat) in wfn.dpat.iter().enumerate() {
                for iat in 0..dpat.ncols() {
                    for comp in 0..dpat.nrows().min(3) {
                        eprintln!(
                            "DBG_SCF_DPAT iter={} phase={} spin={} comp={} atom={} val={:.16e}",
                            iter,
                            phase,
                            ispin,
                            comp,
                            iat,
                            dpat[[comp, iat]]
                        );
                    }
                }
            }
            for (ispin, qpat) in wfn.qpat.iter().enumerate() {
                for iat in 0..qpat.ncols() {
                    for comp in 0..qpat.nrows().min(6) {
                        eprintln!(
                            "DBG_SCF_QPAT iter={} phase={} spin={} comp={} atom={} val={:.16e}",
                            iter,
                            phase,
                            ispin,
                            comp,
                            iat,
                            qpat[[comp, iat]]
                        );
                    }
                }
            }
        }
    }

    if !debug_full {
        return;
    }

    eprintln!("  [multipole:{label}] atomic channels (q-order xx,xy,yy,xz,yz,zz)");
    for iat in 0..nat {
        let z = structure.elements[iat].atomic_number();
        let q = wfn
            .qat
            .first()
            .and_then(|v| v.get(iat))
            .copied()
            .unwrap_or(0.0);
        let dx = wfn
            .dpat
            .first()
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .first()
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .first()
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xx = wfn
            .qpat
            .first()
            .and_then(|m| m.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .first()
            .and_then(|m| m.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xz = wfn
            .qpat
            .first()
            .and_then(|m| m.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yy = wfn
            .qpat
            .first()
            .and_then(|m| m.get((3, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yz = wfn
            .qpat
            .first()
            .and_then(|m| m.get((4, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_zz = wfn
            .qpat
            .first()
            .and_then(|m| m.get((5, iat)))
            .copied()
            .unwrap_or(0.0);

        eprintln!(
            "    atom {:>3} Z={:>2} q={:+.8} d=({:+.8},{:+.8},{:+.8}) q=({:+.8},{:+.8},{:+.8},{:+.8},{:+.8},{:+.8})",
            iat + 1, z, q, dx, dy, dz, q_xx, q_xy, q_xz, q_yy, q_yz, q_zz
        );
    }
}

fn build_projector_matrix(coeffs: &Array2<f64>, focc: &Array1<f64>) -> Array2<f64> {
    let nocc = coeffs.ncols().min(focc.len());
    if coeffs.nrows() == 0 || nocc == 0 {
        return Array2::zeros((coeffs.nrows(), coeffs.nrows()));
    }

    let occ = focc.slice(ndarray::s![..nocc]).to_owned();
    let coeffs = coeffs.slice(ndarray::s![.., ..nocc]).to_owned();
    coeffs.dot(&Array2::from_diag(&occ)).dot(&coeffs.t())
}

fn reduced_eigenvalue_snapshot(
    eigenvalues: &Array1<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let e1 = eigenvalues.get(0).copied().unwrap_or(0.0);
    let e2 = eigenvalues.get(1).copied().unwrap_or(0.0);
    let e3 = eigenvalues.get(2).copied().unwrap_or(0.0);
    let e4 = eigenvalues.get(3).copied().unwrap_or(0.0);
    let homo = last_occupied_index(focc, eigenvalues.len());
    let lumo = homo.and_then(|idx| (idx + 1 < eigenvalues.len()).then_some(idx + 1));
    let homo_idx = homo.map_or(0.0, |idx| (idx + 1) as f64);
    let lumo_idx = lumo.map_or(0.0, |idx| (idx + 1) as f64);
    let ehomo = homo
        .and_then(|idx| eigenvalues.get(idx))
        .copied()
        .unwrap_or(0.0);
    let elumo = lumo
        .and_then(|idx| eigenvalues.get(idx))
        .copied()
        .unwrap_or(0.0);
    (e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo)
}

fn reduced_vector_snapshot(
    vectors: &Array2<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let homo = last_occupied_index(focc, vectors.ncols());
    let lumo = homo.and_then(|idx| (idx + 1 < vectors.ncols()).then_some(idx + 1));
    (
        vector_entry(vectors, 0, 0),
        vector_entry(vectors, 1, 0),
        vector_entry(vectors, 2, 0),
        vector_entry(vectors, 0, 1),
        vector_entry(vectors, 1, 1),
        vector_entry(vectors, 2, 1),
        homo.map_or(0.0, |col| vector_entry(vectors, 0, col)),
        homo.map_or(0.0, |col| vector_entry(vectors, 1, col)),
        homo.map_or(0.0, |col| vector_entry(vectors, 2, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 0, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 1, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 2, col)),
    )
}

fn reduced_matrix_snapshot(
    matrix: &Array2<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let homo = last_occupied_index(focc, matrix.ncols());
    let lumo = homo.and_then(|idx| (idx + 1 < matrix.ncols()).then_some(idx + 1));
    let trace = (0..matrix.nrows().min(matrix.ncols()))
        .map(|idx| matrix[[idx, idx]])
        .sum::<f64>();
    let fro = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    (
        fro,
        trace,
        matrix.get((0, 0)).copied().unwrap_or(0.0),
        matrix.get((0, 1)).copied().unwrap_or(0.0),
        matrix.get((1, 1)).copied().unwrap_or(0.0),
        homo.and_then(|idx| matrix.get((idx, idx)).copied())
            .unwrap_or(0.0),
        homo.and_then(|h| lumo.and_then(|l| matrix.get((h, l)).copied()))
            .unwrap_or(0.0),
        lumo.and_then(|idx| matrix.get((idx, idx)).copied())
            .unwrap_or(0.0),
    )
}

fn canonicalize_vector_signs_debug(vectors: &mut Array2<f64>) {
    for col in 0..vectors.ncols() {
        let mut pivot_row = 0usize;
        let mut pivot_abs = 0.0_f64;
        for row in 0..vectors.nrows() {
            let value_abs = vectors[[row, col]].abs();
            if value_abs > pivot_abs {
                pivot_abs = value_abs;
                pivot_row = row;
            }
        }

        if pivot_abs > 0.0 && vectors[[pivot_row, col]] < 0.0 {
            for row in 0..vectors.nrows() {
                vectors[[row, col]] = -vectors[[row, col]];
            }
        }
    }
}

fn last_occupied_index(focc: &Array1<f64>, ncols: usize) -> Option<usize> {
    let n = focc.len().min(ncols);
    (0..n).rfind(|&idx| focc[idx].abs() > 1.0e-12)
}

fn vector_entry(vectors: &Array2<f64>, row: usize, col: usize) -> f64 {
    vectors.get((row, col)).copied().unwrap_or(0.0)
}

fn matrix_snapshot(matrix: &Array2<f64>) -> (f64, f64, f64, f64, f64) {
    let fro = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    let trace = matrix.diag().sum();
    let p11 = matrix.get((0, 0)).copied().unwrap_or(0.0);
    let p12 = matrix.get((0, 1)).copied().unwrap_or(0.0);
    let p22 = matrix.get((1, 1)).copied().unwrap_or(0.0);
    (fro, trace, p11, p12, p22)
}

fn symmetric_upper_matrix_snapshot(matrix: &Array2<f64>) -> (f64, f64, f64, f64, f64) {
    let n = matrix.nrows().min(matrix.ncols());
    let mut fro_sq = 0.0;
    let mut trace = 0.0;
    for row in 0..n {
        for col in row..n {
            let value = matrix[[row, col]];
            fro_sq += if row == col {
                value * value
            } else {
                2.0 * value * value
            };
            if row == col {
                trace += value;
            }
        }
    }
    let p11 = matrix.get((0, 0)).copied().unwrap_or(0.0);
    let p12 = matrix.get((0, 1)).copied().unwrap_or(0.0);
    let p22 = matrix.get((1, 1)).copied().unwrap_or(0.0);
    (fro_sq.sqrt(), trace, p11, p12, p22)
}

fn format_symmetric_upper_array2_csv(values: &Array2<f64>) -> String {
    let mut out = String::new();
    for row in 0..values.nrows() {
        if row > 0 {
            out.push(';');
        }
        for col in 0..values.ncols() {
            if col > 0 {
                out.push(',');
            }
            let value = if row <= col {
                values.get((row, col)).copied()
            } else {
                values.get((col, row)).copied()
            }
            .unwrap_or(0.0);
            out.push_str(&format!("{value:.16e}"));
        }
    }
    out
}

fn shell_charge_debug_summary(wfn: &ElectronicState, channel: usize) -> (f64, f64, f64) {
    let Some(qsh) = wfn.qsh.get(channel) else {
        return (0.0, 0.0, 0.0);
    };
    let norm = qsh.iter().map(|q| q * q).sum::<f64>().sqrt();
    let q1 = qsh.get(0).copied().unwrap_or(0.0);
    let q2 = qsh.get(1).copied().unwrap_or(0.0);
    (norm, q1, q2)
}
