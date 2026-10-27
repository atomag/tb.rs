//! Frozen-density attribution only. Removing image coefficients is an algebraic
//! diagnostic; it is never an alternate SCF Hamiltonian or a voltage correction.
use ndarray::Array2;
use serde_json::{json, Value};
use tb::audit::exchange::{
    gxtb_kfock_default_parameter_table, gxtb_kfock_parameter_table_from_ao_gamma,
    gxtb_mfx_ao_gamma_from_tables, gxtb_mfx_reference_distances_from_tables, GxtbKfockDenseFock,
};
use tb::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use tb::xtb::ScfOptions;

pub(super) fn report(
    calc: &GxtbCalculation,
    options: &ScfOptions,
    copies: usize,
) -> Result<Value, String> {
    let state = calc
        .state()
        .map_err(|e| e.to_string())?
        .ok_or("exchange audit has no state")?;
    let structure = calc.structure();
    let basis = calc.basis();
    let s = calc.overlap().map_err(|e| e.to_string())?;
    let all = calc
        .evaluate_cpu_density(&state.density, options, CpuDensityRequest::Energy)
        .map_err(|e| e.to_string())?;
    let table = gxtb_kfock_default_parameter_table(structure, basis).map_err(|e| e.to_string())?;
    let refs = gxtb_mfx_reference_distances_from_tables(structure).map_err(|e| e.to_string())?;
    let mut finite = structure.clone();
    finite.periodic = mctc::io::PeriodicBoundary::None;
    finite.lattice = None;
    let central = gxtb_mfx_ao_gamma_from_tables(
        &finite,
        basis,
        refs.view(),
        tb::xtb::gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
    )
    .map_err(|e| e.to_string())?;
    let central_table = gxtb_kfock_parameter_table_from_ao_gamma(basis, central.view())
        .map_err(|e| e.to_string())?;
    let gamma = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
        table.density[[basis.ao2sh[i], basis.ao2sh[j]]]
    });
    let zero = Array2::zeros((basis.nao, basis.nao));
    let self_images = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
        if basis.ao2at[i] == basis.ao2at[j] {
            gamma[[i, j]] - central[[i, j]]
        } else {
            0.
        }
    });
    let image = &gamma - &central;
    let exchange = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
        structure,
        basis,
        state.qsh[0].view(),
    )
    .map_err(|e| e.to_string())?;
    let calculate = |g: &Array2<f64>| -> Result<f64, String> {
        let t =
            gxtb_kfock_parameter_table_from_ao_gamma(basis, g.view()).map_err(|e| e.to_string())?;
        let kernel = exchange.clone().with_parameter_table(t);
        let mut e = 0.0;
        for spin in 0..state.nspin {
            let p = &state.density[spin];
            let f = kernel
                .fock_matrix_for_density_with_nspin(
                    structure,
                    basis,
                    s.view(),
                    p.view(),
                    state.nspin,
                )
                .map_err(|e| e.to_string())?;
            e += 0.5 * f.iter().zip(p).map(|(a, b)| a * b).sum::<f64>();
        }
        Ok(e)
    };
    let e_full = calculate(&gamma)?;
    let e_local = calculate(&zero)?;
    let e_central = calculate(&central)?;
    let e_images = calculate(&image)? - e_local;
    let e_self_images = calculate(&self_images)? - e_local;
    let rebuild = (e_full - all.energy_terms["combined_exchange"]).abs();
    let closure = (e_full - e_central - e_images).abs();
    if rebuild > 1e-9 || closure > 1e-9 {
        return Err(format!(
            "exchange attribution does not close: replay={rebuild:e} split={closure:e}"
        ));
    }
    let diag = |g: &Array2<f64>| (0..g.nrows()).map(|i| g[[i, i]]).collect::<Vec<_>>();
    let e_terms: std::collections::BTreeMap<_, _> = all
        .energy_terms
        .iter()
        .map(|(&k, &v)| (k, v / copies as f64))
        .collect();
    let max = |g: &Array2<f64>| g.iter().map(|v| v.abs()).fold(0., f64::max);
    let qerror = all.state.qsh[0]
        .iter()
        .zip(&state.qsh[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let model = tb::xtb::gxtb::Model::from_gxtb_tables(structure).map_err(|e| e.to_string())?;
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)
        .map_err(|e| e.to_string())?;
    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(structure, &prepared.state)
        .map_err(|e| e.to_string())?;
    let mut radius_rows = Vec::new();
    for radius in [40.0, 60.0, 80.0, 120.0, 160.0] {
        let owner = aes
            .clone()
            .with_periodic_higher_rank_cutoff(radius, 10.0)
            .map_err(|e| e.to_string())?;
        let e = owner
            .energy_terms(
                structure,
                all.state.qat[0].as_slice().ok_or("noncontiguous charge")?,
                &all.state.dpat[0],
                &all.state.qpat[0],
            )
            .map_err(|e| e.to_string())?;
        if radius == 80.0 && (e.total() - all.energy_terms["aes"]).abs() > 1e-9 {
            return Err("AES component reconstruction failed".into());
        }
        radius_rows.push(json!({"radius_bohr":radius,"window_bohr":10.0,
            "dq_hartree_per_input_cell":e.dipole_quadrupole/copies as f64,
            "qq_hartree_per_input_cell":e.quadrupole_quadrupole/copies as f64,
            "restored_energy_hartree_per_input_cell":(e.dipole_quadrupole+e.quadrupole_quadrupole)/copies as f64}));
    }
    Ok(
        json!({"status":"attributed_at_unchanged_density","physical_model_changed":false,
        "scope":"gamma-kernel image attribution; onsite and bond-order terms remain unchanged",
        "total_energy_hartree_per_input_cell":all.total_energy/copies as f64,
        "component_energies_hartree_per_input_cell":e_terms,
        "kfock_full":e_full/copies as f64,"kfock_central_gamma_only":e_central/copies as f64,
        "kfock_onsite_and_bond_order":e_local/copies as f64,
        "kfock_gamma_images":e_images/copies as f64,"kfock_same_atom_gamma_images":e_self_images/copies as f64,
        "kfock_distinct_atom_gamma_images":(e_images-e_self_images)/copies as f64,
        "gamma_shell_diagonal":diag(&table.density),"central_gamma_shell_diagonal":diag(&central_table.density),
        "gamma_absmax":max(&gamma),"central_gamma_absmax":max(&central),
        "full_replay_error_hartree":rebuild,"linear_split_error_hartree":closure,
        "fresh_shell_charge_error":qerror,"voltage_correction_proposed":false,
        "higher_rank_frozen_density_cutoff_study":radius_rows}),
    )
}
