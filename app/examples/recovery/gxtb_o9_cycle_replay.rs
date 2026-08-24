//! Replay captured released g-xTB SCF source states through the accepted O8
//! electronic Fock owner.
//!
//! This is a fixture-generation tool, not a normal-runtime fallback.  It reads
//! the durable x86 JSONL boundary capture, installs the exact pre-solve density,
//! charge, dipole, and quadrupole state in a production-compatible
//! wavefunction, and emits the Rust O8 electronic Fock for every captured
//! cycle.  The fixture curator subtracts this matrix from the released raw
//! pre-mixer Fock to obtain O9's explicitly frozen classical oracle.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use mctc::io::{read_structure, CoordinateUnit};
use ndarray::{Array1, Array2};
use serde_json::{json, Value};
use tb::audit::exchange_recovery::gxtb_apply_exchange_sources_to_spin_fock;
use tb::method::XtbCalculator;
use tb::scf::solve_generalized_eigenvalue;
use tb::wavefunction::density::compute_density;
use tb::xtb::singlepoint::{
    xtb_gxtb_fixed_density_electronic_ledger, xtb_gxtb_fixed_density_full_ledger, AccuracySettings,
};
use tb::xtb::GxtbModel;

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if !(4..=6).contains(&args.len()) {
        bail!(
            "usage: {} <case> <geometry.xyz> <released-cycles.jsonl> [max-cycle] [unpaired-electrons]",
            args.first()
                .map(String::as_str)
                .unwrap_or("gxtb_o9_cycle_replay")
        );
    }
    let case = &args[1];
    let geometry_path = Path::new(&args[2]);
    let capture_path = Path::new(&args[3]);

    let mut structure = read_structure(geometry_path, None, CoordinateUnit::Angstrom)
        .with_context(|| format!("read geometry {}", geometry_path.display()))?;
    structure.total_charge = 0.0;
    structure.num_unpaired = args
        .get(5)
        .map(|value| {
            value
                .parse::<usize>()
                .with_context(|| format!("invalid unpaired-electrons '{value}'"))
        })
        .transpose()?
        .unwrap_or(0);

    let calc = XtbCalculator::gxtb(&structure).context("construct g-xTB calculator")?;
    let model = GxtbModel::from_gxtb_tables(&structure).context("construct g-xTB model")?;
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .context("prepare g-xTB pre-SCF state")?;

    let records = read_capture(capture_path)?;
    let last_cycle = records
        .keys()
        .map(|(cycle, _)| *cycle)
        .max()
        .context("capture contains no cycles")?;
    // Focused recovery captures intentionally stop after the first failing
    // boundary. Full release-fixture curation still validates trajectory
    // completeness in `generate_gxtb_scf_cycles.py`; the replay executable
    // itself must also accept a provenance-bound one-cycle microscope.
    let replay_last_cycle = args
        .get(4)
        .map(|value| {
            value
                .parse::<usize>()
                .with_context(|| format!("invalid max-cycle '{value}'"))
        })
        .transpose()?
        .unwrap_or(last_cycle)
        .min(last_cycle);
    if replay_last_cycle == 0 {
        bail!("max-cycle must be positive");
    }
    let captured_cycles = records
        .keys()
        .map(|(cycle, _)| *cycle)
        .filter(|cycle| *cycle <= replay_last_cycle)
        .collect::<std::collections::BTreeSet<_>>();
    if captured_cycles.is_empty() {
        bail!("capture has no cycles at or below {replay_last_cycle}");
    }

    let nao = calc.basis().nao();
    let nsh = calc.basis().nsh();
    let nat = structure.natoms;
    let first_cycle = *captured_cycles
        .iter()
        .next()
        .expect("nonempty captured-cycle set");
    let first_source = record_payload(&records, first_cycle, "post_mixer_source_state")?;
    let density_shape = first_source["density"]["shape"]
        .as_array()
        .context("source density shape")?;
    let nspin = match density_shape.len() {
        2 => 1,
        3 => density_shape[2]
            .as_u64()
            .context("source density spin extent")? as usize,
        rank => bail!("source density rank {rank} is not 2 or 3"),
    };
    if nspin == 0 || nspin > 2 {
        bail!("unsupported source density spin extent {nspin}");
    }
    let mut replayed = Vec::new();

    for cycle in captured_cycles {
        let source = record_payload(&records, cycle, "post_mixer_source_state")?;
        let released_exchange = record_payload(&records, cycle, "exchange_sources")?;
        let released_raw = record_payload(&records, cycle, "raw_pre_fock_mixer")?;
        let solve = record_payload(&records, cycle, "solve_input")?;
        let output_state = record_payload(&records, cycle, "output_state")?;
        let density = decode_matrix_channels(&source["density"], nao, nspin, "density")?;
        let mut wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &density,
            )
            .with_context(|| format!("cycle {cycle}: construct fixed-density wavefunction"))?;

        // The released post-mixer source state is authoritative at this
        // boundary.  next_scf.A applies mixer.next/mixer.get before assembling
        // cycles >1; using the function-entry state instead misattributes the
        // applied mixer correction to the frozen classical Fock.
        //
        // In particular, cycle 1 has the binary initial qsh/qat while its density
        // buffer is still zero, so recomputing these channels from P would be a
        // different state and produce a scientifically invalid residual.
        wfn.qat = decode_vector_channels(&source["qat"], nat, nspin, "qat")?;
        wfn.qsh = decode_vector_channels(&source["qsh"], nsh, nspin, "qsh")?;
        wfn.dpat = decode_moment_channels(&source["dpat"], 3, nat, nspin, "dpat")?;
        wfn.qpat = decode_moment_channels(&source["qpat"], 6, nat, nspin, "qpat")?;

        let ledger = xtb_gxtb_fixed_density_electronic_ledger(
            &structure,
            &calc,
            &wfn,
            AccuracySettings::default(),
        )
        .with_context(|| format!("cycle {cycle}: build O8 electronic ledger"))?;
        let fock = ledger
            .matrices
            .hamiltonian
            .as_ref()
            .context("O8 electronic ledger omitted Hamiltonian")?;
        if fock.len() != nspin {
            bail!(
                "cycle {cycle}: electronic Fock has {} spin channels, expected {nspin}",
                fock.len()
            );
        }
        let full_ledger = xtb_gxtb_fixed_density_full_ledger(
            &structure,
            &calc,
            &wfn,
            AccuracySettings::default(),
        )
        .with_context(|| format!("cycle {cycle}: build explicit full Fock ledger"))?;
        let full_fock = full_ledger
            .matrices
            .hamiltonian
            .as_ref()
            .context("full Fock ledger omitted Hamiltonian")?;
        let released_raw_fock =
            decode_matrix_channels(&released_raw["fock"], nao, nspin, "raw_pre_fock_mixer.fock")?;
        let raw_full_fock_max_abs = max_abs_channel_difference(full_fock, &released_raw_fock)?;
        let raw_full_fock_residual = channel_difference_stats(full_fock, &released_raw_fock)?;
        let raw_full_fock_residual_matrices = full_fock
            .iter()
            .zip(released_raw_fock.iter())
            .map(|(rust, released)| rust - released)
            .collect::<Vec<_>>();
        let classical_fock = full_fock
            .iter()
            .zip(fock.iter())
            .map(|(full, electronic)| full - electronic)
            .collect::<Vec<_>>();

        let mut exchange = model
            .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
                &structure,
                &prepared.acp_basis,
                &prepared.state,
            )
            .with_context(|| format!("cycle {cycle}: build released exchange owner"))?;
        let exchange_sources = exchange
            .source_generator_for_density_with_shell_charges(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals.overlap,
                &wfn.density,
                nspin,
                wfn.qsh.first().map(|charges| charges.view()),
            )
            .with_context(|| format!("cycle {cycle}: generate released exchange sources"))?;
        let mut joint_exchange_fock = (0..nspin)
            .map(|_| Array2::zeros((nao, nao)))
            .collect::<Vec<_>>();
        gxtb_apply_exchange_sources_to_spin_fock(
            &prepared.acp_basis,
            &prepared.scf_integrals.overlap,
            &exchange_sources,
            &mut joint_exchange_fock,
            nspin,
        )
        .with_context(|| format!("cycle {cycle}: lower released exchange sources"))?;
        let scalar_exchange_fock = joint_exchange_fock
            .iter()
            .zip(exchange_sources.kao_exchange.iter())
            .map(|(joint, dense)| joint - dense)
            .collect::<Vec<_>>();
        let non_exchange_fock = fock
            .iter()
            .zip(joint_exchange_fock.iter())
            .map(|(electronic, exchange)| electronic - exchange)
            .collect::<Vec<_>>();

        let released_dense_exchange = decode_matrix_channels(
            &released_exchange["dense_kao"],
            nao,
            nspin,
            "exchange_sources.dense_kao",
        )?;
        let released_scalar_exchange = decode_vector_channels(
            &released_exchange["scalar_vsh"],
            nsh,
            nspin,
            "exchange_sources.scalar_vsh",
        )?;
        let mut released_joint_exchange = released_dense_exchange.clone();
        for spin in 0..nspin {
            for mu in 0..nao {
                let shell_mu = calc.basis().ao2sh[mu];
                for nu in 0..nao {
                    let shell_nu = calc.basis().ao2sh[nu];
                    released_joint_exchange[spin][[mu, nu]] -= 0.5
                        * prepared.scf_integrals.overlap[[mu, nu]]
                        * (released_scalar_exchange[spin][shell_mu]
                            + released_scalar_exchange[spin][shell_nu]);
                }
            }
        }
        let dense_exchange_max_abs =
            max_abs_channel_difference(&exchange_sources.kao_exchange, &released_dense_exchange)?;
        let mut scalar_exchange_max_abs = 0.0_f64;
        for spin in 0..nspin {
            for shell in 0..nsh {
                scalar_exchange_max_abs = scalar_exchange_max_abs.max(
                    (exchange_sources.vsh_exchange[[shell, spin]]
                        - released_scalar_exchange[spin][shell])
                        .abs(),
                );
            }
        }
        let joint_exchange_max_abs =
            max_abs_channel_difference(&joint_exchange_fock, &released_joint_exchange)?;

        let released_overlap = decode_matrix_channels(&solve["overlap"], nao, 1, "overlap")?;
        let overlap_max_abs =
            max_abs_matrix_difference(&ledger.matrices.overlap, &released_overlap[0])?;
        if overlap_max_abs > 1.0e-12 {
            bail!(
                "cycle {cycle}: Rust/released overlap mismatch {overlap_max_abs:.16e} exceeds 1e-12"
            );
        }

        let solve_fock = decode_matrix_channels(&solve["fock"], nao, nspin, "solve_input.fock")?;
        let released_output_density =
            decode_matrix_channels(&output_state["density"], nao, nspin, "output_state.density")?;
        require_shape(
            &output_state["occupations"],
            &[nao, 2],
            "output_state.occupations",
        )?;
        let occupation_values =
            descriptor_values(&output_state["occupations"], "output_state.occupations")?;
        let occupation_channels = if nspin == 1 {
            vec![(0..nao)
                .map(|orbital| {
                    Ok(number(
                        &occupation_values[orbital],
                        "output_state.occupations.alpha",
                    )? + number(
                        &occupation_values[nao + orbital],
                        "output_state.occupations.beta",
                    )?)
                })
                .collect::<Result<Vec<_>>>()?]
        } else {
            (0..nspin)
                .map(|spin| {
                    (0..nao)
                        .map(|orbital| {
                            number(
                                &occupation_values[spin * nao + orbital],
                                "output_state.occupations",
                            )
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?
        };
        require_shape(
            &output_state["orbital_energies"],
            &[nao, nspin],
            "output_state.orbital_energies",
        )?;
        let released_eigenvalues = descriptor_values(
            &output_state["orbital_energies"],
            "output_state.orbital_energies",
        )?;
        let mut solve_density_max_abs = 0.0_f64;
        let mut solve_eigenvalue_max_abs = 0.0_f64;
        for spin in 0..nspin {
            let (eigenvalues, coefficients) =
                solve_generalized_eigenvalue(&solve_fock[spin], &released_overlap[0])
                    .with_context(|| {
                        format!("cycle {cycle}: replay released eigensolve spin {spin}")
                    })?;
            let replay_density = compute_density(&coefficients, &occupation_channels[spin]);
            solve_density_max_abs = solve_density_max_abs.max(max_abs_matrix_difference(
                &replay_density,
                &released_output_density[spin],
            )?);
            for (orbital, rust) in eigenvalues.iter().enumerate() {
                let released = number(
                    &released_eigenvalues[spin * nao + orbital],
                    "output_state.orbital_energies",
                )?;
                solve_eigenvalue_max_abs = solve_eigenvalue_max_abs.max((rust - released).abs());
            }
        }

        let dense_exchange_delta = fock
            .iter()
            .zip(ledger.fock_before_dense_exchange.iter())
            .map(|(final_fock, pre_exchange)| final_fock - pre_exchange)
            .collect::<Vec<_>>();
        replayed.push(json!({
            "iteration": cycle,
            "source_density_sha256": source["density"]["sha256"],
            "source_qat_sha256": source["qat"]["sha256"],
            "source_qsh_sha256": source["qsh"]["sha256"],
            "source_dpat_sha256": source["dpat"]["sha256"],
            "source_qpat_sha256": source["qpat"]["sha256"],
            "overlap_max_abs": overlap_max_abs,
            "solve_eigenvalue_max_abs": solve_eigenvalue_max_abs,
            "solve_density_max_abs": solve_density_max_abs,
            "electronic_fock": fock.iter().map(matrix_json).collect::<Vec<_>>(),
            "electronic_potential_vat": matrix_json(&ledger.scc_potential.vat),
            "electronic_potential_vsh": matrix_json(&ledger.scc_potential.vsh),
            "classical_fock": classical_fock.iter().map(matrix_json).collect::<Vec<_>>(),
            "full_fock": full_fock.iter().map(matrix_json).collect::<Vec<_>>(),
            "full_potential_vat": matrix_json(&full_ledger.scc_potential.vat),
            "full_potential_vsh": matrix_json(&full_ledger.scc_potential.vsh),
            "released_raw_fock": released_raw_fock.iter().map(matrix_json).collect::<Vec<_>>(),
            "raw_full_fock_max_abs": raw_full_fock_max_abs,
            "raw_full_fock_residual": raw_full_fock_residual,
            "raw_full_fock_residual_matrices": raw_full_fock_residual_matrices.iter().map(matrix_json).collect::<Vec<_>>(),
            "one_electron_fock": matrix_json(&ledger.one_electron_hamiltonian),
            "pre_exchange_fock": ledger.fock_before_dense_exchange.iter().map(matrix_json).collect::<Vec<_>>(),
            "dense_exchange_delta": dense_exchange_delta.iter().map(matrix_json).collect::<Vec<_>>(),
            "scalar_exchange_fock": scalar_exchange_fock.iter().map(matrix_json).collect::<Vec<_>>(),
            "joint_exchange_fock": joint_exchange_fock.iter().map(matrix_json).collect::<Vec<_>>(),
            "released_dense_exchange_fock": released_dense_exchange.iter().map(matrix_json).collect::<Vec<_>>(),
            "released_scalar_exchange_source": released_scalar_exchange.iter().map(vector_json).collect::<Vec<_>>(),
            "released_joint_exchange_fock": released_joint_exchange.iter().map(matrix_json).collect::<Vec<_>>(),
            "dense_exchange_max_abs": dense_exchange_max_abs,
            "scalar_exchange_max_abs": scalar_exchange_max_abs,
            "joint_exchange_max_abs": joint_exchange_max_abs,
            "non_exchange_electronic_fock": non_exchange_fock.iter().map(matrix_json).collect::<Vec<_>>(),
        }));
    }

    let mut h0_shell_selfenergy = vec![0.0_f64; prepared.h0_basis.nsh];
    for atom in 0..structure.natoms {
        let atom_type = prepared.h0_basis.atom_types[atom];
        for local_shell in 0..prepared.h0_basis.nsh_at[atom] {
            let shell = prepared.h0_basis.ish_at[atom] + local_shell;
            h0_shell_selfenergy[shell] = calc.h0().selfenergy[[local_shell, atom_type]]
                - calc.h0().kcn[[local_shell, atom_type]]
                    * prepared.state.coordination_numbers().internal()[atom];
        }
    }
    let h0_ntyp_basis = prepared.h0_basis.nsh_id.len().max(1);
    let mut h0_basis_shells = Vec::with_capacity(prepared.h0_basis.nsh);
    for atom in 0..structure.natoms {
        let atom_type = prepared.h0_basis.atom_types[atom];
        for local_shell in 0..prepared.h0_basis.nsh_at[atom] {
            let shell = prepared.h0_basis.ish_at[atom] + local_shell;
            let shell_type = prepared.h0_basis.sh2type[shell];
            let cgto_index = local_shell * h0_ntyp_basis + shell_type;
            let cgto = prepared
                .h0_basis
                .cgtos
                .get(cgto_index)
                .and_then(|shells| shells.first())
                .with_context(|| {
                    format!(
                        "missing H0 diagnostic CGTO for atom {atom} shell {local_shell} type {shell_type}"
                    )
                })?;
            h0_basis_shells.push(json!({
                "atom": atom,
                "atom_type": atom_type,
                "shell": shell,
                "local_shell": local_shell,
                "angular": cgto.angular,
                "exponents": cgto.exponents,
                "coefficients": cgto.coefficients,
            }));
        }
    }
    let scf_ntyp_basis = calc.basis().nsh_id.len().max(1);
    let mut scf_basis_shells = Vec::with_capacity(calc.basis().nsh);
    for atom in 0..structure.natoms {
        let atom_type = calc.basis().atom_types[atom];
        for local_shell in 0..calc.basis().nsh_at[atom] {
            let shell = calc.basis().ish_at[atom] + local_shell;
            let shell_type = calc.basis().sh2type[shell];
            let cgto_index = local_shell * scf_ntyp_basis + shell_type;
            let cgto = calc.basis()
                .cgtos
                .get(cgto_index)
                .and_then(|shells| shells.first())
                .with_context(|| {
                    format!(
                        "missing SCF diagnostic CGTO for atom {atom} shell {local_shell} type {shell_type}"
                    )
                })?;
            scf_basis_shells.push(json!({
                "atom": atom,
                "atom_type": atom_type,
                "shell": shell,
                "local_shell": local_shell,
                "angular": cgto.angular,
                "exponents": cgto.exponents,
                "coefficients": cgto.coefficients,
            }));
        }
    }
    let output = json!({
        "schema_version": 1,
        "case": case,
        "dimensions": {"nao": nao, "nat": nat, "nsh": nsh, "nspin": nspin},
        "ao_to_shell": calc.basis().ao2sh,
        "fixed_h0_diagnostics": {
            "atom_types": calc.basis().atom_types,
            "internal_cn": prepared.state.coordination_numbers().internal(),
            "qvszp_cn": prepared.state.coordination_numbers().qvszp(),
            "eeqbc_cn": prepared.state.coordination_numbers().eeqbc(),
            "h0_shell_selfenergy": h0_shell_selfenergy,
            "h0_basis_shells": h0_basis_shells,
            "scf_basis_shells": scf_basis_shells,
            "h_eht": matrix_json(&prepared.one_electron.h_eht),
            "h_h1_anisotropy": matrix_json(&prepared.one_electron.h_h1_anisotropy),
            "h_acp": matrix_json(&prepared.one_electron.h_acp),
            "one_electron": matrix_json(&prepared.one_electron.hamiltonian),
            "base_selfenergy": matrix_json(&calc.h0().selfenergy),
            "kcn": matrix_json(&calc.h0().kcn),
        },
        "cycles": replayed,
    });
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

fn read_capture(path: &Path) -> Result<BTreeMap<(usize, String), Value>> {
    let contents = fs::read_to_string(path)
        .with_context(|| format!("read released capture {}", path.display()))?;
    let mut records = BTreeMap::new();
    for (line_index, line) in contents.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: Value = serde_json::from_str(line)
            .with_context(|| format!("parse {} line {}", path.display(), line_index + 1))?;
        if record["tag"].as_str() != Some("O9_CYCLE_CAPTURE") {
            bail!(
                "{} line {} has unexpected tag",
                path.display(),
                line_index + 1
            );
        }
        let cycle = record["cycle"]
            .as_u64()
            .with_context(|| format!("{} line {} missing cycle", path.display(), line_index + 1))?
            as usize;
        let label = record["label"]
            .as_str()
            .with_context(|| format!("{} line {} missing label", path.display(), line_index + 1))?
            .to_string();
        if records.insert((cycle, label.clone()), record).is_some() {
            bail!(
                "{} has duplicate cycle {cycle} label {label}",
                path.display()
            );
        }
    }
    Ok(records)
}

fn record_payload<'a>(
    records: &'a BTreeMap<(usize, String), Value>,
    cycle: usize,
    label: &str,
) -> Result<&'a Value> {
    records
        .get(&(cycle, label.to_string()))
        .map(|record| &record["payload"])
        .with_context(|| format!("missing cycle {cycle} {label} record"))
}

fn descriptor_values<'a>(descriptor: &'a Value, label: &str) -> Result<&'a [Value]> {
    descriptor["values"]
        .as_array()
        .map(Vec::as_slice)
        .with_context(|| format!("{label}.values missing"))
}

fn number(value: &Value, label: &str) -> Result<f64> {
    value
        .as_f64()
        .with_context(|| format!("{label} contains a non-numeric value"))
}

fn require_shape(descriptor: &Value, expected: &[usize], label: &str) -> Result<()> {
    let actual = descriptor["shape"]
        .as_array()
        .with_context(|| format!("{label}.shape missing"))?
        .iter()
        .map(|value| value.as_u64().map(|extent| extent as usize))
        .collect::<Option<Vec<_>>>()
        .with_context(|| format!("{label}.shape contains a non-integer extent"))?;
    if actual != expected {
        bail!("{label}.shape is {actual:?}, expected {expected:?}");
    }
    Ok(())
}

fn decode_matrix_channels(
    descriptor: &Value,
    extent: usize,
    nspin: usize,
    label: &str,
) -> Result<Vec<Array2<f64>>> {
    let expected_shape = if nspin == 1 && descriptor["shape"].as_array().map(Vec::len) == Some(2) {
        vec![extent, extent]
    } else {
        vec![extent, extent, nspin]
    };
    require_shape(descriptor, &expected_shape, label)?;
    let values = descriptor_values(descriptor, label)?;
    if values.len() != extent * extent * nspin {
        bail!(
            "{label} has {} values, expected {}",
            values.len(),
            extent * extent * nspin
        );
    }
    let mut channels = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        let mut channel = Array2::zeros((extent, extent));
        for col in 0..extent {
            for row in 0..extent {
                channel[[row, col]] =
                    number(&values[spin * extent * extent + col * extent + row], label)?;
            }
        }
        channels.push(channel);
    }
    Ok(channels)
}

fn decode_vector_channels(
    descriptor: &Value,
    extent: usize,
    nspin: usize,
    label: &str,
) -> Result<Vec<Array1<f64>>> {
    require_shape(descriptor, &[extent, nspin], label)?;
    let values = descriptor_values(descriptor, label)?;
    if values.len() != extent * nspin {
        bail!(
            "{label} has {} values, expected {}",
            values.len(),
            extent * nspin
        );
    }
    let mut channels = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        let mut channel = Vec::with_capacity(extent);
        for index in 0..extent {
            channel.push(number(&values[spin * extent + index], label)?);
        }
        channels.push(Array1::from_vec(channel));
    }
    Ok(channels)
}

fn decode_moment_channels(
    descriptor: &Value,
    components: usize,
    nat: usize,
    nspin: usize,
    label: &str,
) -> Result<Vec<Array2<f64>>> {
    require_shape(descriptor, &[components, nat, nspin], label)?;
    let values = descriptor_values(descriptor, label)?;
    if values.len() != components * nat * nspin {
        bail!(
            "{label} has {} values, expected {}",
            values.len(),
            components * nat * nspin
        );
    }
    let mut channels = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        let mut channel = Array2::zeros((components, nat));
        for atom in 0..nat {
            for component in 0..components {
                let offset = spin * components * nat + atom * components + component;
                channel[[component, atom]] = number(&values[offset], label)?;
            }
        }
        channels.push(channel);
    }
    Ok(channels)
}

fn max_abs_matrix_difference(lhs: &Array2<f64>, rhs: &Array2<f64>) -> Result<f64> {
    if lhs.dim() != rhs.dim() {
        bail!(
            "matrix dimensions differ: {:?} vs {:?}",
            lhs.dim(),
            rhs.dim()
        );
    }
    Ok(lhs
        .iter()
        .zip(rhs.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max))
}

fn max_abs_channel_difference(lhs: &[Array2<f64>], rhs: &[Array2<f64>]) -> Result<f64> {
    if lhs.len() != rhs.len() {
        bail!(
            "matrix channel counts differ: {} vs {}",
            lhs.len(),
            rhs.len()
        );
    }
    lhs.iter()
        .zip(rhs)
        .map(|(left, right)| max_abs_matrix_difference(left, right))
        .try_fold(0.0_f64, |maximum, difference| {
            difference.map(|value| maximum.max(value))
        })
}

fn channel_difference_stats(lhs: &[Array2<f64>], rhs: &[Array2<f64>]) -> Result<Value> {
    if lhs.len() != rhs.len() {
        bail!(
            "matrix channel counts differ: {} vs {}",
            lhs.len(),
            rhs.len()
        );
    }
    let mut max_abs = 0.0_f64;
    let mut frobenius_squared = 0.0_f64;
    let mut maximum = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64, 0.0_f64);
    for (spin, (left, right)) in lhs.iter().zip(rhs).enumerate() {
        if left.dim() != right.dim() {
            bail!(
                "matrix dimensions differ in channel {spin}: {:?} vs {:?}",
                left.dim(),
                right.dim()
            );
        }
        for row in 0..left.nrows() {
            for col in 0..left.ncols() {
                let difference = left[[row, col]] - right[[row, col]];
                frobenius_squared += difference * difference;
                if difference.abs() > max_abs {
                    max_abs = difference.abs();
                    maximum = (
                        spin,
                        row,
                        col,
                        left[[row, col]],
                        right[[row, col]],
                        difference,
                    );
                }
            }
        }
    }
    Ok(json!({
        "max_abs": max_abs,
        "frobenius": frobenius_squared.sqrt(),
        "spin": maximum.0,
        "row": maximum.1,
        "col": maximum.2,
        "rust": maximum.3,
        "released": maximum.4,
        "rust_minus_released": maximum.5,
    }))
}

fn matrix_json(matrix: &Array2<f64>) -> Value {
    json!({
        "nrows": matrix.nrows(),
        "ncols": matrix.ncols(),
        "values_colmajor": (0..matrix.ncols())
            .flat_map(|col| (0..matrix.nrows()).map(move |row| matrix[[row, col]]))
            .collect::<Vec<_>>(),
    })
}

fn vector_json(vector: &Array1<f64>) -> Value {
    json!({"values": vector.to_vec()})
}
