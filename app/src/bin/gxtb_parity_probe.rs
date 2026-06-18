//! Minimal g-xTB parity probe.
//!
//! This binary exists outside the public `tb` UX so parity scripts can compare
//! the reference `xtb --gxtb --sp --verbose` executable against the Rust
//! `XtbCalculator::gxtb` path with a stable key-value output.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use ndarray::{Array1, Array2};
use tblite::scf::{InitialGuess, ScfEigensolver, ScfProgressCallback};
use tblite::wavefunction::Wavefunction;
use tblite::xtb::calculator::XtbCalculator;
use tblite::xtb::gxtb_exchange::{
    gxtb_fock_charge_exchange_scaling_by_atom_shell,
    gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage, gxtb_kfock_hadamard_add_aliases,
    gxtb_kfock_pre_stage_symmetric_factor, GxtbKfockCluster1ScaleFields, GxtbMfxOfxDenseFock,
    GXTB_EXCHANGE_TRACE_ENV,
};
use tblite::xtb::gxtb_shell_tb::{GxtbShellTbRuntime, GXTB_SHELL_TB_POTENTIAL_TRACE_ENV};
use tblite::xtb::gxtb_spin::{GxtbSpinPolarization, GXTB_SPIN_TRACE_ENV};
use tblite::xtb::singlepoint::{
    xtb_singlepoint, xtb_singlepoint_with_electronic_matrices, AccuracySettings,
};
use tblite::xtb::GxtbModel;

const STRICT_GXTB_COULOMB_BOUNDARY_ENV: &str = "TB_GXTB_STRICT_COULOMB_BOUNDARY";

#[derive(Debug, Clone)]
struct ProbeOptions {
    input: PathBuf,
    charge: i32,
    unpaired: usize,
    trace_scf: bool,
    trace_components: bool,
    trace_matrices: bool,
    trace_one_electron_matrices: bool,
    trace_shell_tb_potentials: bool,
    trace_exchange: bool,
    trace_kfock_audit: bool,
    trace_xtbrestart_fixed_point: bool,
    trace_spin: bool,
    strict_coulomb_boundary: bool,
    start_from_xtbrestart: bool,
    xtbrestart: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct XtbRestart {
    version: i64,
    method: i64,
    natoms: usize,
    nshells: usize,
    nelec: i64,
    uhf: i64,
    shell_charge: Vec<Real>,
    shell_spin: Vec<Real>,
    density: Vec<Array2<Real>>,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 2 || args.iter().any(|arg| arg == "-h" || arg == "--help") {
        print_usage(&args[0]);
        if args.len() < 2 {
            std::process::exit(2);
        }
        return Ok(());
    }

    let options = parse_options(&args)?;
    if options.start_from_xtbrestart && options.xtbrestart.is_none() {
        return Err(anyhow::anyhow!(
            "--start-from-xtbrestart requires --xtbrestart <path>"
        ));
    }

    if options.trace_components {
        // The SCF component printer is intentionally environment-gated in the
        // library. The probe exposes it as a stable parity CLI flag so reference
        // comparisons can capture `e_el`, shell-TB, MFX/OFX, spin, AES, and any
        // accidental dispersion coupling in one log.
        std::env::set_var("TB_DEBUG_ENERGY", "1");
        std::env::set_var("TB_DEBUG_CLASSICAL", "1");
    }
    if options.trace_shell_tb_potentials {
        // Emit per-component shell/atom potential vectors from the existing
        // g-xTB shell-TB runtime. This is intentionally a probe flag rather
        // than another one-off binary so matrix/potential parity work remains
        // centralized.
        std::env::set_var(GXTB_SHELL_TB_POTENTIAL_TRACE_ENV, "1");
    }
    if options.trace_exchange {
        // Split the dense exchange scalar into MFX and OFX pieces. This is the
        // binary-recovery target for the one-center local exchange residuals.
        std::env::set_var(GXTB_EXCHANGE_TRACE_ENV, "1");
    }
    if options.trace_spin {
        // Emit the g-xTB onsite spin energy and magnetization potential split.
        std::env::set_var(GXTB_SPIN_TRACE_ENV, "1");
    }
    if options.strict_coulomb_boundary {
        // Diagnostic parity mode for the recovered binary ownership boundary.
        // The default keeps the legacy stabilizer until the g-xTB TB2 potential
        // is matrix-parity clean for neutral organic molecules.
        std::env::set_var(STRICT_GXTB_COULOMB_BOUNDARY_ENV, "1");
    }

    let mut structure = read_structure(&options.input, None, CoordinateUnit::Angstrom)
        .with_context(|| format!("failed to read input geometry {}", options.input.display()))?;
    structure.total_charge = options.charge as Real;
    structure.num_unpaired = options.unpaired;

    let calc = XtbCalculator::gxtb(&structure).with_context(|| {
        format!(
            "failed to construct g-xTB calculator for {}",
            options.input.display()
        )
    })?;
    let gxtb_model = GxtbModel::from_gxtb_tables(&structure)?;
    let prepared_components = gxtb_model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)?;

    let mut wfn = Wavefunction::new(&calc.basis, &structure)?;
    let mut settings = AccuracySettings {
        initial_guess: Some(InitialGuess::Sad),
        eigensolver: ScfEigensolver::Sygvd,
        ..AccuracySettings::default()
    };
    if options.start_from_xtbrestart {
        let path = options
            .xtbrestart
            .as_ref()
            .expect("validated xtbrestart path");
        let restart = read_xtbrestart(path)?;
        wfn.nuhf = options.unpaired as Real;
        let nspin = if options.unpaired > 0 { 2 } else { 1 };
        wfn.initialize_occupation(structure.nelectrons(), nspin);
        let adapted_density = adapt_restart_density_to_wavefunction_spin(&restart, &wfn)?;
        wfn = build_restart_wavefunction_for_component_eval(&restart, &wfn, &adapted_density)?;
    }
    if options.trace_scf {
        settings.scf_progress = Some(ScfProgressCallback::new(|progress| {
            eprintln!(
                "TRACE_SCF iter={} max={} energy={:.16e} delta_e={:.6e} density_rmsd={:.6e} orbital_gradient={:.6e} status={:?}",
                progress.iteration,
                progress.max_iterations,
                progress.energy,
                progress.delta_e,
                progress.density_rmsd,
                progress.orbital_gradient,
                progress.status
            );
        }));
    }
    let needs_electronic_matrices = options.trace_matrices || options.xtbrestart.is_some();
    let (result, electronic_matrices) = if needs_electronic_matrices {
        let (result, matrices) = xtb_singlepoint_with_electronic_matrices(
            &structure,
            &calc,
            &mut wfn,
            settings,
            options.trace_matrices,
        )?;
        (result, Some(matrices))
    } else {
        (
            xtb_singlepoint(&structure, &calc, &mut wfn, settings)?,
            None,
        )
    };
    let components = calc.compute_gxtb_classical_energy_components(&structure)?;

    println!("input={}", options.input.display());
    println!("method=gxtb");
    println!("charge={}", options.charge);
    println!("unpaired={}", options.unpaired);
    println!("trace_scf={}", options.trace_scf);
    println!("trace_components={}", options.trace_components);
    println!("trace_matrices={}", options.trace_matrices);
    println!(
        "trace_one_electron_matrices={}",
        options.trace_one_electron_matrices
    );
    println!(
        "trace_shell_tb_potentials={}",
        options.trace_shell_tb_potentials
    );
    println!("trace_exchange={}", options.trace_exchange);
    println!("trace_kfock_audit={}", options.trace_kfock_audit);
    println!(
        "trace_xtbrestart_fixed_point={}",
        options.trace_xtbrestart_fixed_point
    );
    println!("trace_spin={}", options.trace_spin);
    println!(
        "strict_coulomb_boundary={}",
        options.strict_coulomb_boundary
    );
    println!("start_from_xtbrestart={}", options.start_from_xtbrestart);
    println!("xtbrestart_present={}", options.xtbrestart.is_some());
    println!("natoms={}", structure.natoms);
    println!("nao={}", calc.nao());
    println!("nsh={}", calc.nsh());
    println!("nspin={}", wfn.nspin);
    println!("converged={}", result.converged);
    println!("iterations={}", result.iterations);
    println!("total_energy_hartree={:.16e}", result.energy);
    println!("scf_energy_hartree={:.16e}", result.scf_energy);
    println!("classical_energy_hartree={:.16e}", result.classical_energy);
    println!(
        "component_atomic_increment_hartree={:.16e}",
        components.atomic_increment_energy
    );
    println!(
        "component_repulsion_prescf_hartree={:.16e}",
        components.repulsion_energy
    );
    println!(
        "component_dispersion_hartree={:.16e}",
        components.dispersion_energy
    );
    println!(
        "component_interactions_hartree={:.16e}",
        components.interaction_energy
    );
    print_one_electron_energy("scf_density", &prepared_components, &wfn.density)?;
    if options.trace_one_electron_matrices {
        print_gxtb_one_electron_matrix_audit(&prepared_components)?;
    }

    if let Some(charges) = wfn.qat.first() {
        println!("qat_charge={}", join(charges.iter().copied()));
    }
    if wfn.qat.len() > 1 {
        println!("qat_spin={}", join(wfn.qat[1].iter().copied()));
    }
    if let Some(shell_charges) = wfn.qsh.first() {
        println!("qsh_charge={}", join(shell_charges.iter().copied()));
    }
    if wfn.qsh.len() > 1 {
        println!("qsh_spin={}", join(wfn.qsh[1].iter().copied()));
    }

    if options.trace_matrices {
        if let Some(matrices) = electronic_matrices.as_ref() {
            print_matrix_stats("overlap", &matrices.overlap);
            for (ispin, density) in wfn.density.iter().enumerate() {
                print_matrix_stats(&format!("density_spin{ispin}"), density);
            }
            match matrices.hamiltonian.as_ref() {
                Some(channels) => {
                    println!("matrix_hamiltonian_spins={}", channels.len());
                    for (ispin, hamiltonian) in channels.iter().enumerate() {
                        print_matrix_stats(&format!("hamiltonian_spin{ispin}"), hamiltonian);
                    }
                }
                None => println!("matrix_hamiltonian_spins=0"),
            }
        }
    }

    if let Some(path) = options.xtbrestart.as_ref() {
        let restart = read_xtbrestart(path)?;
        let overlap = electronic_matrices
            .as_ref()
            .map(|matrices| &matrices.overlap);
        let hamiltonian = electronic_matrices
            .as_ref()
            .and_then(|matrices| matrices.hamiltonian.as_deref());
        print_xtbrestart_report(
            path,
            &restart,
            &structure,
            &calc,
            &wfn,
            &prepared_components,
            overlap,
            hamiltonian,
            options.trace_kfock_audit,
            options.trace_xtbrestart_fixed_point,
        )?;
    }

    Ok(())
}

fn parse_options(args: &[String]) -> Result<ProbeOptions> {
    let mut positional = Vec::new();
    let mut trace_scf = false;
    let mut trace_components = false;
    let mut trace_matrices = false;
    let mut trace_one_electron_matrices = false;
    let mut trace_shell_tb_potentials = false;
    let mut trace_exchange = false;
    let mut trace_kfock_audit = false;
    let mut trace_xtbrestart_fixed_point = false;
    let mut trace_spin = false;
    let mut strict_coulomb_boundary = false;
    let mut start_from_xtbrestart = false;
    let mut xtbrestart = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trace-scf" => trace_scf = true,
            "--trace-components" => trace_components = true,
            "--trace-matrices" => trace_matrices = true,
            "--trace-one-electron-matrices" => trace_one_electron_matrices = true,
            "--trace-shell-tb-potentials" => trace_shell_tb_potentials = true,
            "--trace-exchange" => trace_exchange = true,
            "--trace-kfock-audit" => trace_kfock_audit = true,
            "--trace-xtbrestart-fixed-point" => trace_xtbrestart_fixed_point = true,
            "--trace-spin" => trace_spin = true,
            "--strict-coulomb-boundary" => strict_coulomb_boundary = true,
            "--start-from-xtbrestart" => start_from_xtbrestart = true,
            "--xtbrestart" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--xtbrestart requires a path"))?;
                xtbrestart = Some(PathBuf::from(path));
            }
            flag if flag.starts_with("--") => {
                return Err(anyhow::anyhow!("unknown g-xTB probe flag `{flag}`"));
            }
            value => positional.push(value.to_string()),
        }
        i += 1;
    }

    let input = positional
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("missing input geometry"))?;
    let charge = parse_positional(&positional, 1, 0_i32, "charge")?;
    let unpaired = parse_positional(&positional, 2, 0_usize, "unpaired")?;

    Ok(ProbeOptions {
        input,
        charge,
        unpaired,
        trace_scf,
        trace_components,
        trace_matrices,
        trace_one_electron_matrices,
        trace_shell_tb_potentials,
        trace_exchange,
        trace_kfock_audit,
        trace_xtbrestart_fixed_point,
        trace_spin,
        strict_coulomb_boundary,
        start_from_xtbrestart,
        xtbrestart,
    })
}

fn parse_positional<T>(args: &[String], index: usize, default: T, name: &str) -> Result<T>
where
    T: std::str::FromStr + Copy,
    T::Err: std::fmt::Display,
{
    match args.get(index) {
        Some(raw) => raw
            .parse::<T>()
            .map_err(|err| anyhow::anyhow!("failed to parse {name} `{raw}`: {err}")),
        None => Ok(default),
    }
}

fn read_xtbrestart(path: &Path) -> Result<XtbRestart> {
    let records = read_fortran_records(path)
        .with_context(|| format!("failed to read xtbrestart {}", path.display()))?;
    if records.len() < 5 {
        return Err(anyhow::anyhow!(
            "xtbrestart {} has {} Fortran records, expected at least 5",
            path.display(),
            records.len()
        ));
    }

    let header = read_i64_record(&records[0])?;
    if header.len() < 6 {
        return Err(anyhow::anyhow!(
            "xtbrestart {} header has {} int64 fields, expected at least 6",
            path.display(),
            header.len()
        ));
    }
    let natoms = usize::try_from(header[2])
        .map_err(|_| anyhow::anyhow!("invalid xtbrestart natoms {}", header[2]))?;
    let nshells = usize::try_from(header[3])
        .map_err(|_| anyhow::anyhow!("invalid xtbrestart nshells {}", header[3]))?;
    let shell_record = read_f64_record(&records[1])?;
    if shell_record.len() < nshells {
        return Err(anyhow::anyhow!(
            "xtbrestart {} shell record has {} doubles, expected at least {} shell charges",
            path.display(),
            shell_record.len(),
            nshells
        ));
    }
    let shell_charge = shell_record[..nshells].to_vec();
    let shell_spin = if shell_record.len() >= 2 * nshells {
        shell_record[nshells..2 * nshells].to_vec()
    } else {
        // Closed-shell/restricted g-xTB restart files store only the shell-charge
        // vector in this record. The unrestricted/open-shell writer appends
        // shell magnetizations after the charge block.
        vec![0.0; nshells]
    };
    let density_record = read_f64_record(&records[4])?;
    let density = decode_density_record(&density_record)?;

    Ok(XtbRestart {
        version: header[0],
        method: header[1],
        natoms,
        nshells,
        nelec: header[4],
        uhf: header[5],
        shell_charge,
        shell_spin,
        density,
    })
}

fn read_fortran_records(path: &Path) -> Result<Vec<Vec<u8>>> {
    let bytes = fs::read(path)?;
    let mut records = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        if bytes.len() - offset < 8 {
            return Err(anyhow::anyhow!(
                "trailing {} bytes after last Fortran record",
                bytes.len() - offset
            ));
        }
        let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let start = offset + 4;
        let end = start + len;
        if end + 4 > bytes.len() {
            return Err(anyhow::anyhow!(
                "Fortran record at byte {offset} declares length {len}, beyond file length {}",
                bytes.len()
            ));
        }
        let tail = u32::from_le_bytes(bytes[end..end + 4].try_into().unwrap()) as usize;
        if tail != len {
            return Err(anyhow::anyhow!(
                "Fortran record at byte {offset} has leading length {len} but trailing length {tail}"
            ));
        }
        records.push(bytes[start..end].to_vec());
        offset = end + 4;
    }
    Ok(records)
}

fn read_i64_record(record: &[u8]) -> Result<Vec<i64>> {
    if record.len() % 8 != 0 {
        return Err(anyhow::anyhow!(
            "int64 Fortran record byte length {} is not divisible by 8",
            record.len()
        ));
    }
    Ok(record
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn read_f64_record(record: &[u8]) -> Result<Vec<Real>> {
    if record.len() % 8 != 0 {
        return Err(anyhow::anyhow!(
            "float64 Fortran record byte length {} is not divisible by 8",
            record.len()
        ));
    }
    Ok(record
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()) as Real)
        .collect())
}

fn decode_density_record(values: &[Real]) -> Result<Vec<Array2<Real>>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }

    for nspin in [2usize, 1usize] {
        if values.len() % nspin != 0 {
            continue;
        }
        let per_spin = values.len() / nspin;
        let nao = integer_square_root(per_spin);
        if nao * nao != per_spin {
            continue;
        }
        let mut matrices = Vec::with_capacity(nspin);
        for ispin in 0..nspin {
            let start = ispin * per_spin;
            let stop = start + per_spin;
            matrices.push(
                Array2::from_shape_vec((nao, nao), values[start..stop].to_vec())
                    .map_err(|err| anyhow::anyhow!("invalid xtbrestart density shape: {err}"))?,
            );
        }
        return Ok(matrices);
    }

    Err(anyhow::anyhow!(
        "xtbrestart density record with {} doubles cannot be decoded as 1 or 2 square AO matrices",
        values.len()
    ))
}

fn integer_square_root(value: usize) -> usize {
    (value as f64).sqrt().round() as usize
}

fn print_gxtb_one_electron_matrix_audit(
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
) -> Result<()> {
    let h_eht = &prepared_components.one_electron.h_eht;
    let h_acp = &prepared_components.one_electron.h_acp;
    let h_total = &prepared_components.one_electron.hamiltonian;

    println!("gxtb_one_electron_matrix_audit=true");
    print_matrix_stats("gxtb_h0_eht", h_eht);
    print_matrix_stats("gxtb_h0_acp", h_acp);
    print_matrix_stats("gxtb_h0_total", h_total);

    if h_eht.dim() == h_acp.dim() {
        let residual = h_total - h_eht - h_acp;
        print_matrix_stats("gxtb_h0_total_minus_eht_minus_acp", &residual);
    } else {
        println!(
            "matrix_gxtb_h0_total_minus_eht_minus_acp_skipped=eht_shape_{:?}_acp_shape_{:?}",
            h_eht.dim(),
            h_acp.dim()
        );
    }

    Ok(())
}

fn print_xtbrestart_report(
    path: &Path,
    restart: &XtbRestart,
    structure: &Structure,
    calc: &XtbCalculator,
    wfn: &Wavefunction,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    overlap: Option<&Array2<Real>>,
    hamiltonian: Option<&[Array2<Real>]>,
    trace_kfock_audit: bool,
    trace_xtbrestart_fixed_point: bool,
) -> Result<()> {
    println!("xtbrestart_path={}", path.display());
    println!("xtbrestart_version={}", restart.version);
    println!("xtbrestart_method={}", restart.method);
    println!("xtbrestart_natoms={}", restart.natoms);
    println!("xtbrestart_nshells={}", restart.nshells);
    println!("xtbrestart_nelec={}", restart.nelec);
    println!("xtbrestart_uhf={}", restart.uhf);
    println!("xtbrestart_density_spins={}", restart.density.len());
    if let Some(first_density) = restart.density.first() {
        println!("xtbrestart_density_nao={}", first_density.nrows());
    }
    println!(
        "xtbrestart_qsh_charge={}",
        join(restart.shell_charge.iter().copied())
    );
    println!(
        "xtbrestart_qsh_spin={}",
        join(restart.shell_spin.iter().copied())
    );

    if let Some(qsh) = wfn.qsh.first() {
        println!(
            "xtbrestart_qsh_charge_rms_vs_scf={:.16e}",
            rms_difference(qsh.iter().copied(), restart.shell_charge.iter().copied())?
        );
        println!(
            "xtbrestart_qsh_charge_maxabs_vs_scf={:.16e}",
            max_abs_difference(qsh.iter().copied(), restart.shell_charge.iter().copied())?
        );
    }
    if wfn.qsh.len() > 1 {
        println!(
            "xtbrestart_qsh_spin_rms_vs_scf={:.16e}",
            rms_difference(
                wfn.qsh[1].iter().copied(),
                restart.shell_spin.iter().copied()
            )?
        );
        println!(
            "xtbrestart_qsh_spin_maxabs_vs_scf={:.16e}",
            max_abs_difference(
                wfn.qsh[1].iter().copied(),
                restart.shell_spin.iter().copied()
            )?
        );
    }

    for (ispin, density) in restart.density.iter().enumerate() {
        print_matrix_stats(&format!("xtbrestart_density_spin{ispin}"), density);
    }
    let adapted_density = adapt_restart_density_to_wavefunction_spin(restart, wfn)?;
    if let Some(first) = adapted_density.first() {
        if first.dim() == (calc.nao(), calc.nao()) {
            print_one_electron_energy("xtbrestart_density", prepared_components, &adapted_density)?;
            let restart_wfn =
                build_restart_wavefunction_for_component_eval(restart, wfn, &adapted_density)?;
            print_xtbrestart_component_energy(
                structure,
                prepared_components,
                &restart_wfn,
                overlap,
            )?;
            if trace_xtbrestart_fixed_point {
                if let (Some(overlap), Some(hamiltonian)) = (overlap, hamiltonian) {
                    print_xtbrestart_fixed_point_residual(&adapted_density, overlap, hamiltonian)?;
                } else {
                    println!("xtbrestart_fixed_point_residual_skipped=no_overlap_or_hamiltonian_matrix_available");
                }
            }
            if trace_kfock_audit {
                if let Some(overlap) = overlap {
                    print_xtbrestart_recovered_kfock_audit(
                        structure,
                        &prepared_components.h0_basis,
                        &restart_wfn,
                        overlap,
                    )?;
                } else {
                    println!(
                        "xtbrestart_recovered_kfock_audit_skipped=no_overlap_matrix_available"
                    );
                }
            }
        } else {
            println!(
                "xtbrestart_one_electron_skipped=restart_density_shape_{:?}_does_not_match_calc_nao_{}",
                first.dim(),
                calc.nao()
            );
            println!(
                "xtbrestart_component_eval_skipped=restart_density_shape_{:?}_does_not_match_calc_nao_{}",
                first.dim(),
                calc.nao()
            );
        }
    }

    Ok(())
}

fn build_restart_wavefunction_for_component_eval(
    restart: &XtbRestart,
    template: &Wavefunction,
    adapted_density: &[Array2<Real>],
) -> Result<Wavefunction> {
    let mut out = template.clone();
    out.density = adapted_density.to_vec();

    if out.qsh.is_empty() || out.qat.is_empty() {
        return Err(anyhow::anyhow!(
            "wavefunction template has no shell/atom charge channel"
        ));
    }
    if restart.shell_charge.len() != out.qsh[0].len() {
        return Err(anyhow::anyhow!(
            "xtbrestart shell charge length {} does not match wavefunction shell count {}",
            restart.shell_charge.len(),
            out.qsh[0].len()
        ));
    }
    out.qsh[0] = Array1::from_vec(restart.shell_charge.clone());
    out.qat[0] =
        shell_to_atom_channel(&out.shell_to_atom, &restart.shell_charge, out.qat[0].len())?;

    if out.qsh.len() > 1 {
        if restart.shell_spin.len() != out.qsh[1].len() {
            return Err(anyhow::anyhow!(
                "xtbrestart shell spin length {} does not match wavefunction shell count {}",
                restart.shell_spin.len(),
                out.qsh[1].len()
            ));
        }
        out.qsh[1] = Array1::from_vec(restart.shell_spin.clone());
        out.qat[1] =
            shell_to_atom_channel(&out.shell_to_atom, &restart.shell_spin, out.qat[1].len())?;
    }

    Ok(out)
}

fn shell_to_atom_channel(
    shell_to_atom: &[usize],
    shell_values: &[Real],
    natoms: usize,
) -> Result<Array1<Real>> {
    if shell_to_atom.len() != shell_values.len() {
        return Err(anyhow::anyhow!(
            "shell-to-atom map length {} does not match shell vector length {}",
            shell_to_atom.len(),
            shell_values.len()
        ));
    }
    let mut out = Array1::zeros(natoms);
    for (ish, &iat) in shell_to_atom.iter().enumerate() {
        if iat >= natoms {
            return Err(anyhow::anyhow!(
                "shell {ish} maps to atom {iat}, outside atom count {natoms}"
            ));
        }
        out[iat] += shell_values[ish];
    }
    Ok(out)
}

fn print_xtbrestart_component_energy(
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    restart_wfn: &Wavefunction,
    overlap: Option<&Array2<Real>>,
) -> Result<()> {
    let basis = &prepared_components.h0_basis;
    let coordination_numbers = prepared_components
        .state
        .coordination_numbers()
        .internal()
        .to_vec();

    let mut shell_tb =
        GxtbShellTbRuntime::from_gxtb_tables(structure, basis, &coordination_numbers)?;
    let shell_tb_energy = shell_tb.energy(basis, restart_wfn)?;
    println!(
        "xtbrestart_component_shell_tb1_onsite_hartree={:.16e}",
        shell_tb_energy.first_order_onsite
    );
    println!(
        "xtbrestart_component_shell_tb1_offsite_hartree={:.16e}",
        shell_tb_energy.first_order_offsite
    );
    println!(
        "xtbrestart_component_shell_tb2_hartree={:.16e}",
        shell_tb_energy.second_order
    );
    println!(
        "xtbrestart_component_shell_tb3_hartree={:.16e}",
        shell_tb_energy.third_order
    );
    println!(
        "xtbrestart_component_shell_tb4_hartree={:.16e}",
        shell_tb_energy.fourth_order
    );
    println!(
        "xtbrestart_component_shell_tb_total_hartree={:.16e}",
        shell_tb_energy.total
    );

    let spin = GxtbSpinPolarization::from_gxtb_tables(structure, basis)?;
    let spin_energy = spin.energy(restart_wfn)?;
    println!("xtbrestart_component_spin_hartree={:.16e}", spin_energy);

    if let Some(overlap) = overlap {
        let mut dense_exchange =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?;
        let exchange_energy = dense_exchange.component_energy_for_density(
            structure,
            basis,
            overlap,
            &restart_wfn.density,
            restart_wfn.nspin,
        )?;
        println!(
            "xtbrestart_component_exchange_mfx_hartree={:.16e}",
            exchange_energy.mfx
        );
        println!(
            "xtbrestart_component_exchange_ofx_hartree={:.16e}",
            exchange_energy.ofx
        );
        println!(
            "xtbrestart_component_exchange_recovered_kfock_hadamard_hartree={:.16e}",
            exchange_energy.recovered_kfock_hadamard
        );
        println!(
            "xtbrestart_component_exchange_total_hartree={:.16e}",
            exchange_energy.total
        );
        let one_electron_total = restart_wfn
            .density
            .iter()
            .map(|density| {
                prepared_components
                    .one_electron
                    .energy(density.view())
                    .map(|energy| energy.total)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .sum::<Real>();
        println!(
            "xtbrestart_component_known_electronic_total_hartree={:.16e}",
            one_electron_total + shell_tb_energy.total + spin_energy + exchange_energy.total
        );
    } else {
        println!("xtbrestart_component_exchange_skipped=no_overlap_matrix_available");
        let one_electron_total = restart_wfn
            .density
            .iter()
            .map(|density| {
                prepared_components
                    .one_electron
                    .energy(density.view())
                    .map(|energy| energy.total)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .sum::<Real>();
        println!(
            "xtbrestart_component_known_electronic_total_hartree={:.16e}",
            one_electron_total + shell_tb_energy.total + spin_energy
        );
    }

    Ok(())
}

fn print_xtbrestart_fixed_point_residual(
    densities: &[Array2<Real>],
    overlap: &Array2<Real>,
    hamiltonian: &[Array2<Real>],
) -> Result<()> {
    let nspin = densities.len().min(hamiltonian.len());
    if nspin == 0 {
        println!("xtbrestart_fixed_point_residual_skipped=no_common_density_hamiltonian_channel");
        return Ok(());
    }

    println!("xtbrestart_fixed_point_residual_channels={nspin}");
    println!("xtbrestart_fixed_point_residual_form=F_P_S_minus_S_P_F");
    for ispin in 0..nspin {
        let density = &densities[ispin];
        let fock = &hamiltonian[ispin];
        if density.dim() != overlap.dim() || fock.dim() != overlap.dim() {
            println!(
                "xtbrestart_fixed_point_residual_spin{ispin}_skipped=density_shape_{:?}_fock_shape_{:?}_overlap_shape_{:?}",
                density.dim(),
                fock.dim(),
                overlap.dim()
            );
            continue;
        }

        let fps = fock.dot(density).dot(overlap);
        let spf = overlap.dot(density).dot(fock);
        let residual = fps - spf;
        print_matrix_stats(
            &format!("xtbrestart_fixed_point_residual_spin{ispin}"),
            &residual,
        );
    }

    Ok(())
}

fn print_xtbrestart_recovered_kfock_audit(
    structure: &Structure,
    basis: &tblite::basis::BasisSet,
    restart_wfn: &Wavefunction,
    overlap: &Array2<Real>,
) -> Result<()> {
    if overlap.dim() != (basis.nao, basis.nao) {
        return Err(anyhow::anyhow!(
            "g-xTB recovered get_kfock audit overlap shape {:?} does not match basis nao {}",
            overlap.dim(),
            basis.nao
        ));
    }

    let scale_fields = GxtbKfockCluster1ScaleFields::from_gxtb_tables(structure, basis)?;
    let atom_shell_charge_exchange = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
    let shell_scale =
        shell_pair_geometric_scale_from_atom_shell_descriptor(basis, &atom_shell_charge_exchange)?;
    println!("xtbrestart_recovered_kfock_audit_scale_source=pg_fock_kq_geometric_shell_pair_proxy");
    print_matrix_stats("xtbrestart_recovered_kfock_shell_scale", &shell_scale);
    print_matrix_stats(
        "xtbrestart_recovered_kfock_bocorr_atom_scale",
        &scale_fields.atom_bond_order_damping_matrix,
    );

    for (ispin, density) in restart_wfn.density.iter().enumerate() {
        if density.dim() != (basis.nao, basis.nao) {
            println!(
                "xtbrestart_recovered_kfock_spin{ispin}_skipped=density_shape_{:?}_does_not_match_basis_nao_{}",
                density.dim(),
                basis.nao
            );
            continue;
        }

        let density_overlap_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
        let zero_dgemm_workspace_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
        let stage = gxtb_kfock_pre_stage_symmetric_factor(
            overlap.view(),
            density.view(),
            density_overlap_scratch.view(),
            density.view(),
            1,
            zero_dgemm_workspace_scratch.view(),
            basis,
            scale_fields.onsite_fock_exchange_tensor.view(),
        )?;

        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_overlap_line1468"),
            &stage.source_stage.density_overlap_after_line1468,
        );
        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_overlap_product"),
            &stage.source_stage.density_overlap_product,
        );
        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_zero_dgemm_workspace_line2524"),
            &stage.zero_dgemm_workspace_after_line2524,
        );
        print_vector_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_column_source"),
            stage
                .source_stage
                .onsite_fx_inputs
                .density_column_source
                .iter()
                .copied(),
        );
        print_vector_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_overlap_diagonal_source"),
            stage
                .source_stage
                .onsite_fx_inputs
                .density_overlap_diagonal_source
                .iter()
                .copied(),
        );
        print_vector_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_product_row_sum_source"),
            stage
                .source_stage
                .onsite_fx_inputs
                .product_row_sum_source
                .iter()
                .copied(),
        );

        let scale_inputs = scale_fields
            .cluster1_scale_inputs_from_recovered_literals(basis, shell_scale.view())?;
        let aliases = gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
            &stage,
            stage.source_stage.density_overlap_product.view(),
            density.view(),
        )?;
        let mut delta = Array2::<Real>::zeros((basis.nao, basis.nao));
        gxtb_kfock_hadamard_add_aliases(&mut delta, basis, aliases, &scale_inputs)?;
        let candidate_energy = 0.5 * hadamard_trace_local(delta.view(), density.view());

        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_candidate_fock_delta"),
            &delta,
        );
        println!(
            "xtbrestart_recovered_kfock_spin{ispin}_candidate_energy_hartree={:.16e}",
            candidate_energy
        );
        println!(
            "xtbrestart_recovered_kfock_spin{ispin}_candidate_note=kfock_candidate_gated: cluster2 uses product, cluster3 uses density until source windows are proven"
        );
    }

    Ok(())
}

fn shell_pair_geometric_scale_from_atom_shell_descriptor(
    basis: &tblite::basis::BasisSet,
    atom_shell: &Array2<Real>,
) -> Result<Array2<Real>> {
    let mut shell_scale = Array2::<Real>::zeros((basis.nsh, basis.nsh));
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let local_i = ish - basis.ish_at[iat];
        let scale_i = atom_shell[[local_i, iat]];
        for jsh in 0..basis.nsh {
            let jat = basis.sh2at[jsh];
            let local_j = jsh - basis.ish_at[jat];
            let scale_j = atom_shell[[local_j, jat]];
            if scale_i < 0.0 || scale_j < 0.0 {
                return Err(anyhow::anyhow!(
                    "g-xTB recovered get_kfock shell-scale proxy has negative input: shell {ish}={scale_i}, shell {jsh}={scale_j}"
                ));
            }
            shell_scale[[ish, jsh]] = (scale_i * scale_j).sqrt();
        }
    }
    Ok(shell_scale)
}

fn hadamard_trace_local(
    lhs: ndarray::ArrayView2<'_, Real>,
    rhs: ndarray::ArrayView2<'_, Real>,
) -> Real {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(left, right)| left * right)
        .sum()
}

fn adapt_restart_density_to_wavefunction_spin(
    restart: &XtbRestart,
    wfn: &Wavefunction,
) -> Result<Vec<Array2<Real>>> {
    if restart.density.is_empty() {
        return Ok(Vec::new());
    }
    if wfn.nspin == restart.density.len() {
        return Ok(restart.density.clone());
    }
    if wfn.nspin == 1 {
        let shape = restart.density[0].dim();
        let mut total = Array2::<Real>::zeros(shape);
        for density in restart.density.iter() {
            if density.dim() != shape {
                return Err(anyhow::anyhow!(
                    "xtbrestart density spin-channel shapes differ: {:?} vs {:?}",
                    density.dim(),
                    shape
                ));
            }
            total += density;
        }
        return Ok(vec![total]);
    }
    Err(anyhow::anyhow!(
        "cannot adapt {} xtbrestart density spin channels to Rust wavefunction nspin={}",
        restart.density.len(),
        wfn.nspin
    ))
}

fn print_one_electron_energy(
    label: &str,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<()> {
    let mut e_eht = 0.0;
    let mut e_acp = 0.0;
    let mut total = 0.0;
    for channel in density {
        let energy = prepared_components.one_electron.energy(channel.view())?;
        e_eht += energy.e_eht;
        e_acp += energy.e_acp;
        total += energy.total;
    }
    println!("gxtb_one_electron_{label}_eht_hartree={:.16e}", e_eht);
    println!("gxtb_one_electron_{label}_acp_hartree={:.16e}", e_acp);
    println!("gxtb_one_electron_{label}_total_hartree={:.16e}", total);
    Ok(())
}

fn rms_difference(
    lhs: impl IntoIterator<Item = Real>,
    rhs: impl IntoIterator<Item = Real>,
) -> Result<Real> {
    let pairs = lhs.into_iter().zip(rhs).collect::<Vec<_>>();
    if pairs.is_empty() {
        return Ok(0.0);
    }
    Ok((pairs
        .iter()
        .map(|(left, right)| {
            let delta = left - right;
            delta * delta
        })
        .sum::<Real>()
        / pairs.len() as Real)
        .sqrt())
}

fn max_abs_difference(
    lhs: impl IntoIterator<Item = Real>,
    rhs: impl IntoIterator<Item = Real>,
) -> Result<Real> {
    Ok(lhs
        .into_iter()
        .zip(rhs)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, |acc, value| if value > acc { value } else { acc }))
}

fn join(values: impl IntoIterator<Item = Real>) -> String {
    values
        .into_iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn join_limited(values: impl IntoIterator<Item = Real>, limit: usize) -> String {
    values
        .into_iter()
        .take(limit)
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn print_vector_stats(label: &str, values: impl IntoIterator<Item = Real>) {
    let values = values.into_iter().collect::<Vec<_>>();
    let count = values.len();
    let l2_norm = values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    let max_abs = values.iter().fold(
        0.0,
        |acc, value| {
            if value.abs() > acc {
                value.abs()
            } else {
                acc
            }
        },
    );
    println!("vector_{label}_count={count}");
    println!("vector_{label}_l2_norm={:.16e}", l2_norm);
    println!("vector_{label}_max_abs={:.16e}", max_abs);
    println!(
        "vector_{label}_head={}",
        join_limited(values.iter().copied(), 16)
    );
}

fn print_matrix_stats(label: &str, matrix: &Array2<Real>) {
    let (nrow, ncol) = matrix.dim();
    let frobenius = matrix
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    let max_abs = matrix.iter().fold(
        0.0,
        |acc, value| {
            if value.abs() > acc {
                value.abs()
            } else {
                acc
            }
        },
    );
    let trace = if nrow == ncol {
        (0..nrow).map(|idx| matrix[[idx, idx]]).sum::<Real>()
    } else {
        0.0
    };
    let diag_count = nrow.min(ncol);
    println!("matrix_{label}_shape={}x{}", nrow, ncol);
    println!("matrix_{label}_trace={:.16e}", trace);
    println!("matrix_{label}_frobenius={:.16e}", frobenius);
    println!("matrix_{label}_max_abs={:.16e}", max_abs);
    println!("matrix_{label}_diag_count={}", diag_count);
    println!(
        "matrix_{label}_diag_head={}",
        join_limited((0..diag_count).map(|idx| matrix[[idx, idx]]), 16)
    );
}

fn print_usage(program: &str) {
    eprintln!(
        "usage: {program} <geometry.xyz> [charge] [unpaired] [--trace-scf] [--trace-components] [--trace-matrices] [--trace-one-electron-matrices] [--trace-shell-tb-potentials] [--trace-exchange] [--trace-kfock-audit] [--trace-xtbrestart-fixed-point] [--trace-spin] [--strict-coulomb-boundary] [--start-from-xtbrestart] [--xtbrestart <path>]"
    );
}
