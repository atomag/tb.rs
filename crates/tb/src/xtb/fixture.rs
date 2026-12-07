//! Single-point fixture generation for parity tests.
//!
//! This module runs the real `xtb_singlepoint` path and captures the
//! resulting state in a serde-friendly structure that parity tests can
//! persist and compare directly.

use std::io::{self, Write};
use std::path::Path;

use crate::container::ContainerCache;
use crate::disp::d4::{D4DebugState, D4Dispersion, D4QMod, RationalDampingParameters};
use crate::disp::DispersionCorrection;
use crate::electronic::{get_molecular_dipole_moment, ElectronicState};
use crate::error::{Error, Result};
use crate::scf::{InitialGuess, ScfEigensolver};
use crate::xtb::common::PreparedXtbSystem;
use crate::xtb::gfn2::Gfn2System;
use crate::xtb::gxtb::{GxtbSystem, ResponseLevel};
use crate::xtb::singlepoint::{xtb_singlepoint, AtomEnergyMode, ScfOptions, SinglepointOutput};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, FileType, PeriodicBoundary, Structure};
use ndarray::{Array1, Array2};

const KELVIN_TO_HARTREE: Real = 3.166_808_578_545_117e-6;

/// xTB method used for fixture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FixtureMethod {
    Gfn2,
    Gxtb,
}

/// Initial guess used for fixture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FixtureGuess {
    Sad,
    Eeq,
    Ceh,
}

/// Dispersion setup used for fixture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FixtureDispersion {
    Default,
    None,
    D4,
    D4S,
}

/// Input geometry format used for fixture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FixtureInputFormat {
    Auto,
    Xyz,
    Coord,
    Sdf,
    Poscar,
}

/// Input coordinate unit used for fixture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FixtureInputUnit {
    Angstrom,
    Bohr,
}

/// Runtime options for fixture generation.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SinglepointFixtureRequest {
    pub method: FixtureMethod,
    pub dispersion: FixtureDispersion,
    pub input_format: FixtureInputFormat,
    pub input_unit: FixtureInputUnit,
    pub charge: i32,
    pub unpaired: usize,
    pub spin_polarized: bool,
    pub solver: ScfEigensolver,
    pub max_iterations: Option<usize>,
    pub accuracy: Option<Real>,
    pub electronic_temperature_kelvin: Option<Real>,
    pub guess: FixtureGuess,
    pub compute_gradient: bool,
    pub dump_d4_state: bool,
    pub d4_override_charges: Option<Vec<Real>>,
}

impl Default for SinglepointFixtureRequest {
    fn default() -> Self {
        Self {
            method: FixtureMethod::Gfn2,
            dispersion: FixtureDispersion::Default,
            input_format: FixtureInputFormat::Auto,
            input_unit: FixtureInputUnit::Angstrom,
            charge: 0,
            unpaired: 0,
            spin_polarized: false,
            solver: ScfEigensolver::default(),
            max_iterations: None,
            accuracy: None,
            electronic_temperature_kelvin: None,
            guess: FixtureGuess::Sad,
            compute_gradient: true,
            dump_d4_state: false,
            d4_override_charges: None,
        }
    }
}

/// Row-major matrix payload for fixture serialization.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MatrixFixture {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Real>,
}

/// Geometry and electronic-state snapshot used for a fixture.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StructureFixture {
    pub natoms: usize,
    pub atomic_numbers: Vec<u8>,
    pub symbols: Vec<String>,
    pub positions_bohr: MatrixFixture,
    pub lattice_bohr: Option<MatrixFixture>,
    pub periodic: String,
    pub total_charge: Real,
    pub num_unpaired: usize,
}

/// Single-point result payload.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SinglepointResultFixture {
    pub energy: Real,
    pub scf_energy: Real,
    pub classical_energy: Real,
    pub converged: bool,
    pub iterations: usize,
    pub gradient: Option<MatrixFixture>,
    pub stress: Option<MatrixFixture>,
}

/// Frontier-orbital snapshot for a spin channel.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierFixture {
    pub spin: usize,
    pub homo: Option<usize>,
    pub lumo: Option<usize>,
    pub homo_energy: Real,
    pub lumo_energy: Real,
    pub homo_occupation: Real,
    pub lumo_occupation: Real,
    pub gap: Real,
}

/// Final wavefunction-derived state used by parity checks.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FinalStateFixture {
    pub nspin: usize,
    pub natoms: usize,
    pub nao: usize,
    pub qat_charge: Vec<Real>,
    pub qat_spin: Vec<Real>,
    pub qat_charge_norm: Real,
    pub qat_spin_norm: Real,
    pub dipole_bohr_e: [Real; 3],
    pub dipole_norm: Real,
    pub frontiers: Vec<FrontierFixture>,
}

/// Raw SCC D4 debug state for parity checks.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct D4StateFixture {
    pub q: Vec<Real>,
    pub gwvec: MatrixFixture,
    pub gwdcn: MatrixFixture,
    pub dgwdq: MatrixFixture,
    pub c6: MatrixFixture,
    pub dc6dcn: MatrixFixture,
    pub dc6dq: MatrixFixture,
    pub vvec: MatrixFixture,
    pub vvec_eff: MatrixFixture,
    pub vat: Vec<Real>,
    pub pair_gradient: MatrixFixture,
    pub pair_sigma: MatrixFixture,
    pub dedcn: Vec<Real>,
    pub chain_gradient: MatrixFixture,
    pub chain_sigma: MatrixFixture,
}

/// Top-level parity fixture generated from the translated `tblite` runtime.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SinglepointFixture {
    pub input_path: Option<String>,
    pub request: SinglepointFixtureRequest,
    pub structure: StructureFixture,
    pub result: SinglepointResultFixture,
    pub final_state: FinalStateFixture,
    pub d4_state: Option<D4StateFixture>,
}

impl SinglepointFixture {
    /// Render the historical key-value output expected by existing parity tooling.
    pub fn write_parity_text<W: Write>(&self, mut writer: W) -> io::Result<()> {
        writeln!(writer, "total_energy_ha={:.16}", self.result.energy)?;
        writeln!(writer, "scf_energy_ha={:.16}", self.result.scf_energy)?;
        writeln!(
            writer,
            "classical_energy_ha={:.16}",
            self.result.classical_energy
        )?;
        writeln!(writer, "converged={}", self.result.converged)?;
        writeln!(writer, "iterations={}", self.result.iterations)?;
        write_parity_matrix(&mut writer, "gradient", self.result.gradient.as_ref())?;
        write_parity_matrix(&mut writer, "stress", self.result.stress.as_ref())?;
        write_parity_final_state(&mut writer, &self.final_state)?;
        if let Some(d4_state) = &self.d4_state {
            write_parity_d4_state(&mut writer, d4_state)?;
        }
        Ok(())
    }
}

/// Run a single-point calculation and render the legacy parity key/value output
/// directly, avoiding full fixture assembly when only the text format is needed.
pub fn write_singlepoint_parity_text<W: Write>(
    structure: &Structure,
    request: &SinglepointFixtureRequest,
    mut writer: W,
) -> Result<()> {
    let system = build_system(structure, request)?;
    let settings = ScfOptions {
        compute_gradient: request.compute_gradient,
        initial_guess: Some(map_initial_guess(request.guess)),
        eigensolver: request.solver,
        max_iter: request
            .max_iterations
            .unwrap_or(ScfOptions::default().max_iter),
        energy_tolerance: 1.0e-6 * request.accuracy.unwrap_or(1.0),
        density_tolerance: 2.0e-5 * request.accuracy.unwrap_or(1.0),
        integral_cutoff: request
            .accuracy
            .unwrap_or(ScfOptions::default().integral_cutoff),
        electronic_temperature: map_electronic_temperature(request),
        atom_energy_mode: AtomEnergyMode::Atomwise,
        ..ScfOptions::default()
    };
    let (result, wfn) = run_fixture_singlepoint(&system, structure, settings)?;

    writeln!(writer, "total_energy_ha={:.16}", result.energy)?;
    writeln!(writer, "scf_energy_ha={:.16}", result.scf_energy)?;
    writeln!(
        writer,
        "classical_energy_ha={:.16}",
        result.classical_energy
    )?;
    writeln!(writer, "converged={}", result.converged)?;
    writeln!(writer, "iterations={}", result.iterations)?;
    write_parity_array2(&mut writer, "gradient", result.gradient.as_ref())?;
    write_parity_array2(&mut writer, "stress", result.stress.as_ref())?;
    write_parity_final_state_from_wfn(&mut writer, structure, &wfn)?;

    if request.dump_d4_state {
        let d4_state = build_d4_state_fixture(structure, request, &wfn)?;
        write_parity_d4_state(&mut writer, &d4_state)?;
    }

    Ok(())
}

/// Load a structure from disk and write the legacy parity key/value output
/// directly without materializing the full fixture payload.
pub fn write_singlepoint_parity_text_from_file<W: Write>(
    path: &Path,
    request: &SinglepointFixtureRequest,
    writer: W,
) -> Result<()> {
    let mut structure = read_structure_for_request(path, request)?;
    apply_electronic_state(&mut structure, request.charge, request.unpaired);
    write_singlepoint_parity_text(&structure, request, writer)
}

/// Generate a parity fixture from an in-memory structure.
pub fn generate_singlepoint_fixture(
    structure: &Structure,
    request: &SinglepointFixtureRequest,
) -> Result<SinglepointFixture> {
    let system = build_system(structure, request)?;
    let settings = ScfOptions {
        compute_gradient: request.compute_gradient,
        initial_guess: Some(map_initial_guess(request.guess)),
        eigensolver: request.solver,
        max_iter: request
            .max_iterations
            .unwrap_or(ScfOptions::default().max_iter),
        energy_tolerance: 1.0e-6 * request.accuracy.unwrap_or(1.0),
        density_tolerance: 2.0e-5 * request.accuracy.unwrap_or(1.0),
        integral_cutoff: request
            .accuracy
            .unwrap_or(ScfOptions::default().integral_cutoff),
        electronic_temperature: map_electronic_temperature(request),
        atom_energy_mode: AtomEnergyMode::Atomwise,
        ..ScfOptions::default()
    };
    let (result, wfn) = run_fixture_singlepoint(&system, structure, settings)?;

    Ok(SinglepointFixture {
        input_path: None,
        request: request.clone(),
        structure: build_structure_fixture(structure),
        result: build_result_fixture(&result),
        final_state: build_final_state_fixture(structure, &wfn)?,
        d4_state: if request.dump_d4_state {
            Some(build_d4_state_fixture(structure, request, &wfn)?)
        } else {
            None
        },
    })
}

/// Load a structure from disk and generate a parity fixture.
pub fn generate_singlepoint_fixture_from_file(
    path: &Path,
    request: &SinglepointFixtureRequest,
) -> Result<SinglepointFixture> {
    let mut structure = read_structure_for_request(path, request)?;
    apply_electronic_state(&mut structure, request.charge, request.unpaired);
    let mut fixture = generate_singlepoint_fixture(&structure, request)?;
    fixture.input_path = Some(path.display().to_string());
    Ok(fixture)
}

#[cfg(feature = "fixture-json")]
/// Persist a fixture as pretty-printed JSON.
pub fn write_singlepoint_fixture_json(path: &Path, fixture: &SinglepointFixture) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(writer, fixture).map_err(|err| {
        Error::External(format!(
            "failed to write fixture JSON {}: {err}",
            path.display()
        ))
    })
}

#[cfg(feature = "fixture-json")]
/// Load a fixture from JSON.
pub fn read_singlepoint_fixture_json(path: &Path) -> Result<SinglepointFixture> {
    let file = std::fs::File::open(path)?;
    let reader = std::io::BufReader::new(file);
    serde_json::from_reader(reader).map_err(|err| {
        Error::External(format!(
            "failed to read fixture JSON {}: {err}",
            path.display()
        ))
    })
}

fn apply_electronic_state(structure: &mut Structure, charge: i32, unpaired: usize) {
    structure.total_charge = charge as Real;
    structure.num_unpaired = unpaired;
}

fn read_structure_for_request(
    path: &Path,
    request: &SinglepointFixtureRequest,
) -> Result<Structure> {
    Ok(read_structure(
        path,
        map_input_format(request.input_format),
        map_input_unit(request.input_unit),
    )?)
}

fn map_input_format(format: FixtureInputFormat) -> Option<FileType> {
    match format {
        FixtureInputFormat::Auto => None,
        FixtureInputFormat::Xyz => Some(FileType::Xyz),
        FixtureInputFormat::Coord => Some(FileType::Turbomole),
        FixtureInputFormat::Sdf => Some(FileType::Sdf),
        FixtureInputFormat::Poscar => Some(FileType::Poscar),
    }
}

fn map_input_unit(unit: FixtureInputUnit) -> CoordinateUnit {
    match unit {
        FixtureInputUnit::Angstrom => CoordinateUnit::Angstrom,
        FixtureInputUnit::Bohr => CoordinateUnit::Bohr,
    }
}

fn map_electronic_temperature(
    request: &SinglepointFixtureRequest,
) -> crate::xtb::singlepoint::ElectronicTemperature {
    request.electronic_temperature_kelvin.map_or(
        crate::xtb::singlepoint::ElectronicTemperature::MethodDefault,
        |temperature| {
            crate::xtb::singlepoint::ElectronicTemperature::Explicit(
                temperature * KELVIN_TO_HARTREE,
            )
        },
    )
}

enum FixtureSystem {
    Gfn2(Gfn2System),
    Gxtb(GxtbSystem),
}

impl FixtureSystem {
    fn set_dispersion(&mut self, dispersion: DispersionCorrection) {
        match self {
            Self::Gfn2(system) => system.dispersion = dispersion,
            Self::Gxtb(system) => system.dispersion = dispersion,
        }
    }

    fn set_max_iterations(&mut self, max_iterations: usize) {
        match self {
            Self::Gfn2(system) => system.max_iter = max_iterations,
            Self::Gxtb(system) => system.max_iter = max_iterations,
        }
    }

    fn enable_spin_polarization(&mut self, structure: &Structure) {
        match self {
            Self::Gfn2(system) => system.enable_spin_polarization(structure),
            Self::Gxtb(system) => system.enable_spin_polarization(structure),
        }
    }
}

fn build_system(
    structure: &Structure,
    request: &SinglepointFixtureRequest,
) -> Result<FixtureSystem> {
    let mut system = match request.method {
        FixtureMethod::Gfn2 => FixtureSystem::Gfn2(Gfn2System::new(structure)?),
        FixtureMethod::Gxtb => FixtureSystem::Gxtb(GxtbSystem::new(
            structure,
            ResponseLevel::for_nuclear_derivatives(request.compute_gradient),
        )?),
    };

    let dispersion = match request.dispersion {
        FixtureDispersion::Default => None,
        FixtureDispersion::None => Some(DispersionCorrection::None),
        FixtureDispersion::D4 => Some(D4Dispersion::from_gfn2(structure).into()),
        FixtureDispersion::D4S => Some(
            D4Dispersion::smooth(
                structure,
                RationalDampingParameters {
                    s6: 1.0,
                    s8: 2.7,
                    s9: 5.0,
                    a1: 0.52,
                    a2: 5.0,
                    alp: 16.0,
                },
                D4QMod::Gfn2,
            )
            .into(),
        ),
    };
    if let Some(dispersion) = dispersion {
        system.set_dispersion(dispersion);
    }
    if let Some(max_iterations) = request.max_iterations {
        system.set_max_iterations(max_iterations);
    }
    if request.spin_polarized {
        system.enable_spin_polarization(structure);
    }
    Ok(system)
}

fn run_fixture_singlepoint(
    system: &FixtureSystem,
    structure: &Structure,
    settings: ScfOptions,
) -> Result<(SinglepointOutput, ElectronicState)> {
    match system {
        FixtureSystem::Gfn2(system) => {
            run_concrete_fixture_singlepoint(system, structure, settings)
        }
        FixtureSystem::Gxtb(system) => {
            run_concrete_fixture_singlepoint(system, structure, settings)
        }
    }
}

fn run_concrete_fixture_singlepoint<S: PreparedXtbSystem>(
    system: &S,
    structure: &Structure,
    settings: ScfOptions,
) -> Result<(SinglepointOutput, ElectronicState)> {
    let mut state = ElectronicState::new(system.basis(), structure)?;
    let result = xtb_singlepoint(structure, system, &mut state, settings.clone())?;
    // Fixtures record LUMO energies; range-I g-xTB SCF solves only occupied orbitals.
    if state.has_unsolved_orbitals() {
        let ledger = crate::xtb::singlepoint::xtb_gxtb_fixed_density_full_ledger(
            structure, system, &state, settings,
        )?;
        let focks = ledger.matrices.hamiltonian.ok_or_else(|| {
            Error::Numerical("fixture orbital completion has no physical Fock".into())
        })?;
        state.complete_orbitals(&focks, &ledger.matrices.overlap)?;
    }
    Ok((result, state))
}

fn map_initial_guess(guess: FixtureGuess) -> InitialGuess {
    match guess {
        FixtureGuess::Sad => InitialGuess::Sad,
        FixtureGuess::Eeq => InitialGuess::Eeq,
        FixtureGuess::Ceh => InitialGuess::Ceh,
    }
}

fn build_structure_fixture(structure: &Structure) -> StructureFixture {
    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number())
        .collect::<Vec<_>>();
    let symbols = structure
        .elements
        .iter()
        .map(|element| element.symbol().to_string())
        .collect::<Vec<_>>();
    let positions_bohr = matrix_fixture_from_rows(
        structure.natoms,
        3,
        structure
            .positions
            .iter()
            .flat_map(|pos| [pos.x, pos.y, pos.z]),
    );
    let lattice_bohr = structure.lattice.as_ref().map(|lattice| {
        let mut data = Vec::with_capacity(9);
        for row in 0..3 {
            for col in 0..3 {
                data.push(lattice.vectors[(row, col)]);
            }
        }
        MatrixFixture {
            rows: 3,
            cols: 3,
            data,
        }
    });

    StructureFixture {
        natoms: structure.natoms,
        atomic_numbers,
        symbols,
        positions_bohr,
        lattice_bohr,
        periodic: periodic_boundary_label(structure.periodic).to_string(),
        total_charge: structure.total_charge,
        num_unpaired: structure.num_unpaired,
    }
}

fn build_result_fixture(result: &SinglepointOutput) -> SinglepointResultFixture {
    SinglepointResultFixture {
        energy: result.energy,
        scf_energy: result.scf_energy,
        classical_energy: result.classical_energy,
        converged: result.converged,
        iterations: result.iterations,
        gradient: result.gradient.as_ref().map(matrix_fixture_from_array2),
        stress: result.stress.as_ref().map(matrix_fixture_from_array2),
    }
}

fn build_final_state_fixture(
    structure: &Structure,
    wfn: &ElectronicState,
) -> Result<FinalStateFixture> {
    let nat = structure.natoms;
    let positions = Array2::from_shape_vec(
        (nat, 3),
        structure
            .positions
            .iter()
            .flat_map(|pos| [pos.x, pos.y, pos.z])
            .collect(),
    )?;
    let qat_charge = wfn
        .qat
        .first()
        .cloned()
        .unwrap_or_else(|| Array1::zeros(nat));
    let qat_spin = if wfn.qat.len() > 1 {
        wfn.qat[1].clone()
    } else {
        Array1::zeros(nat)
    };
    let dpat_charge = wfn
        .dpat
        .first()
        .cloned()
        .unwrap_or_else(|| Array2::zeros((3, nat)));
    let dipole = get_molecular_dipole_moment(&qat_charge, &positions, &dpat_charge);

    let mut frontiers = Vec::new();
    for ispin in 0..wfn.nspin.min(wfn.emo.len()).min(wfn.focc.len()) {
        let (homo, lumo) = frontier_indices(&wfn.focc[ispin]);
        let homo_energy = homo
            .and_then(|idx| wfn.emo[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let lumo_energy = lumo
            .and_then(|idx| wfn.emo[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let homo_occupation = homo
            .and_then(|idx| wfn.focc[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let lumo_occupation = lumo
            .and_then(|idx| wfn.focc[ispin].get(idx).copied())
            .unwrap_or(0.0);
        frontiers.push(FrontierFixture {
            spin: ispin,
            homo,
            lumo,
            homo_energy,
            lumo_energy,
            homo_occupation,
            lumo_occupation,
            gap: if homo.is_some() && lumo.is_some() {
                lumo_energy - homo_energy
            } else {
                0.0
            },
        });
    }

    Ok(FinalStateFixture {
        nspin: wfn.nspin,
        natoms: nat,
        nao: wfn.emo.first().map(|values| values.len()).unwrap_or(0),
        qat_charge: qat_charge.to_vec(),
        qat_spin: qat_spin.to_vec(),
        qat_charge_norm: vector_norm_array(&qat_charge),
        qat_spin_norm: vector_norm_array(&qat_spin),
        dipole_bohr_e: [dipole[0], dipole[1], dipole[2]],
        dipole_norm: dipole
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt(),
        frontiers,
    })
}

fn build_d4_state_fixture(
    structure: &Structure,
    request: &SinglepointFixtureRequest,
    wfn: &ElectronicState,
) -> Result<D4StateFixture> {
    let d4 = match request.dispersion {
        FixtureDispersion::Default => match request.method {
            FixtureMethod::Gfn2 => D4Dispersion::from_gfn2(structure),
            FixtureMethod::Gxtb => D4Dispersion::from_gxtb(structure),
        },
        FixtureDispersion::D4 => D4Dispersion::from_gfn2(structure),
        FixtureDispersion::D4S => D4Dispersion::smooth(
            structure,
            RationalDampingParameters {
                s6: 1.0,
                s8: 2.7,
                s9: 5.0,
                a1: 0.52,
                a2: 5.0,
                alp: 16.0,
            },
            D4QMod::Gfn2,
        ),
        FixtureDispersion::None => {
            return Err(Error::InvalidInput(
                "cannot dump D4 state when dispersion is disabled".to_string(),
            ));
        }
    };
    let q = if let Some(values) = &request.d4_override_charges {
        if values.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "D4 override charge count mismatch: got {}, expected {}",
                values.len(),
                structure.natoms
            )));
        }
        Array1::from_vec(values.clone())
    } else {
        wfn.qat
            .first()
            .cloned()
            .unwrap_or_else(|| Array1::zeros(structure.natoms))
    };
    let mut cache = ContainerCache::new();
    let state = d4.debug_state_from_charge(structure, &mut cache, &q)?;
    Ok(build_d4_state_fixture_from_debug_state(state))
}

fn build_d4_state_fixture_from_debug_state(state: D4DebugState) -> D4StateFixture {
    D4StateFixture {
        q: state.q.to_vec(),
        gwvec: matrix_fixture_from_array2(&state.gwvec),
        gwdcn: matrix_fixture_from_array2(&state.gwdcn),
        dgwdq: matrix_fixture_from_array2(&state.dgwdq),
        c6: matrix_fixture_from_array2(&state.c6),
        dc6dcn: matrix_fixture_from_array2(&state.dc6dcn),
        dc6dq: matrix_fixture_from_array2(&state.dc6dq),
        vvec: matrix_fixture_from_array2(&state.vvec),
        vvec_eff: matrix_fixture_from_array2(&state.vvec_eff),
        vat: state.vat.to_vec(),
        pair_gradient: matrix_fixture_from_array2(&state.pair_gradient),
        pair_sigma: matrix_fixture_from_array2(&state.pair_sigma),
        dedcn: state.dedcn.to_vec(),
        chain_gradient: matrix_fixture_from_array2(&state.chain_gradient),
        chain_sigma: matrix_fixture_from_array2(&state.chain_sigma),
    }
}

fn matrix_fixture_from_array2(matrix: &Array2<Real>) -> MatrixFixture {
    MatrixFixture {
        rows: matrix.nrows(),
        cols: matrix.ncols(),
        data: matrix.iter().copied().collect(),
    }
}

fn matrix_fixture_from_rows<I>(rows: usize, cols: usize, data: I) -> MatrixFixture
where
    I: IntoIterator<Item = Real>,
{
    MatrixFixture {
        rows,
        cols,
        data: data.into_iter().collect(),
    }
}

fn write_parity_array2<W: Write>(
    writer: &mut W,
    name: &str,
    matrix: Option<&Array2<Real>>,
) -> io::Result<()> {
    let Some(matrix) = matrix else {
        writeln!(writer, "{name}_rows=0")?;
        writeln!(writer, "{name}_cols=0")?;
        writeln!(writer, "{name}_data=")?;
        return Ok(());
    };

    let data = matrix
        .iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",");
    writeln!(writer, "{name}_rows={}", matrix.nrows())?;
    writeln!(writer, "{name}_cols={}", matrix.ncols())?;
    writeln!(writer, "{name}_data={data}")?;
    Ok(())
}

fn periodic_boundary_label(periodic: PeriodicBoundary) -> &'static str {
    match periodic {
        PeriodicBoundary::None => "none",
        PeriodicBoundary::Chain => "chain",
        PeriodicBoundary::Slab => "slab",
        PeriodicBoundary::Bulk => "bulk",
    }
}

fn write_parity_matrix<W: Write>(
    writer: &mut W,
    name: &str,
    matrix: Option<&MatrixFixture>,
) -> io::Result<()> {
    let Some(matrix) = matrix else {
        writeln!(writer, "{name}_rows=0")?;
        writeln!(writer, "{name}_cols=0")?;
        writeln!(writer, "{name}_data=")?;
        return Ok(());
    };

    let data = matrix
        .data
        .iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",");
    writeln!(writer, "{name}_rows={}", matrix.rows)?;
    writeln!(writer, "{name}_cols={}", matrix.cols)?;
    writeln!(writer, "{name}_data={data}")?;
    Ok(())
}

fn write_parity_final_state<W: Write>(
    writer: &mut W,
    final_state: &FinalStateFixture,
) -> io::Result<()> {
    writeln!(
        writer,
        "DBG_FINAL_STATE nspin={} nat={} nao={} qat_charge_norm={:.16e} qat_spin_norm={:.16e} dipole_norm={:.16e} dipx={:.16e} dipy={:.16e} dipz={:.16e}",
        final_state.nspin,
        final_state.natoms,
        final_state.nao,
        final_state.qat_charge_norm,
        final_state.qat_spin_norm,
        final_state.dipole_norm,
        final_state.dipole_bohr_e[0],
        final_state.dipole_bohr_e[1],
        final_state.dipole_bohr_e[2],
    )?;
    write_parity_debug_vector(writer, "DBG_FINAL_QAT", "charge", &final_state.qat_charge)?;
    write_parity_debug_vector(writer, "DBG_FINAL_QAT", "spin", &final_state.qat_spin)?;

    for frontier in &final_state.frontiers {
        writeln!(
            writer,
            "DBG_FINAL_FRONTIER spin={} homo={} lumo={} homo_e={:.16e} lumo_e={:.16e} homo_occ={:.16e} lumo_occ={:.16e} gap={:.16e}",
            frontier.spin,
            frontier.homo.map(|idx| idx as i64).unwrap_or(-1),
            frontier.lumo.map(|idx| idx as i64).unwrap_or(-1),
            frontier.homo_energy,
            frontier.lumo_energy,
            frontier.homo_occupation,
            frontier.lumo_occupation,
            frontier.gap,
        )?;
    }

    Ok(())
}

fn write_parity_final_state_from_wfn<W: Write>(
    writer: &mut W,
    structure: &Structure,
    wfn: &ElectronicState,
) -> Result<()> {
    let nat = structure.natoms;
    let positions = Array2::from_shape_vec(
        (nat, 3),
        structure
            .positions
            .iter()
            .flat_map(|pos| [pos.x, pos.y, pos.z])
            .collect(),
    )?;
    let zero_qat_charge;
    let qat_charge = if let Some(qat) = wfn.qat.first() {
        qat
    } else {
        zero_qat_charge = Array1::zeros(nat);
        &zero_qat_charge
    };
    let zero_qat_spin;
    let qat_spin = if wfn.qat.len() > 1 {
        &wfn.qat[1]
    } else {
        zero_qat_spin = Array1::zeros(nat);
        &zero_qat_spin
    };
    let zero_dpat_charge;
    let dpat_charge = if let Some(dpat) = wfn.dpat.first() {
        dpat
    } else {
        zero_dpat_charge = Array2::zeros((3, nat));
        &zero_dpat_charge
    };
    let dipole = get_molecular_dipole_moment(qat_charge, &positions, dpat_charge);
    let dipole_norm = dipole
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();

    writeln!(
        writer,
        "DBG_FINAL_STATE nspin={} nat={} nao={} qat_charge_norm={:.16e} qat_spin_norm={:.16e} dipole_norm={:.16e} dipx={:.16e} dipy={:.16e} dipz={:.16e}",
        wfn.nspin,
        nat,
        wfn.emo.first().map(|values| values.len()).unwrap_or(0),
        vector_norm_array(qat_charge),
        vector_norm_array(qat_spin),
        dipole_norm,
        dipole[0],
        dipole[1],
        dipole[2],
    )?;
    write_parity_debug_vector(
        writer,
        "DBG_FINAL_QAT",
        "charge",
        qat_charge.as_slice().unwrap_or(&[]),
    )?;
    write_parity_debug_vector(
        writer,
        "DBG_FINAL_QAT",
        "spin",
        qat_spin.as_slice().unwrap_or(&[]),
    )?;

    for ispin in 0..wfn.nspin.min(wfn.emo.len()).min(wfn.focc.len()) {
        let (homo, lumo) = frontier_indices(&wfn.focc[ispin]);
        let homo_energy = homo
            .and_then(|idx| wfn.emo[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let lumo_energy = lumo
            .and_then(|idx| wfn.emo[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let homo_occupation = homo
            .and_then(|idx| wfn.focc[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let lumo_occupation = lumo
            .and_then(|idx| wfn.focc[ispin].get(idx).copied())
            .unwrap_or(0.0);
        writeln!(
            writer,
            "DBG_FINAL_FRONTIER spin={} homo={} lumo={} homo_e={:.16e} lumo_e={:.16e} homo_occ={:.16e} lumo_occ={:.16e} gap={:.16e}",
            ispin,
            homo.map(|idx| idx as i64).unwrap_or(-1),
            lumo.map(|idx| idx as i64).unwrap_or(-1),
            homo_energy,
            lumo_energy,
            homo_occupation,
            lumo_occupation,
            if homo.is_some() && lumo.is_some() {
                lumo_energy - homo_energy
            } else {
                0.0
            },
        )?;
    }

    Ok(())
}

fn write_parity_debug_vector<W: Write>(
    writer: &mut W,
    prefix: &str,
    label: &str,
    values: &[Real],
) -> io::Result<()> {
    let data = values
        .iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(" ");
    writeln!(writer, "{prefix} label={label} n={} {data}", values.len())
}

fn write_parity_d4_state<W: Write>(writer: &mut W, d4_state: &D4StateFixture) -> io::Result<()> {
    writeln!(
        writer,
        "DBG_D4_POT q_norm={:.12e} q1={:.12e} q2={:.12e} gw_norm={:.12e} gw11={:.12e} gw21={:.12e} dq_norm={:.12e} dq11={:.12e} dq21={:.12e} vv_norm={:.12e} vv11={:.12e} vv21={:.12e} vat_norm={:.12e} vat1={:.12e} vat2={:.12e}",
        vector_norm_slice(&d4_state.q),
        vector_value(&d4_state.q, 0),
        vector_value(&d4_state.q, 1),
        matrix_norm_fixture(&d4_state.gwvec),
        matrix_value_fixture(&d4_state.gwvec, 0, 0),
        matrix_value_fixture(&d4_state.gwvec, 1, 0),
        matrix_norm_fixture(&d4_state.dgwdq),
        matrix_value_fixture(&d4_state.dgwdq, 0, 0),
        matrix_value_fixture(&d4_state.dgwdq, 1, 0),
        matrix_norm_fixture(&d4_state.vvec_eff),
        matrix_value_fixture(&d4_state.vvec_eff, 0, 0),
        matrix_value_fixture(&d4_state.vvec_eff, 1, 0),
        vector_norm_slice(&d4_state.vat),
        vector_value(&d4_state.vat, 0),
        vector_value(&d4_state.vat, 1),
    )?;
    writeln!(
        writer,
        "DBG_D4_DERIV q_norm={:.12e} q1={:.12e} q2={:.12e} gcn_norm={:.12e} gcn11={:.12e} gcn21={:.12e} dc6cn_norm={:.12e} dc611={:.12e} dc612={:.12e} dc621={:.12e} dc6q_norm={:.12e} dc6q11={:.12e} dedcn_norm={:.12e} dedcn1={:.12e} dedcn2={:.12e} pair_sigma_norm={:.12e} pair_s11={:.12e} chain_sigma_norm={:.12e} chain_s11={:.12e}",
        vector_norm_slice(&d4_state.q),
        vector_value(&d4_state.q, 0),
        vector_value(&d4_state.q, 1),
        matrix_norm_fixture(&d4_state.gwdcn),
        matrix_value_fixture(&d4_state.gwdcn, 0, 0),
        matrix_value_fixture(&d4_state.gwdcn, 1, 0),
        matrix_norm_fixture(&d4_state.dc6dcn),
        matrix_value_fixture(&d4_state.dc6dcn, 0, 0),
        matrix_value_fixture(&d4_state.dc6dcn, 0, 1),
        matrix_value_fixture(&d4_state.dc6dcn, 1, 0),
        matrix_norm_fixture(&d4_state.dc6dq),
        matrix_value_fixture(&d4_state.dc6dq, 0, 0),
        vector_norm_slice(&d4_state.dedcn),
        vector_value(&d4_state.dedcn, 0),
        vector_value(&d4_state.dedcn, 1),
        matrix_norm_fixture(&d4_state.pair_sigma),
        matrix_value_fixture(&d4_state.pair_sigma, 0, 0),
        matrix_norm_fixture(&d4_state.chain_sigma),
        matrix_value_fixture(&d4_state.chain_sigma, 0, 0),
    )
}

fn frontier_indices(occupations: &Array1<Real>) -> (Option<usize>, Option<usize>) {
    let homo = occupations
        .iter()
        .rposition(|occupation| occupation.abs() > 1.0e-8);
    let lumo = homo.and_then(|idx| {
        if idx + 1 < occupations.len() {
            Some(idx + 1)
        } else {
            None
        }
    });
    (homo, lumo)
}

fn vector_norm_array(values: &Array1<Real>) -> Real {
    values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn vector_norm_slice(values: &[Real]) -> Real {
    values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn vector_value(values: &[Real], idx: usize) -> Real {
    values.get(idx).copied().unwrap_or(0.0)
}

fn matrix_norm_fixture(matrix: &MatrixFixture) -> Real {
    matrix
        .data
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn matrix_value_fixture(matrix: &MatrixFixture, row: usize, col: usize) -> Real {
    if row >= matrix.rows || col >= matrix.cols {
        return 0.0;
    }
    matrix.data[row * matrix.cols + col]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn parity_system_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/parity_systems")
            .join(name)
    }

    #[test]
    fn test_generate_singlepoint_fixture_from_file_runs_tblite_runtime() {
        let fixture = generate_singlepoint_fixture_from_file(
            &parity_system_path("BF3.xyz"),
            &SinglepointFixtureRequest::default(),
        )
        .expect("fixture generation should run through xtb_singlepoint");

        assert!(fixture.result.converged);
        assert_eq!(fixture.structure.natoms, 4);
        assert_eq!(fixture.structure.atomic_numbers, vec![5, 9, 9, 9]);
        assert_eq!(fixture.result.gradient.as_ref().unwrap().rows, 4);
        assert_eq!(fixture.result.stress.as_ref().unwrap().rows, 3);
        assert_eq!(fixture.final_state.natoms, 4);
        assert_eq!(
            fixture.final_state.frontiers.len(),
            fixture.final_state.nspin
        );
    }

    #[test]
    fn test_generate_singlepoint_fixture_can_capture_d4_state() {
        let request = SinglepointFixtureRequest {
            dump_d4_state: true,
            ..SinglepointFixtureRequest::default()
        };
        let fixture =
            generate_singlepoint_fixture_from_file(&parity_system_path("BF3.xyz"), &request)
                .expect("fixture generation with D4 state should succeed");

        let d4_state = fixture
            .d4_state
            .expect("requested D4 state must be present");
        assert_eq!(d4_state.q.len(), 4);
        assert!(d4_state.gwvec.rows > 0);
        assert_eq!(d4_state.gwvec.cols, 4);
        assert_eq!(d4_state.pair_sigma.rows, 3);
        assert_eq!(d4_state.pair_sigma.cols, 3);
    }

    #[test]
    fn test_generate_singlepoint_fixture_eeq_guess_runs_tblite_runtime() {
        let request = SinglepointFixtureRequest {
            guess: FixtureGuess::Eeq,
            ..SinglepointFixtureRequest::default()
        };
        let fixture =
            generate_singlepoint_fixture_from_file(&parity_system_path("BF3.xyz"), &request)
                .expect("eeq-guess fixture generation should succeed");

        assert!(fixture.result.converged);
        assert!(fixture.result.energy.is_finite());
        assert_eq!(fixture.structure.natoms, 4);
        assert_eq!(fixture.result.gradient.as_ref().unwrap().rows, 4);
        assert_eq!(fixture.result.stress.as_ref().unwrap().rows, 3);
    }

    #[test]
    fn test_generate_singlepoint_fixture_ceh_guess_runs_tblite_runtime() {
        let request = SinglepointFixtureRequest {
            guess: FixtureGuess::Ceh,
            ..SinglepointFixtureRequest::default()
        };
        let fixture =
            generate_singlepoint_fixture_from_file(&parity_system_path("BF3.xyz"), &request)
                .expect("ceh-guess fixture generation should succeed");

        assert!(fixture.result.converged);
        assert!(fixture.result.energy.is_finite());
        assert_eq!(fixture.structure.natoms, 4);
        assert_eq!(fixture.result.gradient.as_ref().unwrap().rows, 4);
        assert_eq!(fixture.result.stress.as_ref().unwrap().rows, 3);
    }

    #[test]
    fn test_direct_parity_writer_matches_fixture_output() {
        let path = parity_system_path("BF3.xyz");
        let request = SinglepointFixtureRequest::default();
        let fixture = generate_singlepoint_fixture_from_file(&path, &request)
            .expect("fixture generation should succeed");

        let mut fixture_output = Vec::new();
        fixture
            .write_parity_text(&mut fixture_output)
            .expect("fixture output should serialize");

        let mut direct_output = Vec::new();
        write_singlepoint_parity_text_from_file(&path, &request, &mut direct_output)
            .expect("direct output should serialize");

        assert_eq!(direct_output, fixture_output);
    }

    #[cfg(feature = "fixture-json")]
    #[test]
    fn test_singlepoint_fixture_json_roundtrip() {
        let fixture = generate_singlepoint_fixture_from_file(
            &parity_system_path("BF3.xyz"),
            &SinglepointFixtureRequest::default(),
        )
        .expect("fixture generation should succeed");

        let payload = serde_json::to_string(&fixture).expect("fixture must serialize");
        let decoded: SinglepointFixture =
            serde_json::from_str(&payload).expect("fixture must deserialize");

        assert_eq!(decoded.structure.natoms, fixture.structure.natoms);
        assert_eq!(decoded.result.iterations, fixture.result.iterations);
        assert_eq!(decoded.final_state.nspin, fixture.final_state.nspin);
    }
}
