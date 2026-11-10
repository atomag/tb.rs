//! Prepared GFN2-xTB calculation session.
//!
//! The session owns geometry, accepted electronic state and reusable work. Normal
//! results own only the requested observables. Borrow state for analysis or move it
//! with `take_state`/`replace_state`; no implicit result-side matrix snapshot occurs.

#![deny(missing_docs)]

use crate::basis::BasisSet;
use crate::container::InteractionType;
use crate::disp::DispersionKind;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
use crate::xtb::optimization::{xtb_optimize, OptimizationResult, OptimizationSettings};
use crate::xtb::session::{
    run_atomic_energies, run_energy, run_gradient, validate_replacement_state,
    validate_replacement_topology, validate_state, StateReuse,
};
use crate::xtb::singlepoint::{ElectronicTemperature, ScfOptions, SinglepointExecutionRuntime};
use crate::xtb::{AtomicEnergyResult, EnergyResult, GradientResult};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

use super::method::Gfn2;
use super::system::Gfn2System;

/// Prepared GFN2-xTB calculation with one restart state and reusable work.
///
/// Construct with [`Gfn2::prepare`]. Repeated operations at unchanged geometry
/// reuse prepared data. `Ok` records completion, while
/// [`EnergyResult::convergence`] records whether SCF actually converged.
/// A numerical error during SCF may leave partially updated state; use
/// [`Self::reset_state`] to request a new initial guess after such an error.
pub struct Gfn2Calculation {
    method: Gfn2,
    system: Gfn2System,
    state: Option<ElectronicState>,
    work: SinglepointExecutionRuntime,
}

impl Gfn2Calculation {
    pub(crate) fn from_system(method: Gfn2, system: Gfn2System) -> Self {
        Self {
            method,
            system,
            state: None,
            work: SinglepointExecutionRuntime::for_session(),
        }
    }

    /// Resolve the final electronic temperature as kT in Hartree.
    ///
    /// The GFN2 default is 300 K. Explicit kT must be finite and nonnegative.
    pub fn temperature(&self, temperature: ElectronicTemperature) -> Result<Real> {
        temperature.resolve(&self.system)
    }

    /// Return the stable human-readable method label.
    pub const fn method_name(&self) -> &'static str {
        "GFN2-xTB"
    }

    /// Return the active dispersion family without constructing any cache.
    pub fn dispersion_kind(&self) -> DispersionKind {
        self.system.dispersion_kind()
    }

    /// Return the selected dispersion model's static label.
    pub fn dispersion_model_name(&self) -> &'static str {
        self.system.dispersion_model_name()
    }

    /// Whether preparation installed a solvation model.
    pub fn has_solvation(&self) -> bool {
        self.system.has_solvation()
    }

    /// Whether auxiliary interactions are installed, including solvation terms.
    pub fn has_interactions(&self) -> bool {
        self.system.has_interactions()
    }

    /// Evaluate the geometry-only subtotal in Hartree without running SCF.
    ///
    /// This includes repulsion and charge-independent dispersion/interactions.
    /// Charge-dependent D4 pair energy is included by the electronic SCF operation.
    pub fn classical_energy(&self) -> Result<Real> {
        self.system.classical_energy(&self.system.structure)
    }

    /// Report supported response operations for the prepared method.
    pub fn capabilities(&self) -> PropertyCapabilities {
        self.system.capabilities()
    }

    /// Run SCF and return scalar energies in Hartree.
    ///
    /// A missing state triggers a fresh guess; otherwise the current state seeds
    /// SCF. Iteration budget and convergence thresholds come from `options`.
    /// No gradient or atomwise matrix snapshot is requested by this operation.
    /// Inspect the returned convergence report before using the state as converged.
    pub fn energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        run_energy(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            options,
        )
    }

    /// Run SCF and evaluate analytical Cartesian energy derivatives.
    ///
    /// The owned gradient has shape `(natoms, 3)`, row-major order and units
    /// Hartree/Bohr. Forces are its negative. The optional `stress` field is the
    /// unnormalized deformation derivative in Hartree, with shape `(3, 3)`.
    pub fn gradient(&mut self, options: &ScfOptions) -> Result<GradientResult> {
        run_gradient(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            options,
        )
    }

    /// Compute a numerical nuclear Hessian from central differences of gradients.
    ///
    /// `step` is finite and positive, in Bohr. The raw, unsymmetrized matrix has
    /// shape `(3 * natoms, 3 * natoms)`, atom-major xyz order, and units
    /// Hartree/Bohr². Each of the `6 * natoms` gradients starts from the same
    /// reference state, converged in one additional energy evaluation.
    /// All evaluations must converge with `options`. Periodic calculations
    /// differentiate nuclear coordinates at a fixed lattice, yielding the cell's
    /// Gamma-point Hessian. Geometry, electronic state (including an empty state
    /// slot), and reusable work remain unchanged on success or error.
    pub fn nuclear_hessian(&mut self, options: &ScfOptions, step: Real) -> Result<Array2<Real>> {
        let structure = self.system.structure.clone();
        crate::xtb::hessian::nuclear_hessian(
            &mut self.system,
            &structure,
            self.state.as_ref(),
            options,
            step,
            SinglepointExecutionRuntime::for_session(),
            |structure, _work| self.method.prepare_system(structure),
        )
    }

    /// Run SCF and return atom-resolved energies in Hartree, in input atom order.
    ///
    /// The decomposition is evaluated only for this operation. Electronic matrices
    /// remain owned by the session and are available through [`Self::state`].
    pub fn atomic_energies(&mut self, options: &ScfOptions) -> Result<AtomicEnergyResult> {
        run_atomic_energies(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            options,
        )
    }

    /// Evaluate an optional response property using independent response work.
    ///
    /// The session's restart state is unchanged. Finite-field response runs its own
    /// SCF calculations; unsupported requests or unconverged field calculations
    /// return an error. Excitation backends are provided by the separate STDA package.
    pub fn property(
        &mut self,
        request: PropertyRequest,
        options: &ScfOptions,
    ) -> Result<PropertyResult> {
        self.system
            .compute_property_with_options(&self.system.structure, request, Some(options))
    }

    /// Optimize geometry, install the returned structure and reset the restart state.
    ///
    /// The optimizer uses `settings.accuracy` for each SCF evaluation. The active
    /// structure remains unchanged if optimization or replacement returns an error.
    /// Interactions that cannot support internal geometry rebuilding return an error.
    pub fn optimize(&mut self, settings: &OptimizationSettings) -> Result<OptimizationResult> {
        let mut structure = self.system.structure.clone();
        let result = xtb_optimize(&self.system, &mut structure, settings)?;
        self.replace_structure(structure, StateReuse::Reset)?;
        Ok(result)
    }

    /// Replace geometry transactionally while retaining method configuration.
    ///
    /// Coordinates are in Bohr. Atom order, elements and periodic topology must
    /// match. `Preserve` additionally requires unchanged charge and unpaired count;
    /// compatible electronic matrices are retained at the same allocation addresses.
    /// Preparation failure leaves the active structure and state intact. `Reset`
    /// removes the state only after replacement succeeds.
    pub fn replace_structure(&mut self, structure: Structure, reuse: StateReuse) -> Result<()> {
        validate_replacement_topology(&self.system.structure, &structure, reuse)?;
        let mut next_system = self.method.prepare_system(structure)?;
        validate_replacement_state(
            self.state.as_ref(),
            &next_system,
            &next_system.structure,
            reuse,
        )?;
        let mut interaction_cache = crate::container::ContainerCache::new();
        self.system
            .interactions
            .update(&next_system.structure, &mut interaction_cache)?;
        // All fallible preparation completed. Move the installed interaction owners.
        std::mem::swap(&mut self.system.interactions, &mut next_system.interactions);
        self.system = next_system;
        self.work.replace_geometry(interaction_cache);
        if reuse == StateReuse::Reset {
            self.state = None;
        }
        Ok(())
    }

    /// Borrow the input-order structure without copying its coordinate storage.
    pub fn structure(&self) -> &Structure {
        &self.system.structure
    }

    /// Borrow the prepared AO basis and its atom/shell mapping.
    pub fn basis(&self) -> &BasisSet {
        self.system.basis()
    }

    /// Borrow the last completed SCF state; `None` precedes the first operation.
    ///
    /// Export and reset also leave this slot empty. This borrow allocates nothing.
    pub fn state(&self) -> Option<&ElectronicState> {
        self.state.as_ref()
    }

    /// Borrow the cached AO overlap matrix when SCF geometry preparation has already run.
    pub fn overlap_cached(&self) -> Option<&Array2<Real>> {
        self.work.prepared_overlap()
    }

    /// Borrow the cached AO overlap matrix or evaluate it on demand for the current geometry.
    pub fn overlap(&self) -> Result<std::borrow::Cow<'_, Array2<Real>>> {
        if let Some(overlap) = self.work.prepared_overlap() {
            return Ok(std::borrow::Cow::Borrowed(overlap));
        }
        let overlap = crate::integral::overlap::compute_overlap(
            self.system.basis(),
            &self.system.structure,
            self.system.structure.lattice.as_ref(),
        )?;
        Ok(std::borrow::Cow::Owned(overlap))
    }

    /// Compute spin-expectation and broken-symmetry diagnostics ($\langle S^2 \rangle$, ideal $S(S+1)$,
    /// and $\Delta\langle S^2 \rangle$) for the retained electronic state, if present.
    pub fn spin_contamination(&self) -> Result<Option<crate::electronic::SpinContamination>> {
        let Some(state) = self.state.as_ref() else {
            return Ok(None);
        };
        let overlap = self.overlap()?;
        state.spin_contamination(overlap.as_ref()).map(Some)
    }

    /// Flip the local spin polarization on `atoms` in-place in the retained electronic state
    /// to seed a broken-symmetry (BS) SCF calculation.
    pub fn flip_atom_spins(&mut self, atoms: &[usize]) -> Result<()> {
        let new_unpaired = {
            let state = self.state.as_mut().ok_or_else(|| {
                Error::InvalidInput("GFN2 calculation has no accepted electronic state to flip".into())
            })?;
            state.flip_atom_spins(atoms)?;
            state.nuhf.abs().round().max(0.0) as usize
        };
        self.system.structure.num_unpaired = new_unpaired;
        Ok(())
    }

    /// Copy reference occupations and total atomic charges from the retained electronic state.
    pub fn atomic_field_data(&self) -> Result<Option<(Vec<Real>, Vec<Real>)>> {
        let Some(state) = self.state.as_ref() else {
            return Ok(None);
        };
        let charges = state.qat.first().ok_or_else(|| {
            Error::InvalidInput("atomic charge channel is unavailable".into())
        })?;
        if charges.len() != self.system.structure.natoms || state.n0at.len() != charges.len() {
            return Err(Error::InvalidInput(
                "atomic field metadata does not match geometry".into(),
            ));
        }
        Ok(Some((state.n0at.clone(), charges.to_vec())))
    }

    /// Evaluate the retained electron density (or spin density) at Cartesian points in Bohr.
    pub fn evaluate_density_points(&self, points: &[[Real; 3]], spin: bool) -> Result<Vec<Real>> {
        let state = self.state.as_ref().ok_or_else(|| {
            Error::InvalidInput("GFN2 state is empty; run energy() or gradient() first".into())
        })?;
        crate::fields::evaluate_density_points(
            &self.system.structure,
            self.system.basis(),
            state,
            points,
            spin,
        )
    }

    /// Evaluate one signed molecular orbital at Cartesian points in Bohr.
    pub fn evaluate_orbital_points(
        &self,
        points: &[[Real; 3]],
        spin: usize,
        band: usize,
    ) -> Result<Vec<Real>> {
        let state = self.state.as_ref().ok_or_else(|| {
            Error::InvalidInput("GFN2 state is empty; run energy() or gradient() first".into())
        })?;
        crate::fields::evaluate_orbital_points(
            &self.system.structure,
            self.system.basis(),
            state,
            points,
            spin,
            band,
        )
    }

    /// Validate model reference occupations and resolved spin before restart import.
    pub fn validate_restart_reference(
        &self,
        state: &ElectronicState,
        moments: Option<&[Real]>,
    ) -> Result<()> {
        crate::xtb::singlepoint::validate_restart_reference(
            &self.system.structure,
            &self.system,
            state,
            moments,
        )
    }

    /// Seed the restart wavefunction from one restricted or two unrestricted AO density blocks.
    pub fn set_initial_density(
        &mut self,
        density: &[Array2<Real>],
        moments: Option<&[Real]>,
    ) -> Result<()> {
        let state = crate::xtb::singlepoint::seed_restart_density(
            &self.system.structure,
            &self.system,
            density,
            moments,
        )?;
        self.replace_state(state)
    }

    /// Edit restart data in place without copying matrix storage.
    ///
    /// All channel dimensions and mapping arrays must remain consistent. The next
    /// SCF operation checks structural compatibility before using the edited state.
    /// For transactional import, edit an exported state and use [`Self::replace_state`].
    pub fn state_mut(&mut self) -> Option<&mut ElectronicState> {
        self.state.as_mut()
    }

    /// Validate and move an externally supplied restart state into this session.
    ///
    /// Atom/shell/AO mapping and every spin-channel shape must match preparation.
    /// No electronic matrix is cloned. Rejection leaves the previous state intact.
    pub fn replace_state(&mut self, state: ElectronicState) -> Result<()> {
        validate_state(&state, self.system.basis(), &self.system.structure)?;
        self.state = Some(state);
        Ok(())
    }

    /// Move the electronic state out, leaving the session ready for a fresh guess.
    ///
    /// Prepared geometry and work buffers are retained. Returns an error when the
    /// state slot is already empty; matrix storage is never copied by this call.
    pub fn take_state(&mut self) -> Result<ElectronicState> {
        self.state.take().ok_or_else(|| {
            Error::InvalidInput("GFN2 calculation has no accepted electronic state".to_string())
        })
    }

    /// Drop the restart state while retaining prepared geometry and reusable work.
    pub fn reset_state(&mut self) {
        self.state = None;
    }

    /// Install an auxiliary interaction and invalidate interaction-dependent caches.
    ///
    /// Ownership of the interaction moves into the session. Its cache is prepared
    /// during the next operation; the electronic state remains available as a guess.
    pub fn add_interaction(&mut self, interaction: Box<dyn InteractionType>) {
        self.system.add_interaction(interaction);
        self.work.invalidate_interactions();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{read_structure, CoordinateUnit, Element};
    use std::path::PathBuf;

    fn isotropically_strained(mut structure: Structure, strain: Real) -> Structure {
        let scale = 1.0 + strain;
        for position in &mut structure.positions {
            position.coords *= scale;
        }
        structure
            .lattice
            .as_mut()
            .expect("periodic stress fixture must have a lattice")
            .vectors *= scale;
        structure
    }

    fn periodic_tio2() -> Structure {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/parity_systems/TiO2_rutile.poscar");
        read_structure(&path, None, CoordinateUnit::Angstrom)
            .expect("read periodic TiO2 stress fixture")
    }

    #[test]
    fn periodic_cartesian_gradient_matches_total_energy_finite_difference() {
        let structure = periodic_tio2();
        let options = ScfOptions {
            energy_threshold: 1.0e-10,
            density_threshold: 1.0e-8,
            max_iterations: 250,
            ..ScfOptions::default()
        };

        let mut calculation = Gfn2::default()
            .prepare(structure.clone())
            .expect("prepare periodic GFN2 Cartesian derivative fixture");
        let derivatives = calculation
            .gradient(&options)
            .expect("evaluate periodic GFN2 Cartesian derivatives");
        assert!(derivatives.energy.convergence.converged);
        let analytic = derivatives.gradient[[2, 1]];

        let step = 1.0e-4;
        let mut plus = structure.clone();
        plus.positions[2].y += step;
        let mut minus = structure;
        minus.positions[2].y -= step;
        let mut plus_calc = Gfn2::default()
            .prepare(plus)
            .expect("prepare +displacement");
        let mut minus_calc = Gfn2::default()
            .prepare(minus)
            .expect("prepare -displacement");
        let e_plus = plus_calc.energy(&options).expect("+displacement energy");
        let e_minus = minus_calc.energy(&options).expect("-displacement energy");
        assert!(e_plus.convergence.converged && e_minus.convergence.converged);
        let finite_difference = (e_plus.total - e_minus.total) / (2.0 * step);
        let abs_error = (analytic - finite_difference).abs();
        let scale = analytic.abs().max(finite_difference.abs()).max(1.0);
        assert!(
            abs_error <= 2.0e-4 || abs_error / scale <= 2.0e-3,
            "periodic GFN2 Cartesian derivative mismatch: analytic={analytic:.12e}, finite_difference={finite_difference:.12e}, abs_error={abs_error:.3e}"
        );
    }

    #[test]
    fn periodic_stress_matches_total_energy_isotropic_strain_derivative() {
        let structure = periodic_tio2();
        let options = ScfOptions {
            energy_threshold: 1.0e-10,
            density_threshold: 1.0e-8,
            max_iterations: 250,
            ..ScfOptions::default()
        };

        let volume = structure
            .lattice
            .as_ref()
            .expect("periodic stress fixture must have a lattice")
            .vectors
            .determinant()
            .abs();
        let mut calculation = Gfn2::default()
            .prepare(structure.clone())
            .expect("prepare periodic GFN2 stress fixture");
        let derivatives = calculation
            .gradient(&options)
            .expect("evaluate periodic GFN2 derivatives");
        assert!(derivatives.energy.convergence.converged);
        let sigma = derivatives
            .deformation_derivative
            .as_ref()
            .expect("periodic GFN2 gradient must include deformation derivative");
        let stress = derivatives
            .stress
            .as_ref()
            .expect("periodic GFN2 gradient must include physical stress");
        for row in 0..3 {
            for col in 0..3 {
                assert!(
                    (stress[[row, col]] * volume - sigma[[row, col]]).abs() < 1.0e-12,
                    "public stress must be the volume-normalized deformation derivative"
                );
            }
        }
        assert!(stress.iter().any(|value| value.abs() > 1.0e-8));
        let analytic = sigma[[0, 0]] + sigma[[1, 1]] + sigma[[2, 2]];

        let step = 1.0e-4;
        let plus = isotropically_strained(structure.clone(), step);
        let minus = isotropically_strained(structure, -step);
        let mut plus_calc = Gfn2::default().prepare(plus).expect("prepare +strain");
        let mut minus_calc = Gfn2::default().prepare(minus).expect("prepare -strain");
        let e_plus = plus_calc.energy(&options).expect("+strain energy");
        let e_minus = minus_calc.energy(&options).expect("-strain energy");
        assert!(e_plus.convergence.converged && e_minus.convergence.converged);
        let finite_difference = (e_plus.total - e_minus.total) / (2.0 * step);
        let finite_difference_pre_scf = (e_plus.pre_scf - e_minus.pre_scf) / (2.0 * step);
        let finite_difference_electronic = (e_plus.electronic - e_minus.electronic) / (2.0 * step);

        let abs_error = (analytic - finite_difference).abs();
        let scale = analytic.abs().max(finite_difference.abs()).max(1.0);
        assert!(
            abs_error <= 2.0e-5 || abs_error / scale <= 2.0e-4,
            "periodic GFN2 deformation derivative mismatch: analytic_trace={analytic:.12e}, finite_difference={finite_difference:.12e}, finite_difference_pre_scf={finite_difference_pre_scf:.12e}, finite_difference_electronic={finite_difference_electronic:.12e}, abs_error={abs_error:.3e}"
        );
    }

    #[test]
    fn session_retains_and_invalidates_preparation() {
        let molecule = Structure::new(
            vec![Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [1.4, 0.0, 0.0].into()],
        )
        .unwrap();
        let mut calculation = Gfn2::default().prepare(molecule.clone()).unwrap();
        let options = ScfOptions::default();
        let reference = calculation.energy(&options).unwrap();
        assert!(reference.convergence.converged);
        let overlap = calculation.work.prepared_overlap().unwrap().as_ptr();
        for _ in 0..3 {
            calculation.reset_state();
            let repeated = calculation.energy(&options).unwrap();
            assert_eq!(repeated.total, reference.total);
            assert_eq!(
                repeated.convergence.iterations,
                reference.convergence.iterations
            );
            assert_eq!(calculation.work.preparations(), 1);
            assert_eq!(
                calculation.work.prepared_overlap().unwrap().as_ptr(),
                overlap
            );
        }
        calculation.reset_state();
        calculation.gradient(&options).unwrap();
        assert_eq!(calculation.work.preparations(), 2);
        calculation.energy(&options).unwrap();
        assert_eq!(calculation.work.preparations(), 2);
        calculation
            .replace_structure(molecule, StateReuse::Preserve)
            .unwrap();
        calculation.energy(&options).unwrap();
        assert_eq!(calculation.work.preparations(), 3);
    }
}
