//! Compact, coupled uniform-mesh Mulliken exchange (SI148b/153).
//!
//! One n x n matrix per k point, with no (N_k n)^2 supercell matrix.
//! The coefficient transform is unnormalized; momentum convolution has 1/N_k.
//! Image coefficients must be summed from physical translations before this
//! boundary. The mesh and the interaction support are independent controls.
//! A finite mesh is a quadrature, not a bulk-accuracy certificate.

use super::*;
use nalgebra::Complex;
pub type Matrix = Array2<Complex<f64>>;

/// All three one-electron terms and the periodic population integrals on a
/// declared mesh. This boundary consumes the existing prepared environment
/// and both q-vSZP bases, retaining their distinct physical roles.
pub struct PreparedOneElectron {
    pub hamiltonian: Vec<Matrix>,
    pub populations: PopulationProjector,
}

/// Restricted periodic fixed-density objective. Uses the existing TB1–4,
/// AES, charge-dependent repulsion and revD4 owners with Bloch populations.
/// This boundary has no geometry optimizer or automatic mesh selection.
pub struct Objective {
    structure: Structure,
    prepared: std::sync::Arc<crate::xtb::gxtb::PreparedSystem>,
    model: crate::xtb::gxtb::Model,
    one: PreparedOneElectron,
    exchange: Exchange,
    shell: crate::xtb::gxtb::charge::Expansion,
    aes: crate::xtb::gxtb::multipole::Electrostatics,
    cache: crate::xtb::gxtb::model::RuntimeCache,
    d4: crate::disp::d4::D4Dispersion,
    d4_cache: crate::container::ContainerCache,
    d4_atm: f64,
    state: crate::electronic::ElectronicState,
    support: Vec<[i32; 3]>,
    band_solver: Option<BandSolver>,
}

/// Explicit acceptance controls for the coupled periodic solve.
pub struct ScfControls {
    pub max_iterations: usize,
    pub energy_tolerance: f64,
    pub residual_tolerance: f64,
    pub history: usize,
}

/// Accepted restricted state at fixed electronic temperature. An exhausted iteration budget
/// is an error, never a nominally converged result.
pub struct ScfResult {
    /// Variational free energy E-kT*S (equal to E at zero temperature).
    pub energy: f64,
    pub internal_energy: f64,
    pub entropy: f64,
    pub density: Vec<Matrix>,
    pub weighted_density: Vec<Matrix>,
    pub iterations: usize,
    pub residual: f64,
}

/// Fixed-descriptor electronic response components. This deliberately does
/// not implement GradientResult: CN/q-vSZP, local energy and dispersion chain
/// rules must be assembled before an optimizer may consume a total force.
pub struct ElectronicResponse {
    pub gradient: Array2<f64>,
    pub deformation_derivative: Array2<f64>,
    pub internal_cn_adjoint: Array1<f64>,
    pub normal_basis_adjoint: Array1<f64>,
    pub h0_basis_adjoint: Array1<f64>,
}

/// Response with all local-energy geometry/CN terms, still excluding the
/// q-vSZP basis descriptor chain rule. Kept distinct from a total gradient.
pub struct FixedBasisResponse {
    pub gradient: Array2<f64>,
    pub deformation_derivative: Array2<f64>,
}

/// Full analytic response of the restricted periodic objective. Validation
/// of this implementation is separate from mesh and physical-model accuracy.
pub struct Response {
    pub gradient: Array2<f64>,
    pub deformation_derivative: Array2<f64>,
}

impl Objective {
    pub(crate) fn shared_preparation(&self) -> std::sync::Arc<crate::xtb::gxtb::PreparedSystem> {
        std::sync::Arc::clone(&self.prepared)
    }
    pub fn fixed_energy(&self) -> f64 {
        self.prepared.atomic_increment_energy + self.d4_atm
    }
    pub fn response(&mut self, result: &ScfResult) -> Result<Response> {
        let electronic = self.electronic_response(result)?;
        let normal = electronic.normal_basis_adjoint.clone();
        let h0 = electronic.h0_basis_adjoint.clone();
        let fixed = self.finish_local_response(electronic)?;
        let mut gradient = fixed.gradient;
        let mut sigma = fixed.deformation_derivative;
        let cn = self.prepared.state.coordination_numbers().qvszp();
        let charges = self.prepared.state.eeqbc_charges();
        let parameters = crate::xtb::qvszp::gxtb_qvszp_effective_charge_parameters();
        let mut dq = Array1::<f64>::zeros(self.structure.natoms);
        let mut dc = Array1::<f64>::zeros(self.structure.natoms);
        for a in 0..self.structure.natoms {
            let z = self.structure.elements[a].atomic_number() as usize;
            let p = parameters[z - 1];
            let hp = crate::xtb::qvszp::gxtb_h0_qvszp_effective_charge_parameters(z, p)?;
            for (weight, p) in [(normal[a], p), (h0[a], hp)] {
                let d = crate::xtb::qvszp::qvszp_effective_charge_derivatives(
                    charges[a], cn[a], charges[a], p,
                )?;
                dq[a] += weight * (d.charge + d.eeqbc_charge);
                dc[a] += weight * d.coordination_number;
            }
        }
        let (_, dcn, dcl) = crate::xtb::qvszp::qvszp_coordination_numbers_with_derivatives(
            &self.structure,
            self.prepared.state.translations(),
        )?;
        let mut cache = self.model.new_cache();
        let eeq = self
            .model
            .solve_eeqbc_with_contracted_derivatives_for_structure(
                &self.structure,
                crate::xtb::gxtb::environment::ChargeEquilibrationInput {
                    positions: self.prepared.state.positions(),
                    translations: self.prepared.state.translations(),
                    external_potential: None,
                    total_charge: self.structure.total_charge,
                },
                dq.view(),
                &mut cache,
            )?;
        if eeq
            .charges
            .iter()
            .zip(charges)
            .any(|(a, b)| (a - b).abs() > 1e-10)
        {
            return Err(Error::Numerical(
                "periodic response changed descriptor charge state".into(),
            ));
        }
        gradient += &eeq.gradient;
        sigma += &eeq.sigma;
        for source in 0..self.structure.natoms {
            for atom in 0..self.structure.natoms {
                for a in 0..3 {
                    gradient[[atom, a]] += dc[source] * dcn[[a, atom, source]];
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    sigma[[a, b]] += dc[source] * dcl[[a, b, source]];
                }
            }
        }
        // Stress is the response to symmetric strain. The antisymmetric
        // deformation rotates both the crystal and its atom-centered angular
        // basis; fixed Cartesian AO blocks do not include that basis rotation.
        // Project the assembled tensor onto symmetric strain, as the existing
        // H0/multipole derivative convention does, rather than mixing the two.
        let sigma = (&sigma + &sigma.t()) * 0.5;
        Ok(Response {
            gradient,
            deformation_derivative: sigma,
        })
    }

    pub fn fixed_basis_response(&mut self, result: &ScfResult) -> Result<FixedBasisResponse> {
        let electronic = self.electronic_response(result)?;
        self.finish_local_response(electronic)
    }

    fn finish_local_response(
        &mut self,
        electronic: ElectronicResponse,
    ) -> Result<FixedBasisResponse> {
        let mut gradient = electronic.gradient;
        let mut sigma = electronic.deformation_derivative;
        let cn = crate::xtb::gxtb::model::gxtb_internal_coordination_derivative_bundle(
            &self.structure,
            self.prepared.state.translations(),
        )?;
        let dc = cn.cartesian_derivatives();
        let dl = cn.lattice_derivatives();
        let basis = &self.prepared.acp_basis;
        let tb = self
            .shell
            .fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
                &self.structure,
                basis,
                cn.coordination_numbers(),
                dc,
                dl,
                self.state.qat[0].view(),
                self.state.qsh[0].view(),
            )?;
        gradient += &tb.total;
        sigma += &tb.total_sigma;
        let charges = self.state.qat[0].as_slice().expect("charges");
        self.model
            .repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
                &self.prepared.state,
                dc,
                dl,
                charges,
                &mut self.cache,
                &mut gradient,
                &mut sigma,
            )?;
        let aes = self.aes.periodic_rank_gradient_sigma_and_scale_adjoints(
            &self.structure,
            charges,
            &self.state.dpat[0],
            &self.state.qpat[0],
        )?;
        let scales=crate::xtb::gxtb::multipole::electrostatics::gxtb_aes_dipole_response_scale_cn_derivatives(
            &self.structure,cn.coordination_numbers())?;
        let mut cn_adjoint = electronic.internal_cn_adjoint;
        let weights = self.aes.term_weights();
        let rank_weights = [
            weights.charge_dipole,
            weights.dipole_dipole,
            weights.charge_quadrupole,
            weights.dipole_quadrupole,
            weights.quadrupole_quadrupole,
        ];
        for rank in 0..5 {
            gradient += &(&aes.gradient[rank] * rank_weights[rank]);
            sigma += &(&aes.sigma[rank] * rank_weights[rank]);
            for a in 0..self.structure.natoms {
                cn_adjoint[a] += rank_weights[rank] * aes.scale_adjoint[rank][a] * scales[a];
            }
        }
        for source in 0..self.structure.natoms {
            for atom in 0..self.structure.natoms {
                for d in 0..3 {
                    gradient[[atom, d]] += cn_adjoint[source] * dc[[d, atom, source]];
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    sigma[[a, b]] += cn_adjoint[source] * dl[[a, b, source]];
                }
            }
        }
        let (dg, ds) =
            self.d4
                .scf_gradient_sigma(&self.structure, &mut self.d4_cache, &self.state)?;
        gradient += &dg;
        sigma += &ds;
        let (dg, ds) = self
            .d4
            .non_scf_gradient_sigma(&self.structure, &mut self.d4_cache)?;
        gradient += &dg;
        sigma += &ds;
        Ok(FixedBasisResponse {
            gradient,
            deformation_derivative: sigma,
        })
    }

    /// Assemble EHT, ACP, exchange, population-integral and overlap/Pulay
    /// response at the supplied accepted state, holding basis descriptors and
    /// local-energy geometry fixed. Exposes components for full-force wiring.
    pub fn electronic_response(&mut self, result: &ScfResult) -> Result<ElectronicResponse> {
        let n = self.prepared.acp_basis.nao;
        let count = self.exchange.mesh.len();
        let mut fock = vec![Matrix::zeros((n, n)); count];
        let energy = self.evaluate(&result.density, &mut fock)?;
        if (energy - result.internal_energy).abs() > 1e-8 {
            return Err(Error::InvalidInput(
                "response state belongs to another objective".into(),
            ));
        }
        validate(&result.weighted_density, count, Some(n))?;
        validate_hermitian(&result.weighted_density)?;
        let basis = &self.prepared.acp_basis;
        let p = &result.density;
        let mut potential =
            crate::scf::potential::ScfPotentialScratch::new(&self.structure, basis, 1);
        self.shell
            .add_potential_into(&self.structure, basis, &self.state, &mut potential)?;
        let charges = self.state.qat[0].as_slice().expect("charges");
        self.aes.accumulate_potential_into(
            &self.structure,
            charges,
            &self.state.dpat[0],
            &self.state.qpat[0],
            &mut potential,
            0,
        )?;
        let mut repulsion = vec![0.0; self.structure.natoms];
        self.model
            .repulsion_charge_potential_from_pre_scf_state_with_charges(
                &self.prepared.state,
                charges,
                &mut self.cache,
                &mut repulsion,
            )?;
        let dispersion = self
            .d4
            .scf_potential(&self.structure, &mut self.d4_cache, &self.state)?;
        let (_, _, local_charge) = super::bloch_onsite::evaluate(
            self.exchange.mesh(),
            basis,
            &self.structure,
            self.one.populations.overlap(),
            p,
            self.state.qsh[0].view(),
        )?;
        let mut shell = potential.vsh.column(0).to_owned();
        for s in 0..basis.nsh {
            let a = basis.sh2at[s];
            shell[s] += potential.vat[[a, 0]] + repulsion[a] + dispersion[a] + local_charge[s];
        }
        let mut overlap = vec![Matrix::zeros((n, n)); count];
        self.exchange.overlap_response(p, &mut overlap)?;
        let onsite = super::bloch_onsite::overlap_response(
            self.exchange.mesh(),
            basis,
            &self.structure,
            self.one.populations.overlap(),
            p,
            self.state.qsh[0].view(),
        )?;
        for k in 0..count {
            overlap[k] += &onsite[k];
            overlap[k] -= &result.weighted_density[k];
        }
        let real_blocks = |values: &[Matrix]| -> Result<Vec<Array2<f64>>> {
            self.exchange
                .mesh
                .images(values)?
                .into_iter()
                .map(|block| {
                    if block
                        .iter()
                        .any(|v| v.im.abs() > 1e-10 * (1.0 + v.re.abs()))
                    {
                        return Err(Error::InvalidInput(
                            "response requires time-reversal real image blocks".into(),
                        ));
                    }
                    Ok(block.mapv(|v| v.re))
                })
                .collect()
        };
        let density = real_blocks(p)?;
        let overlap = real_blocks(&overlap)?;
        let mesh = self.exchange.mesh.dimensions;
        let field = crate::xtb::h0::gxtb_h0_anisotropy_field(&self.structure)?;
        let weight = |r: [i32; 3], i: usize, j: usize| {
            let r: [usize; 3] = std::array::from_fn(|a| r[a].rem_euclid(mesh[a] as i32) as usize);
            let slot = (r[0] * mesh[1] + r[1]) * mesh[2] + r[2];
            let p = density[slot][[i, j]];
            let mut w = [0.0; 10];
            w[0] =
                overlap[slot][[i, j]] - 0.5 * p * (shell[basis.ao2sh[i]] + shell[basis.ao2sh[j]]);
            let atom = basis.ao2at[j];
            for a in 0..3 {
                w[1 + a] = -p * (potential.vdp[[a, atom, 0]] + field[[atom, a]]);
            }
            for a in 0..6 {
                w[4 + a] = -p * potential.vqp[[a, atom, 0]];
            }
            w
        };
        let normal_derivatives = crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(
            &self.structure,
            self.prepared.state.qvszp_effective_charges(),
            false,
        )?;
        let normal_basis_adjoint = crate::integral::multipole::image_multipole_basis_response(
            basis,
            &self.structure,
            &normal_derivatives,
            weight,
        )?;
        let (gradient, deformation_derivative) =
            crate::integral::multipole::image_multipole_response(basis, &self.structure, weight)?;
        let mut out = ElectronicResponse {
            gradient,
            deformation_derivative,
            internal_cn_adjoint: Array1::zeros(self.structure.natoms),
            normal_basis_adjoint,
            h0_basis_adjoint: Array1::zeros(self.structure.natoms),
        };
        let interaction =
            self.exchange
                .interaction_response(&self.structure, basis, &self.support, p)?;
        out.gradient += &interaction.gradient;
        out.deformation_derivative += &interaction.deformation_derivative;
        let h0 =
            crate::xtb::h0::CoreHamiltonian::new_gxtb(&self.structure, &self.prepared.h0_basis)?;
        let levels = crate::xtb::gxtb::model::gxtb_h0_shell_selfenergy_from_internal_cn(
            &h0,
            &self.prepared.h0_basis,
            &self.structure,
            &self.prepared.state,
        )?;
        let h0_basis = &self.prepared.h0_basis;
        let derivatives: Vec<_> = (0..h0_basis.nsh)
            .map(|s| {
                let atom = h0_basis.sh2at[s];
                -h0.kcn[[s - h0_basis.ish_at[atom], h0_basis.atom_types[atom]]]
            })
            .collect();
        let context = crate::xtb::h0::build_hamiltonian_derivative_context_with_cutoff(
            &self.structure,
            h0_basis,
            basis.realspace_cutoff(None),
        )?;
        let eht = h0.gxtb_fixed_density_eht_derivative_components(
            &self.structure,
            &context,
            h0_basis,
            crate::xtb::h0::HamiltonianMatrixInput::periodic(&density, mesh)?,
            &levels,
            &derivatives,
        )?;
        out.gradient += &eht.scaled_overlap.gradient;
        out.gradient += &eht.shell_distance_polynomial.gradient;
        out.deformation_derivative += &eht.scaled_overlap.sigma;
        out.deformation_derivative += &eht.shell_distance_polynomial.sigma;
        out.internal_cn_adjoint += &eht.cn_shell_energy_d_edcn;
        let h0_derivatives = crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(
            &self.structure,
            self.prepared.state.h0_qvszp_effective_charges(),
            true,
        )?;
        out.h0_basis_adjoint = crate::xtb::h0::gxtb_eht_image_basis_response(
            &h0,
            &self.structure,
            h0_basis,
            &context,
            crate::xtb::h0::HamiltonianMatrixInput::periodic(&density, mesh)?,
            &levels,
            &h0_derivatives,
        )?;
        let acp =
            crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables())?
                .periodic_bloch_response_with_basis(
                    &self.structure,
                    basis,
                    self.prepared.state.coordination_numbers().internal(),
                    self.exchange.mesh(),
                    p,
                    Some(&normal_derivatives),
                )?;
        out.gradient += &acp.gradient;
        out.deformation_derivative += &acp.deformation_derivative;
        out.internal_cn_adjoint += &acp.coordination_number_derivative;
        out.normal_basis_adjoint += &acp.basis_coefficient_derivative;
        let field_response = crate::xtb::h0::gxtb_h0_anisotropy_field_gradient(
            &self.structure,
            self.state.dpat[0].t(),
        )?;
        out.gradient += &field_response.gradient;
        out.deformation_derivative += &field_response.sigma;
        Ok(out)
    }

    pub fn with_bounded_interaction(
        structure: &Structure,
        dimensions: [usize; 3],
        tail_tolerance: f64,
    ) -> Result<Self> {
        let model = crate::xtb::gxtb::Model::from_gxtb_tables(structure)?;
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)?;
        let support = interaction_support(structure, &prepared.acp_basis, tail_tolerance)?;
        Self::from_prepared(structure, dimensions, &support, model, prepared)
    }

    pub fn new(
        structure: &Structure,
        dimensions: [usize; 3],
        support: &[[i32; 3]],
    ) -> Result<Self> {
        let model = crate::xtb::gxtb::Model::from_gxtb_tables(structure)?;
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)?;
        Self::from_prepared(structure, dimensions, support, model, prepared)
    }

    fn from_prepared(
        structure: &Structure,
        dimensions: [usize; 3],
        support: &[[i32; 3]],
        model: crate::xtb::gxtb::Model,
        prepared: crate::xtb::gxtb::PreparedSystem,
    ) -> Result<Self> {
        if structure.num_unpaired != 0 {
            return Err(Error::InvalidInput(
                "Bloch objective currently requires restricted spin".into(),
            ));
        }
        let mesh = Mesh::new(dimensions)?;
        let one = PreparedOneElectron::from_prepared(structure, &prepared, &mesh)?;
        let gamma = interaction_transform(&mesh, structure, &prepared.acp_basis, support)?;
        let exchange = Exchange::new(mesh, one.populations.overlap().to_vec(), gamma)?;
        let band_solver = Some(BandSolver::new(
            Mesh::new(dimensions)?,
            one.populations.overlap().to_vec(),
        )?);
        let shell = model.shell_tb_runtime_from_pre_scf_state(
            structure,
            &prepared.acp_basis,
            &prepared.state,
        )?;
        let aes = model.aes_from_pre_scf_state_with_gxtb_defaults(structure, &prepared.state)?;
        let cache = model.new_cache();
        let basis = &prepared.acp_basis;
        let h0 = crate::xtb::h0::CoreHamiltonian::new_gxtb(structure, basis)?;
        let mut state = crate::electronic::ElectronicState::new(basis, structure)?;
        let electrons = crate::scf::guess::reference_electron_count(&h0, basis, structure);
        state.initialize_occupation(electrons, 1);
        crate::scf::guess::initialize_reference_occupations(&mut state, &h0, basis, structure);
        let d4 = crate::disp::d4::D4Dispersion::from_gxtb(structure);
        let mut d4_cache = crate::container::ContainerCache::new();
        d4.update(structure, &mut d4_cache)?;
        let d4_atm = d4.non_scf_energy(structure, &mut d4_cache)?;
        Ok(Self {
            structure: structure.clone(),
            prepared: std::sync::Arc::new(prepared),
            model,
            one,
            exchange,
            shell,
            aes,
            cache,
            d4,
            d4_cache,
            d4_atm,
            state,
            support: support.to_vec(),
            band_solver,
        })
    }

    pub fn one_electron(&self) -> &PreparedOneElectron {
        &self.one
    }

    /// Joint zero-temperature SCF across the declared mesh. Uses the existing
    /// Fock-DIIS coefficient solver and current physical FPS-SPF residual.
    /// The mesh/support are fixed for the entire solve; no adaptive geometry-
    /// dependent approximation is introduced into the energy surface.
    pub fn solve(&mut self, controls: &ScfControls) -> Result<ScfResult> {
        self.solve_with_density(controls, None)
    }

    pub fn solve_with_density(
        &mut self,
        controls: &ScfControls,
        restart: Option<&[Matrix]>,
    ) -> Result<ScfResult> {
        self.solve_at_temperature(controls, restart, 0.0)
    }

    pub fn solve_at_temperature(
        &mut self,
        controls: &ScfControls,
        restart: Option<&[Matrix]>,
        kt: f64,
    ) -> Result<ScfResult> {
        if !kt.is_finite() || kt < 0.0 {
            return Err(Error::InvalidInput(
                "invalid periodic electronic temperature".into(),
            ));
        }
        let solver = self
            .band_solver
            .take()
            .ok_or_else(|| Error::Numerical("periodic eigensolver is already borrowed".into()))?;
        let result = self.solve_with_solver(controls, restart, &solver, kt);
        self.band_solver = Some(solver);
        result
    }

    fn solve_with_solver(
        &mut self,
        controls: &ScfControls,
        restart: Option<&[Matrix]>,
        solver: &BandSolver,
        kt: f64,
    ) -> Result<ScfResult> {
        if controls.max_iterations == 0
            || controls.history == 0
            || controls.history > 32
            || !controls.energy_tolerance.is_finite()
            || controls.energy_tolerance <= 0.0
            || !controls.residual_tolerance.is_finite()
            || controls.residual_tolerance <= 0.0
        {
            return Err(Error::InvalidInput("invalid periodic SCF controls".into()));
        }
        let electrons = self.state.n0sh.iter().sum::<f64>() - self.structure.total_charge;
        let mut p = if let Some(p) = restart {
            validate(
                p,
                self.exchange.mesh.len(),
                Some(self.prepared.acp_basis.nao),
            )?;
            validate_hermitian(p)?;
            let population = self.one.populations.project(p)?.shell_electrons.sum();
            if (population - electrons).abs() > 1e-8 {
                return Err(Error::InvalidInput(
                    "periodic restart electron count changed".into(),
                ));
            }
            p.to_vec()
        } else {
            solver
                .solve(&self.one.hamiltonian, electrons * 0.5, 0.0)?
                .density
                .iter()
                .map(|a| a * Complex::new(2.0, 0.0))
                .collect()
        };
        let n = p[0].nrows();
        let count = p.len();
        let mut fock = vec![Matrix::zeros((n, n)); count];
        let mut entropy = 0.0;
        if kt > 0.0 {
            // Construct a thermal state in the current metric before tracking
            // free-energy changes. A restart density remains only a guess.
            self.evaluate(&p, &mut fock)?;
            let thermal = solver.solve(&fock, electrons * 0.5, kt)?;
            entropy = 2.0 * thermal.entropy;
            for (target, source) in p.iter_mut().zip(thermal.density) {
                for (out, value) in target.iter_mut().zip(source) {
                    *out = value * 2.0;
                }
            }
        }
        let mut history = Vec::<Vec<Matrix>>::new();
        let mut errors = Vec::<Array1<f64>>::new();
        let mut diis = crate::scf::diis::DiisCoefficientSolver::new(controls.history);
        let mut previous = f64::INFINITY;
        for iteration in 1..=controls.max_iterations {
            let internal_energy = self.evaluate(&p, &mut fock).map_err(|error| {
                Error::Numerical(format!("periodic SCF iteration {iteration}: {error}"))
            })?;
            let energy = internal_energy - kt * entropy;
            let mut error = Vec::with_capacity(2 * count * n * n);
            let mut residual = 0.0_f64;
            for k in 0..count {
                let fps = fock[k].dot(&p[k]).dot(&self.one.populations.overlap[k]);
                let commutator = &fps - &fps.t().mapv(|v| v.conj());
                for v in &commutator {
                    residual = residual.max(v.norm());
                    error.push(v.re);
                    error.push(v.im);
                }
            }
            if residual <= controls.residual_tolerance
                && (energy - previous).abs() <= controls.energy_tolerance
            {
                // A commuting density may still have excited occupations.
                // Require the current global filling and entropy as well.
                let physical = solver.solve(&fock, electrons * 0.5, kt)?;
                let occupation_error = p
                    .iter()
                    .zip(&physical.density)
                    .flat_map(|(p, q)| p.iter().zip(q).map(|(p, q)| (*p - *q * 2.0).norm()))
                    .fold(0.0, f64::max);
                if occupation_error > controls.residual_tolerance
                    || kt * (entropy - 2.0 * physical.entropy).abs() > controls.energy_tolerance
                {
                    entropy = 2.0 * physical.entropy;
                    history.clear();
                    errors.clear();
                    diis.reset();
                    for (target, source) in p.iter_mut().zip(physical.density) {
                        for (out, value) in target.iter_mut().zip(source) {
                            *out = value * 2.0;
                        }
                    }
                    previous = energy;
                    continue;
                }
                // W=sym(S^-1 F P), valid also for a fractionally occupied
                // degenerate frontier. PFP/2 would incorrectly square those
                // occupations. No terminal solve changes the accepted state.
                let weighted_density = solver.weighted_density(&fock, &p)?;
                return Ok(ScfResult {
                    energy,
                    internal_energy,
                    entropy,
                    density: p,
                    weighted_density,
                    iterations: iteration,
                    residual,
                });
            }
            previous = energy;
            // Once stationarity is satisfied, the remaining energy check
            // needs one fresh physical solve, not extrapolation of nearly
            // zero residual histories into a singular DIIS Gram matrix.
            if residual <= controls.residual_tolerance {
                history.clear();
                errors.clear();
                diis.reset();
                let next = solver.solve(&fock, electrons * 0.5, kt)?;
                entropy = 2.0 * next.entropy;
                for (target, source) in p.iter_mut().zip(next.density) {
                    for (out, value) in target.iter_mut().zip(source) {
                        *out = value * 2.0;
                    }
                }
                continue;
            }
            if history.len() == controls.history {
                history.remove(0);
                errors.remove(0);
            }
            history.push(fock.clone());
            errors.push(Array1::from_vec(error));
            if history.len() > 1 {
                let coefficients = diis.solve_fock_with_gram(errors.len(), |i, j| {
                    errors[i].dot(&errors[j]) / count as f64
                })?;
                for k in 0..count {
                    fock[k].fill(Complex::new(0.0, 0.0));
                    for (h, &c) in history.iter().zip(&coefficients) {
                        for (out, &v) in fock[k].iter_mut().zip(&h[k]) {
                            *out += v * c;
                        }
                    }
                }
            }
            let next = solver.solve(&fock, electrons * 0.5, kt)?;
            entropy = 2.0 * next.entropy;
            for (target, source) in p.iter_mut().zip(next.density) {
                for (out, value) in target.iter_mut().zip(source) {
                    *out = value * 2.0;
                }
            }
        }
        Err(Error::Numerical(format!(
            "periodic SCF exhausted {} iterations",
            controls.max_iterations
        )))
    }

    /// Complete internal energy and restricted physical Fock for the supplied
    /// density. No entropy or SCF convergence is implied by this evaluation.
    pub fn evaluate(&mut self, p: &[Matrix], fock: &mut [Matrix]) -> Result<f64> {
        let basis = &self.prepared.acp_basis;
        let pop = self.one.populations.project(p)?;
        self.state.qat[0].fill(0.0);
        for shell in 0..basis.nsh {
            self.state.qsh[0][shell] = self.state.n0sh[shell] - pop.shell_electrons[shell];
            self.state.qat[0][basis.sh2at[shell]] += self.state.qsh[0][shell];
        }
        self.state.dpat[0] = pop.dipole;
        // Match ElectronicState's INTERNAL_TO_FORTRAN map exactly.
        for (src, dst) in [0, 1, 3, 2, 4, 5].into_iter().enumerate() {
            self.state.qpat[0]
                .row_mut(dst)
                .assign(&pop.quadrupole.row(src));
        }
        let mut energy = self.exchange.evaluate(p, fock)?;
        let (local, local_fock, local_charge) = super::bloch_onsite::evaluate(
            self.exchange.mesh(),
            basis,
            &self.structure,
            self.one.populations.overlap(),
            p,
            self.state.qsh[0].view(),
        )?;
        energy += local;
        for k in 0..p.len() {
            fock[k] += &self.one.hamiltonian[k];
            fock[k] += &local_fock[k];
            energy += p[k]
                .indexed_iter()
                .map(|((i, j), x)| (x * self.one.hamiltonian[k][[j, i]]).re)
                .sum::<f64>()
                / p.len() as f64;
        }
        let mut potential =
            crate::scf::potential::ScfPotentialScratch::new(&self.structure, basis, 1);
        self.shell
            .add_potential_into(&self.structure, basis, &self.state, &mut potential)?;
        energy += self.shell.energy(basis, &self.state)?.total;
        let charges = self.state.qat[0].as_slice().expect("owned charges");
        energy += self.aes.energy(
            &self.structure,
            charges,
            &self.state.dpat[0],
            &self.state.qpat[0],
        )?;
        self.aes.accumulate_potential_into(
            &self.structure,
            charges,
            &self.state.dpat[0],
            &self.state.qpat[0],
            &mut potential,
            0,
        )?;
        energy += self
            .model
            .repulsion_energy_from_pre_scf_state_with_charges(
                &self.prepared.state,
                charges,
                &mut self.cache,
            )?;
        let mut repulsion = vec![0.0; self.structure.natoms];
        self.model
            .repulsion_charge_potential_from_pre_scf_state_with_charges(
                &self.prepared.state,
                charges,
                &mut self.cache,
                &mut repulsion,
            )?;
        energy += self
            .d4
            .scf_energy(&self.structure, &mut self.d4_cache, &self.state)?
            + self.d4_atm
            + self.prepared.atomic_increment_energy;
        let dispersion = self
            .d4
            .scf_potential(&self.structure, &mut self.d4_cache, &self.state)?;
        let mut shell = potential.vsh.column(0).to_owned();
        for s in 0..basis.nsh {
            let a = basis.sh2at[s];
            shell[s] += potential.vat[[a, 0]] + repulsion[a] + dispersion[a] + local_charge[s];
        }
        self.one.populations.add_potential(
            shell.view(),
            potential.vdp.index_axis(ndarray::Axis(2), 0),
            potential.vqp.index_axis(ndarray::Axis(2), 0),
            fock,
        )?;
        if !energy.is_finite() {
            return Err(Error::Numerical("nonfinite periodic objective".into()));
        }
        Ok(energy)
    }
}

/// Construct the momentum-transfer coefficient from explicitly declared
/// physical images. Geometry support is independent of the electronic mesh.
/// Shell coefficients are transformed before AO expansion to avoid one dense
/// AO matrix per image. No minimum-image selection or density repetition is
/// introduced by this constructor.
pub fn interaction_transform(
    mesh: &Mesh,
    structure: &Structure,
    basis: &BasisSet,
    images: &[[i32; 3]],
) -> Result<Vec<Matrix>> {
    if structure.periodic != PeriodicBoundary::Bulk
        || structure.natoms == 0
        || structure.positions.len() != structure.natoms
        || structure.elements.len() != structure.natoms
        || basis.sh2at.len() != basis.nsh
        || basis.ao2sh.len() != basis.nao
        || basis.ish_at.len() != structure.natoms
        || basis.nsh_at.len() != structure.natoms
        || basis.sh2at.iter().any(|&a| a >= structure.natoms)
        || basis.ao2sh.iter().any(|&s| s >= basis.nsh)
        || structure
            .positions
            .iter()
            .any(|p| p.iter().any(|x| !x.is_finite()))
    {
        return Err(Error::InvalidInput(
            "invalid Bloch interaction geometry/basis".into(),
        ));
    }
    let cell = &structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing Bloch cell".into()))?
        .vectors;
    if cell.iter().any(|x| !x.is_finite()) || cell.try_inverse().is_none() {
        return Err(Error::InvalidInput("invalid Bloch interaction cell".into()));
    }
    let support: std::collections::BTreeSet<_> = images.iter().copied().collect();
    if support.is_empty()
        || support.len() != images.len()
        || !support.contains(&[0; 3])
        || support
            .iter()
            .any(|r| r.contains(&i32::MIN) || !support.contains(&r.map(|x| x.saturating_neg())))
    {
        return Err(Error::InvalidInput(
            "Bloch interaction needs unique reciprocal image support including zero".into(),
        ));
    }
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let kernel = mulliken::Kernel::gxtb_2025_defaults();
    // Fold coefficients by translation residue first. Phase work is O(Nk^2),
    // independent of the possibly large physical interaction image count.
    let mut folded = vec![Array2::<f64>::zeros((basis.nsh, basis.nsh)); mesh.len()];
    let parameters: Vec<_> = (0..basis.nsh)
        .flat_map(|i| (0..basis.nsh).map(move |j| (i, j)))
        .map(|(i, j)| {
            let ia = basis.sh2at[i];
            let ja = basis.sh2at[j];
            Ok((
                i,
                j,
                ia,
                ja,
                super::periodic::pair_hardness(structure, basis, i, j, false)?,
                super::periodic::pair_hardness(structure, basis, i, j, ia == ja)?,
            ))
        })
        .collect::<Result<_>>()?;
    for &r in images {
        let shift = cell * nalgebra::Vector3::new(r[0] as f64, r[1] as f64, r[2] as f64);
        let residue: [usize; 3] =
            std::array::from_fn(|a| r[a].rem_euclid(mesh.dimensions[a] as i32) as usize);
        let slot = (residue[0] * mesh.dimensions[1] + residue[1]) * mesh.dimensions[2] + residue[2];
        for &(i, j, ia, ja, offsite, onsite) in &parameters {
            let central = r == [0; 3] && ia == ja;
            let distance = (structure.positions[ja] - structure.positions[ia] + shift).norm();
            if !distance.is_finite() || (!central && distance < 1e-12) {
                return Err(Error::InvalidInput(
                    "invalid/overlapping Bloch interaction image".into(),
                ));
            }
            let hardness = if central { onsite } else { offsite };
            let gamma = mfx_screened_gamma_from_effective_hardness(
                distance,
                refs[[ia, ja]],
                hardness,
                kernel,
            )?;
            folded[slot][[i, j]] += gamma;
        }
    }
    let transformed = mesh.transform(
        basis.nsh,
        folded
            .iter()
            .zip(&mesh.coordinates)
            .map(|(g, r)| (r.map(|v| v as i32), g.view())),
    )?;
    let result: Vec<_> = transformed
        .iter()
        .map(|g| {
            Matrix::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
                g[[basis.ao2sh[i], basis.ao2sh[j]]]
            })
        })
        .collect();
    validate(&result, mesh.len(), Some(basis.nao))?;
    validate_hermitian(&result)?;
    Ok(result)
}

/// Image box whose omitted radial coefficient sum is bounded by `tolerance`
/// for each shell pair. This bounds interaction support, not density sampling
/// or total energy error. Derived from gamma(r)<=U exp(beta*r), beta<0,
/// and disjoint lattice packing balls, as in periodic.rs::support_radius.
pub fn interaction_support(
    structure: &Structure,
    basis: &BasisSet,
    tolerance: f64,
) -> Result<Vec<[i32; 3]>> {
    if structure.periodic != PeriodicBoundary::Bulk
        || structure.natoms == 0
        || structure.positions.len() != structure.natoms
        || structure.elements.len() != structure.natoms
        || structure
            .positions
            .iter()
            .any(|p| p.iter().any(|x| !x.is_finite()))
        || basis.sh2at.len() != basis.nsh
        || basis.sh2at.iter().any(|&a| a >= structure.natoms)
        || basis.ish_at.len() != structure.natoms
        || basis.nsh_at.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "invalid interaction support geometry/basis".into(),
        ));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 || tolerance >= 1.0 {
        return Err(Error::InvalidInput(
            "invalid periodic interaction tail tolerance".into(),
        ));
    }
    let cell = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing periodic cell".into()))?;
    let inverse = cell
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("singular periodic cell".into()))?;
    let rho = 0.5 / inverse.norm();
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let kernel = mulliken::Kernel::gxtb_2025_defaults();
    let mut radius = 0.0_f64;
    for i in 0..basis.nsh {
        for j in 0..=i {
            let beta = kernel.screening_intercept
                + kernel.screening_reference_distance_slope
                    * refs[[basis.sh2at[i], basis.sh2at[j]]];
            if beta >= 0.0 || !beta.is_finite() || !rho.is_finite() || rho <= 0.0 {
                return Err(Error::InvalidInput(
                    "periodic exchange tail has no exponential bound".into(),
                ));
            }
            let u = super::periodic::pair_hardness(structure, basis, i, j, false)?;
            let b = -beta;
            let mut r = 2.0 * rho + 1.0 / b;
            loop {
                let x = r - rho;
                let log = (3.0 * u).ln() - 3.0 * rho.ln() - b * (r - 2.0 * rho)
                    + (x * x / b + 2.0 * x / (b * b) + 2.0 / (b * b * b)).ln();
                if log <= tolerance.ln() {
                    break;
                }
                r += 1.0 / b;
                if !r.is_finite() || r > 1e6 {
                    return Err(Error::InvalidInput("excessive exchange support".into()));
                }
            }
            radius = radius.max(r);
        }
    }
    let mut extent = 0.0_f64;
    for a in &structure.positions {
        for b in &structure.positions {
            extent = extent.max((a - b).norm());
        }
    }
    let bounds: [usize; 3] =
        std::array::from_fn(|a| ((radius + extent) * inverse.row(a).norm()).ceil() as usize);
    let count = bounds.iter().try_fold(1usize, |n, &b| {
        b.checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| n.checked_mul(v))
    });
    if count.is_none_or(|n| n > 2_000_000) {
        return Err(Error::InvalidInput(
            "periodic exchange image budget exceeded".into(),
        ));
    }
    let mut images = Vec::with_capacity(count.unwrap());
    for x in -(bounds[0] as i32)..=bounds[0] as i32 {
        for y in -(bounds[1] as i32)..=bounds[1] as i32 {
            for z in -(bounds[2] as i32)..=bounds[2] as i32 {
                images.push([x, y, z]);
            }
        }
    }
    Ok(images)
}

impl PreparedOneElectron {
    pub fn from_prepared(
        structure: &Structure,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        mesh: &Mesh,
    ) -> Result<Self> {
        if structure.periodic != PeriodicBoundary::Bulk {
            return Err(Error::InvalidInput(
                "Bloch preparation requires bulk periodicity".into(),
            ));
        }
        let basis = &prepared.acp_basis;
        let h0 = crate::xtb::h0::CoreHamiltonian::new_gxtb(structure, &prepared.h0_basis)?;
        let levels = crate::xtb::gxtb::model::gxtb_h0_shell_selfenergy_from_internal_cn(
            &h0,
            &prepared.h0_basis,
            structure,
            &prepared.state,
        )?;
        let (_, eht) = h0.build_gxtb_hamiltonian_images_at_cutoff(
            structure,
            &prepared.h0_basis,
            &levels,
            basis.realspace_cutoff(None),
        )?;
        let mut hamiltonian = mesh.transform(basis.nao, eht.iter().map(|(&r, a)| (r, a.view())))?;
        let field = crate::xtb::h0::gxtb_h0_anisotropy_field(structure)?;
        let (_, images) = crate::integral::multipole::compute_multipole_fused_images(
            basis,
            structure,
            Some(field.view()),
        )?;
        let vector = mesh.integral_component(basis.nao, &images, 10)?;
        let acp =
            crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables())?
                .periodic_bloch_hamiltonian(
                    structure,
                    basis,
                    prepared.state.coordination_numbers().internal(),
                    mesh,
                )?;
        for k in 0..mesh.len() {
            hamiltonian[k] += &vector[k];
            hamiltonian[k] += &acp[k];
        }
        validate_hermitian(&hamiltonian)?;
        let populations = PopulationProjector::new(mesh, basis, &images)?;
        Ok(Self {
            hamiltonian,
            populations,
        })
    }
}

/// Uniform Gamma-centered mesh. Cell and k indices share lexicographic order.
pub struct Mesh {
    dimensions: [usize; 3],
    coordinates: Vec<[usize; 3]>,
}

impl Mesh {
    pub fn new(dimensions: [usize; 3]) -> Result<Self> {
        let count =
            dimensions
                .iter()
                .try_fold(1usize, |n, &m| if m == 0 { None } else { n.checked_mul(m) });
        let count = count
            .filter(|&n| n <= 32768)
            .ok_or_else(|| Error::InvalidInput("invalid or excessive Bloch mesh".into()))?;
        let mut coordinates = Vec::with_capacity(count);
        for x in 0..dimensions[0] {
            for y in 0..dimensions[1] {
                for z in 0..dimensions[2] {
                    coordinates.push([x, y, z]);
                }
            }
        }
        Ok(Self {
            dimensions,
            coordinates,
        })
    }

    pub fn len(&self) -> usize {
        self.coordinates.len()
    }
    pub fn is_empty(&self) -> bool {
        self.coordinates.is_empty()
    }

    fn difference(&self, k: usize, q: usize) -> usize {
        let r: [usize; 3] = std::array::from_fn(|a| {
            (self.coordinates[k][a] + self.dimensions[a] - self.coordinates[q][a])
                % self.dimensions[a]
        });
        (r[0] * self.dimensions[1] + r[1]) * self.dimensions[2] + r[2]
    }

    /// Phase uses integer translations, so wrapping an image by mesh periods
    /// is exact at this quadrature; no geometric nearest image is selected.
    fn phase(&self, k: usize, r: [i32; 3]) -> Complex<f64> {
        let angle = std::f64::consts::TAU
            * (0..3)
                .map(|a| {
                    self.coordinates[k][a] as f64
                        * r[a].rem_euclid(self.dimensions[a] as i32) as f64
                        / self.dimensions[a] as f64
                })
                .sum::<f64>();
        Complex::new(angle.cos(), angle.sin())
    }

    #[allow(dead_code)]
    pub(crate) fn image_phase(&self, k: usize, r: [i32; 3]) -> Complex<f64> {
        self.phase(k, r)
    }

    /// Transform explicit real image blocks without normalizing their sum.
    /// Applies equally to overlap, H0 and exchange coefficient fields.
    pub fn transform<'a>(
        &self,
        n: usize,
        images: impl IntoIterator<Item = ([i32; 3], ArrayView2<'a, f64>)>,
    ) -> Result<Vec<Matrix>> {
        if n == 0 {
            return Err(Error::InvalidInput("empty Bloch AO domain".into()));
        }
        let mut out = vec![Matrix::zeros((n, n)); self.len()];
        for (r, block) in images {
            if block.dim() != (n, n) || block.iter().any(|x| !x.is_finite()) {
                return Err(Error::InvalidInput("invalid Bloch image block".into()));
            }
            let slot = self.residue(r);
            for (value, &x) in out[slot].iter_mut().zip(block) {
                *value += Complex::new(x, 0.0);
            }
        }
        let mut work = vec![Matrix::zeros((n, n)); self.len()];
        transform_mesh(self, &mut out, &mut work, false);
        Ok(out)
    }

    pub(crate) fn residue(&self, r: [i32; 3]) -> usize {
        let r: [usize; 3] =
            std::array::from_fn(|a| r[a].rem_euclid(self.dimensions[a] as i32) as usize);
        (r[0] * self.dimensions[1] + r[1]) * self.dimensions[2] + r[2]
    }

    pub fn images(&self, values: &[Matrix]) -> Result<Vec<Matrix>> {
        let n = validate(values, self.len(), None)?;
        let mut out = values.to_vec();
        let mut work = vec![Matrix::zeros((n, n)); self.len()];
        transform_mesh(self, &mut out, &mut work, true);
        Ok(out)
    }

    pub(crate) fn transform_rectangular(&self, values: &mut [Matrix], inverse: bool) -> Result<()> {
        let shape = values
            .first()
            .map(|a| a.dim())
            .ok_or_else(|| Error::InvalidInput("empty rectangular transform".into()))?;
        if values.len() != self.len()
            || values.iter().any(|a| {
                a.dim() != shape || a.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
            })
        {
            return Err(Error::InvalidInput("invalid rectangular transform".into()));
        }
        let mut work = vec![Matrix::zeros(shape); self.len()];
        transform_mesh(self, values, &mut work, inverse);
        Ok(())
    }

    /// Inverse transform at a requested physical translation. Complex output
    /// supports states without time-reversal symmetry; no imaginary part is discarded.
    pub fn image(&self, values: &[Matrix], r: [i32; 3]) -> Result<Matrix> {
        let n = validate(values, self.len(), None)?;
        let mut out = Matrix::zeros((n, n));
        for (k, block) in values.iter().enumerate() {
            let phase = self.phase(k, r).conj() / self.len() as f64;
            for (value, &x) in out.iter_mut().zip(block) {
                *value += phase * x;
            }
        }
        Ok(out)
    }

    /// Transform captured shell/image integrals directly into primitive-sized
    /// Bloch blocks, without materializing a dense matrix for every image.
    /// Components: 0 overlap, 1..3 dipoles, 4..9 quadrupoles, 10 vector H0.
    pub fn integral_component(
        &self,
        n: usize,
        images: &[crate::integral::multipole::ImageMultipoleBlock],
        component: usize,
    ) -> Result<Vec<Matrix>> {
        if n == 0 || component > 10 {
            return Err(Error::InvalidInput(
                "invalid Bloch integral component".into(),
            ));
        }
        let mut out = vec![Matrix::zeros((n, n)); self.len()];
        for image in images {
            let a = match component {
                0 => &image.overlap,
                1..=3 => &image.dipole[component - 1],
                4..=9 => &image.quadrupole[component - 4],
                _ => &image.local_vector_h0,
            };
            if image.row_start.checked_add(a.nrows()).is_none_or(|v| v > n)
                || image.col_start.checked_add(a.ncols()).is_none_or(|v| v > n)
                || a.iter().any(|x| !x.is_finite())
            {
                return Err(Error::InvalidInput(
                    "invalid captured Bloch integral".into(),
                ));
            }
            let slot = self.residue(image.translation);
            for ((i, j), &value) in a.indexed_iter() {
                out[slot][[image.row_start + i, image.col_start + j]] += Complex::new(value, 0.0);
            }
        }
        let mut work = vec![Matrix::zeros((n, n)); self.len()];
        transform_mesh(self, &mut out, &mut work, false);
        Ok(out)
    }
}

/// Primitive-cell charge and multipole projection, and its exact linear
/// potential adjoint. Supplies the existing atom/shell energy owners with
/// periodically normalized observables instead of a folded Gamma density.
pub struct PopulationProjector {
    overlap: Vec<Matrix>,
    dipole: [Vec<Matrix>; 3],
    quadrupole: [Vec<Matrix>; 6],
    ao_shell: Vec<usize>,
    ao_atom: Vec<usize>,
    shells: usize,
    atoms: usize,
}

pub struct Populations {
    /// Electron populations; subtract from the method reference to get q_shell.
    pub shell_electrons: Array1<f64>,
    /// Electronic moments with the charge sign, in the existing local convention.
    pub dipole: Array2<f64>,
    pub quadrupole: Array2<f64>,
}

impl PopulationProjector {
    pub fn new(
        mesh: &Mesh,
        basis: &BasisSet,
        images: &[crate::integral::multipole::ImageMultipoleBlock],
    ) -> Result<Self> {
        let overlap = mesh.integral_component(basis.nao, images, 0)?;
        validate_hermitian(&overlap)?;
        let dipole = (1..=3)
            .map(|c| mesh.integral_component(basis.nao, images, c))
            .collect::<Result<Vec<_>>>()?;
        let quadrupole = (4..=9)
            .map(|c| mesh.integral_component(basis.nao, images, c))
            .collect::<Result<Vec<_>>>()?;
        if basis.ao2sh.len() != basis.nao
            || basis.ao2at.len() != basis.nao
            || basis.ao2sh.iter().any(|&s| s >= basis.nsh)
            || basis.ao2at.iter().any(|&a| a >= basis.nsh_at.len())
        {
            return Err(Error::InvalidInput(
                "invalid periodic population mapping".into(),
            ));
        }
        Ok(Self {
            overlap,
            dipole: dipole.try_into().unwrap(),
            quadrupole: quadrupole.try_into().unwrap(),
            ao_shell: basis.ao2sh.clone(),
            ao_atom: basis.ao2at.clone(),
            shells: basis.nsh,
            atoms: basis.nsh_at.len(),
        })
    }

    pub fn overlap(&self) -> &[Matrix] {
        &self.overlap
    }

    pub fn project(&self, density: &[Matrix]) -> Result<Populations> {
        let n = validate(density, self.overlap.len(), Some(self.ao_shell.len()))?;
        validate_hermitian(density)?;
        let weight = 1.0 / density.len() as f64;
        let mut result = Populations {
            shell_electrons: Array1::zeros(self.shells),
            dipole: Array2::zeros((3, self.atoms)),
            quadrupole: Array2::zeros((6, self.atoms)),
        };
        for k in 0..density.len() {
            for j in 0..n {
                for i in 0..n {
                    let p = density[k][[j, i]] * weight;
                    result.shell_electrons[self.ao_shell[j]] += (p * self.overlap[k][[i, j]]).re;
                    for a in 0..3 {
                        result.dipole[[a, self.ao_atom[j]]] -= (p * self.dipole[a][k][[i, j]]).re;
                    }
                    for a in 0..6 {
                        result.quadrupole[[a, self.ao_atom[j]]] -=
                            (p * self.quadrupole[a][k][[i, j]]).re;
                    }
                }
            }
        }
        Ok(result)
    }

    /// Add dE/dP for shell-charge, dipole and quadrupole potentials. Shell
    /// potentials include any atom potential distributed by the existing owner.
    pub fn add_potential(
        &self,
        shell: ArrayView1<'_, f64>,
        dipole: ArrayView2<'_, f64>,
        quadrupole: ArrayView2<'_, f64>,
        fock: &mut [Matrix],
    ) -> Result<()> {
        let n = validate(fock, self.overlap.len(), Some(self.ao_shell.len()))?;
        if shell.len() != self.shells
            || dipole.dim() != (3, self.atoms)
            || quadrupole.dim() != (6, self.atoms)
            || shell
                .iter()
                .chain(dipole.iter())
                .chain(quadrupole.iter())
                .any(|x| !x.is_finite())
        {
            return Err(Error::InvalidInput(
                "invalid periodic population potential".into(),
            ));
        }
        for k in 0..fock.len() {
            for i in 0..n {
                for j in 0..n {
                    let mut value = self.overlap[k][[i, j]]
                        * (shell[self.ao_shell[i]] + shell[self.ao_shell[j]]);
                    for a in 0..3 {
                        value += self.dipole[a][k][[i, j]] * dipole[[a, self.ao_atom[j]]]
                            + self.dipole[a][k][[j, i]].conj() * dipole[[a, self.ao_atom[i]]];
                    }
                    for a in 0..6 {
                        value += self.quadrupole[a][k][[i, j]] * quadrupole[[a, self.ao_atom[j]]]
                            + self.quadrupole[a][k][[j, i]].conj()
                                * quadrupole[[a, self.ao_atom[i]]];
                    }
                    fock[k][[i, j]] -= value * 0.5;
                }
            }
        }
        validate_hermitian(fock)
    }
}

fn validate(values: &[Matrix], count: usize, width: Option<usize>) -> Result<usize> {
    let n = width.unwrap_or_else(|| values.first().map_or(0, |a| a.nrows()));
    if n == 0
        || values.len() != count
        || values
            .iter()
            .any(|a| a.dim() != (n, n) || a.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()))
    {
        return Err(Error::InvalidInput(
            "invalid Bloch matrix layout or value".into(),
        ));
    }
    Ok(n)
}

fn validate_hermitian(values: &[Matrix]) -> Result<()> {
    for a in values {
        for ((i, j), v) in a.indexed_iter() {
            if (*v - a[[j, i]].conj()).norm() > 1e-11 * (1.0 + v.norm()) {
                return Err(Error::InvalidInput("non-Hermitian Bloch operator".into()));
            }
        }
    }
    Ok(())
}

/// Electronic state for one spin channel on a uniform mesh. Occupations are
/// globally assigned across all k points (maximum one electron per band).
pub struct BandState {
    pub density: Vec<Matrix>,
    pub weighted_density: Vec<Matrix>,
    pub eigenvalues: Vec<Vec<f64>>,
    pub occupations: Vec<Vec<f64>>,
    pub electrons_per_cell: f64,
    pub max_residual: f64,
    /// Dimensionless entropy per physical cell for this spin channel.
    pub entropy: f64,
}

/// Solve the generalized Hermitian pencils, then fill their combined spectrum
/// with one chemical potential. Geometry inverse factors also supply W.
pub struct BandSolver {
    mesh: Mesh,
    overlap: Vec<Matrix>,
    inverse_lower: Vec<nalgebra::DMatrix<Complex<f64>>>,
    prepared: std::cell::RefCell<Vec<Option<PreparedPencil>>>,
}

struct PreparedPencil {
    solver: crate::scf::solver::GeneralizedEigenSolver,
    overlap: Array2<f64>,
    hamiltonian: Array2<f64>,
    values: Array1<f64>,
    vectors: Array2<f64>,
}

impl PreparedPencil {
    fn new(overlap: Array2<f64>) -> Result<Self> {
        let n = overlap.nrows();
        let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
            n,
            crate::scf::ScfEigensolver::Sygvd,
        )?;
        solver.prepare_overlap(&overlap)?;
        Ok(Self {
            solver,
            overlap,
            hamiltonian: Array2::zeros((n, n)),
            values: Array1::zeros(n),
            vectors: Array2::zeros((n, n)),
        })
    }
    fn solve(&mut self, f: &nalgebra::DMatrix<Complex<f64>>, embedded: bool) -> Result<()> {
        let n = f.nrows();
        for ((i, j), value) in self.hamiltonian.indexed_iter_mut() {
            let v = f[(i % n, j % n)];
            *value = if !embedded {
                v.re
            } else {
                match (i < n, j < n) {
                    (true, true) | (false, false) => v.re,
                    (true, false) => -v.im,
                    (false, true) => v.im,
                }
            };
        }
        self.solver.solve_into_prepared_in_place(
            &mut self.hamiltonian,
            &self.overlap,
            &mut self.values,
            &mut self.vectors,
        )
    }
}

impl BandSolver {
    pub fn new(mesh: Mesh, overlap: Vec<Matrix>) -> Result<Self> {
        validate(&overlap, mesh.len(), None)?;
        validate_hermitian(&overlap)?;
        let mut inverse_lower = Vec::with_capacity(mesh.len());
        for s in &overlap {
            let n = s.nrows();
            let matrix = nalgebra::DMatrix::from_fn(n, n, |i, j| s[[i, j]]);
            let lower = matrix
                .cholesky()
                .ok_or_else(|| Error::Numerical("Bloch overlap is not positive definite".into()))?
                .l();
            inverse_lower.push(
                lower
                    .try_inverse()
                    .ok_or_else(|| Error::Numerical("singular Bloch overlap factor".into()))?,
            );
        }
        let prepared = std::cell::RefCell::new((0..mesh.len()).map(|_| None).collect());
        Ok(Self {
            mesh,
            overlap,
            inverse_lower,
            prepared,
        })
    }

    pub fn weighted_density(&self, fock: &[Matrix], density: &[Matrix]) -> Result<Vec<Matrix>> {
        let n = validate(fock, self.mesh.len(), Some(self.overlap[0].nrows()))?;
        validate(density, self.mesh.len(), Some(n))?;
        validate_hermitian(fock)?;
        validate_hermitian(density)?;
        Ok((0..self.mesh.len())
            .map(|k| {
                let inverse = self.inverse_lower[k].adjoint() * &self.inverse_lower[k];
                let inverse = Matrix::from_shape_fn((n, n), |(i, j)| inverse[(i, j)]);
                let raw = inverse.dot(&fock[k]).dot(&density[k]);
                (&raw + &raw.t().mapv(|v| v.conj())) * Complex::new(0.5, 0.0)
            })
            .collect())
    }

    pub fn solve(&self, fock: &[Matrix], electrons_per_cell: f64, kt: f64) -> Result<BandState> {
        let n = validate(fock, self.mesh.len(), Some(self.overlap[0].nrows()))?;
        validate_hermitian(fock)?;
        if !electrons_per_cell.is_finite()
            || !(0.0..=n as f64).contains(&electrons_per_cell)
            || !kt.is_finite()
            || kt < 0.0
        {
            return Err(Error::InvalidInput(
                "invalid Bloch population/temperature".into(),
            ));
        }
        let mut vectors = Vec::<nalgebra::DMatrix<Complex<f64>>>::with_capacity(self.mesh.len());
        let mut eigenvalues = Vec::<Vec<f64>>::with_capacity(self.mesh.len());
        let mut spectrum = Vec::with_capacity(n * self.mesh.len());
        let mut max_residual = 0.0_f64;
        let mut prepared = self.prepared.borrow_mut();
        for (k, f) in fock.iter().enumerate() {
            let reverse = self.mesh.difference(0, k);
            if reverse < k
                && f.iter()
                    .zip(&fock[reverse])
                    .all(|(a, b)| (*a - b.conj()).norm() < 1e-13 * (1.0 + a.norm()))
                && self.overlap[k]
                    .iter()
                    .zip(&self.overlap[reverse])
                    .all(|(a, b)| (*a - b.conj()).norm() < 1e-13 * (1.0 + a.norm()))
            {
                let values = eigenvalues[reverse].clone();
                for (band, &e) in values.iter().enumerate() {
                    spectrum.push((e, k, band));
                }
                eigenvalues.push(values);
                vectors.push(vectors[reverse].map(|x| x.conj()));
                continue;
            }
            let f = nalgebra::DMatrix::from_fn(n, n, |i, j| f[[i, j]]);
            let s = nalgebra::DMatrix::from_fn(n, n, |i, j| self.overlap[k][[i, j]]);
            let (energies, c) = if f.iter().chain(s.iter()).all(|v| v.im.abs() < 1e-14) {
                let sr = Array2::from_shape_fn((n, n), |(i, j)| s[(i, j)].re);
                if prepared[k].as_ref().is_none_or(|p| p.overlap.nrows() != n) {
                    prepared[k] = Some(PreparedPencil::new(sr)?);
                }
                let pencil = prepared[k].as_mut().expect("prepared pencil");
                pencil.solve(&f, false)?;
                let values = &pencil.values;
                let vectors = &pencil.vectors;
                (
                    values.to_vec(),
                    nalgebra::DMatrix::from_fn(n, n, |i, j| Complex::new(vectors[[i, j]], 0.0)),
                )
            } else {
                // Real representation of the complex Hermitian pencil. Each
                // physical vector has two real representatives related by i.
                // Select independent complex vectors in the overlap metric.
                let embed = |a: &nalgebra::DMatrix<Complex<f64>>| {
                    Array2::from_shape_fn((2 * n, 2 * n), |(i, j)| {
                        let v = a[(i % n, j % n)];
                        match (i < n, j < n) {
                            (true, true) | (false, false) => v.re,
                            (true, false) => -v.im,
                            (false, true) => v.im,
                        }
                    })
                };
                if prepared[k]
                    .as_ref()
                    .is_none_or(|p| p.overlap.nrows() != 2 * n)
                {
                    prepared[k] = Some(PreparedPencil::new(embed(&s))?);
                }
                let pencil = prepared[k].as_mut().expect("prepared pencil");
                pencil.solve(&f, true)?;
                let values = &pencil.values;
                let real = &pencil.vectors;
                let mut columns = Vec::<nalgebra::DVector<Complex<f64>>>::with_capacity(n);
                let mut energies = Vec::with_capacity(n);
                for rank in 0..2 * n {
                    let mut v = nalgebra::DVector::from_fn(n, |i, _| {
                        Complex::new(real[[i, rank]], real[[n + i, rank]])
                    });
                    for _ in 0..2 {
                        for old in &columns {
                            let coefficient = old.dotc(&(&s * &v));
                            v -= old * coefficient;
                        }
                    }
                    let norm = v.dotc(&(&s * &v)).re;
                    // The real pencil returns two representatives of each
                    // complex direction. Numerical remnants of the second
                    // copy must not be normalized into a spurious orbital.
                    // Accept rank only on the scale of an O(1) eigenvector;
                    // the physical residual below remains the accuracy gate.
                    if norm < 1e-6 {
                        continue;
                    }
                    v *= Complex::new(1.0 / norm.sqrt(), 0.0);
                    columns.push(v);
                    energies.push(values[rank]);
                    if columns.len() == n {
                        break;
                    }
                }
                if columns.len() != n {
                    return Err(Error::Numerical("complex Bloch pencil lost rank".into()));
                }
                (energies, nalgebra::DMatrix::from_columns(&columns))
            };
            let diagonal = nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                n,
                energies.iter().map(|&x| Complex::new(x, 0.0)),
            ));
            let residual = &f * &c - &s * &c * diagonal;
            max_residual = residual
                .iter()
                .map(|v| v.norm())
                .fold(max_residual, f64::max);
            let metric = c.adjoint() * &s * &c - nalgebra::DMatrix::identity(n, n);
            if metric
                .iter()
                .any(|v| !v.norm().is_finite() || v.norm() > 1e-10)
            {
                return Err(Error::Numerical(
                    "Bloch orbitals failed metric check".into(),
                ));
            }
            for (band, &e) in energies.iter().enumerate() {
                spectrum.push((e, k, band));
            }
            eigenvalues.push(energies);
            vectors.push(c);
        }
        if !max_residual.is_finite() || max_residual > 1e-9 {
            return Err(Error::Numerical(format!(
                "Bloch eigenpair residual {max_residual:e}"
            )));
        }
        spectrum.sort_by(|a, b| a.0.total_cmp(&b.0));
        let energies = Array1::from_iter(spectrum.iter().map(|x| x.0));
        let total = electrons_per_cell * self.mesh.len() as f64;
        let mut filling = periodic_filling(total, kt, &energies)?;
        // At zero temperature use an equal ensemble for exactly degenerate
        // frontier levels, preserving k/-k symmetry instead of list ordering.
        if kt == 0.0 {
            let mut begin = 0;
            while begin < spectrum.len() {
                let mut end = begin + 1;
                while end < spectrum.len() && spectrum[end].0 == spectrum[begin].0 {
                    end += 1;
                }
                let population = filling.slice(s![begin..end]).sum() / (end - begin) as f64;
                filling.slice_mut(s![begin..end]).fill(population);
                begin = end;
            }
        }
        let mut occupations = vec![vec![0.0; n]; self.mesh.len()];
        for (rank, &(_, k, band)) in spectrum.iter().enumerate() {
            occupations[k][band] = filling[rank];
        }
        let mut density = vec![Matrix::zeros((n, n)); self.mesh.len()];
        let mut weighted_density = density.clone();
        for k in 0..self.mesh.len() {
            for i in 0..n {
                for j in 0..n {
                    for band in 0..n {
                        let value = vectors[k][(i, band)]
                            * vectors[k][(j, band)].conj()
                            * occupations[k][band];
                        density[k][[i, j]] += value;
                        weighted_density[k][[i, j]] += value * eigenvalues[k][band];
                    }
                }
            }
        }
        let population = filling.sum() / self.mesh.len() as f64;
        if (population - electrons_per_cell).abs() > 1e-8 {
            return Err(Error::Numerical(
                "Bloch occupations changed electron count".into(),
            ));
        }
        Ok(BandState {
            density,
            weighted_density,
            eigenvalues,
            occupations,
            electrons_per_cell: population,
            max_residual,
            entropy: filling
                .iter()
                .filter(|&&f| f > 0.0 && f < 1.0)
                .map(|&f| -f * f.ln() - (1.0 - f) * (1.0 - f).ln())
                .sum::<f64>()
                / self.mesh.len() as f64,
        })
    }
}

/// The Fermi function is the one in ref/tblite/src/tblite/wavefunction/fermi.f90.
/// Its molecular integer HOMO target is replaced by the actual mesh population.
/// Bracketing keeps the chemical-potential solve bounded in narrow/gapped bands.
fn periodic_filling(total: f64, kt: f64, energies: &Array1<f64>) -> Result<Array1<f64>> {
    let (_, mut filling) = crate::electronic::fermi::get_aufbau_filling(total, energies.len());
    if kt == 0.0 || total == 0.0 || total == energies.len() as f64 {
        return Ok(filling);
    }
    let mut lower = energies[0] - 50.0 * kt;
    let mut upper = energies[energies.len() - 1] + 50.0 * kt;
    if !lower.is_finite() || !upper.is_finite() {
        return Err(Error::Numerical(
            "nonfinite periodic chemical-potential bracket".into(),
        ));
    }
    for _ in 0..200 {
        let chemical_potential = 0.5 * lower + 0.5 * upper;
        for (occupation, &energy) in filling.iter_mut().zip(energies) {
            *occupation = crate::electronic::fermi::fermi_dirac(energy, chemical_potential, kt);
        }
        let population = filling.sum();
        if (population - total).abs() <= 1e-12 {
            return Ok(filling);
        }
        if population < total {
            lower = chemical_potential;
        } else {
            upper = chemical_potential;
        }
    }
    Err(Error::Numerical(
        "periodic chemical potential did not converge".into(),
    ))
}

/// Geometry-owned coefficient transform and overlap, plus reusable SCF work.
/// This is the exchange functional engine; it does not choose occupations,
/// mix densities, or assert convergence of the surrounding electronic problem.
pub struct Exchange {
    mesh: Mesh,
    overlap: Vec<Matrix>,
    gamma: Vec<Matrix>,
    transform_work: Vec<Matrix>,
    sp: Vec<Matrix>,
    ps: Vec<Matrix>,
    sps: Vec<Matrix>,
    weighted: Vec<Matrix>,
    temporary: Matrix,
}

/// Explicit interaction-coefficient response only. The complete force also
/// needs integral, descriptor, local energy and overlap/Pulay responses.
pub struct InteractionResponse {
    pub gradient: Array2<f64>,
    pub deformation_derivative: Array2<f64>,
}

impl Exchange {
    pub fn interaction_response(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        images: &[[i32; 3]],
        density: &[Matrix],
    ) -> Result<InteractionResponse> {
        let translations: Vec<_> = self
            .mesh
            .coordinates
            .iter()
            .map(|r| r.map(|v| v as i32))
            .collect();
        let weights = self.kernel_responses(density, &translations)?;
        let mut shell_weights = vec![Array2::<f64>::zeros((basis.nsh, basis.nsh)); self.mesh.len()];
        if basis.nao != self.overlap[0].nrows()
            || basis.ao2sh.len() != basis.nao
            || basis.ao2sh.iter().any(|&s| s >= basis.nsh)
            || basis.sh2at.len() != basis.nsh
            || basis.sh2at.iter().any(|&a| a >= structure.natoms)
            || structure.positions.len() != structure.natoms
        {
            return Err(Error::InvalidInput(
                "invalid periodic exchange response mapping".into(),
            ));
        }
        for (target, source) in shell_weights.iter_mut().zip(weights) {
            for ((i, j), v) in source.indexed_iter() {
                target[[basis.ao2sh[i], basis.ao2sh[j]]] += v;
            }
        }
        let cell = &structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("missing response cell".into()))?
            .vectors;
        let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
        let kernel = mulliken::Kernel::gxtb_2025_defaults();
        let mut response = InteractionResponse {
            gradient: Array2::zeros((structure.natoms, 3)),
            deformation_derivative: Array2::zeros((3, 3)),
        };
        let parameters: Vec<_> = (0..basis.nsh)
            .flat_map(|i| (0..basis.nsh).map(move |j| (i, j)))
            .map(|(i, j)| {
                Ok((
                    i,
                    j,
                    basis.sh2at[i],
                    basis.sh2at[j],
                    super::periodic::pair_hardness(structure, basis, i, j, false)?,
                ))
            })
            .collect::<Result<_>>()?;
        for &r in images {
            let residue: [usize; 3] =
                std::array::from_fn(|a| r[a].rem_euclid(self.mesh.dimensions[a] as i32) as usize);
            let slot = (residue[0] * self.mesh.dimensions[1] + residue[1])
                * self.mesh.dimensions[2]
                + residue[2];
            let shift = cell * nalgebra::Vector3::new(r[0] as f64, r[1] as f64, r[2] as f64);
            for &(i, j, ia, ja, hardness) in &parameters {
                if ia == ja && r == [0; 3] {
                    continue;
                }
                let v = structure.positions[ja] - structure.positions[ia] + shift;
                let distance = v.norm();
                if !distance.is_finite() || distance < 1e-12 {
                    return Err(Error::InvalidInput(
                        "invalid exchange response image".into(),
                    ));
                }
                let radial = shell_weights[slot][[i, j]]
                    * mfx_screened_gamma_radial_derivative_from_effective_hardness(
                        distance,
                        refs[[ia, ja]],
                        hardness,
                        kernel,
                    )?
                    / distance;
                for a in 0..3 {
                    response.gradient[[ja, a]] += radial * v[a];
                    response.gradient[[ia, a]] -= radial * v[a];
                    for b in 0..3 {
                        response.deformation_derivative[[a, b]] += radial * v[a] * v[b];
                    }
                }
            }
        }
        if response
            .gradient
            .iter()
            .chain(response.deformation_derivative.iter())
            .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical(
                "nonfinite periodic exchange response".into(),
            ));
        }
        Ok(response)
    }

    pub fn new(mesh: Mesh, overlap: Vec<Matrix>, gamma: Vec<Matrix>) -> Result<Self> {
        let n = validate(&overlap, mesh.len(), None)?;
        validate(&gamma, mesh.len(), Some(n))?;
        validate_hermitian(&overlap)?;
        validate_hermitian(&gamma)?;
        let zero = vec![Matrix::zeros((n, n)); mesh.len()];
        let mut gamma_real = gamma;
        let mut transform_work = zero.clone();
        transform_mesh(&mesh, &mut gamma_real, &mut transform_work, true);
        Ok(Self {
            mesh,
            overlap,
            gamma: gamma_real,
            transform_work,
            sp: zero.clone(),
            ps: zero.clone(),
            sps: zero.clone(),
            weighted: zero,
            temporary: Matrix::zeros((n, n)),
        })
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Fill the overlap derivative operator of the same restricted energy.
    /// Contraction is (1/Nk) sum_k Re Tr(G_S(k) dS(k)). This is the
    /// explicit exchange integral response, before the SCF Pulay contribution.
    pub fn overlap_response(&mut self, density: &[Matrix], out: &mut [Matrix]) -> Result<()> {
        let n = self.overlap[0].nrows();
        validate(density, self.mesh.len(), Some(n))?;
        validate(out, self.mesh.len(), Some(n))?;
        validate_hermitian(density)?;
        use ndarray::linalg::general_mat_mul;
        let one = Complex::new(1.0, 0.0);
        let zero = Complex::new(0.0, 0.0);
        let factor = Complex::new(-0.125, 0.0);
        for k in 0..self.mesh.len() {
            general_mat_mul(one, &self.overlap[k], &density[k], zero, &mut self.sp[k]);
            general_mat_mul(one, &density[k], &self.overlap[k], zero, &mut self.ps[k]);
        }
        contract(
            &self.mesh,
            &self.gamma,
            &self.ps,
            &mut self.weighted,
            &mut self.transform_work,
        );
        for k in 0..self.mesh.len() {
            general_mat_mul(factor, &self.weighted[k], &density[k], zero, &mut out[k]);
        }
        contract(
            &self.mesh,
            &self.gamma,
            &self.sp,
            &mut self.weighted,
            &mut self.transform_work,
        );
        for k in 0..self.mesh.len() {
            general_mat_mul(factor, &density[k], &self.weighted[k], one, &mut out[k]);
        }
        contract(
            &self.mesh,
            &self.gamma,
            density,
            &mut self.weighted,
            &mut self.transform_work,
        );
        for k in 0..self.mesh.len() {
            general_mat_mul(factor, &self.weighted[k], &self.sp[k], one, &mut out[k]);
            general_mat_mul(factor, &self.ps[k], &self.weighted[k], one, &mut out[k]);
        }
        validate(out, self.mesh.len(), Some(n))?;
        validate_hermitian(out)
    }

    /// Kernel responses at physical images, recomputing products for the
    /// supplied density so no stale state from an earlier evaluation is used.
    pub fn kernel_responses(
        &mut self,
        density: &[Matrix],
        translations: &[[i32; 3]],
    ) -> Result<Vec<Array2<f64>>> {
        let n = validate(density, self.mesh.len(), Some(self.overlap[0].nrows()))?;
        validate_hermitian(density)?;
        use ndarray::linalg::general_mat_mul;
        let one = Complex::new(1.0, 0.0);
        let zero = Complex::new(0.0, 0.0);
        for k in 0..self.mesh.len() {
            general_mat_mul(one, &self.overlap[k], &density[k], zero, &mut self.sp[k]);
            general_mat_mul(one, &density[k], &self.overlap[k], zero, &mut self.ps[k]);
            general_mat_mul(one, &self.sp[k], &self.overlap[k], zero, &mut self.sps[k]);
        }
        let pr = self.mesh.images(density)?;
        let ar = self.mesh.images(&self.sp)?;
        let cr = self.mesh.images(&self.ps)?;
        let br = self.mesh.images(&self.sps)?;
        translations
            .iter()
            .map(|&r| {
                let slot = self.mesh.residue(r);
                let p = &pr[slot];
                let sp = &ar[slot];
                let ps = &cr[slot];
                let sps = &br[slot];
                Ok(Array2::from_shape_fn((n, n), |(i, j)| {
                    -0.125 * (sp[[i, j]].conj() * ps[[i, j]] + p[[i, j]].conj() * sps[[i, j]]).re
                }))
            })
            .collect()
    }

    /// Fill the restricted Fock and return exchange energy per physical cell.
    /// For a single-spin density, use twice this Fock/energy and sum spins.
    /// The caller owns output storage, allowing reuse on every SCF cycle.
    pub fn evaluate(&mut self, density: &[Matrix], fock: &mut [Matrix]) -> Result<f64> {
        let n = self.overlap[0].nrows();
        validate(density, self.mesh.len(), Some(n))?;
        validate(fock, self.mesh.len(), Some(n))?;
        validate_hermitian(density)?;
        use ndarray::linalg::general_mat_mul;
        let one = Complex::new(1.0, 0.0);
        let zero = Complex::new(0.0, 0.0);
        let factor = Complex::new(-0.125, 0.0);
        for k in 0..self.mesh.len() {
            general_mat_mul(one, &self.overlap[k], &density[k], zero, &mut self.sp[k]);
            general_mat_mul(one, &density[k], &self.overlap[k], zero, &mut self.ps[k]);
            general_mat_mul(one, &self.sp[k], &self.overlap[k], zero, &mut self.sps[k]);
        }
        contract(
            &self.mesh,
            &self.gamma,
            &self.sp,
            &mut self.weighted,
            &mut self.transform_work,
        );
        for k in 0..self.mesh.len() {
            general_mat_mul(
                factor,
                &self.weighted[k],
                &self.overlap[k],
                zero,
                &mut fock[k],
            );
        }
        contract(
            &self.mesh,
            &self.gamma,
            &self.sps,
            &mut self.weighted,
            &mut self.transform_work,
        );
        for k in 0..self.mesh.len() {
            for (f, &w) in fock[k].iter_mut().zip(&self.weighted[k]) {
                *f += factor * w;
            }
        }
        contract(
            &self.mesh,
            &self.gamma,
            density,
            &mut self.weighted,
            &mut self.transform_work,
        );
        for k in 0..self.mesh.len() {
            general_mat_mul(
                one,
                &self.overlap[k],
                &self.weighted[k],
                zero,
                &mut self.temporary,
            );
            general_mat_mul(factor, &self.temporary, &self.overlap[k], one, &mut fock[k]);
        }
        contract(
            &self.mesh,
            &self.gamma,
            &self.ps,
            &mut self.weighted,
            &mut self.transform_work,
        );
        for k in 0..self.mesh.len() {
            general_mat_mul(
                factor,
                &self.overlap[k],
                &self.weighted[k],
                one,
                &mut fock[k],
            );
        }
        validate(fock, self.mesh.len(), Some(n))?;
        validate_hermitian(fock)?;
        let energy = 0.5 / self.mesh.len() as f64
            * density
                .iter()
                .zip(fock.iter())
                .map(|(p, f)| {
                    p.indexed_iter()
                        .map(|((i, j), &x)| (x * f[[j, i]]).re)
                        .sum::<f64>()
                })
                .sum::<f64>();
        if !energy.is_finite() {
            return Err(Error::Numerical("nonfinite Bloch exchange energy".into()));
        }
        Ok(energy)
    }
}

fn contract(
    mesh: &Mesh,
    gamma_real: &[Matrix],
    source: &[Matrix],
    out: &mut [Matrix],
    work: &mut [Matrix],
) {
    for (target, source) in out.iter_mut().zip(source) {
        target.assign(source);
    }
    transform_mesh(mesh, out, work, true);
    for (a, g) in out.iter_mut().zip(gamma_real) {
        for (v, &g) in a.iter_mut().zip(g) {
            *v *= g;
        }
    }
    transform_mesh(mesh, out, work, false);
}

/// Separable three-dimensional DFT, O(Nk*(Nx+Ny+Nz)*nAO^2), with retained
/// work buffers. Avoids the O(Nk^2) momentum-convolution loop and dependency
/// on platform FFT libraries. Inverse normalization is applied per axis.
fn transform_mesh(mesh: &Mesh, values: &mut [Matrix], work: &mut [Matrix], inverse: bool) {
    // Real image coefficients and conjugate Bloch pairs are equivalent
    // representations. Preserve that exact subspace through roundoff, as a
    // real FFT does; otherwise DIIS can amplify imaginary cancellation noise.
    // General complex inputs retain the unrestricted complex transform.
    let real_transform = if inverse {
        values.iter().enumerate().all(|(k, block)| {
            block
                .iter()
                .zip(&values[mesh.difference(0, k)])
                .all(|(a, b)| *a == b.conj())
        })
    } else {
        values.iter().all(|block| block.iter().all(|v| v.im == 0.0))
    };
    for axis in 0..3 {
        let width = mesh.dimensions[axis];
        if width == 1 {
            continue;
        }
        for (index, &coordinate) in mesh.coordinates.iter().enumerate() {
            work[index].fill(Complex::new(0.0, 0.0));
            for source in 0..width {
                let mut r = coordinate;
                r[axis] = source;
                let slot = (r[0] * mesh.dimensions[1] + r[1]) * mesh.dimensions[2] + r[2];
                let angle =
                    std::f64::consts::TAU * coordinate[axis] as f64 * source as f64 / width as f64;
                let phase = if inverse {
                    Complex::new(angle.cos(), -angle.sin()) / width as f64
                } else {
                    Complex::new(angle.cos(), angle.sin())
                };
                for (target, &value) in work[index].iter_mut().zip(&values[slot]) {
                    *target += phase * value;
                }
            }
        }
        for (value, scratch) in values.iter_mut().zip(work.iter_mut()) {
            std::mem::swap(value, scratch);
        }
    }
    if real_transform {
        for k in 0..mesh.len() {
            if inverse {
                values[k].iter_mut().for_each(|v| v.im = 0.0);
            } else {
                let reverse = mesh.difference(0, k);
                if reverse == k {
                    values[k].iter_mut().for_each(|v| v.im = 0.0);
                } else if reverse < k {
                    let (earlier, later) = values.split_at_mut(k);
                    for (target, source) in later[0].iter_mut().zip(&earlier[reverse]) {
                        *target = source.conj();
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_objective_is_invariant_under_cell_folding() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        for (elements, separation, cell) in [
            (vec![Element::Hydrogen; 2], [1.4, 0.2, 0.1], 7.0),
            (
                vec![
                    Element::from_atomic_number(55).unwrap(),
                    Element::from_atomic_number(17).unwrap(),
                ],
                [4.03, 4.0, 4.0],
                8.0,
            ),
        ] {
            for copies in [2, 3] {
                let structure = Structure::new(
                    elements.clone(),
                    vec![Point3::origin(), Point3::from(separation)],
                )
                .unwrap()
                .with_lattice(
                    Lattice::new(Matrix3::identity() * cell),
                    PeriodicBoundary::Bulk,
                );
                let sampling = crate::xtb::gxtb::GxtbPeriodicSampling::new(
                    &structure,
                    [copies, 1, 1],
                    0,
                    2 * copies,
                )
                .unwrap();
                let mut primitive =
                    Objective::with_bounded_interaction(&structure, [copies, 1, 1], 1e-12).unwrap();
                let mut repeated =
                    Objective::with_bounded_interaction(sampling.supercell(), [1; 3], 1e-12)
                        .unwrap();
                let n = primitive.prepared.acp_basis.nao;
                let electrons = primitive.state.n0sh.iter().sum::<f64>() - structure.total_charge;
                let bands = primitive
                    .band_solver
                    .as_ref()
                    .unwrap()
                    .solve(&primitive.one.hamiltonian, electrons * 0.5, 0.02)
                    .unwrap();
                let p: Vec<_> = bands
                    .density
                    .iter()
                    .map(|p| p * Complex::new(2.0, 0.0))
                    .collect();
                let fold = |blocks: &[Matrix]| {
                    let images = primitive.exchange.mesh().images(blocks).unwrap();
                    Matrix::from_shape_fn((copies * n, copies * n), |(i, j)| {
                        images[(j / n + copies - i / n) % copies][[i % n, j % n]]
                    })
                };
                for (label, actual, expected) in [
                    (
                        "overlap",
                        fold(primitive.one.populations.overlap()),
                        &repeated.one.populations.overlap()[0],
                    ),
                    (
                        "one-electron Hamiltonian",
                        fold(&primitive.one.hamiltonian),
                        &repeated.one.hamiltonian[0],
                    ),
                ] {
                    let error = actual
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| (*a - *b).norm())
                        .fold(0.0, f64::max);
                    assert!(
                        error < 1e-9,
                        "{label} cell-folding error {error:e} for {:?}",
                        structure.elements
                    );
                }
                let repeated_p = vec![fold(&p)];
                let mut fock = vec![Matrix::zeros((n, n)); copies];
                let mut repeated_fock = vec![Matrix::zeros((copies * n, copies * n))];
                let energy = primitive.evaluate(&p, &mut fock).unwrap();
                let repeated_energy =
                    repeated.evaluate(&repeated_p, &mut repeated_fock).unwrap() / copies as f64;
                assert!(
                    (energy - repeated_energy).abs() < 1e-8,
                    "energy cell-folding error {:e} for {:?}",
                    energy - repeated_energy,
                    structure.elements
                );
                let folded_fock = primitive.exchange.mesh().images(&fock).unwrap();
                let error = repeated_fock[0]
                    .indexed_iter()
                    .map(|((i, j), v)| {
                        (*v - folded_fock[(j / n + copies - i / n) % copies][[i % n, j % n]]).norm()
                    })
                    .fold(0.0, f64::max);
                assert!(
                    error < 1e-8,
                    "Fock cell-folding error {error:e} for {:?}",
                    structure.elements
                );
            }
        }
    }

    #[test]
    fn periodic_thermal_fractional_population_and_entropy() {
        let solver =
            BandSolver::new(Mesh::new([3, 1, 1]).unwrap(), vec![Matrix::eye(2); 3]).unwrap();
        let fock = vec![Matrix::eye(2) * Complex::new(-0.3, 0.0); 3];
        for electrons in [0.0, 0.125, 0.75, 1.25, 2.0] {
            let state = solver.solve(&fock, electrons, 0.02).unwrap();
            let occupation = electrons / 2.0;
            assert!((state.electrons_per_cell - electrons).abs() < 1e-12);
            assert!(state
                .occupations
                .iter()
                .flatten()
                .all(|&f| (f - occupation).abs() < 1e-12));
            let entropy = if occupation == 0.0 || occupation == 1.0 {
                0.0
            } else {
                -2.0 * (occupation * occupation.ln() + (1.0 - occupation) * (1.0 - occupation).ln())
            };
            assert!((state.entropy - entropy).abs() < 1e-12);
        }
    }

    #[test]
    fn periodic_transform_preserves_real_subspace_and_complex_inputs() {
        let mesh = Mesh::new([3, 2, 2]).unwrap();
        for complex in [false, true] {
            let original: Vec<_> = (0..mesh.len())
                .map(|r| {
                    Matrix::from_shape_fn((2, 3), |(i, j)| {
                        Complex::new(
                            ((r * 7 + i * 3 + j) as f64).sin(),
                            if complex {
                                (r + i + j) as f64 * 0.03
                            } else {
                                0.0
                            },
                        )
                    })
                })
                .collect();
            let mut values = original.clone();
            mesh.transform_rectangular(&mut values, false).unwrap();
            for k in 0..mesh.len() {
                for ((i, j), &value) in values[k].indexed_iter() {
                    let expected: Complex<f64> = original
                        .iter()
                        .enumerate()
                        .map(|(r, block)| {
                            mesh.phase(k, mesh.coordinates[r].map(|x| x as i32)) * block[[i, j]]
                        })
                        .sum();
                    assert!((value - expected).norm() < 1e-13);
                    if !complex {
                        assert_eq!(value, values[mesh.difference(0, k)][[i, j]].conj());
                    }
                }
            }
            mesh.transform_rectangular(&mut values, true).unwrap();
            for (actual, expected) in values.iter().zip(&original) {
                for (a, b) in actual.iter().zip(expected) {
                    assert!((*a - *b).norm() < 1e-13);
                    if !complex {
                        assert_eq!(a.im, 0.0);
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "full CsCl analytic force/stress acceptance"]
    fn cscl_bloch_analytic_force_and_strain() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let mut structure = Structure::new(
            vec![
                Element::from_atomic_number(55).unwrap(),
                Element::from_atomic_number(17).unwrap(),
            ],
            vec![Point3::origin(), Point3::new(4.0, 4.0, 4.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        structure.positions[1].x += 0.03;
        let controls = ScfControls {
            max_iterations: 100,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        let mut objective = Objective::with_bounded_interaction(&structure, [3; 3], 1e-12).unwrap();
        let state = objective.solve(&controls).unwrap();
        let response = objective.response(&state).unwrap();
        let energy = |s: &Structure| {
            Objective::with_bounded_interaction(s, [3; 3], 1e-12)
                .unwrap()
                .solve(&controls)
                .unwrap()
                .energy
        };
        for h in [1e-3, 5e-4] {
            let mut plus = structure.clone();
            plus.positions[1].x += h;
            let mut minus = structure.clone();
            minus.positions[1].x -= h;
            let fd = (energy(&plus) - energy(&minus)) / (2.0 * h);
            println!(
                "CSCL_ANALYTIC h={h:e} coordinate_fd={fd:e} analytic={:e}",
                response.gradient[[1, 0]]
            );
            assert!(
                (fd - response.gradient[[1, 0]]).abs() < 1e-6,
                "CsCl analytic force mismatch"
            );
            let strained = |sign: f64| {
                let mut f = Matrix3::identity();
                f[(0, 0)] += sign * h;
                let mut s = structure.clone();
                s.lattice.as_mut().unwrap().vectors =
                    f * structure.lattice.as_ref().unwrap().vectors;
                for p in &mut s.positions {
                    *p = Point3::from(f * p.coords);
                }
                energy(&s)
            };
            let fd = (strained(1.0) - strained(-1.0)) / (2.0 * h);
            println!(
                "CSCL_ANALYTIC h={h:e} strain_fd={fd:e} analytic={:e}",
                response.deformation_derivative[[0, 0]]
            );
            assert!(
                (fd - response.deformation_derivative[[0, 0]]).abs() < 1e-5,
                "CsCl analytic strain mismatch"
            );
        }
    }

    #[test]
    #[ignore = "explicit periodic crystal SCF acceptance"]
    fn cscl_coupled_bloch_scf_acceptance() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let structure = Structure::new(
            vec![
                Element::from_atomic_number(55).unwrap(),
                Element::from_atomic_number(17).unwrap(),
            ],
            vec![Point3::origin(), Point3::new(4.0, 4.0, 4.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let support: Vec<_> = (-3..=3)
            .flat_map(|x| (-3..=3).flat_map(move |y| (-3..=3).map(move |z| [x, y, z])))
            .collect();
        let mut objective = Objective::new(&structure, [2, 2, 2], &support).unwrap();
        let result = objective
            .solve(&ScfControls {
                max_iterations: 100,
                energy_tolerance: 1e-8,
                residual_tolerance: 1e-7,
                history: 6,
            })
            .unwrap();
        println!(
            "CSCL_BLOCH_SCF iterations={} energy={} residual={:e}",
            result.iterations, result.energy, result.residual
        );
        let n = result.density[0].nrows();
        let count = result.density.len();
        let mut fock = vec![Matrix::zeros((n, n)); count];
        objective.evaluate(&result.density, &mut fock).unwrap();
        let direction: Vec<_> = result
            .density
            .iter()
            .map(|p| p * Complex::new(0.01, 0.0))
            .collect();
        let expected = direction
            .iter()
            .zip(&fock)
            .map(|(d, f)| {
                d.indexed_iter()
                    .map(|((i, j), x)| (x * f[[j, i]]).re)
                    .sum::<f64>()
            })
            .sum::<f64>()
            / count as f64;
        let h = 1e-4;
        let mut shifted = |sign: f64| {
            let p: Vec<_> = result
                .density
                .iter()
                .zip(&direction)
                .map(|(p, d)| p + &(d * Complex::new(sign * h, 0.0)))
                .collect();
            objective.evaluate(&p, &mut fock).unwrap()
        };
        let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
        assert!(
            (fd - expected).abs() < 1e-7,
            "CsCl Fock/scalar derivative {fd:e} != {expected:e}"
        );
    }

    #[test]
    #[ignore = "explicit crystal smoothness and sampling characterization"]
    fn cscl_bloch_scf_smoothness_and_sampling() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let structure = Structure::new(
            vec![
                Element::from_atomic_number(55).unwrap(),
                Element::from_atomic_number(17).unwrap(),
            ],
            vec![Point3::origin(), Point3::new(4.0, 4.0, 4.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let controls = ScfControls {
            max_iterations: 100,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        let solve = |s: &Structure, mesh: usize, tolerance: f64| {
            let mut objective =
                Objective::with_bounded_interaction(s, [mesh; 3], tolerance).unwrap();
            let result = objective.solve(&controls).unwrap();
            println!("CSCL_SAMPLING mesh={mesh} tail={tolerance:e} energy={:.12} iterations={} residual={:e}",result.energy,result.iterations,result.residual);
            result.energy
        };
        let center = solve(&structure, 2, 1e-12);
        let mut previous = f64::INFINITY;
        for h in [0.01, 0.005, 0.0025] {
            let mut plus = structure.clone();
            plus.positions[1].x += h;
            let mut minus = structure.clone();
            minus.positions[1].x -= h;
            let ep = solve(&plus, 2, 1e-12);
            let em = solve(&minus, 2, 1e-12);
            let jump = ((ep - center) / h - (center - em) / h).abs();
            println!("CSCL_SCF_SMOOTHNESS h={h:e} one_sided_slope_difference={jump:e}");
            assert!((ep - em).abs() < 1e-8, "broken inversion symmetry");
            assert!(
                jump < 0.6 * previous,
                "persistent self-consistent cusp {jump:e}"
            );
            previous = jump;
        }
        for mesh in [2, 3, 4, 6, 8, 10, 12] {
            for tolerance in [1e-10, 1e-12] {
                solve(&structure, mesh, tolerance);
            }
        }
    }

    #[test]
    fn complete_periodic_objective_fock_differentiates_scalar() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::new(0.2, 0.3, 0.1), Point3::new(1.6, 0.6, 0.4)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 9.0),
            PeriodicBoundary::Bulk,
        );
        let support: Vec<_> = (-1..=1)
            .flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| [x, y, z])))
            .collect();
        let mut objective = Objective::new(&structure, [3, 1, 1], &support).unwrap();
        let solver = BandSolver::new(
            Mesh::new([3, 1, 1]).unwrap(),
            objective.one.populations.overlap().to_vec(),
        )
        .unwrap();
        let state = solver.solve(&objective.one.hamiltonian, 1.0, 0.0).unwrap();
        let p: Vec<_> = state
            .density
            .iter()
            .map(|p| p * Complex::new(2.0, 0.0))
            .collect();
        let n = p[0].nrows();
        let mut f = vec![Matrix::zeros((n, n)); 3];
        objective.evaluate(&p, &mut f).unwrap();
        let direction: Vec<_> = p.iter().map(|a| a * Complex::new(0.03, 0.0)).collect();
        let expected = direction
            .iter()
            .zip(&f)
            .map(|(d, f)| {
                d.indexed_iter()
                    .map(|((i, j), x)| (x * f[[j, i]]).re)
                    .sum::<f64>()
            })
            .sum::<f64>()
            / 3.0;
        let h = 1e-4;
        let mut shifted = |sign: f64| {
            let displaced: Vec<_> = p
                .iter()
                .zip(&direction)
                .map(|(p, d)| p + &(d * Complex::new(sign * h, 0.0)))
                .collect();
            objective.evaluate(&displaced, &mut f).unwrap()
        };
        let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
        assert!(
            (fd - expected).abs() < 1e-7,
            "complete periodic Fock derivative {fd:e} != {expected:e}"
        );
        let result = objective
            .solve(&ScfControls {
                max_iterations: 100,
                energy_tolerance: 1e-8,
                residual_tolerance: 1e-7,
                history: 6,
            })
            .unwrap();
        println!(
            "PERIODIC_BLOCH_SCF iterations={} energy={} residual={:e}",
            result.iterations, result.energy, result.residual
        );
        assert!(result.residual < 1e-7);
        let population = objective
            .one
            .populations
            .project(&result.density)
            .unwrap()
            .shell_electrons
            .sum();
        assert!((population - 2.0).abs() < 1e-10);
        let response = objective.response(&result).unwrap();
        let controls = ScfControls {
            max_iterations: 100,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-9,
            history: 6,
        };
        let h = 1e-4;
        let energy = |s: &Structure| {
            Objective::new(s, [3, 1, 1], &support)
                .unwrap()
                .solve(&controls)
                .unwrap()
                .energy
        };
        let mut plus = structure.clone();
        plus.positions[1].x += h;
        let mut minus = structure.clone();
        minus.positions[1].x -= h;
        let fd = (energy(&plus) - energy(&minus)) / (2.0 * h);
        println!(
            "BLOCH_FULL_RESPONSE coordinate_fd={fd:e} analytic={:e}",
            response.gradient[[1, 0]]
        );
        assert!(
            (fd - response.gradient[[1, 0]]).abs() < 1e-6,
            "full periodic force mismatch"
        );
        let strained = |sign: f64| {
            let mut f = Matrix3::identity();
            f[(0, 0)] += sign * h;
            let mut s = structure.clone();
            s.lattice.as_mut().unwrap().vectors = f * structure.lattice.as_ref().unwrap().vectors;
            for p in &mut s.positions {
                *p = Point3::from(f * p.coords);
            }
            energy(&s)
        };
        let fd = (strained(1.0) - strained(-1.0)) / (2.0 * h);
        println!(
            "BLOCH_FULL_RESPONSE strain_fd={fd:e} analytic={:e}",
            response.deformation_derivative[[0, 0]]
        );
        assert!(
            (fd - response.deformation_derivative[[0, 0]]).abs() < 1e-6,
            "full periodic stress mismatch"
        );
    }

    #[test]
    fn complete_bloch_one_electron_gamma_matches_prepared_gxtb() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::new(0.2, 0.3, 0.1), Point3::new(1.6, 0.6, 0.4)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 9.0),
            PeriodicBoundary::Bulk,
        );
        let model = crate::xtb::gxtb::Model::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();
        let mesh = Mesh::new([3, 1, 1]).unwrap();
        let bloch = PreparedOneElectron::from_prepared(&structure, &prepared, &mesh).unwrap();
        let error = bloch.hamiltonian[0]
            .iter()
            .zip(&prepared.one_electron.hamiltonian)
            .map(|(a, b)| (a - Complex::new(*b, 0.0)).norm())
            .fold(0.0, f64::max);
        assert!(error < 1e-11, "complete Gamma H0 error {error:e}");
        assert!(bloch.populations.overlap()[0]
            .iter()
            .zip(&prepared.scf_integrals.overlap)
            .all(|(a, b)| (a - Complex::new(*b, 0.0)).norm() < 1e-12));
        let solver = BandSolver::new(mesh, bloch.populations.overlap().to_vec()).unwrap();
        let state = solver.solve(&bloch.hamiltonian, 1.0, 0.0).unwrap();
        let pop = bloch.populations.project(&state.density).unwrap();
        assert!((pop.shell_electrons.sum() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn physical_bloch_kernel_has_no_cscl_nearest_image_cusp() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let structure = Structure::new(
            vec![
                Element::from_atomic_number(55).unwrap(),
                Element::from_atomic_number(17).unwrap(),
            ],
            vec![Point3::origin(), Point3::new(4.0, 4.0, 4.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        // Electronic sampling and physical interaction images are distinct.
        let support: Vec<_> = (-2..=2)
            .flat_map(|x| (-2..=2).flat_map(move |y| (-2..=2).map(move |z| [x, y, z])))
            .collect();
        let mesh = Mesh::new([3, 1, 1]).unwrap();
        let images: Vec<_> = support
            .iter()
            .map(|&r| {
                (
                    r,
                    Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
                        let a = basis.sh2at[basis.ao2sh[i]];
                        let b = basis.sh2at[basis.ao2sh[j]];
                        if r == [0; 3] && i == j {
                            0.7
                        } else if (a, b) == (0, 1) && r.iter().all(|&v| v == 0 || v == -1)
                            || (a, b) == (1, 0) && r.iter().all(|&v| v == 0 || v == 1)
                        {
                            0.02
                        } else {
                            0.0
                        }
                    }),
                )
            })
            .collect();
        let p = mesh
            .transform(basis.nao, images.iter().map(|(r, a)| (*r, a.view())))
            .unwrap();
        let energy = |s: &Structure| {
            let mesh = Mesh::new([3, 1, 1]).unwrap();
            let gamma = interaction_transform(&mesh, s, &basis, &support).unwrap();
            let mut engine = Exchange::new(mesh, vec![Matrix::eye(basis.nao); 3], gamma).unwrap();
            let mut f = vec![Matrix::zeros((basis.nao, basis.nao)); 3];
            engine.evaluate(&p, &mut f).unwrap()
        };
        let e0 = energy(&structure);
        let mesh = Mesh::new([3, 1, 1]).unwrap();
        let gamma = interaction_transform(&mesh, &structure, &basis, &support).unwrap();
        let mut engine = Exchange::new(mesh, vec![Matrix::eye(basis.nao); 3], gamma).unwrap();
        let response = engine
            .interaction_response(&structure, &basis, &support, &p)
            .unwrap();
        let dh = 1e-5;
        let mut plus = structure.clone();
        plus.positions[1].x += dh;
        let mut minus = structure.clone();
        minus.positions[1].x -= dh;
        let fd = (energy(&plus) - energy(&minus)) / (2.0 * dh);
        assert!((fd - response.gradient[[1, 0]]).abs() < 1e-9);
        let strained = |sign: f64| {
            let mut s = structure.clone();
            let mut f = Matrix3::identity();
            f[(0, 0)] += sign * dh;
            s.lattice.as_mut().unwrap().vectors = f * s.lattice.as_ref().unwrap().vectors;
            for p in &mut s.positions {
                *p = Point3::from(f * p.coords);
            }
            energy(&s)
        };
        let fd = (strained(1.0) - strained(-1.0)) / (2.0 * dh);
        assert!((fd - response.deformation_derivative[[0, 0]]).abs() < 1e-9);
        let mut previous = f64::INFINITY;
        for h in [1e-2, 1e-3, 1e-4] {
            let mut plus = structure.clone();
            plus.positions[1].x += h;
            let mut minus = structure.clone();
            minus.positions[1].x -= h;
            // Difference of one-sided secants tends to zero for a smooth
            // scalar even if this deliberately finite support leaves a slope.
            let jump = ((energy(&plus) - e0) / h - (e0 - energy(&minus)) / h).abs();
            assert!(
                jump > 1e-12 && jump < 0.2 * previous,
                "nonvanishing Bloch slope jump {jump:e}"
            );
            previous = jump;
        }
    }

    #[test]
    fn periodic_populations_and_potential_are_variational_adjoints() {
        use mctc::io::{Element, Lattice};
        use nalgebra::{Matrix3, Point3};
        let structure = Structure::new(
            vec![Element::C, Element::Hydrogen],
            vec![Point3::new(0.2, 0.3, 0.1), Point3::new(2.0, 0.6, 0.4)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let (_, images) =
            crate::integral::multipole::compute_multipole_fused_images(&basis, &structure, None)
                .unwrap();
        let mesh = Mesh::new([3, 1, 1]).unwrap();
        let projector = PopulationProjector::new(&mesh, &basis, &images).unwrap();
        let n = basis.nao;
        let p: Vec<_> = (0..mesh.len())
            .map(|k| {
                Matrix::from_shape_fn((n, n), |(i, j)| {
                    if i == j {
                        Complex::new(0.6, 0.0)
                    } else {
                        Complex::new(
                            0.03 * ((i + j + 1) as f64).cos(),
                            0.01 * (i as f64 - j as f64) * (k as f64 + 1.0),
                        )
                    }
                })
            })
            .collect();
        let v = Array1::from_shape_fn(basis.nsh, |s| 0.2 + 0.03 * s as f64);
        let d = Array2::from_shape_fn((3, 2), |(a, b)| 0.01 * (a + b + 1) as f64);
        let q = Array2::from_shape_fn((6, 2), |(a, b)| 0.02 * (a + b + 1) as f64);
        let scalar = |p: &[Matrix]| {
            let x = projector.project(p).unwrap();
            -x.shell_electrons.dot(&v) + (&x.dipole * &d).sum() + (&x.quadrupole * &q).sum()
        };
        let mut f = vec![Matrix::zeros((n, n)); mesh.len()];
        projector
            .add_potential(v.view(), d.view(), q.view(), &mut f)
            .unwrap();
        let expected = p
            .iter()
            .zip(&f)
            .map(|(p, f)| {
                p.indexed_iter()
                    .map(|((i, j), x)| (x * f[[j, i]]).re)
                    .sum::<f64>()
            })
            .sum::<f64>()
            / mesh.len() as f64;
        assert!((scalar(&p) - expected).abs() < 1e-12);
        let h = 1e-5;
        let plus: Vec<_> = p.iter().map(|a| a * Complex::new(1.0 + h, 0.0)).collect();
        let minus: Vec<_> = p.iter().map(|a| a * Complex::new(1.0 - h, 0.0)).collect();
        assert!(((scalar(&plus) - scalar(&minus)) / (2.0 * h) - expected).abs() < 1e-9);
        let acp =
            crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables())
                .unwrap();
        let reference = acp
            .projector_source(&structure, &basis, &[1.0, 1.0])
            .unwrap()
            .hamiltonian()
            .unwrap();
        let ak = acp
            .periodic_bloch_hamiltonian(&structure, &basis, &[1.0, 1.0], &mesh)
            .unwrap();
        validate_hermitian(&ak).unwrap();
        assert!(ak[0]
            .iter()
            .zip(&reference)
            .all(|(a, b)| (a.re - b).abs() < 1e-12 && a.im.abs() < 1e-12));
        assert!(ak[1]
            .iter()
            .zip(&ak[2])
            .all(|(a, b)| (*a - b.conj()).norm() < 1e-11));
    }

    #[test]
    fn band_solver_uses_global_population_and_stationary_weighted_density() {
        let mesh = Mesh::new([3, 1, 1]).unwrap();
        let overlap = vec![Matrix::eye(2); 3];
        let fock: Vec<_> = (0..3)
            .map(|k| {
                let mut f = Matrix::zeros((2, 2));
                f[[0, 0]] = Complex::new(k as f64 * 3.0, 0.0);
                f[[1, 1]] = Complex::new(k as f64 * 3.0 + 1.0, 0.0);
                f[[0, 1]] = Complex::new(0.0, 0.2);
                f[[1, 0]] = f[[0, 1]].conj();
                f
            })
            .collect();
        let solver = BandSolver::new(mesh, overlap).unwrap();
        for temperature in [0.0, 0.01] {
            let state = solver.solve(&fock, 1.0, temperature).unwrap();
            assert!((state.electrons_per_cell - 1.0).abs() < 1e-10);
            assert!(state.max_residual < 1e-12);
            assert!((state.occupations[0].iter().sum::<f64>() - 2.0).abs() < 1e-10);
            assert!(state.occupations[2].iter().sum::<f64>() < 1e-10);
            for k in 0..3 {
                let fp = fock[k].dot(&state.density[k]);
                assert!(fp
                    .iter()
                    .zip(&state.weighted_density[k])
                    .all(|(a, b)| (*a - *b).norm() < 1e-12));
            }
        }
        assert!(solver.solve(&fock, 3.0, 0.0).is_err());
    }

    #[test]
    fn compact_bloch_exchange_matches_explicit_supercell_and_density_derivative() {
        for count in [3, 5] {
            let mesh = Mesh::new([count, 1, 1]).unwrap();
            let n = 2;
            let field = |kind: usize| -> Vec<Array2<f64>> {
                (0..count)
                    .map(|r| {
                        Array2::from_shape_fn((n, n), |(i, j)| {
                            let raw = |r: usize, i: usize, j: usize| {
                                0.03 * ((r * 7 + i * 3 + j * 5 + 1) as f64).sin()
                            };
                            let value = 0.5 * (raw(r, i, j) + raw((count - r) % count, j, i));
                            value
                                + if r == 0 && i == j {
                                    [1.0, 0.8, 0.5][kind]
                                } else {
                                    0.0
                                }
                        })
                    })
                    .collect()
            };
            let sr = field(0);
            let pr = field(1);
            let gr = field(2);
            let transform = |a: &Vec<Array2<f64>>| {
                mesh.transform(
                    n,
                    a.iter()
                        .enumerate()
                        .map(|(r, b)| ([r as i32, 0, 0], b.view())),
                )
                .unwrap()
            };
            let s = transform(&sr);
            let p = transform(&pr);
            let g = transform(&gr);
            assert!(p.iter().any(|a| a.iter().any(|v| v.im.abs() > 1e-4)));
            let dense = |a: &Vec<Array2<f64>>| {
                Array2::from_shape_fn((n * count, n * count), |(i, j)| {
                    a[(j / n + count - i / n) % count][[i % n, j % n]]
                })
            };
            let sd = dense(&sr);
            let pd = dense(&pr);
            let gd = dense(&gr);
            let expected_f = mfx_fock_matrix_compact(sd.view(), pd.view(), gd.view()).unwrap();
            let expected_e =
                mfx_energy_from_fock(expected_f.view(), pd.view()).unwrap() / count as f64;
            let mut engine = Exchange::new(mesh, s, g).unwrap();
            let mut f = vec![Matrix::zeros((n, n)); count];
            let e = engine.evaluate(&p, &mut f).unwrap();
            assert!((e - expected_e).abs() < 1e-13);
            for r in 0..count {
                let block = engine.mesh().image(&f, [r as i32, 0, 0]).unwrap();
                for ((i, j), v) in block.indexed_iter() {
                    assert!(v.im.abs() < 1e-13);
                    assert!((v.re - expected_f[[i, r * n + j]]).abs() < 1e-13);
                }
            }
            let direction: Vec<_> = p.iter().map(|a| a * Complex::new(0.13, 0.0)).collect();
            let expected: f64 = direction
                .iter()
                .zip(&f)
                .map(|(d, f)| {
                    d.indexed_iter()
                        .map(|((i, j), x)| (x * f[[j, i]]).re)
                        .sum::<f64>()
                })
                .sum::<f64>()
                / count as f64;
            let h = 1e-5;
            let mut output = f.clone();
            let mut shifted = |sign: f64| {
                let p: Vec<_> = p
                    .iter()
                    .zip(&direction)
                    .map(|(p, d)| p + &(d * Complex::new(sign * h, 0.0)))
                    .collect();
                engine.evaluate(&p, &mut output).unwrap()
            };
            let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
            assert!((fd - expected).abs() < 1e-10);
            let mut gs = vec![Matrix::zeros((n, n)); count];
            engine.overlap_response(&p, &mut gs).unwrap();
            let expected_s: f64 = direction
                .iter()
                .zip(&gs)
                .map(|(d, g)| {
                    d.indexed_iter()
                        .map(|((i, j), x)| (x * g[[j, i]]).re)
                        .sum::<f64>()
                })
                .sum::<f64>()
                / count as f64;
            let overlap = engine.overlap.clone();
            let mut shifted_s = |sign: f64| {
                engine.overlap = overlap
                    .iter()
                    .zip(&direction)
                    .map(|(s, d)| s + &(d * Complex::new(sign * h, 0.0)))
                    .collect();
                engine.evaluate(&p, &mut output).unwrap()
            };
            let fd_s = (shifted_s(1.0) - shifted_s(-1.0)) / (2.0 * h);
            assert!(
                (fd_s - expected_s).abs() < 1e-10,
                "overlap derivative {fd_s:e} != {expected_s:e}"
            );
            engine.overlap = overlap;
            let images: Vec<_> = (0..count).map(|r| [r as i32, 0, 0]).collect();
            let weights = engine.kernel_responses(&p, &images).unwrap();
            let expected_g: f64 = weights.iter().zip(&gr).map(|(w, g)| (w * g).sum()).sum();
            // Uniform coefficient scaling is a nonzero exact derivative.
            assert!(
                (expected_g - e).abs() < 1e-13,
                "kernel derivative {expected_g:e} != {e:e}"
            );
            // Repeat in the same buffers to catch stale accumulation.
            assert!((engine.evaluate(&p, &mut output).unwrap() - e).abs() < 1e-14);
            let mut invalid = p.clone();
            invalid[0][[0, 0]].im = 0.1;
            assert!(engine.evaluate(&invalid, &mut output).is_err());
        }
    }
}
