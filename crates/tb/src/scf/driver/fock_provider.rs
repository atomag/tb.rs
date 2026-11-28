// AO Fock assembly and TRAH response.
// Included into scf::driver to retain private zero-cost boundaries.

#[cfg(test)]
use crate::xtb::gxtb;
#[derive(Debug, Clone)]
struct OrbitalUpdateReference {
    coefficients: Vec<Array2<f64>>,
    energies: Vec<Array1<f64>>,
    // Logical density-channel occupations define the orbital-rotation layout.
    occupations: Vec<Array1<f64>>,
    // Restricted storage still owns separate alpha/beta arrays; never restore
    // a logical alpha+beta occupation into just the raw alpha channel.
    raw_occupations: Vec<Array1<f64>>,
}

fn build_ao_fock_channels_from_scratch(
    focks: &mut [Array2<f64>],
    nspin: usize,
    expose_full_unrestricted_potential: bool,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    integrals: &crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &crate::electronic::integrals::SparseIntegralKernelCache,
) -> Result<()> {
    let nspin = nspin.max(1);
    if focks.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "AO Fock assembly needs {nspin} channels, got {}",
            focks.len()
        )));
    }
    if nspin == 2 {
        let (up, down) = focks.split_at_mut(1);
        build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch(
            &mut up[0],
            &mut down[0],
            h0_matrix,
            overlap,
            potential,
            basis,
            integrals,
            sparse_cache,
        )?;
        if expose_full_unrestricted_potential {
            // Released g-xTB x86 `add_pot_to_h1_.V` calls the potential-dual
            // `updown_to_magnet_3` map before its final `add_kao_to_h1` tail:
            // F_alpha = F_charge + F_magnet and
            // F_beta  = F_charge - F_magnet.  The shared helper above retains
            // tblite's half-exposed solver staging, so undo that exact 1/2 at
            // this named g-xTB boundary before dense exchange is added.
            up[0].mapv_inplace(|value| 2.0 * value);
            down[0].mapv_inplace(|value| 2.0 * value);
        }
    } else {
        // The released x86 HF(2.5 Angstrom) cycle-2 raw-Fock capture in
        // `var/gxtb_recovery/convergence_hf_r2p50_released_A_cycles1_4.jsonl`
        // has exact zeros at (2, 4)/(4, 2).  This upper-triangle builder owns
        // the scratch buffer, so discard stale MO coefficients before writing.
        focks[0].fill(0.0);
        build_restricted_fock_upper_from_scratch_integrals_cached(
            &mut focks[0],
            h0_matrix,
            overlap,
            potential,
            basis,
            0,
            1.0,
            integrals,
            sparse_cache,
        );
    }
    Ok(())
}

fn symmetrize_fock_storage(matrix: &mut Array2<f64>) {
    let n = matrix.nrows().min(matrix.ncols());
    for row in 0..n {
        for col in row + 1..n {
            let upper = matrix[[row, col]];
            let lower = matrix[[col, row]];
            if upper != 0.0 || lower == 0.0 {
                matrix[[col, row]] = upper;
            } else {
                matrix[[row, col]] = lower;
            }
        }
    }
}

struct RawFockBuild {
    focks: Vec<Array2<f64>>,
    potential: ScfPotentialScratch,
}

#[allow(clippy::too_many_arguments)]
fn build_raw_focks_for_wavefunction_with_method_hooks(
    wfn: &ElectronicState,
    hamiltonian: &CoreHamiltonian,
    gfn2_multipole_fallback: bool,
    gxtb_fock_storage: bool,
    structure: &Structure,
    basis: &BasisSet,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    integrals: &crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &crate::electronic::integrals::SparseIntegralKernelCache,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&D4Dispersion>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
) -> Result<RawFockBuild> {
    let nspin = wfn.nspin.max(1);
    let mut scratch = ScfScratch::new(structure, basis, basis.nao(), nspin);
    if gfn2_multipole_fallback && multipole.is_none() {
        scratch.multipole = Some(Multipole::from_gfn2(structure, cn)?);
    }
    update_scc_potential_for_fock_with_method_hooks(
        hamiltonian,
        wfn,
        structure,
        basis,
        coulomb,
        shell_cache,
        generic_spin_polarization,
        method_hooks,
        cn,
        third_order,
        multipole,
        interactions,
        include_stabilizers,
        dispersion,
        external_electric_field,
        dcache,
        icache,
        &mut scratch,
    )?;

    let mut focks = vec![Array2::<f64>::zeros((overlap.nrows(), overlap.ncols())); nspin];
    let charge_shell_charges = wfn.qsh.first().map(|charges| charges.view());
    let method_built_fock = method_hooks.build_fock_channels(
        ScfExecutionFockInput {
            structure,
            basis,
            h0: h0_matrix,
            integrals,
            potential: &scratch.scc_potential,
            density: &wfn.density,
            charge_shell_charges,
            nspin,
        },
        &mut focks[..nspin],
    )?;
    if !method_built_fock {
        build_ao_fock_channels_from_scratch(
            &mut focks,
            nspin,
            gxtb_fock_storage,
            h0_matrix,
            overlap,
            &scratch.scc_potential,
            basis,
            integrals,
            sparse_cache,
        )?;
    }
    for fock in &mut focks {
        symmetrize_fock_storage(fock);
    }
    Ok(RawFockBuild {
        focks,
        potential: scratch.scc_potential,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn build_raw_focks_for_wavefunction(
    wfn: &ElectronicState,
    hamiltonian: &CoreHamiltonian,
    gfn2_multipole_fallback: bool,
    gxtb_fock_storage: bool,
    structure: &Structure,
    basis: &BasisSet,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    integrals: &crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &crate::electronic::integrals::SparseIntegralKernelCache,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&spin::Polarization>,
    gxtb_aes: Option<&Electrostatics>,
    gxtb_pre_scf_components: Option<&PreparedSystem>,
    gxtb_model: Option<&Model>,
    gxtb_model_cache: Option<&mut RuntimeCache>,
    shell_tb_runtime: Option<&mut Expansion>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&D4Dispersion>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
) -> Result<RawFockBuild> {
    let nspin = wfn.nspin.max(1);
    let mut scratch = ScfScratch::new(structure, basis, basis.nao(), nspin);
    if gfn2_multipole_fallback && multipole.is_none() {
        scratch.multipole = Some(Multipole::from_gfn2(structure, cn)?);
    }
    crate::scf::scc_potential::update_scc_potential_for_fock(
        hamiltonian,
        wfn,
        structure,
        basis,
        coulomb,
        shell_cache,
        generic_spin_polarization,
        gxtb_spin_polarization,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        shell_tb_runtime,
        cn,
        third_order,
        multipole,
        interactions,
        include_stabilizers,
        dispersion,
        external_electric_field,
        dcache,
        icache,
        &mut scratch,
    )?;
    let mut focks = vec![Array2::<f64>::zeros((overlap.nrows(), overlap.ncols())); nspin];
    build_ao_fock_channels_from_scratch(
        &mut focks,
        nspin,
        gxtb_fock_storage,
        h0_matrix,
        overlap,
        &scratch.scc_potential,
        basis,
        integrals,
        sparse_cache,
    )?;
    for fock in &mut focks {
        symmetrize_fock_storage(fock);
    }
    Ok(RawFockBuild {
        focks,
        potential: scratch.scc_potential,
    })
}

fn add_dense_fock_contribution_to_channels(
    contribution: &mut dyn DenseFockContribution,
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<f64>,
    density: &[Array2<f64>],
    nspin: usize,
    charge_shell_charges: Option<ArrayView1<'_, f64>>,
    generation: Option<DenseFockStateGeneration>,
    focks: &mut [Array2<f64>],
) -> Result<()> {
    contribution.add_fock_for_generation(
        DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        },
        focks,
        generation,
    )
}

fn dense_fock_reborrow<'a>(
    dense_fock: &'a mut Option<&mut dyn DenseFockContribution>,
) -> Option<&'a mut dyn DenseFockContribution> {
    dense_fock
        .as_mut()
        .map(|contribution| &mut **contribution as &mut dyn DenseFockContribution)
}

struct ScfAoSigmaResponse<'a> {
    base_wfn: &'a ElectronicState,
    hamiltonian: &'a CoreHamiltonian,
    gfn2_model: bool,
    gxtb_fock_storage: bool,
    structure: &'a Structure,
    basis: &'a BasisSet,
    overlap: &'a Array2<f64>,
    integrals: &'a crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &'a crate::electronic::integrals::SparseIntegralKernelCache,
    projection_cache: &'a crate::electronic::integrals::MullikenProjectionCache,
    coulomb: Option<&'a EffectiveCoulomb>,
    local_shell_coulomb_cache: Option<ShellCoulombCache>,
    spin_polarization: Option<&'a SpinPolarization>,
    method_hooks: Box<dyn ScfMethodHooks>,
    cn: Option<&'a [f64]>,
    third_order: Option<&'a ThirdOrderInteraction>,
    multipole: Option<&'a Multipole>,
    interactions: Option<&'a InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&'a D4Dispersion>,
    external_electric_field: Option<[f64; 3]>,
    local_dispersion_cache: Option<ContainerCache>,
    local_interaction_cache: Option<ContainerCache>,
    dense_fock: Option<&'a mut dyn DenseFockContribution>,
    scratch: ScfScratch,
    zero_h0: Array2<f64>,
    temperature: f64,
    timing: Option<&'a mut ScfTimingSummary>,
}

impl<'a> ScfAoSigmaResponse<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new_with_method_hooks(
        base_wfn: &'a ElectronicState,
        hamiltonian: &'a CoreHamiltonian,
        gfn2_model: bool,
        gxtb_fock_storage: bool,
        structure: &'a Structure,
        basis: &'a BasisSet,
        overlap: &'a Array2<f64>,
        integrals: &'a crate::electronic::integrals::HamiltonianIntegrals,
        sparse_cache: &'a crate::electronic::integrals::SparseIntegralKernelCache,
        projection_cache: &'a crate::electronic::integrals::MullikenProjectionCache,
        coulomb: Option<&'a EffectiveCoulomb>,
        spin_polarization: Option<&'a SpinPolarization>,
        method_hooks: &(impl ScfMethodHooks + ?Sized),
        cn: Option<&'a [f64]>,
        third_order: Option<&'a ThirdOrderInteraction>,
        multipole: Option<&'a Multipole>,
        interactions: Option<&'a InteractionList>,
        include_stabilizers: bool,
        dispersion: Option<&'a D4Dispersion>,
        external_electric_field: Option<[f64; 3]>,
        dense_fock: Option<&'a mut dyn DenseFockContribution>,
        temperature: f64,
        timing: Option<&'a mut ScfTimingSummary>,
    ) -> Result<Self> {
        let nao = overlap.nrows();
        let nspin = base_wfn.nspin.max(1);
        let method_hooks = method_hooks.fork_for_response(ScfMethodResponseInput {
            structure,
            basis,
            coordination_numbers: cn,
        })?;
        let local_shell_coulomb_cache = if gfn2_model {
            coulomb
                .map(|model| ShellCoulombCache::new(model, structure, basis))
                .transpose()?
        } else {
            None
        };
        let local_dispersion_cache = if let Some(dispersion) = dispersion {
            let mut cache = ContainerCache::new();
            dispersion.update(structure, &mut cache)?;
            Some(cache)
        } else {
            None
        };

        Ok(Self {
            base_wfn,
            hamiltonian,
            gfn2_model,
            gxtb_fock_storage,
            structure,
            basis,
            overlap,
            integrals,
            sparse_cache,
            projection_cache,
            coulomb,
            local_shell_coulomb_cache,
            spin_polarization,
            method_hooks,
            cn,
            third_order,
            multipole,
            interactions,
            include_stabilizers,
            dispersion,
            external_electric_field,
            local_dispersion_cache,
            local_interaction_cache: interactions.map(|_| ContainerCache::new()),
            dense_fock,
            scratch: ScfScratch::new(structure, basis, nao, nspin),
            zero_h0: Array2::<f64>::zeros((nao, nao)),
            temperature,
            timing,
        })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn new(
        base_wfn: &'a ElectronicState,
        hamiltonian: &'a CoreHamiltonian,
        gfn2_model: bool,
        gxtb_fock_storage: bool,
        structure: &'a Structure,
        basis: &'a BasisSet,
        overlap: &'a Array2<f64>,
        integrals: &'a crate::electronic::integrals::HamiltonianIntegrals,
        sparse_cache: &'a crate::electronic::integrals::SparseIntegralKernelCache,
        projection_cache: &'a crate::electronic::integrals::MullikenProjectionCache,
        coulomb: Option<&'a EffectiveCoulomb>,
        spin_polarization: Option<&'a SpinPolarization>,
        gxtb_spin_polarization: Option<&'a spin::Polarization>,
        gxtb_aes: Option<&'a Electrostatics>,
        gxtb_pre_scf_components: Option<&'a PreparedSystem>,
        gxtb_model: Option<&'a Model>,
        cn: Option<&'a [f64]>,
        third_order: Option<&'a ThirdOrderInteraction>,
        multipole: Option<&'a Multipole>,
        interactions: Option<&'a InteractionList>,
        include_stabilizers: bool,
        dispersion: Option<&'a D4Dispersion>,
        external_electric_field: Option<[f64; 3]>,
        dense_fock: Option<&'a mut dyn DenseFockContribution>,
        temperature: f64,
        timing: Option<&'a mut ScfTimingSummary>,
    ) -> Result<Self> {
        if gxtb_fock_storage {
            let spin = gxtb_spin_polarization.ok_or_else(|| {
                Error::InvalidInput("g-xTB TRAH response test requires spin state".to_string())
            })?;
            let aes = gxtb_aes.ok_or_else(|| {
                Error::InvalidInput("g-xTB TRAH response test requires AES state".to_string())
            })?;
            let model = gxtb_model.ok_or_else(|| {
                Error::InvalidInput("g-xTB TRAH response test requires model state".to_string())
            })?;
            let cn_values = cn.ok_or_else(|| {
                Error::InvalidInput("g-xTB TRAH response test requires CN state".to_string())
            })?;
            let mut shell_charge = match gxtb_pre_scf_components {
                Some(prepared) => Expansion::from_gxtb_tables_with_translations(
                    structure,
                    basis,
                    cn_values,
                    prepared.state.translations(),
                )?,
                None => Expansion::from_gxtb_tables(structure, basis, cn_values)?,
            };
            let mut model_cache = model.new_cache();
            let hooks = GxtbScfHooks::new(
                aes,
                &mut shell_charge,
                spin,
                gxtb_pre_scf_components,
                model,
                &mut model_cache,
                gxtb::scf::IterationPolicy::CpuF64,
                #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
                None,
            );
            Self::new_with_method_hooks(
                base_wfn,
                hamiltonian,
                gfn2_model,
                gxtb_fock_storage,
                structure,
                basis,
                overlap,
                integrals,
                sparse_cache,
                projection_cache,
                coulomb,
                spin_polarization,
                &hooks,
                cn,
                third_order,
                multipole,
                interactions,
                include_stabilizers,
                dispersion,
                external_electric_field,
                dense_fock,
                temperature,
                timing,
            )
        } else {
            let hooks = NoScfMethodHooks;
            Self::new_with_method_hooks(
                base_wfn,
                hamiltonian,
                gfn2_model,
                gxtb_fock_storage,
                structure,
                basis,
                overlap,
                integrals,
                sparse_cache,
                projection_cache,
                coulomb,
                spin_polarization,
                &hooks,
                cn,
                third_order,
                multipole,
                interactions,
                include_stabilizers,
                dispersion,
                external_electric_field,
                dense_fock,
                temperature,
                timing,
            )
        }
    }

    fn response_wavefunction(
        &self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
    ) -> Result<ElectronicState> {
        let nspin = problem.nspin();
        if self.base_wfn.density.len() < nspin || density_response.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "TRAH AO sigma needs {nspin} density channels, got base={} response={}",
                self.base_wfn.density.len(),
                density_response.len()
            )));
        }
        let mut response_wfn = self.base_wfn.clone();
        response_wfn.nspin = nspin;
        for (spin, delta) in density_response.iter().enumerate().take(nspin) {
            let base = self.base_wfn.density.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!("missing base density channel {spin}"))
            })?;
            if base.dim() != delta.dim() {
                return Err(Error::InvalidInput(format!(
                    "TRAH AO sigma density channel {spin} shape mismatch: base {:?}, response {:?}",
                    base.dim(),
                    delta.dim()
                )));
            }
            response_wfn.density[spin] = delta.clone();
        }
        response_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            self.integrals,
            self.sparse_cache,
            self.projection_cache,
        );
        remove_static_reference_charges_from_response(&mut response_wfn);
        Ok(response_wfn)
    }

    fn shifted_wavefunction(
        &self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
        scale: f64,
    ) -> Result<ElectronicState> {
        let nspin = problem.nspin();
        if self.base_wfn.density.len() < nspin || density_response.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "TRAH AO sigma needs {nspin} density channels, got base={} response={}",
                self.base_wfn.density.len(),
                density_response.len()
            )));
        }
        let mut response_wfn = self.base_wfn.clone();
        response_wfn.nspin = nspin;
        for (spin, delta) in density_response.iter().enumerate().take(nspin) {
            let base = self.base_wfn.density.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!("missing base density channel {spin}"))
            })?;
            if base.dim() != delta.dim() {
                return Err(Error::InvalidInput(format!(
                    "TRAH AO sigma density channel {spin} shape mismatch: base {:?}, response {:?}",
                    base.dim(),
                    delta.dim()
                )));
            }
            let mut density = base.clone();
            density.scaled_add(scale, delta);
            response_wfn.density[spin] = density;
        }
        response_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            self.integrals,
            self.sparse_cache,
            self.projection_cache,
        );
        Ok(response_wfn)
    }

    fn build_density_dependent_focks(
        &mut self,
        response_wfn: &ElectronicState,
        nspin: usize,
    ) -> Result<Vec<Array2<f64>>> {
        #[cfg(test)]
        increment_trah_ao_sigma_fd_fock_builds();
        let started = Instant::now();
        let nao = self.overlap.nrows();
        let shell_cache = self.local_shell_coulomb_cache.as_mut();
        update_scc_potential_for_fock_with_method_hooks(
            self.hamiltonian,
            response_wfn,
            self.structure,
            self.basis,
            self.coulomb,
            shell_cache,
            self.spin_polarization,
            self.method_hooks.as_mut(),
            self.cn,
            self.third_order,
            self.multipole,
            self.interactions,
            self.include_stabilizers,
            self.dispersion,
            self.external_electric_field,
            self.local_dispersion_cache.as_mut(),
            self.local_interaction_cache.as_mut(),
            &mut self.scratch,
        )?;

        let mut response_focks = vec![Array2::<f64>::zeros((nao, nao)); nspin.max(1)];
        build_ao_fock_channels_from_scratch(
            &mut response_focks,
            nspin,
            self.gxtb_fock_storage,
            &self.zero_h0,
            self.overlap,
            &self.scratch.scc_potential,
            self.basis,
            self.integrals,
            self.sparse_cache,
        )?;
        for fock in &mut response_focks {
            symmetrize_fock_storage(fock);
        }
        if let Some(contribution) = self.dense_fock.as_deref_mut() {
            let active_nspin = nspin.max(1);
            if response_focks.len() != active_nspin {
                return Err(Error::InvalidInput(format!(
                    "TRAH response Fock channel mismatch: got {}, expected {active_nspin}",
                    response_focks.len()
                )));
            }
            add_dense_fock_contribution_to_channels(
                contribution,
                self.structure,
                self.basis,
                self.overlap,
                &response_wfn.density,
                active_nspin,
                response_wfn.qsh.first().map(|charges| charges.view()),
                None,
                &mut response_focks[..active_nspin],
            )?;
        }
        if let Some(stats) = self.timing.as_deref_mut() {
            stats.trah_sigma_fock_time += started.elapsed();
            stats.trah_sigma_fock_builds += 1;
        }
        Ok(response_focks)
    }

    fn finite_difference_response_focks(
        &mut self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
        scale: f64,
    ) -> Result<Vec<Array2<f64>>> {
        let plus_wfn = self.shifted_wavefunction(problem, density_response, scale)?;
        let minus_wfn = self.shifted_wavefunction(problem, density_response, -scale)?;
        let plus_focks = self.build_density_dependent_focks(&plus_wfn, problem.nspin())?;
        let minus_focks = self.build_density_dependent_focks(&minus_wfn, problem.nspin())?;
        let denom = 2.0 * scale;
        Ok(plus_focks
            .into_iter()
            .zip(minus_focks)
            .map(|(mut plus, minus)| {
                plus -= &minus;
                plus.mapv_inplace(|value| value / denom);
                plus
            })
            .collect())
    }

    fn density_response_max_abs(density_response: &[Array2<f64>]) -> Result<f64> {
        let mut max_abs = 0.0_f64;
        for density in density_response {
            for value in density {
                if !value.is_finite() {
                    return Err(Error::Numerical(
                        "TRAH AO sigma density response contains a non-finite value".to_string(),
                    ));
                }
                max_abs = max_abs.max(value.abs());
            }
        }
        Ok(max_abs)
    }

    fn analytic_gfn2_response_focks(
        &mut self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
    ) -> Result<Option<Vec<Array2<f64>>>> {
        if self.has_uncovered_analytic_response_terms() {
            return Ok(None);
        }
        if !self.gfn2_model
            || problem.nspin() > 2
            || self.method_hooks.has_shell_charge_state()
            || self.method_hooks.has_anisotropic_state()
        {
            return Ok(None);
        }
        let (Some(third_order), Some(multipole)) = (self.third_order, self.multipole) else {
            return Ok(None);
        };
        let started = Instant::now();
        // H0 and the applied electric field are constant in the density response.
        let response_wfn = self.response_wavefunction(problem, density_response)?;
        self.scratch
            .ensure_scc_potential(self.structure, self.basis, problem.nspin());
        let ScfScratch {
            scc_potential,
            multipole_input,
            disp_vat,
            ..
        } = &mut self.scratch;
        scc_potential.reset();
        if let Some(shell_cache) = self.local_shell_coulomb_cache.as_mut() {
            let qsh = response_wfn.qsh.first().ok_or_else(|| {
                Error::InvalidInput("GFN2 analytic response needs a shell-charge channel".into())
            })?;
            shell_cache.accumulate_potential_into(qsh, scc_potential.vsh.column_mut(0))?;
        } else {
            let vsh = crate::xtb::gfn2::charge::shell::potential(
                self.structure,
                self.basis,
                &response_wfn,
            );
            scc_potential.vsh.column_mut(0).assign(&vsh);
        }
        add_third_order_response_potential(
            third_order,
            self.base_wfn,
            &response_wfn,
            self.structure,
            scc_potential,
        );
        crate::scf::scc_potential::add_gfn2_multipole_potential_terms(
            &response_wfn,
            self.structure,
            self.cn,
            multipole,
            scc_potential,
            multipole_input,
        )?;
        if let Some(interaction) = self.spin_polarization {
            interaction.add_potential(self.structure, &response_wfn, scc_potential);
        }
        if let Some(dispersion) = self.dispersion {
            let dcache = self.local_dispersion_cache.as_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "GFN2 analytic D4 response requires a prepared dispersion cache".to_string(),
                )
            })?;
            prepare_disp_vat_buffer(disp_vat, self.structure.natoms);
            dispersion.accumulate_scf_potential_response(
                self.structure,
                dcache,
                self.base_wfn,
                &response_wfn,
                disp_vat,
            )?;
            for (iat, v) in disp_vat
                .iter()
                .copied()
                .enumerate()
                .take(self.structure.natoms.min(scc_potential.vat.nrows()))
            {
                scc_potential.vat[[iat, 0]] += v;
            }
        }
        prepare_shell_potential_for_fock(scc_potential, self.basis, self.structure);

        let nao = self.overlap.nrows();
        let mut response_focks = vec![Array2::<f64>::zeros((nao, nao)); problem.nspin().max(1)];
        build_ao_fock_channels_from_scratch(
            &mut response_focks,
            problem.nspin(),
            self.gxtb_fock_storage,
            &self.zero_h0,
            self.overlap,
            scc_potential,
            self.basis,
            self.integrals,
            self.sparse_cache,
        )?;
        for fock in &mut response_focks {
            symmetrize_fock_storage(fock);
        }
        if let Some(stats) = self.timing.as_deref_mut() {
            stats.trah_sigma_fock_time += started.elapsed();
            stats.trah_sigma_fock_builds += 1;
        }
        Ok(Some(response_focks))
    }

    fn has_uncovered_analytic_response_terms(&self) -> bool {
        self.interactions
            .map(|interactions| {
                interactions.into_iter().any(|term| {
                    self.include_stabilizers
                        || term.role() != crate::container::InteractionRole::ScfStabilizer
                })
            })
            .unwrap_or(false)
            || self.dense_fock.is_some()
    }

    fn response_focks_for_density_response(
        &mut self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>> {
        let max_abs = Self::density_response_max_abs(density_response)?;
        if max_abs == 0.0 {
            let nao = self.overlap.nrows();
            return Ok(vec![
                Array2::<f64>::zeros((nao, nao));
                problem.nspin().max(1)
            ]);
        }
        if let Some(response_focks) =
            self.analytic_gfn2_response_focks(problem, density_response)?
        {
            return Ok(response_focks);
        }
        let scale = TRAH_AO_SIGMA_FD_STEP / max_abs.max(1.0);
        self.finite_difference_response_focks(problem, density_response, scale)
    }

    fn record_sigma_call(&mut self, started: Instant) {
        if let Some(stats) = self.timing.as_deref_mut() {
            stats.trah_sigma_calls += 1;
            stats.trah_sigma_time += started.elapsed();
        }
    }
}

fn remove_static_reference_charges_from_response(wfn: &mut ElectronicState) {
    let nref = wfn.n0sh.len();
    assert_eq!(
        wfn.qsh.len(),
        wfn.nspin.max(1),
        "response shell-charge channel count mismatch"
    );
    assert_eq!(
        wfn.qat.len(),
        wfn.nspin.max(1),
        "response atom-charge channel count mismatch"
    );
    assert_eq!(
        wfn.shell_to_atom.len(),
        nref,
        "response shell-to-atom map length mismatch"
    );
    let qsh = &mut wfn.qsh[0];
    let qat = &mut wfn.qat[0];
    assert_eq!(
        qsh.len(),
        nref,
        "response shell-charge length does not match reference populations"
    );
    for ish in 0..nref {
        let reference = wfn.n0sh[ish];
        qsh[ish] -= reference;
        let iat = wfn.shell_to_atom[ish];
        assert!(
            iat < qat.len(),
            "response shell-to-atom index {iat} is out of range for {} atoms",
            qat.len()
        );
        qat[iat] -= reference;
    }
}

fn add_third_order_response_potential(
    third_order: &ThirdOrderInteraction,
    base_wfn: &ElectronicState,
    response_wfn: &ElectronicState,
    structure: &Structure,
    potential: &mut ScfPotentialScratch,
) {
    const ISPIN: usize = 0;
    // Spin channel ISPIN only; with ISPIN == 0 this is the "channel absent" test.
    const _: () = assert!(ISPIN == 0, "guard below assumes spin channel 0");
    if third_order.shell_resolved {
        assert!(
            potential.nspin > ISPIN,
            "GFN2 third-order response needs a spin channel"
        );
        let base_qsh = base_wfn
            .qsh
            .get(ISPIN)
            .expect("GFN2 third-order response needs base shell charges");
        let response_qsh = response_wfn
            .qsh
            .get(ISPIN)
            .expect("GFN2 third-order response needs response shell charges");
        let nsh = potential.vsh.nrows();
        assert_eq!(
            third_order.ish_at.len(),
            structure.natoms,
            "GFN2 third-order response needs one shell offset per atom"
        );
        assert_eq!(
            third_order.nsh_at.len(),
            structure.natoms,
            "GFN2 third-order response needs one shell count per atom"
        );
        assert_eq!(
            base_qsh.len(),
            nsh,
            "GFN2 third-order response base charges have the wrong shell count"
        );
        assert_eq!(
            response_qsh.len(),
            nsh,
            "GFN2 third-order response charges have the wrong shell count"
        );
        for iat in 0..structure.natoms {
            let izp = structure.elements[iat].atomic_number() as usize - 1;
            let derivs = &third_order.hubbard_derivs[izp];
            let offset = third_order.ish_at[iat];
            for local_ish in 0..third_order.nsh_at[iat] {
                let sh = offset + local_ish;
                potential.vsh[[sh, ISPIN]] +=
                    2.0 * base_qsh[sh] * response_qsh[sh] * derivs[local_ish];
            }
        }
    } else {
        if potential.nspin == 0 {
            return;
        }
        let (Some(base_qat), Some(response_qat)) =
            (base_wfn.qat.get(ISPIN), response_wfn.qat.get(ISPIN))
        else {
            return;
        };
        let nat = potential
            .vat
            .nrows()
            .min(structure.natoms)
            .min(base_qat.len())
            .min(response_qat.len());
        for iat in 0..nat {
            let izp = structure.elements[iat].atomic_number() as usize - 1;
            let Some(derivs) = third_order.hubbard_derivs.get(izp) else {
                continue;
            };
            let Some(&gamma) = derivs.first() else {
                continue;
            };
            potential.vat[[iat, ISPIN]] += 2.0 * base_qat[iat] * response_qat[iat] * gamma;
        }
    }
}
