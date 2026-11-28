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
    base_wfn: ElectronicState,
    response_wfn: ElectronicState,
    use_generic_shell_coulomb: bool,
    gfn2_model: bool,
    gxtb_fock_storage: bool,
    structure: &'a Structure,
    basis: &'a BasisSet,
    overlap: &'a Array2<f64>,
    integrals: &'a crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &'a crate::electronic::integrals::SparseIntegralKernelCache,
    projection_cache: &'a crate::electronic::integrals::MullikenProjectionCache,
    local_shell_coulomb_cache: Option<ShellCoulombCache>,
    spin_polarization: Option<&'a SpinPolarization>,
    method_hooks: Box<dyn ScfMethodHooks>,
    cn: Option<&'a [f64]>,
    third_order: Option<&'a ThirdOrderInteraction>,
    multipole: Option<&'a Multipole>,
    interactions: Option<&'a InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&'a D4Dispersion>,
    local_dispersion_cache: Option<ContainerCache>,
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
        _external_electric_field: Option<[f64; 3]>,
        dense_fock: Option<&'a mut dyn DenseFockContribution>,
        temperature: f64,
        timing: Option<&'a mut ScfTimingSummary>,
    ) -> Result<Self> {
        let nao = overlap.nrows();
        let nspin = base_wfn.nspin.max(1);
        let mut base_wfn = base_wfn.clone();
        base_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            integrals,
            sparse_cache,
            projection_cache,
        );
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

        let mut response_wfn = base_wfn.clone();
        response_wfn.n0sh.fill(0.0);
        Ok(Self {
            base_wfn,
            response_wfn,
            use_generic_shell_coulomb:
                crate::scf::coulomb_boundary::uses_generic_shell_coulomb_for_structure(
                    hamiltonian, structure,
                ),
            gfn2_model,
            gxtb_fock_storage,
            structure,
            basis,
            overlap,
            integrals,
            sparse_cache,
            projection_cache,
            local_shell_coulomb_cache,
            spin_polarization,
            method_hooks,
            cn,
            third_order,
            multipole,
            interactions,
            include_stabilizers,
            dispersion,
            local_dispersion_cache,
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
                None,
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
                None,
                dense_fock,
                temperature,
                timing,
            )
        }
    }

    fn response_focks_for_density_response(
        &mut self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>> {
        let nspin = problem.nspin();
        if nspin != self.base_wfn.nspin.max(1)
            || !(1..=2).contains(&nspin)
            || density_response.len() != nspin
            || density_response
                .iter()
                .any(|d| d.dim() != self.overlap.dim())
        {
            return Err(Error::InvalidInput(
                "TRAH density response must match the base spin and AO layout".into(),
            ));
        }
        let nao = self.overlap.nrows();
        let mut response_focks = vec![Array2::zeros((nao, nao)); nspin];
        let mut active = false;
        for &value in density_response.iter().flatten() {
            if !value.is_finite() {
                return Err(Error::Numerical(
                    "TRAH AO sigma density response contains a non-finite value".into(),
                ));
            }
            active |= value != 0.0;
        }
        if !active {
            return Ok(response_focks);
        }
        if let Some(term) = self.interactions.into_iter().flatten().find(|term| {
            self.include_stabilizers
                || term.role() != crate::container::InteractionRole::ScfStabilizer
        }) {
            return Err(Error::UnsupportedProperty(format!(
                "TRAH interaction {} has no analytical density response",
                term.label()
            )));
        }

        let started = Instant::now();
        // H0 and the applied electric field are constant in the density response.
        let response_wfn = &mut self.response_wfn;
        for (target, change) in response_wfn.density.iter_mut().zip(density_response) {
            target.assign(change);
        }
        response_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            self.integrals,
            self.sparse_cache,
            self.projection_cache,
        );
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
                Error::InvalidInput("TRAH response needs a shell-charge channel".into())
            })?;
            shell_cache.accumulate_potential_into(qsh, scc_potential.vsh.column_mut(0))?;
        } else if self.use_generic_shell_coulomb {
            let vsh = crate::xtb::gfn2::charge::shell::potential(
                self.structure,
                self.basis,
                response_wfn,
            );
            scc_potential.vsh.column_mut(0).assign(&vsh);
        }
        if self.gfn2_model {
            let third_order = self.third_order.ok_or_else(|| {
                Error::InvalidInput(
                    "TRAH requires the prepared GFN2 third-order interaction".into(),
                )
            })?;
            let multipole = self.multipole.ok_or_else(|| {
                Error::InvalidInput("TRAH requires the prepared GFN2 multipole model".into())
            })?;
            add_third_order_response_potential(
                third_order,
                &self.base_wfn,
                response_wfn,
                self.structure,
                scc_potential,
            );
            crate::scf::scc_potential::add_gfn2_multipole_potential_terms(
                response_wfn,
                self.structure,
                self.cn,
                multipole,
                scc_potential,
                multipole_input,
            )?;
        }
        if let Some(interaction) = self.spin_polarization {
            interaction.add_potential(self.structure, response_wfn, scc_potential);
        }
        self.method_hooks.add_density_potential_response(
            crate::scf::model::ScfMethodInput {
                structure: self.structure,
                basis: self.basis,
                wavefunction: &self.base_wfn,
            },
            response_wfn,
            scc_potential,
            multipole_input,
            disp_vat,
        )?;
        if let Some(dispersion) = self.dispersion {
            let dcache = self.local_dispersion_cache.as_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "TRAH D4 response requires a prepared dispersion cache".to_string(),
                )
            })?;
            prepare_disp_vat_buffer(disp_vat, self.structure.natoms);
            dispersion.accumulate_scf_potential_response(
                self.structure,
                dcache,
                &self.base_wfn,
                response_wfn,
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
        if let Some(contribution) = self.dense_fock.as_deref_mut() {
            let base = DenseFockInput {
                structure: self.structure,
                basis: self.basis,
                overlap: self.overlap,
                density: &self.base_wfn.density,
                nspin,
                charge_shell_charges: self.base_wfn.qsh.first().map(|q| q.view()),
            };
            let tangent = DenseFockInput {
                density: &response_wfn.density,
                charge_shell_charges: response_wfn.qsh.first().map(|q| q.view()),
                ..base
            };
            self.method_hooks.add_dense_fock_response(
                contribution,
                base,
                tangent,
                &mut response_focks,
            )?;
        }
        if let Some(stats) = self.timing.as_deref_mut() {
            stats.trah_sigma_fock_time += started.elapsed();
            stats.trah_sigma_fock_builds += 1;
        }
        Ok(response_focks)
    }

    fn record_sigma_call(&mut self, started: Instant) {
        if let Some(stats) = self.timing.as_deref_mut() {
            stats.trah_sigma_calls += 1;
            stats.trah_sigma_time += started.elapsed();
        }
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
