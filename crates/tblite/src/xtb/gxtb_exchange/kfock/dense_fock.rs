/// Recovered finite `get_kfock` dense AO-cache contribution.
///
/// This source-tensor backed runtime wrapper runs the recovered source stage,
/// decoded global source producer, post-cluster3 AO-cache mutation, and final
/// symmetrization. It produces the full finite `get_kfock` AO cache for one
/// density channel when supplied the binary-aligned one-center source tensor.
#[derive(Debug, Clone)]
pub struct GxtbKfockDenseFock {
    onecenter_shell_tensor: Array3<Real>,
    onecenter_shell_tensor_source: GxtbKfockOnecenterShellTensorSource,
    parameter_table: Option<GxtbParameterTable>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GxtbKfockOnecenterShellTensorSource {
    Fixed,
    Eq155ChargeScaledLiveShellCharges,
    Eq156DualDensityChargeSourceWindow,
}

/// Spin-resolved AO-cache output from the dense K-Fock path.
///
/// The binary `get_kfock` dense replay is applied independently to the alpha and
/// beta density matrices.  This type keeps the two products separated so open
/// shell tests cannot accidentally collapse into a restricted density.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockSpinResolvedAoCache {
    pub alpha: Array2<Real>,
    pub beta: Array2<Real>,
}

/// Paper-named local-correction sources recovered for the finite `get_kfock` path.
///
/// The source families are the SI Eq. 153/159 density/overlap roles observed at
/// the helper callsites: cluster 1 uses `S*P`, cluster 2 uses `0.5*S*P*S`, and
/// cluster 3 uses `P`. The scale fields keep the SI Sec. 1.16 local correction
/// objects together: finite atom BO damping plus onsite-FX and onsite-RI tensors.
/// This is a replay/source contract; the table-backed combined exchange runtime
/// activates it through `GXTB_KFOCK_HADAMARD_GATE` when live shell charges are
/// available.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteRiBoReplaySources {
    pub source_families: GxtbKfockHadamardCallsiteSourceMatrices,
    pub cluster1_scale_fields: GxtbKfockCluster1ScaleFields,
}

/// Recovered dense replay state for one density channel.
///
/// This keeps the onsite-RI/BO source bundle, Eq.153/159 source-producer planes,
/// pre-line-3220 source stage, dense product source, line-3220/3244 loop entry,
/// and post-cluster3 AO-cache mutation inspectable as separate paper/binary
/// boundaries. The final Fock cache is
/// `post_cluster3.final_cache`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDenseReplayForDensity {
    pub onsite_ri_bo_sources: GxtbKfockOnsiteRiBoReplaySources,
    pub source_producer_source_family: GxtbKfockGeneralSourceProducerSourceFamily,
    pub source_stage: GxtbKfockRecoveredSourceStage,
    pub dense_exchange_product_source: Array2<Real>,
    pub dense_exchange_loop_entry: Array2<Real>,
    pub post_cluster3: GxtbKfockPostCluster3AoCacheMutation,
}

/// Build the recovered onsite-RI/BO source bundle from paper-level inputs.
pub fn gxtb_kfock_onsite_ri_bo_replay_sources_from_density_overlap(
    structure: &Structure,
    basis: &BasisSet,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<GxtbKfockOnsiteRiBoReplaySources> {
    let source_families = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice,
        overlap,
    )?;
    let cluster1_scale_fields = GxtbKfockCluster1ScaleFields::from_gxtb_tables(structure, basis)?;
    Ok(GxtbKfockOnsiteRiBoReplaySources {
        source_families,
        cluster1_scale_fields,
    })
}

/// Build the recovered SI Eq.155/159 onsite-FX one-center source tensor.
///
/// `Lambda0` stays the fixed SI Eq.155 one-center table. The runtime
/// charge-channel shell source scales each source-shell column by
/// `alpha * Lambda0 * (1 - pg_fock_kq * q_shell)`, matching the recovered
/// `get_onsite_kmatrix_ -> get_gons_` producer consumed by `get_kfock`.
pub fn gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<Array3<Real>> {
    let tensors = gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges(
        structure,
        basis,
        shell_charges,
    )?;
    Ok(tensors.eq155_charge_scaled_lambda)
}

/// Build the recovered SI Eq.155/159 one-center source tensor from an Eq.156 source window.
///
/// This is the paper-led replacement for scalar shell-charge compatibility lowering.  It
/// constructs the Eq.156 dual density from the AO density and overlap, projects
/// it onto all atom-local target/source shell pairs, and then feeds that
/// target-shell-resolved window into the recovered `get_gons` Eq.155/159
/// producer.
pub fn gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Array3<Real>> {
    let source_window = gxtb_ofx_eq156_dual_density_charge_source_window(basis, overlap, density)?;
    let tensors = gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window(
        structure,
        basis,
        source_window
            .get_gons_shell_pair_charge_source_window
            .view(),
    )?;
    Ok(tensors.eq155_charge_scaled_lambda)
}

/// Build the recovered Eq.155/159 tensors and keep the Eq.156 producer diagnostics visible.
pub fn gxtb_kfock_eq156_get_gons_source_window_and_onecenter_tensor(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<(GxtbOfxEq156DualDensityChargeSourceWindow, Array3<Real>)> {
    let source_window = gxtb_ofx_eq156_dual_density_charge_source_window(basis, overlap, density)?;
    let tensors = gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window(
        structure,
        basis,
        source_window
            .get_gons_shell_pair_charge_source_window
            .view(),
    )?;
    Ok((source_window, tensors.eq155_charge_scaled_lambda))
}

impl GxtbKfockDenseFock {
    pub fn from_onecenter_shell_tensor(onecenter_shell_tensor: Array3<Real>) -> Result<Self> {
        let shape = onecenter_shell_tensor.dim();
        if shape.0 == 0 || shape.1 == 0 || shape.2 == 0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock one-center tensor must be non-empty, got {shape:?}"
            )));
        }
        for ((local_target, local_source, atom), value) in onecenter_shell_tensor.indexed_iter() {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock one-center tensor ({local_target},{local_source},{atom}) must be finite, got {value}"
                )));
            }
        }
        Ok(Self {
            onecenter_shell_tensor,
            onecenter_shell_tensor_source: GxtbKfockOnecenterShellTensorSource::Fixed,
            parameter_table: None,
        })
    }

    /// Build the table-derived one-center source candidate for diagnostics.
    ///
    /// This keeps the recovered `Lambda0` table projection visible at the
    /// finite `get_kfock` boundary, but it is not the binary-live onsite-FX
    /// `x6` producer used by the active SCC runtime. Production construction
    /// uses `from_gxtb_tables_with_live_shell_charges`.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let mut onecenter_shell_tensor =
            gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
        onecenter_shell_tensor.mapv_inplace(|value| GXTB_MFX_FOCK_EXCHANGE_FRACTION * value);
        Self::from_onecenter_shell_tensor(onecenter_shell_tensor)
    }

    /// Build a replay runtime whose one-center source follows live SCC shell charges.
    ///
    /// The initial tensor is the fixed Eq.155 table projection so shape
    /// validation works before the first SCC call. Every dense-Fock call that
    /// supplies charge-channel shell charges refreshes it with the recovered
    /// Eq.155/159 source producer.
    pub fn from_gxtb_tables_with_live_shell_charges(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        let mut runtime = Self::from_gxtb_tables(structure, basis)?;
        runtime.onecenter_shell_tensor_source =
            GxtbKfockOnecenterShellTensorSource::Eq155ChargeScaledLiveShellCharges;
        Ok(runtime)
    }

    /// Build a replay runtime whose one-center source is regenerated from SI Eq.156.
    ///
    /// The table tensor is kept only as a shape/default placeholder.  During
    /// each density-channel replay, the runtime constructs `P_tilde = 0.5(PS+SP)`,
    /// projects it to the all-shell target/source `get_gons` window, and then
    /// applies the Eq.155/159 charge scaling.
    pub fn from_gxtb_tables_with_eq156_dual_density_charge_source(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        let mut runtime = Self::from_gxtb_tables(structure, basis)?;
        runtime.onecenter_shell_tensor_source =
            GxtbKfockOnecenterShellTensorSource::Eq156DualDensityChargeSourceWindow;
        Ok(runtime)
    }

    /// Build the default replay source when charge-channel shell charges exist.
    ///
    /// This is the paper-shaped onsite-FX one-center producer recovered from
    /// `get_onsite_kmatrix_ -> get_gons_`: fixed SI Eq.155 `Lambda0` plus the
    /// SI Eq.159 charge-channel shell source.
    pub fn from_gxtb_tables_and_shell_charges(
        structure: &Structure,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Self> {
        let onecenter_shell_tensor =
            gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges(
                structure,
                basis,
                shell_charges,
            )?;
        Self::from_onecenter_shell_tensor(onecenter_shell_tensor)
    }

    pub fn onecenter_shell_tensor(&self) -> ArrayView3<'_, Real> {
        self.onecenter_shell_tensor.view()
    }

    pub fn onecenter_shell_tensor_source_label(&self) -> &'static str {
        match self.onecenter_shell_tensor_source {
            GxtbKfockOnecenterShellTensorSource::Fixed => "fixed_onecenter_tensor",
            GxtbKfockOnecenterShellTensorSource::Eq155ChargeScaledLiveShellCharges => {
                "eq155_live_shell_charge_scaled"
            }
            GxtbKfockOnecenterShellTensorSource::Eq156DualDensityChargeSourceWindow => {
                "eq156_dual_density_charge_source_window"
            }
        }
    }

    fn refresh_live_shell_charge_source_from_input(
        &mut self,
        input: DenseFockInput<'_>,
        require_shell_charges: bool,
    ) -> Result<()> {
        if self.onecenter_shell_tensor_source != GxtbKfockOnecenterShellTensorSource::Eq155ChargeScaledLiveShellCharges {
            return Ok(());
        }
        let Some(shell_charges) = input.charge_shell_charges else {
            if require_shell_charges {
                return Err(Error::InvalidInput(
                    "g-xTB SI Eq.155/159 live get_kfock source needs charge-channel shell charges"
                        .to_string(),
                ));
            }
            return Ok(());
        };
        self.onecenter_shell_tensor =
            gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges(
                input.structure,
                input.basis,
                shell_charges,
            )?;
        Ok(())
    }

    /// Attach explicit shell-pair coefficients for the dense product source.
    ///
    /// Without this table the runtime uses the H/O rule set recovered from the
    /// water binary fixture.  Supplying coefficients moves the source-producer
    /// boundary out of the fixture domain, which is required for unrestricted
    /// spin and PBC smoke/parity tests on heavier systems.
    pub fn with_parameter_table(
        mut self,
        parameter_table: GxtbParameterTable,
    ) -> Self {
        self.parameter_table = Some(parameter_table);
        self
    }

    pub fn from_onecenter_shell_tensor_and_parameter_table(
        onecenter_shell_tensor: Array3<Real>,
        parameter_table: GxtbParameterTable,
    ) -> Result<Self> {
        Ok(Self::from_onecenter_shell_tensor(onecenter_shell_tensor)?
            .with_parameter_table(parameter_table))
    }

    pub fn parameter_table(&self) -> Option<&GxtbParameterTable> {
        self.parameter_table.as_ref()
    }

    fn validate_input(&self, input: DenseFockInput<'_>, fock_len: Option<usize>) -> Result<()> {
        let nao = input.basis.nao();
        if nao == 0 {
            return Err(Error::InvalidInput(
                "g-xTB recovered get_kfock dense Fock needs at least one AO".to_string(),
            ));
        }
        if input.structure.natoms != input.basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
                input.structure.natoms,
                input.basis.nsh_at.len()
            )));
        }
        if input.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock overlap shape {:?} does not match AO shape ({nao}, {nao})",
                input.overlap.dim()
            )));
        }
        if input.nspin > input.density.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock input requests {} spin channels but only {} density matrices are available",
                input.nspin,
                input.density.len()
            )));
        }
        if let Some(fock_len) = fock_len {
            if input.nspin > fock_len {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock input requests {} spin channels but only {fock_len} Fock matrices are available",
                    input.nspin
                )));
            }
        }
        for spin in 0..input.nspin {
            if input.density[spin].dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock density channel {spin} shape {:?} does not match AO shape ({nao}, {nao})",
                    input.density[spin].dim()
                )));
            }
        }

        let max_shells = input.basis.nsh_at.iter().copied().max().unwrap_or(0);
        let expected_tensor_shape = (max_shells, max_shells, input.structure.natoms);
        if self.onecenter_shell_tensor.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock one-center tensor shape {:?} does not match expected {:?}",
                self.onecenter_shell_tensor.dim(),
                expected_tensor_shape
            )));
        }
        if let Some(parameter_table) = &self.parameter_table {
            let expected_parameter_shape = (input.basis.nsh, input.basis.nsh);
            if parameter_table.dim() != expected_parameter_shape {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock product-source coefficient shape {:?} does not match expected {:?}",
                    parameter_table.dim(),
                    expected_parameter_shape
                )));
            }
        }

        Ok(())
    }

    /// Replay one restricted spin channel of the recovered finite dense `get_kfock` path.
    ///
    /// This compatibility wrapper uses the released one-channel normalization.
    pub fn replay_for_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
    ) -> Result<GxtbKfockDenseReplayForDensity> {
        self.replay_for_density_with_nspin(structure, basis, overlap, density, 1)
    }

    /// Replay one spin channel with the released restricted/unrestricted normalization.
    pub fn replay_for_density_with_nspin(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
    ) -> Result<GxtbKfockDenseReplayForDensity> {
        let spin_scale = gxtb_get_kfock_spin_scale(nspin)?;
        let nao = basis.nao();
        let onsite_ri_bo_sources =
            gxtb_kfock_onsite_ri_bo_replay_sources_from_density_overlap(
                structure,
                basis,
                density.clone(),
                overlap.clone(),
            )?;
        let dynamic_onecenter_shell_tensor =
            if self.onecenter_shell_tensor_source
                == GxtbKfockOnecenterShellTensorSource::Eq156DualDensityChargeSourceWindow
            {
                Some(gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density(
                    structure,
                    basis,
                    overlap.clone(),
                    density.clone(),
                )?)
            } else {
                None
            };
        let onecenter_shell_tensor = dynamic_onecenter_shell_tensor
            .as_ref()
            .map(|tensor| tensor.view())
            .unwrap_or_else(|| self.onecenter_shell_tensor.view());
        let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
            density,
            overlap,
            Array2::<Real>::zeros((nao, nao)).view(),
            1,
            basis,
            onecenter_shell_tensor,
        )?;
        let source_producer_source_family =
            gxtb_kfock_general_source_producer_source_family(basis, density, overlap)?;
        let dense_exchange_product_source = if let Some(parameter_table) = &self.parameter_table {
            gxtb_kfock_product_source_from_parameter_table(
                basis,
                &source_producer_source_family,
                parameter_table,
            )?
        } else {
            gxtb_kfock_global_upstream_element_shell_source_producer_product_source(
                structure,
                basis,
                &source_producer_source_family,
            )?
        };
        let loop_entry = gxtb_kfock_dense_loop_entry_stage_product_sym(
            overlap,
            &source_stage,
            dense_exchange_product_source.view(),
            Array2::<Real>::zeros((nao, nao)).view(),
        )?;
        let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(nao)?;
        let mutation = gxtb_kfock_post3_cache_update_from_stage_sym(
            loop_entry.view(),
            overlap,
            &source_stage,
            &scatter_indices,
            spin_scale,
        )?;
        Ok(GxtbKfockDenseReplayForDensity {
            onsite_ri_bo_sources,
            source_producer_source_family,
            source_stage,
            dense_exchange_product_source,
            dense_exchange_loop_entry: loop_entry,
            post_cluster3: mutation,
        })
    }

    /// Replay one restricted spin channel of the recovered finite dense `get_kfock` AO cache.
    pub fn fock_matrix_for_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.fock_matrix_for_density_with_nspin(structure, basis, overlap, density, 1)
    }

    /// Replay one spin channel with the released restricted/unrestricted normalization.
    pub fn fock_matrix_for_density_with_nspin(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        nspin: usize,
    ) -> Result<Array2<Real>> {
        Ok(self
            .replay_for_density_with_nspin(structure, basis, overlap, density, nspin)?
            .post_cluster3
            .final_cache)
    }
}

/// Execute the recovered finite g-xTB `get_kfock` AO-cache path from an
/// explicit one-center source tensor.
///
/// This is intentionally not the compact SI Eq. 153 MFX expression. It includes
/// the density-overlap source staging, decoded upstream product-source production,
/// the line-3220/3244 `S_sym * X * S` handoff, post-cluster3 cache mutation,
/// and final symmetrization. The caller supplies the one-center source tensor
/// explicitly because the default table-derived tensor is not yet a proven
/// substitute for the binary object slot on all systems.
pub fn gxtb_kfock_ao_cache_from_onecenter_tensor(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<Array2<Real>> {
    let runtime =
        GxtbKfockDenseFock::from_onecenter_shell_tensor(onecenter_shell_tensor.to_owned())?;
    runtime.fock_matrix_for_density(structure, basis, overlap, density)
}

/// Replay the recovered dense `get_kfock` AO cache using the SI Eq.156 producer.
///
/// D4/revD4 is not part of this electronic cache replay.  The returned matrix is
/// the finite K-Fock AO cache generated by Eq.156 -> Eq.155/159 -> recovered
/// dense `get_kfock` staging for one density channel.
pub fn gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let runtime =
        GxtbKfockDenseFock::from_gxtb_tables_with_eq156_dual_density_charge_source(
            structure,
            basis,
        )?;
    runtime.fock_matrix_for_density(structure, basis, overlap, density)
}

/// Replay the recovered dense `get_kfock` AO cache for unrestricted α/β densities.
///
/// The one-center source tensor is built independently from the α and β
/// SI Eq.156 dual-density windows.  This is the open-shell counterpart of
/// [`gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source`] and keeps the
/// same-spin exchange channels separated until the caller combines final Fock
/// blocks.
pub fn gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    alpha_density: ArrayView2<'_, Real>,
    beta_density: ArrayView2<'_, Real>,
) -> Result<GxtbKfockSpinResolvedAoCache> {
    let parameter_table =
        gxtb_kfock_parameter_table_from_ao_gamma(basis, Array2::<Real>::ones(overlap.dim()).view())?;
    gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table(
        structure,
        basis,
        overlap,
        alpha_density,
        beta_density,
        parameter_table,
    )
}

/// Replay unrestricted α/β Eq.156 K-Fock with an explicit shell-pair parameter table.
pub fn gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    alpha_density: ArrayView2<'_, Real>,
    beta_density: ArrayView2<'_, Real>,
    parameter_table: GxtbParameterTable,
) -> Result<GxtbKfockSpinResolvedAoCache> {
    if alpha_density.dim() != beta_density.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB unrestricted Eq.156 get_kfock alpha/beta density shapes differ: {:?} vs {:?}",
            alpha_density.dim(),
            beta_density.dim()
        )));
    }

    let alpha_onecenter = gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density(
        structure,
        basis,
        overlap,
        alpha_density,
    )?;
    let beta_onecenter = gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density(
        structure,
        basis,
        overlap,
        beta_density,
    )?;

    let alpha = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        structure,
        basis,
        overlap,
        alpha_density,
        alpha_onecenter,
        parameter_table.clone(),
    )?;
    let beta = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        structure,
        basis,
        overlap,
        beta_density,
        beta_onecenter,
        parameter_table,
    )?;

    Ok(GxtbKfockSpinResolvedAoCache { alpha, beta })
}

impl DenseFockContribution for GxtbKfockDenseFock {
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.refresh_live_shell_charge_source_from_input(input, true)?;
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != input.overlap.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock Fock channel {spin} shape {:?} does not match overlap shape {:?}",
                    fock[spin].dim(),
                    input.overlap.dim()
                )));
            }
            let delta = self.fock_matrix_for_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                input.density[spin].view(),
                input.nspin,
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.refresh_live_shell_charge_source_from_input(input, true)?;
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let fock = self.fock_matrix_for_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                input.density[spin].view(),
                input.nspin,
            )?;
            energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
        }
        Ok(energy)
    }
}

/// Replay the recovered `get_kfock` AO-cache path for one density channel.
///
/// This is the public artifact boundary used by parity tests when the caller
/// supplies both the one-center source tensor and the upstream source-producer
/// table explicitly.
pub fn gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    onecenter_shell_tensor: Array3<Real>,
    parameter_table: GxtbParameterTable,
) -> Result<Array2<Real>> {
    let runtime = GxtbKfockDenseFock::from_onecenter_shell_tensor_and_parameter_table(
        onecenter_shell_tensor,
        parameter_table,
    )?;
    runtime.fock_matrix_for_density(structure, basis, overlap, density)
}

/// Replay the recovered `get_kfock` AO-cache path for unrestricted alpha/beta densities.
pub fn gxtb_kfock_spin_resolved_ao_cache_from_onecenter_tensor_and_parameter_table(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    alpha_density: ArrayView2<'_, Real>,
    beta_density: ArrayView2<'_, Real>,
    onecenter_shell_tensor: Array3<Real>,
    parameter_table: GxtbParameterTable,
) -> Result<GxtbKfockSpinResolvedAoCache> {
    if alpha_density.dim() != beta_density.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB unrestricted get_kfock alpha/beta density shapes differ: {:?} vs {:?}",
            alpha_density.dim(),
            beta_density.dim()
        )));
    }
    let runtime = GxtbKfockDenseFock::from_onecenter_shell_tensor_and_parameter_table(
        onecenter_shell_tensor,
        parameter_table,
    )?;
    let alpha =
        runtime.fock_matrix_for_density_with_nspin(structure, basis, overlap, alpha_density, 2)?;
    let beta =
        runtime.fock_matrix_for_density_with_nspin(structure, basis, overlap, beta_density, 2)?;
    Ok(GxtbKfockSpinResolvedAoCache { alpha, beta })
}

fn gxtb_kfock_default_ao_cache_scatter_indices(nao: usize) -> Result<Vec<usize>> {
    if nao == 0 {
        return Err(Error::InvalidInput(
            "g-xTB recovered get_kfock AO-cache scatter needs at least one AO".to_string(),
        ));
    }
    let target_len = nao.checked_mul(nao).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB recovered get_kfock AO-cache target length overflows for {nao} AOs"
        ))
    })?;
    let stride = nao.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB recovered get_kfock AO-cache diagonal stride overflows for {nao} AOs"
        ))
    })?;
    let mut indices = Vec::with_capacity(nao);
    for slot in 0..nao {
        let index = slot.checked_mul(stride).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB recovered get_kfock AO-cache scatter index overflows for slot {slot}"
            ))
        })?;
        if index >= target_len {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock AO-cache scatter index {index} for slot {slot} is out of bounds for length {target_len}"
            )));
        }
        indices.push(index);
    }
    Ok(indices)
}
