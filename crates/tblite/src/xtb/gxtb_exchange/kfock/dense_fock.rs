/// Recovered finite `get_kfock` dense AO-cache contribution.
///
/// This source-tensor backed runtime wrapper runs the recovered source stage,
/// decoded global source producer, post-cluster3 AO-cache mutation, and final
/// symmetrization. It produces the full finite `get_kfock` AO cache for one
/// density channel when supplied the binary-aligned one-center source tensor.
#[derive(Debug, Clone)]
pub struct GxtbKfockDenseFock {
    onecenter_shell_tensor: Array3<Real>,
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
        })
    }

    /// Build the current table-derived one-center source candidate.
    ///
    /// This keeps the recovered one-center exchange table projection available
    /// for probes, but it is not wired as the default `get_kfock` source because
    /// the binary fixture shows onsite-FX `x6` does not equal this table slot.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let mut onecenter_shell_tensor =
            gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
        onecenter_shell_tensor.mapv_inplace(|value| GXTB_MFX_FOCK_EXCHANGE_FRACTION * value);
        Self::from_onecenter_shell_tensor(onecenter_shell_tensor)
    }

    pub fn onecenter_shell_tensor(&self) -> ArrayView3<'_, Real> {
        self.onecenter_shell_tensor.view()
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

        Ok(())
    }

    fn fock_matrix(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        let nao = basis.nao();
        let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
            density,
            overlap,
            Array2::<Real>::zeros((nao, nao)).view(),
            1,
            basis,
            self.onecenter_shell_tensor.view(),
        )?;
        let loop_entry = gxtb_kfock_dense_loop_entry_global_source_producer_sym(
            structure,
            basis,
            density,
            overlap,
            &source_stage,
            Array2::<Real>::zeros((nao, nao)).view(),
        )?;
        let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(nao)?;
        let mutation = gxtb_kfock_post3_cache_update_from_stage_sym(
            loop_entry.view(),
            overlap,
            &source_stage,
            &scatter_indices,
            0.5,
        )?;
        Ok(mutation.final_cache)
    }
}

impl DenseFockContribution for GxtbKfockDenseFock {
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != input.overlap.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock Fock channel {spin} shape {:?} does not match overlap shape {:?}",
                    fock[spin].dim(),
                    input.overlap.dim()
                )));
            }
            let delta = self.fock_matrix(
                input.structure,
                input.basis,
                input.overlap.view(),
                input.density[spin].view(),
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let fock = self.fock_matrix(
                input.structure,
                input.basis,
                input.overlap.view(),
                input.density[spin].view(),
            )?;
            energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
        }
        Ok(energy)
    }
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
