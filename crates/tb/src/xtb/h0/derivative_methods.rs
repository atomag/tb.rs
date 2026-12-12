// CoreHamiltonian derivative entry points and fused dual-basis traversal.
// Associated items included inside impl CoreHamiltonian; preserve writer order.

impl CoreHamiltonian {
    /// Fixed atom chunks of the Hamiltonian gradient traversal.
    const H0_GRADIENT_CHUNKS: usize = 128;
    /// Shell pairs (about 4 us each with q-vSZP adjoints) per gradient worker.
    const H0_GRADIENT_SHELL_PAIRS_PER_WORKER: usize = 500;

    /// Compute Hamiltonian gradient and stress tensor
    ///
    /// This computes:
    /// - Electronic gradient: dE/dr
    /// - Electronic stress tensor: dE/depsilon
    ///
    /// Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
    pub fn get_hamiltonian_gradient(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<HamiltonianGradientResult> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(nat);
        self.get_hamiltonian_gradient_into(
            structure,
            context,
            basis,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            workspace,
        )?;
        Ok(HamiltonianGradientResult {
            gradient,
            sigma,
            d_edcn,
        })
    }

    pub fn get_hamiltonian_gradient_into(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        self.get_hamiltonian_gradient_into_with_multipole_basis(
            structure,
            context,
            basis,
            basis,
            None,
            None,
            None,
            None,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            d_edcn,
            gradient,
            sigma,
            workspace,
        )
    }

    /// Released g-xTB H0 derivative traversal with distinct integral bases.
    ///
    /// Dynamic x86 capture at the H0 worker's `multipole_grad_cgto` boundary
    /// proves that the EHT term receives the H0-adapted q-vSZP basis while the
    /// multipole and raw-overlap derivative terms receive the normal SCF
    /// q-vSZP basis. Both bases must retain the same AO and shell ordering.
    #[allow(clippy::too_many_arguments)]
    pub fn get_gxtb_hamiltonian_gradient_into_dual_basis(
        &self,
        structure: &Structure,
        h0_context: &HamiltonianDerivativeContext,
        h0_basis: &BasisSet,
        scf_basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "dual-basis Hamiltonian gradients are defined only for g-xTB".to_string(),
            ));
        }
        if h0_basis.nao != scf_basis.nao
            || h0_basis.nsh != scf_basis.nsh
            || h0_basis.nsh_at != scf_basis.nsh_at
            || h0_basis.iao_sh != scf_basis.iao_sh
            || h0_basis.nao_sh != scf_basis.nao_sh
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB dual derivative bases do not share AO/shell ordering: h0=({},{}) scf=({},{})",
                h0_basis.nao, h0_basis.nsh, scf_basis.nao, scf_basis.nsh
            )));
        }
        self.get_hamiltonian_gradient_into_with_multipole_basis(
            structure,
            h0_context,
            h0_basis,
            scf_basis,
            None,
            None,
            None,
            None,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            d_edcn,
            gradient,
            sigma,
            workspace,
        )
    }

    /// Released g-xTB H0 derivative and H0-adapted q-vSZP coefficient
    /// response in one atom-pair traversal.
    ///
    /// Both products consume the same H0 basis, geometry, shell energies, and
    /// accepted density.  The standalone adjoint routine remains the focused
    /// oracle; normal runtime uses this fused form to avoid replaying the
    /// complete H0 pair graph after the Cartesian derivative.
    #[allow(clippy::too_many_arguments)]
    pub fn get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
        &self,
        structure: &Structure,
        h0_context: &HamiltonianDerivativeContext,
        h0_basis: &BasisSet,
        scf_basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        h0_derivative_cgtos: &[Vec<Cgto>],
        h0_qeff_adjoint: &mut Array1<Real>,
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        self.get_gxtb_hamiltonian_gradient_and_qvszp_adjoints_into_dual_basis(
            structure,
            h0_context,
            h0_basis,
            scf_basis,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            h0_derivative_cgtos,
            h0_qeff_adjoint,
            None,
            d_edcn,
            gradient,
            sigma,
            workspace,
        )
    }

    /// As [`Self::get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis`],
    /// optionally also accumulating the offsite normal-basis q-vSZP
    /// coefficient adjoint from the same normal-basis multipole blocks.
    /// `pot.vdp` must already contain the static anisotropy field; the onsite
    /// owner is left to `gxtb_h0_qvszp_normal_effective_charge_adjoint_with_anisotropy`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_gxtb_hamiltonian_gradient_and_qvszp_adjoints_into_dual_basis(
        &self,
        structure: &Structure,
        h0_context: &HamiltonianDerivativeContext,
        h0_basis: &BasisSet,
        scf_basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        h0_derivative_cgtos: &[Vec<Cgto>],
        h0_qeff_adjoint: &mut Array1<Real>,
        normal_offsite: Option<(&[Vec<Cgto>], &mut Array1<Real>)>,
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "fused q-vSZP Hamiltonian gradients are defined only for g-xTB".to_string(),
            ));
        }
        if h0_basis.nao != scf_basis.nao
            || h0_basis.nsh != scf_basis.nsh
            || h0_basis.nsh_at != scf_basis.nsh_at
            || h0_basis.iao_sh != scf_basis.iao_sh
            || h0_basis.nao_sh != scf_basis.nao_sh
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB fused q-vSZP derivative bases do not share AO/shell ordering: h0=({},{}) scf=({},{})",
                h0_basis.nao, h0_basis.nsh, scf_basis.nao, scf_basis.nsh
            )));
        }
        let (normal_derivative_cgtos, normal_qeff_adjoint) = normal_offsite.unzip();
        self.get_hamiltonian_gradient_into_with_multipole_basis(
            structure,
            h0_context,
            h0_basis,
            scf_basis,
            Some(h0_derivative_cgtos),
            Some(h0_qeff_adjoint),
            normal_derivative_cgtos,
            normal_qeff_adjoint,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            d_edcn,
            gradient,
            sigma,
            workspace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn get_hamiltonian_gradient_into_with_multipole_basis(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        multipole_basis: &BasisSet,
        h0_derivative_cgtos: Option<&[Vec<Cgto>]>,
        mut h0_qeff_adjoint: Option<&mut Array1<Real>>,
        normal_derivative_cgtos: Option<&[Vec<Cgto>]>,
        mut normal_qeff_adjoint: Option<&mut Array1<Real>>,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &FinalizedScfPotential<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        let nat = structure.natoms;
        if gradient.dim() != (nat, 3) {
            return Err(Error::InvalidInput(format!(
                "gradient buffer has shape {:?}, expected ({nat}, 3)",
                gradient.dim()
            )));
        }
        if sigma.dim() != (3, 3) {
            return Err(Error::InvalidInput(format!(
                "sigma buffer has shape {:?}, expected (3, 3)",
                sigma.dim()
            )));
        }
        if d_edcn.len() != nat {
            return Err(Error::InvalidInput(format!(
                "d_edcn buffer has length {}, expected {nat}",
                d_edcn.len()
            )));
        }
        if h0_derivative_cgtos.is_some() != h0_qeff_adjoint.is_some() {
            return Err(Error::InvalidInput(
                "g-xTB fused q-vSZP derivative needs both derivative CGTOs and an adjoint output"
                    .to_string(),
            ));
        }
        if let Some(derivative_cgtos) = h0_derivative_cgtos {
            if derivative_cgtos.len() != nat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB fused q-vSZP derivative has {} atom CGTO lists, expected {nat}",
                    derivative_cgtos.len()
                )));
            }
            let adjoint = h0_qeff_adjoint
                .as_deref_mut()
                .expect("validated q-vSZP adjoint output");
            if adjoint.len() != nat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB fused q-vSZP adjoint has length {}, expected {nat}",
                    adjoint.len()
                )));
            }
            adjoint.fill(0.0);
        }
        if normal_derivative_cgtos.is_some_and(|cgtos| cgtos.len() != nat)
            || normal_qeff_adjoint.as_ref().is_some_and(|adjoint| adjoint.len() != nat)
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB fused normal q-vSZP adjoint needs {nat} atom CGTO lists and outputs"
            )));
        }
        if let Some(adjoint) = normal_qeff_adjoint.as_deref_mut() {
            adjoint.fill(0.0);
        }
        d_edcn.fill(0.0);
        let mut timing = H0GradientTimingSummary::from_env();
        let total_started = timing.as_ref().map(|_| Instant::now());
        if pot.nspin == 0 {
            return Err(Error::InvalidInput(
                "missing potential channels for Hamiltonian gradient".to_string(),
            ));
        }

        if shell_selfenergy.len() != basis.nsh || dsedcn.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "shell derivative inputs do not match basis shells: selfenergy={} dsedcn={} nsh={}",
                shell_selfenergy.len(),
                dsedcn.len(),
                basis.nsh
            )));
        }

        let magnet_density = spin_inputs.magnet_density;
        let vao_charge = pot.vao.column(0).to_vec();
        let vao_magnet = if pot.nspin > 1 {
            magnet_density.map(|_| pot.vao.column(1).to_vec())
        } else {
            None
        };
        let atom_potentials = build_h0_derivative_atom_potentials(pot, nat);

        let prep_started = timing.as_ref().map(|_| Instant::now());
        workspace.h0_metadata.ensure(structure, basis, self)?;
        ensure_h0_derivative_recurrence_support(basis, workspace.h0_metadata.shell_meta())?;
        let multipole_shell_pair_screening_cutoff2 = if std::ptr::eq(basis, multipole_basis) {
            None
        } else {
            let mut shell_cgto_indices = Vec::new();
            let mut cutoff2 = Vec::new();
            prepare_shell_cgto_indices(multipole_basis, &mut shell_cgto_indices)?;
            prepare_shell_pair_screening_cutoffs(
                multipole_basis,
                &shell_cgto_indices,
                multipole_basis.intcut,
                &mut cutoff2,
            )?;
            Some(cutoff2)
        };
        let multipole_shell_pair_screening_cutoff2 = multipole_shell_pair_screening_cutoff2
            .as_deref()
            .unwrap_or_else(|| workspace.h0_metadata.shell_pair_screening_cutoff2());
        if let (Some(stats), Some(started)) = (timing.as_mut(), prep_started) {
            stats.preparation_time += started.elapsed();
        }

        // Fixed atom chunks balanced by shell-pair work, independent of the
        // thread count, claimed dynamically and summed in chunk order: the
        // result has the same bits for every `TB_THREADS`.
        let chunks = balanced_ranges(context.atom_work(), Self::H0_GRADIENT_CHUNKS);
        let workers = if self.is_gxtb() {
            // Dual-basis chunks include three bond transforms and both coefficient responses.
            thread_count(chunks.len(), chunks.len(), 1)
        } else {
            thread_count(
                chunks.len(),
                context.total_shell_pair_work(),
                Self::H0_GRADIENT_SHELL_PAIRS_PER_WORKER,
            )
        };
        let collect_timing = timing.is_some();
        let atom_type_indices = workspace.h0_metadata.atom_type_indices();
        let shell_meta = workspace.h0_metadata.shell_meta();
        let shell_pair_screening_cutoff2 = workspace.h0_metadata.shell_pair_screening_cutoff2();
        let vao_charge = vao_charge.as_slice();
        let vao_magnet = vao_magnet.as_deref();
        let spin_inputs = *spin_inputs;
        let partials = crate::parallel::map_dynamic(chunks, workers, |_, range| {
            h0_gradient_partial_for_range(
                range,
                self,
                structure,
                basis,
                multipole_basis,
                context,
                atom_type_indices,
                shell_meta,
                shell_pair_screening_cutoff2,
                multipole_shell_pair_screening_cutoff2,
                h0_derivative_cgtos,
                normal_derivative_cgtos,
                spin_inputs,
                vao_charge,
                vao_magnet,
                &atom_potentials,
                shell_selfenergy,
                dsedcn,
                collect_timing,
            )
        });
        for partial in partials {
            let partial = partial?;
            let d_edcn_slice = d_edcn
                .as_slice_mut()
                .expect("Hamiltonian dE/dCN buffer is contiguous");
            partial.add_to(gradient, sigma, d_edcn_slice);
            if let Some(adjoint) = h0_qeff_adjoint.as_deref_mut() {
                for atom in 0..nat {
                    adjoint[atom] += partial.h0_qeff_adjoint[atom];
                }
            }
            if let Some(adjoint) = normal_qeff_adjoint.as_deref_mut() {
                for atom in 0..nat {
                    adjoint[atom] += partial.normal_qeff_adjoint[atom];
                }
            }
            if let Some(stats) = timing.as_mut() {
                stats.merge_worker(&partial.timing);
            }
        }

        for iat in 0..nat {
            let is = basis.ish_at[iat];
            for local_ish in 0..basis.nsh_at[iat] {
                let ish = is + local_ish;
                let ii = basis.iao_sh[ish];
                let mut dcni = 0.0;
                for iao in 0..basis.nao_sh[ish] {
                    dcni += dsedcn[ish] * spin_inputs.charge_density.value(ii + iao, ii + iao);
                }
                d_edcn[iat] += dcni;
            }
        }

        if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
            stats.total_time = started.elapsed();
            stats.emit();
        }

        Ok(())
    }

    /// Split the finite g-xTB EHT fixed-density derivative into its three
    /// product-rule owners.
    ///
    /// The released H0 Hamiltonian writer evaluates these terms in one worker,
    /// but O11 needs each physical source to be independently testable:
    ///
    /// 1. derivative of the diatomic-frame scaled AO overlap;
    /// 2. derivative of the shell-distance polynomial;
    /// 3. derivative of the CN-dependent shell self energies.
    ///
    /// The first two owners return Cartesian gradient and strain derivatives.
    /// The third returns `dE/dCN`; the driver applies the single shared CN
    /// Jacobian exactly once.  Their sum is the EHT-only subset already present
    /// in `get_hamiltonian_gradient_into`; no runtime selection is introduced.
    pub fn gxtb_fixed_density_eht_derivative_components(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        charge_density: HamiltonianMatrixInput<'_>,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
    ) -> Result<GxtbEhtDerivativeComponents> {
        if !self.is_gxtb() {
            return Err(Error::InvalidInput(
                "split EHT derivative components are defined only for g-xTB".to_string(),
            ));
        }
        if charge_density.dim() != (basis.nao, basis.nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB split EHT derivative density has shape {:?}, expected ({}, {})",
                charge_density.dim(),
                basis.nao,
                basis.nao
            )));
        }
        if shell_selfenergy.len() != basis.nsh || dsedcn.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB split EHT derivative shell inputs do not match basis: selfenergy={} dsedcn={} nsh={}",
                shell_selfenergy.len(),
                dsedcn.len(),
                basis.nsh
            )));
        }

        let mut atom_type_indices = Vec::new();
        prepare_atom_type_indices(structure, basis, self, &mut atom_type_indices)?;
        gxtb_eht_derivative_components_for_range(
            0..structure.natoms,
            self,
            structure,
            basis,
            context,
            &atom_type_indices,
            charge_density,
            shell_selfenergy,
            dsedcn,
        )
    }
}
