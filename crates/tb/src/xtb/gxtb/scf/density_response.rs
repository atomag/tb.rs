use super::*;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::electronic::ElectronicState;
use crate::scf::potential::ScfPotentialScratch;
use ndarray::Array1;

macro_rules! density_response_methods {
    () => {
        fn add_density_potential_response(
            &mut self,
            input: ScfMethodInput<'_>,
            response: &crate::electronic::ElectronicState,
            potential: &mut crate::scf::potential::ScfPotentialScratch,
            multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
            atom_buffer: &mut ndarray::Array1<Real>,
        ) -> Result<()> {
            self.add_potential_response(input, response, potential, multipole_input, atom_buffer)
        }

        fn add_dense_fock_response(
            &mut self,
            contribution: &mut dyn crate::scf::dense_fock::DenseFockContribution,
            base: crate::scf::dense_fock::DenseFockInput<'_>,
            tangent: crate::scf::dense_fock::DenseFockInput<'_>,
            fock: &mut [Array2<Real>],
        ) -> Result<()> {
            crate::xtb::gxtb::exchange::dense_fock::exchange_response::add_exchange_response(
                contribution, base, tangent, fock,
            )
        }
    };
}
pub(super) use density_response_methods;

impl GxtbScfHooks<'_> {
    /// Exact Jacobian-vector product of the g-xTB SCC potential (restricted or
    /// unrestricted charge + magnetization channels) along the charge/moment
    /// change carried by `response`.
    ///
    /// `input.wavefunction` supplies the base charges. AES and collinear spin
    /// polarization are homogeneous and quadratic in the atomic moments and
    /// shell magnetizations respectively, so their tangents are the same linear
    /// potential maps applied to `response`. The shell-TB and repulsion
    /// tangents use their analytic second derivatives on the charge channel.
    pub(crate) fn add_potential_response(
        &mut self,
        input: ScfMethodInput<'_>,
        response: &crate::electronic::ElectronicState,
        potential: &mut crate::scf::potential::ScfPotentialScratch,
        multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
        atom_buffer: &mut ndarray::Array1<Real>,
    ) -> Result<()> {
        let nspin = input.wavefunction.nspin.max(1);
        if (nspin != 1 && nspin != 2) || response.nspin.max(1) != nspin {
            return Err(Error::InvalidInput(
                "g-xTB analytic potential response requires matching nspin in {1, 2}"
                    .to_string(),
            ));
        }
        let nat = input.structure.natoms;
        if nat > 0 {
            let moments = multipole_input.prepare(response, nat, 0)?;
            self.aes.accumulate_potential_into(
                input.structure,
                moments.charges.as_ref(),
                moments.dipoles,
                moments.quadrupoles_fortran,
                potential,
                0,
            )?;
        }
        self.shell_charge.add_potential_response_into(
            input.basis,
            input.wavefunction,
            response,
            potential,
        )?;
        if nspin == 2 {
            self.spin.add_potential_into(response, potential)?;
        }
        if self.include_repulsion {
            if let Some(prepared) = self.pre_scf {
                let charges = input.wavefunction.qat[0].as_slice().ok_or_else(|| {
                    Error::InvalidInput("g-xTB repulsion response needs contiguous charges".into())
                })?;
                let dq = response.qat[0].as_slice().ok_or_else(|| {
                    Error::InvalidInput("g-xTB repulsion response needs contiguous charge change".into())
                })?;
                prepare_disp_vat_buffer(atom_buffer, nat);
                let buffer = atom_buffer.as_slice_mut().ok_or_else(|| {
                    Error::InvalidInput("g-xTB repulsion response scratch is not contiguous".into())
                })?;
                self.model
                    .repulsion_charge_potential_response_from_pre_scf_state_with_charges(
                        &prepared.state,
                        charges,
                        dq,
                        self.model_cache,
                        buffer,
                    )?;
                for (iat, value) in buffer.iter().copied().enumerate().take(nat) {
                    potential.vat[[iat, 0]] += value;
                }
            }
        }
        Ok(())
    }
}

impl OwnedGxtbScfHooks {
    pub(super) fn add_potential_response(
        &mut self,
        input: ScfMethodInput<'_>,
        response: &ElectronicState,
        potential: &mut ScfPotentialScratch,
        multipole_input: &mut MultipoleInputScratch,
        atom_buffer: &mut Array1<Real>,
    ) -> Result<()> {
        let mut hooks = GxtbScfHooks::new(
            &self.aes,
            &mut self.shell_charge,
            &self.spin,
            self.pre_scf.as_deref(),
            &self.model,
            &mut self.model_cache,
            gxtb::scf::IterationPolicy::CpuF64,
            #[cfg(feature = "webgpu")]
            None,
        );
        hooks.include_repulsion = self.include_repulsion;
        hooks.add_potential_response(input, response, potential, multipole_input, atom_buffer)
    }
}
