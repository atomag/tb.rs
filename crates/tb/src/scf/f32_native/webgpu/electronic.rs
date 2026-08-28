use super::super::AtomicMultipolesF32;
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ElectronicParamsGpu {
    n: u32,
    atom_count: u32,
    potential_count: u32,
    element_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AoIntegralGpu {
    overlap_and_pad: [f32; 4],
    dipole: [f32; 4],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MultipoleGpu {
    scalar_and_pad: [f32; 4],
    dipole: [f32; 4],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 4],
}

fn checked_square(n: usize, label: &str) -> Result<usize> {
    n.checked_mul(n)
        .ok_or_else(|| Error::InvalidInput(format!("WebGPU {label} dimension overflows usize")))
}

fn require_finite(values: &[f32], expected: usize, label: &str) -> Result<()> {
    if expected == 0 || values.len() != expected || !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "WebGPU {label} requires {expected} finite values, got {}",
            values.len()
        )));
    }
    Ok(())
}

fn pack_ao_integrals(
    overlap: &[f32],
    dipole_integrals: &[f32],
    quadrupole_integrals: &[f32],
    square: usize,
) -> Vec<AoIntegralGpu> {
    (0..square)
        .map(|index| AoIntegralGpu {
            overlap_and_pad: [overlap[index], 0.0, 0.0, 0.0],
            dipole: [
                dipole_integrals[index],
                dipole_integrals[square + index],
                dipole_integrals[2 * square + index],
                0.0,
            ],
            quadrupole0: [
                quadrupole_integrals[index],
                quadrupole_integrals[square + index],
                quadrupole_integrals[2 * square + index],
                quadrupole_integrals[3 * square + index],
            ],
            quadrupole1: [
                quadrupole_integrals[4 * square + index],
                quadrupole_integrals[5 * square + index],
                0.0,
                0.0,
            ],
        })
        .collect()
}

impl WebGpuContext {
    /// Project an AO density to cumulative atomic charge, dipole, and quadrupole moments.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn mulliken_atomic_multipoles_f32(
        &self,
        density: &[f32],
        overlap: &[f32],
        dipole_integrals: &[f32],
        quadrupole_integrals: &[f32],
        ao_to_atom: &[u32],
        reference_charge: &[f32],
        n: usize,
    ) -> Result<AtomicMultipolesF32> {
        let square = checked_square(n, "Mulliken")?;
        require_finite(density, square, "Mulliken density")?;
        require_finite(overlap, square, "Mulliken overlap")?;
        require_finite(dipole_integrals, 3 * square, "Mulliken dipole integrals")?;
        require_finite(
            quadrupole_integrals,
            6 * square,
            "Mulliken quadrupole integrals",
        )?;
        if ao_to_atom.len() != n || reference_charge.is_empty() {
            return Err(Error::InvalidInput(format!(
                "WebGPU Mulliken mapping/reference shape mismatch: n={n}, ao_map={}, atoms={}",
                ao_to_atom.len(),
                reference_charge.len()
            )));
        }
        if !reference_charge.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "WebGPU Mulliken reference charge contains a non-finite value".to_string(),
            ));
        }
        for (ao, &atom) in ao_to_atom.iter().enumerate() {
            if atom as usize >= reference_charge.len() {
                return Err(Error::InvalidInput(format!(
                    "WebGPU Mulliken AO {ao} maps to atom {atom}, atom count is {}",
                    reference_charge.len()
                )));
            }
        }

        let params = ElectronicParamsGpu {
            n: to_u32(n, "Mulliken AO dimension")?,
            atom_count: to_u32(reference_charge.len(), "Mulliken atom count")?,
            potential_count: 0,
            element_count: 0,
        };
        let packed_integrals =
            pack_ao_integrals(overlap, dipole_integrals, quadrupole_integrals, square);
        let params_buffer = self.create_uniform("Mulliken params", &params);
        let density_buffer = self.create_storage("Mulliken density", density)?;
        let integral_buffer =
            self.create_storage("Mulliken packed AO integrals", &packed_integrals)?;
        let ao_map_buffer = self.create_storage("Mulliken AO-to-atom", ao_to_atom)?;
        let reference_buffer =
            self.create_storage("Mulliken reference charge", reference_charge)?;
        let ao_output = self.create_output::<MultipoleGpu>("Mulliken AO multipoles", n)?;
        let atom_output = self
            .create_output::<MultipoleGpu>("Mulliken atomic multipoles", reference_charge.len())?;

        self.dispatch(
            find_kernel("mulliken_ao_main")?,
            &[
                (0, &params_buffer),
                (1, &density_buffer),
                (2, &integral_buffer),
                (13, &ao_output),
            ],
            [div_ceil(params.n, 64), 1, 1],
        );
        self.dispatch(
            find_kernel("reduce_atomic_multipoles_main")?,
            &[
                (0, &params_buffer),
                (3, &ao_map_buffer),
                (4, &reference_buffer),
                (13, &ao_output),
                (14, &atom_output),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        let packed = self.readback::<MultipoleGpu>(
            &atom_output,
            reference_charge.len(),
            "Mulliken atomic multipoles",
        )?;
        Ok(AtomicMultipolesF32 {
            charge: packed.iter().map(|value| value.scalar_and_pad[0]).collect(),
            dipole: packed
                .iter()
                .map(|value| [value.dipole[0], value.dipole[1], value.dipole[2]])
                .collect(),
            quadrupole: packed
                .iter()
                .map(|value| {
                    [
                        value.quadrupole0[0],
                        value.quadrupole0[1],
                        value.quadrupole0[2],
                        value.quadrupole0[3],
                        value.quadrupole1[0],
                        value.quadrupole1[1],
                    ]
                })
                .collect(),
        })
    }

    /// Evaluate a dense shell/atom SCC response and local polynomial potential.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn scc_potential_f32(
        &self,
        response: &[f32],
        charge: &[f32],
        linear: &[f32],
        quadratic: &[f32],
        cubic: &[f32],
    ) -> Result<Vec<f32>> {
        let count = charge.len();
        require_finite(response, count * count, "SCC response")?;
        for (label, values) in [
            ("SCC charge", charge),
            ("SCC linear", linear),
            ("SCC quadratic", quadratic),
            ("SCC cubic", cubic),
        ] {
            require_finite(values, count, label)?;
        }
        let coefficients = (0..count)
            .map(|index| [linear[index], quadratic[index], cubic[index], 0.0])
            .collect::<Vec<_>>();
        let params = ElectronicParamsGpu {
            n: 0,
            atom_count: 0,
            potential_count: to_u32(count, "SCC potential count")?,
            element_count: 0,
        };
        let params_buffer = self.create_uniform("SCC params", &params);
        let response_buffer = self.create_storage("SCC response", response)?;
        let charge_buffer = self.create_storage("SCC charge", charge)?;
        let coefficient_buffer = self.create_storage("SCC local coefficients", &coefficients)?;
        let output = self.create_output::<f32>("SCC potential", count)?;
        self.dispatch(
            find_kernel("scc_potential_main")?,
            &[
                (0, &params_buffer),
                (5, &response_buffer),
                (6, &charge_buffer),
                (7, &coefficient_buffer),
                (15, &output),
            ],
            [div_ceil(params.potential_count, 64), 1, 1],
        );
        self.readback(&output, count, "SCC potential")
    }

    /// Lower packed overlap/dipole/quadrupole potentials into an AO Fock matrix.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn multipole_fock_f32(
        &self,
        h0: &[f32],
        overlap: &[f32],
        dipole_integrals: &[f32],
        quadrupole_integrals: &[f32],
        ao_to_atom: &[u32],
        scalar_potential: &[f32],
        dipole_potential: &[[f32; 3]],
        quadrupole_potential: &[[f32; 6]],
        n: usize,
    ) -> Result<Vec<f32>> {
        let square = checked_square(n, "multipole Fock")?;
        require_finite(h0, square, "multipole Fock H0")?;
        require_finite(overlap, square, "multipole Fock overlap")?;
        require_finite(
            dipole_integrals,
            3 * square,
            "multipole Fock dipole integrals",
        )?;
        require_finite(
            quadrupole_integrals,
            6 * square,
            "multipole Fock quadrupole integrals",
        )?;
        let nat = scalar_potential.len();
        if nat == 0
            || ao_to_atom.len() != n
            || dipole_potential.len() != nat
            || quadrupole_potential.len() != nat
            || !scalar_potential.iter().all(|value| value.is_finite())
            || !dipole_potential
                .iter()
                .flatten()
                .chain(quadrupole_potential.iter().flatten())
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU multipole Fock input shapes or values are invalid".to_string(),
            ));
        }
        for (ao, &atom) in ao_to_atom.iter().enumerate() {
            if atom as usize >= nat {
                return Err(Error::InvalidInput(format!(
                    "WebGPU multipole Fock AO {ao} maps to atom {atom}, atom count is {nat}"
                )));
            }
        }
        let packed_integrals =
            pack_ao_integrals(overlap, dipole_integrals, quadrupole_integrals, square);
        let packed_potentials = (0..nat)
            .map(|atom| MultipoleGpu {
                scalar_and_pad: [scalar_potential[atom], 0.0, 0.0, 0.0],
                dipole: [
                    dipole_potential[atom][0],
                    dipole_potential[atom][1],
                    dipole_potential[atom][2],
                    0.0,
                ],
                quadrupole0: [
                    quadrupole_potential[atom][0],
                    quadrupole_potential[atom][1],
                    quadrupole_potential[atom][2],
                    quadrupole_potential[atom][3],
                ],
                quadrupole1: [
                    quadrupole_potential[atom][4],
                    quadrupole_potential[atom][5],
                    0.0,
                    0.0,
                ],
            })
            .collect::<Vec<_>>();
        let params = ElectronicParamsGpu {
            n: to_u32(n, "multipole Fock AO dimension")?,
            atom_count: to_u32(nat, "multipole Fock atom count")?,
            potential_count: 0,
            element_count: 0,
        };
        let params_buffer = self.create_uniform("multipole Fock params", &params);
        let integral_buffer =
            self.create_storage("multipole Fock AO integrals", &packed_integrals)?;
        let ao_map_buffer = self.create_storage("multipole Fock AO-to-atom", ao_to_atom)?;
        let h0_buffer = self.create_storage("multipole Fock H0", h0)?;
        let potential_buffer =
            self.create_storage("multipole Fock atom potentials", &packed_potentials)?;
        let output = self.create_output::<f32>("multipole Fock output", square)?;
        self.dispatch(
            find_kernel("multipole_fock_main")?,
            &[
                (0, &params_buffer),
                (2, &integral_buffer),
                (3, &ao_map_buffer),
                (8, &h0_buffer),
                (9, &potential_buffer),
                (16, &output),
            ],
            [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
        );
        self.readback(&output, square, "multipole Fock output")
    }

    /// Evaluate an elementwise Hadamard product on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn hadamard_f32(&self, lhs: &[f32], rhs: &[f32]) -> Result<Vec<f32>> {
        if lhs.is_empty()
            || lhs.len() != rhs.len()
            || !lhs.iter().chain(rhs).all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "WebGPU Hadamard inputs must be equal nonempty finite arrays, got {} and {}",
                lhs.len(),
                rhs.len()
            )));
        }
        let params = ElectronicParamsGpu {
            n: 0,
            atom_count: 0,
            potential_count: 0,
            element_count: to_u32(lhs.len(), "Hadamard element count")?,
        };
        let params_buffer = self.create_uniform("Hadamard params", &params);
        let lhs_buffer = self.create_storage("Hadamard lhs", lhs)?;
        let rhs_buffer = self.create_storage("Hadamard rhs", rhs)?;
        let output = self.create_output::<f32>("Hadamard output", lhs.len())?;
        self.dispatch(
            find_kernel("hadamard_main")?,
            &[
                (0, &params_buffer),
                (10, &lhs_buffer),
                (11, &rhs_buffer),
                (17, &output),
            ],
            [div_ceil(params.element_count, 64), 1, 1],
        );
        self.readback(&output, lhs.len(), "Hadamard output")
    }

    /// Combine the four dense MFX Eq. 153 terms on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn mfx_combine_f32(&self, terms: &[[f32; 4]]) -> Result<Vec<f32>> {
        if terms.is_empty() || !terms.iter().flatten().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "WebGPU MFX combine requires nonempty finite term vectors".to_string(),
            ));
        }
        let params = ElectronicParamsGpu {
            n: 0,
            atom_count: 0,
            potential_count: 0,
            element_count: to_u32(terms.len(), "MFX element count")?,
        };
        let params_buffer = self.create_uniform("MFX combine params", &params);
        let term_buffer = self.create_storage("MFX packed terms", terms)?;
        let output = self.create_output::<f32>("MFX output", terms.len())?;
        self.dispatch(
            find_kernel("mfx_combine_main")?,
            &[(0, &params_buffer), (12, &term_buffer), (18, &output)],
            [div_ceil(params.element_count, 64), 1, 1],
        );
        self.readback(&output, terms.len(), "MFX output")
    }

    /// Evaluate the complete dense g-xTB MFX Eq. 153 graph through WebGPU kernels.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn mfx_fock_eq153_f32(
        &self,
        overlap: &[f32],
        density: &[f32],
        gamma: &[f32],
        n: usize,
    ) -> Result<Vec<f32>> {
        let square = checked_square(n, "MFX")?;
        require_finite(overlap, square, "MFX overlap")?;
        require_finite(density, square, "MFX density")?;
        require_finite(gamma, square, "MFX gamma")?;

        let sp = self.square_matmul_f32(overlap, density, n)?;
        let ps = self.square_matmul_f32(density, overlap, n)?;
        let sps = self.square_matmul_f32(&sp, overlap, n)?;
        let term_a_source = self.hadamard_f32(gamma, &sp)?;
        let term_a = self.square_matmul_f32(&term_a_source, overlap, n)?;
        let term_b = self.hadamard_f32(gamma, &sps)?;
        let term_c_source = self.hadamard_f32(gamma, density)?;
        let term_c_left = self.square_matmul_f32(overlap, &term_c_source, n)?;
        let term_c = self.square_matmul_f32(&term_c_left, overlap, n)?;
        let term_d_source = self.hadamard_f32(&ps, gamma)?;
        let term_d = self.square_matmul_f32(overlap, &term_d_source, n)?;
        let packed_terms = (0..square)
            .map(|index| [term_a[index], term_b[index], term_c[index], term_d[index]])
            .collect::<Vec<_>>();
        self.mfx_combine_f32(&packed_terms)
    }
}
