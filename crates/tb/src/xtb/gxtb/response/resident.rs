//! Geometry-only analytical response operators for isolated and Gamma-point systems.
//!
//! A term is `coefficient * source[left] * source[right]`. Geometry producers
//! supply coefficients, never a live density or potential. Accepted electronic
//! sources and all contractions are evaluated by the calculation-owned device.
//! CN and effective-charge Jacobians are a separate linear program, avoiding
//! expansion of every AO-pair term across all nuclear coordinates.

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sources {
    pub nspin: usize,
    pub nao: usize,
    pub nsh: usize,
    pub nat: usize,
    pub nref: usize,
    pub density: usize,
    pub weighted_density: usize,
    pub scalar_potential: usize,
    pub dipole_potential: usize,
    pub quadrupole_potential: usize,
    pub shell_charge: usize,
    pub squared_shell_charge: usize,
    pub switched_shell_charge: usize,
    pub atom_charge: usize,
    pub dipole: usize,
    pub quadrupole: usize,
    pub repulsion_scale: usize,
    pub repulsion_cn_scale: usize,
    pub d4_weight: usize,
    pub d4_cn_weight: usize,
    // Magnetic offsets are zero for restricted states. All offsets count float2 elements.
    pub magnetic_density: usize,
    pub magnetic_scalar_potential: usize,
    pub magnetic_dipole_potential: usize,
    pub magnetic_quadrupole_potential: usize,
    pub magnetic_shell_charge: usize,
    pub magnetic_atom_charge: usize,
    pub magnetic_dipole: usize,
    pub magnetic_quadrupole: usize,
    pub len: usize,
}

impl Sources {
    /// P is the spin sum. Magnetic P is alpha minus beta. W includes the
    /// spin sum of the energy-weighted densities and the exchange overlap adjoint.
    pub fn new_with_spin(nao: usize, nsh: usize, nat: usize, nref: usize, nspin: usize) -> Result<Self> {
        if nao == 0 || nsh == 0 || nat == 0 || nsh > nao || !matches!(nspin, 1 | 2) {
            return Err(Error::InvalidInput("invalid resident response dimensions".into()));
        }
        let square = nao.checked_mul(nao).ok_or_else(extent_error)?;
        let triple = nat.checked_mul(3).ok_or_else(extent_error)?;
        let sextuple = nat.checked_mul(6).ok_or_else(extent_error)?;
        // Slot zero is the exact constant one, including in the Jacobian pass.
        let mut next = 1usize;
        let mut allocate = |count: usize| -> Result<usize> {
            let start = next;
            next = next.checked_add(count).ok_or_else(extent_error)?;
            if next > u32::MAX as usize { return Err(extent_error()); }
            Ok(start)
        };
        let density = allocate(square)?;
        let weighted_density = allocate(square)?;
        let scalar_potential = allocate(nsh)?;
        let dipole_potential = allocate(triple)?;
        let quadrupole_potential = allocate(sextuple)?;
        let shell_charge = allocate(nsh)?;
        let squared_shell_charge = allocate(nsh)?;
        let switched_shell_charge = allocate(nsh)?;
        let atom_charge = allocate(nat)?;
        let dipole = allocate(triple)?;
        let quadrupole = allocate(sextuple)?;
        let repulsion_scale = allocate(nat)?;
        let repulsion_cn_scale = allocate(nat)?;
        let d4_weight = allocate(nref)?;
        let d4_cn_weight = allocate(nref)?;
        let mut magnetic = |count| if nspin == 2 { allocate(count) } else { Ok(0) };
        let magnetic_density = magnetic(square)?;
        let magnetic_scalar_potential = magnetic(nsh)?;
        let magnetic_dipole_potential = magnetic(triple)?;
        let magnetic_quadrupole_potential = magnetic(sextuple)?;
        let magnetic_shell_charge = magnetic(nsh)?;
        let magnetic_atom_charge = magnetic(nat)?;
        let magnetic_dipole = magnetic(triple)?;
        let magnetic_quadrupole = magnetic(sextuple)?;
        Ok(Self {
            nspin, magnetic_density, magnetic_scalar_potential, magnetic_dipole_potential,
            magnetic_quadrupole_potential, magnetic_shell_charge, magnetic_atom_charge,
            magnetic_dipole, magnetic_quadrupole,
            nao, nsh, nat, nref, density, weighted_density, scalar_potential,
            dipole_potential, quadrupole_potential, shell_charge,
            squared_shell_charge, switched_shell_charge, atom_charge, dipole,
            quadrupole, repulsion_scale, repulsion_cn_scale, d4_weight,
            d4_cn_weight, len: next,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rows {
    pub nat: usize,
    pub pre_gradient: usize,
    pub post_gradient: usize,
    pub post_sigma: usize,
    pub pre_cn: usize,
    pub post_cn: usize,
    pub d4_cn: usize,
    pub normal_qeff: usize,
    pub h0_qeff: usize,
    pub anisotropy_adjoint: usize,
    pub len: usize,
}

impl Rows {
    pub fn new(nat: usize) -> Result<Self> {
        let len = nat.checked_mul(14).and_then(|n| n.checked_add(10))
            .filter(|&n| n <= u32::MAX as usize).ok_or_else(extent_error)?;
        if nat == 0 { return Err(extent_error()); }
        let pre_gradient = 1;
        let post_gradient = pre_gradient + 3 * nat;
        let post_sigma = post_gradient + 3 * nat;
        let pre_cn = post_sigma + 9;
        let post_cn = pre_cn + nat;
        let d4_cn = post_cn + nat;
        let normal_qeff = d4_cn + nat;
        let h0_qeff = normal_qeff + nat;
        let anisotropy_adjoint = h0_qeff + nat;
        debug_assert_eq!(anisotropy_adjoint + 3 * nat, len);
        Ok(Self {
            nat, pre_gradient, post_gradient, post_sigma, pre_cn, post_cn,
            d4_cn, normal_qeff, h0_qeff, anisotropy_adjoint, len,
        })
    }

    pub fn final_len(self) -> usize { 1 + 3 * self.nat + 9 }
}

fn extent_error() -> Error {
    Error::InvalidInput("resident response extent is empty or exceeds the device index range".into())
}
