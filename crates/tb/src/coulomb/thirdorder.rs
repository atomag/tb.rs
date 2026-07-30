use mctc::io::Structure;

use crate::scf::info::PotentialInfo;
use crate::scf::potential::{Potential, ScfPotentialScratch};
use crate::wavefunction::Wavefunction;

/// Onsite third-order electrostatic interaction
///
/// Provides an onsite correction for third-order charge expansion, supporting both
/// atom-resolved and shell-resolved contributions
#[derive(Debug, Clone)]
pub struct ThirdOrderInteraction {
    /// Whether the third order contribution is shell-dependent
    pub shell_resolved: bool,
    /// Number of shell for each atom
    pub nsh_at: Vec<usize>,
    /// Shell offset for each atom
    pub ish_at: Vec<usize>,
    /// Hubbard derivatives for each species
    pub hubbard_derivs: Vec<Vec<f64>>,
}

impl ThirdOrderInteraction {
    /// Create new third-order interaction from Hubbard derivatives
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `hubbard_derivs` - Hubbard derivatives for each species (shell, species)
    /// * `nshell` - Number of shells for each species (optional, for shell-resolved interactions)
    pub fn new(
        structure: &Structure,
        hubbard_derivs: Vec<Vec<f64>>,
        nshell: Option<&[usize]>,
    ) -> Self {
        let (shell_resolved, nsh_at, ish_at) = if let Some(nshell) = nshell {
            let mut nsh_at = Vec::with_capacity(structure.natoms);
            let mut ish_at = Vec::with_capacity(structure.natoms);
            let mut ind = 0;
            let mut valid = true;

            for element in &structure.elements {
                let izp = element.atomic_number() as usize - 1; // Species index (0-based)
                let nsh = nshell.get(izp).copied().unwrap_or(0);
                if nsh == 0 {
                    valid = false;
                }
                nsh_at.push(nsh);
                ish_at.push(ind);
                ind += nsh;
            }

            (valid, nsh_at, ish_at)
        } else {
            (false, Vec::new(), Vec::new())
        };

        Self {
            shell_resolved,
            nsh_at,
            ish_at,
            hubbard_derivs,
        }
    }

    /// Compute total third-order atomwise energy into a mutable slice.
    pub fn energy_slice(&self, wfn: &Wavefunction, structure: &Structure, energies: &mut [f64]) {
        const ISPIN: usize = 0;
        // Third-order terms are evaluated on spin channel ISPIN only; bail if
        // that channel is absent. `get` covers both empty and out-of-range.
        if wfn.qat.get(ISPIN).is_none() {
            return;
        }

        if self.shell_resolved {
            if wfn.qsh.is_empty() {
                return;
            }
            let qsh = &wfn.qsh[ISPIN];
            let nat = structure
                .natoms
                .min(self.ish_at.len())
                .min(self.nsh_at.len())
                .min(qsh.len());

            for iat in 0..nat {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = match self.hubbard_derivs.get(izp) {
                    Some(derivs) => derivs,
                    None => continue,
                };
                let ii = self.ish_at[iat];

                if ii >= qsh.len() {
                    continue;
                }

                for ish in 0..self.nsh_at[iat] {
                    let sh = ii + ish;
                    if sh >= qsh.len() || ish >= derivs.len() {
                        continue;
                    }
                    let q = qsh[sh];
                    if iat < energies.len() {
                        energies[iat] += q.powi(3) * derivs[ish] / 3.0;
                    }
                }
            }
        } else {
            if wfn.qat.is_empty() {
                return;
            }
            if energies.len() == 0 {
                return;
            }
            let qat = &wfn.qat[ISPIN];
            let nat = energies.len().min(qat.len()).min(structure.natoms);

            for iat in 0..structure.natoms {
                if iat >= nat {
                    continue;
                }
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = match self.hubbard_derivs.get(izp) {
                    Some(derivs) => derivs,
                    None => continue,
                };
                if derivs.is_empty() {
                    continue;
                }
                let q = qat[iat];
                energies[iat] += q.powi(3) * derivs[0] / 3.0;
            }
        }
    }

    /// Compute total third-order atomwise energy.
    pub fn energy(&self, wfn: &Wavefunction, structure: &Structure, energies: &mut Vec<f64>) {
        self.energy_slice(wfn, structure, energies.as_mut_slice());
    }

    /// Compute the total third-order energy without allocating per-atom storage.
    pub fn total_energy(&self, wfn: &Wavefunction, structure: &Structure) -> f64 {
        const ISPIN: usize = 0;
        if self.shell_resolved {
            let Some(qsh) = wfn.qsh.get(ISPIN) else {
                return 0.0;
            };
            let nat = structure
                .natoms
                .min(self.ish_at.len())
                .min(self.nsh_at.len());
            let mut total = 0.0;
            for iat in 0..nat {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let Some(derivs) = self.hubbard_derivs.get(izp) else {
                    continue;
                };
                let ii = self.ish_at[iat];
                if ii >= qsh.len() {
                    continue;
                }
                for ish in 0..self.nsh_at[iat] {
                    let sh = ii + ish;
                    if sh >= qsh.len() || ish >= derivs.len() {
                        continue;
                    }
                    let q = qsh[sh];
                    total += q.powi(3) * derivs[ish] / 3.0;
                }
            }
            return total;
        }

        let Some(qat) = wfn.qat.get(ISPIN) else {
            return 0.0;
        };
        let nat = structure.natoms.min(qat.len());
        let mut total = 0.0;
        for iat in 0..nat {
            let izp = structure.elements[iat].atomic_number() as usize - 1;
            let Some(derivs) = self.hubbard_derivs.get(izp) else {
                continue;
            };
            let Some(&gamma) = derivs.first() else {
                continue;
            };
            let q = qat[iat];
            total += q.powi(3) * gamma / 3.0;
        }
        total
    }

    /// Compute charge dependent potential shift from third-order interaction
    pub fn potential(
        &self,
        wfn: &Wavefunction,
        structure: &Structure,
        pot: &mut ScfPotentialScratch,
    ) {
        const ISPIN: usize = 0;
        // Spin channel ISPIN only. With ISPIN == 0 (asserted at compile time
        // below) `nspin == 0` is exactly the "channel absent" condition.
        const _: () = assert!(ISPIN == 0, "guard below assumes spin channel 0");
        if pot.nspin == 0 {
            return;
        }

        if self.shell_resolved {
            if wfn.qsh.is_empty() {
                return;
            }
            let qsh = &wfn.qsh[ISPIN];
            let nsh = pot.vsh.nrows();
            let nat = structure
                .natoms
                .min(self.ish_at.len())
                .min(self.nsh_at.len());

            for iat in 0..nat {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = match self.hubbard_derivs.get(izp) {
                    Some(derivs) => derivs,
                    None => continue,
                };
                let ii = self.ish_at[iat];

                if ii >= qsh.len() {
                    continue;
                }

                for ish in 0..self.nsh_at[iat] {
                    let sh = ii + ish;
                    if sh >= qsh.len() || sh >= nsh || ish >= derivs.len() {
                        continue;
                    }
                    let q = qsh[sh];
                    pot.vsh[[sh, ISPIN]] += q.powi(2) * derivs[ish];
                }
            }
        } else {
            if wfn.qat.is_empty() {
                return;
            }
            let qat = &wfn.qat[ISPIN];
            let nat = pot.vat.nrows().min(structure.natoms).min(qat.len());

            for iat in 0..structure.natoms {
                if iat >= nat {
                    continue;
                }
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = match self.hubbard_derivs.get(izp) {
                    Some(derivs) => derivs,
                    None => continue,
                };
                if derivs.is_empty() {
                    continue;
                }
                let q = qat[iat];
                pot.vat[[iat, ISPIN]] += q.powi(2) * derivs[0];
            }
        }
    }

    /// Compute gradient of charge dependent potential shift
    pub fn potential_gradient(
        &self,
        wfn: &Wavefunction,
        structure: &Structure,
        pot: &mut Potential,
    ) {
        const ISPIN: usize = 0;
        // Spin channel ISPIN only. With ISPIN == 0 (asserted at compile time
        // below) `nspin == 0` is exactly the "channel absent" condition.
        const _: () = assert!(ISPIN == 0, "guard below assumes spin channel 0");
        if pot.nspin == 0 {
            return;
        }

        if self.shell_resolved {
            if wfn.qsh.is_empty() {
                return;
            }
            let qsh = &wfn.qsh[ISPIN];
            let dqdr = wfn.dqshdr.get(ISPIN);
            let dqdl = wfn.dqshdL.get(ISPIN);
            let mut dvshdr = pot.dvshdr.as_mut();
            let mut dvshdl = pot.dvsh_dl.as_mut();

            if dqdr.is_none() && dqdl.is_none() {
                return;
            }

            let nat = structure
                .natoms
                .min(self.ish_at.len())
                .min(self.nsh_at.len())
                .min(qsh.len());

            for iat in 0..nat {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = match self.hubbard_derivs.get(izp) {
                    Some(derivs) => derivs,
                    None => continue,
                };
                let ii = self.ish_at[iat];

                if ii >= qsh.len() {
                    continue;
                }

                for ish in 0..self.nsh_at[iat] {
                    let sh = ii + ish;
                    if sh >= qsh.len() || ish >= derivs.len() {
                        continue;
                    }

                    let factor = 2.0 * qsh[sh] * derivs[ish];

                    if let (Some(dqdr), Some(dvshdr)) = (dqdr, dvshdr.as_mut()) {
                        let (nxyz_q, nat_q, nsh_q) = dqdr.dim();
                        let (nxyz_v, nat_v, nsh_v, nspin_v) = dvshdr.dim();
                        if sh < nsh_q && sh < nsh_v && ISPIN < nspin_v {
                            let nxyz = nxyz_q.min(nxyz_v);
                            let nat = structure.natoms.min(nat_q).min(nat_v);
                            for ixyz in 0..nxyz {
                                for jat in 0..nat {
                                    dvshdr[[ixyz, jat, sh, ISPIN]] +=
                                        factor * dqdr[(ixyz, jat, sh)];
                                }
                            }
                        }
                    }

                    if let (Some(dqdl), Some(dvshdl)) = (dqdl, dvshdl.as_mut()) {
                        let (nxyz_q, ncol_q, nsh_q) = dqdl.dim();
                        let (nxyz_v, ncol_v, nsh_v, nspin_v) = dvshdl.dim();
                        if sh < nsh_q && sh < nsh_v && ISPIN < nspin_v {
                            let nxyz = nxyz_q.min(nxyz_v);
                            let ncol = ncol_q.min(ncol_v);
                            for ixyz in 0..nxyz {
                                for icol in 0..ncol {
                                    dvshdl[[ixyz, icol, sh, ISPIN]] +=
                                        factor * dqdl[(ixyz, icol, sh)];
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if wfn.qat.is_empty() {
                return;
            }
            let qat = &wfn.qat[ISPIN];
            let dqatdr = wfn.dqatdr.get(ISPIN);
            let dqatdl = wfn.dqatdL.get(ISPIN);
            let mut dvatdr = pot.dvatdr.as_mut();
            let mut dvatdl = pot.dvat_dl.as_mut();

            if dqatdr.is_none() && dqatdl.is_none() {
                return;
            }

            for iat in 0..structure.natoms.min(qat.len()) {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = match self.hubbard_derivs.get(izp) {
                    Some(derivs) => derivs,
                    None => continue,
                };
                if derivs.is_empty() {
                    continue;
                }

                let factor = 2.0 * qat[iat] * derivs[0];

                if let (Some(dqatdr), Some(dvatdr)) = (dqatdr, dvatdr.as_mut()) {
                    let (nxyz_q, nat_q, nat2_q) = dqatdr.dim();
                    let (nxyz_v, nat_v, nat2_v, nspin_v) = dvatdr.dim();
                    if iat < nat2_q && iat < nat2_v && ISPIN < nspin_v {
                        let nxyz = nxyz_q.min(nxyz_v);
                        let nat = structure.natoms.min(nat_q).min(nat_v);
                        for ixyz in 0..nxyz {
                            for jat in 0..nat {
                                dvatdr[[ixyz, jat, iat, ISPIN]] +=
                                    factor * dqatdr[(ixyz, jat, iat)];
                            }
                        }
                    }
                }

                if let (Some(dqatdl), Some(dvatdl)) = (dqatdl, dvatdl.as_mut()) {
                    let (nxyz_q, ncol_q, nat_q) = dqatdl.dim();
                    let (nxyz_v, ncol_v, nat_v, nspin_v) = dvatdl.dim();
                    if iat < nat_q && iat < nat_v && ISPIN < nspin_v {
                        let nxyz = nxyz_q.min(nxyz_v);
                        let ncol = ncol_q.min(ncol_v);
                        for ixyz in 0..nxyz {
                            for icol in 0..ncol {
                                dvatdl[[ixyz, icol, iat, ISPIN]] +=
                                    factor * dqatdl[(ixyz, icol, iat)];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Get information about density dependent quantities used in the energy
    pub fn variable_info(&self) -> PotentialInfo {
        if self.shell_resolved {
            PotentialInfo::shell_resolved()
        } else {
            PotentialInfo::atom_resolved()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::wavefunction::Wavefunction;
    use mctc::io::Element;
    use mctc::io::Structure;
    use nalgebra::Point3;

    #[test]
    fn test_third_order_creation() {
        // Create a simple structure with 2 hydrogen atoms
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        // Test atom-resolved third-order interaction
        let hubbard_derivs = vec![
            vec![0.1], // H species
        ];
        let third_order = ThirdOrderInteraction::new(&structure, hubbard_derivs.clone(), None);
        assert!(!third_order.shell_resolved);
        assert!(third_order.nsh_at.is_empty());
        assert!(third_order.ish_at.is_empty());
        assert_eq!(third_order.hubbard_derivs[0][0], 0.1);

        // Test shell-resolved third-order interaction
        let hubbard_derivs = vec![
            vec![0.1, 0.2], // H species with 2 shells
        ];
        let third_order = ThirdOrderInteraction::new(&structure, hubbard_derivs, Some(&[2]));
        assert!(third_order.shell_resolved);
        assert_eq!(third_order.nsh_at, vec![2, 2]);
        assert_eq!(third_order.ish_at, vec![0, 2]);
        assert_eq!(third_order.hubbard_derivs[0][0], 0.1);
        assert_eq!(third_order.hubbard_derivs[0][1], 0.2);
    }

    #[test]
    fn test_third_order_energy() {
        let elements = vec![Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let hubbard_derivs = vec![vec![0.3]];
        let third_order = ThirdOrderInteraction::new(&structure, hubbard_derivs, None);

        // Create a simple wavefunction
        let mut wfn = Wavefunction::new(&BasisSet::default(), &structure).unwrap();
        wfn.qat[0][0] = 1.0;

        let mut energies = vec![0.0];
        third_order.energy(&wfn, &structure, &mut energies);

        // Expected energy: 1^3 * 0.3 / 3 = 0.1
        assert!((energies[0] - 0.1).abs() < 1e-12);
    }
}
