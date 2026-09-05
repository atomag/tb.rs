use mctc::io::Structure;

use crate::scf::info::PotentialInfo;
use crate::scf::potential::{Potential, ScfPotentialScratch};
use crate::electronic::ElectronicState;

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

            for element in &structure.elements {
                let izp = element.atomic_number() as usize - 1; // Species index (0-based)
                let nsh = *nshell
                    .get(izp)
                    .expect("third-order shell counts must cover every species");
                assert!(
                    nsh > 0,
                    "third-order shell-resolved model needs at least one shell per species"
                );
                let derivs = hubbard_derivs
                    .get(izp)
                    .expect("third-order derivatives must cover every species");
                assert!(
                    derivs.len() >= nsh,
                    "third-order derivatives do not cover every species shell"
                );
                nsh_at.push(nsh);
                ish_at.push(ind);
                ind += nsh;
            }

            (true, nsh_at, ish_at)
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
    pub fn energy_slice(&self, wfn: &ElectronicState, structure: &Structure, energies: &mut [f64]) {
        const ISPIN: usize = 0;
        assert_eq!(
            energies.len(),
            structure.natoms,
            "third-order energy needs one output per atom"
        );

        if self.shell_resolved {
            assert_eq!(
                self.ish_at.len(),
                structure.natoms,
                "third-order shell offsets need one entry per atom"
            );
            assert_eq!(
                self.nsh_at.len(),
                structure.natoms,
                "third-order shell counts need one entry per atom"
            );
            let qsh = wfn
                .qsh
                .get(ISPIN)
                .expect("third-order energy needs a shell-charge channel");
            let expected_shells = self
                .ish_at
                .last()
                .zip(self.nsh_at.last())
                .map_or(0, |(offset, count)| offset + count);
            assert_eq!(
                qsh.len(),
                expected_shells,
                "third-order energy needs one charge per shell"
            );

            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = &self.hubbard_derivs[izp];
                let ii = self.ish_at[iat];

                for ish in 0..self.nsh_at[iat] {
                    let sh = ii + ish;
                    let q = qsh[sh];
                    energies[iat] += q.powi(3) * derivs[ish] / 3.0;
                }
            }
        } else {
            let Some(qat) = wfn.qat.get(ISPIN) else {
                return;
            };
            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let Some(derivs) = self.hubbard_derivs.get(izp) else {
                    continue;
                };
                let Some(&gamma) = derivs.first() else {
                    continue;
                };
                let q = qat[iat];
                energies[iat] += q.powi(3) * gamma / 3.0;
            }
        }
    }

    /// Compute total third-order atomwise energy.
    pub fn energy(&self, wfn: &ElectronicState, structure: &Structure, energies: &mut Vec<f64>) {
        self.energy_slice(wfn, structure, energies.as_mut_slice());
    }

    /// Compute the total third-order energy without allocating per-atom storage.
    pub fn total_energy(&self, wfn: &ElectronicState, structure: &Structure) -> f64 {
        const ISPIN: usize = 0;
        if self.shell_resolved {
            let mut energies = vec![0.0; structure.natoms];
            self.energy_slice(wfn, structure, &mut energies);
            return energies.into_iter().sum();
        }

        let Some(qat) = wfn.qat.get(ISPIN) else {
            return 0.0;
        };
        let mut total = 0.0;
        for iat in 0..structure.natoms {
            let izp = structure.elements[iat].atomic_number() as usize - 1;
            let Some(derivs) = self.hubbard_derivs.get(izp) else {
                continue;
            };
            let Some(&gamma) = derivs.first() else {
                continue;
            };
            total += qat[iat].powi(3) * gamma / 3.0;
        }
        total
    }

    /// Compute charge dependent potential shift from third-order interaction
    pub fn potential(
        &self,
        wfn: &ElectronicState,
        structure: &Structure,
        pot: &mut ScfPotentialScratch,
    ) {
        const ISPIN: usize = 0;
        // Spin channel ISPIN only. With ISPIN == 0 (asserted at compile time
        // below) `nspin == 0` is exactly the "channel absent" condition.
        const _: () = assert!(ISPIN == 0, "guard below assumes spin channel 0");
        assert!(pot.nspin > 0, "third-order potential needs a spin channel");

        if self.shell_resolved {
            let qsh = wfn
                .qsh
                .get(ISPIN)
                .expect("third-order potential needs a shell-charge channel");
            let nsh = pot.vsh.nrows();
            assert_eq!(
                self.ish_at.len(),
                structure.natoms,
                "third-order shell offsets need one entry per atom"
            );
            assert_eq!(
                self.nsh_at.len(),
                structure.natoms,
                "third-order shell counts need one entry per atom"
            );
            assert_eq!(
                qsh.len(),
                nsh,
                "third-order potential needs one charge per output shell"
            );

            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = &self.hubbard_derivs[izp];
                let ii = self.ish_at[iat];

                for ish in 0..self.nsh_at[iat] {
                    let sh = ii + ish;
                    let q = qsh[sh];
                    pot.vsh[[sh, ISPIN]] += q.powi(2) * derivs[ish];
                }
            }
        } else {
            let Some(qat) = wfn.qat.get(ISPIN) else {
                return;
            };

            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let Some(derivs) = self.hubbard_derivs.get(izp) else {
                    continue;
                };
                let Some(&gamma) = derivs.first() else {
                    continue;
                };
                let q = qat[iat];
                pot.vat[[iat, ISPIN]] += q.powi(2) * gamma;
            }
        }
    }

    /// Compute gradient of charge dependent potential shift
    pub fn potential_gradient(
        &self,
        wfn: &ElectronicState,
        structure: &Structure,
        pot: &mut Potential,
    ) {
        const ISPIN: usize = 0;
        // Spin channel ISPIN only. With ISPIN == 0 (asserted at compile time
        // below) `nspin == 0` is exactly the "channel absent" condition.
        const _: () = assert!(ISPIN == 0, "guard below assumes spin channel 0");

        if self.shell_resolved {
            assert!(
                pot.nspin > ISPIN,
                "GFN2 third-order gradient needs a spin channel"
            );
            let qsh = wfn
                .qsh
                .get(ISPIN)
                .expect("GFN2 third-order gradient needs shell charges");
            let mut dvshdr = pot.dvshdr.as_mut();
            let mut dvshdl = pot.dvsh_dl.as_mut();
            if dvshdr.is_none() && dvshdl.is_none() {
                return;
            }
            assert_eq!(
                self.ish_at.len(),
                structure.natoms,
                "GFN2 third-order gradient needs one shell offset per atom"
            );
            assert_eq!(
                self.nsh_at.len(),
                structure.natoms,
                "GFN2 third-order gradient needs one shell count per atom"
            );
            let nsh = self
                .ish_at
                .last()
                .zip(self.nsh_at.last())
                .map_or(0, |(offset, count)| offset + count);
            assert_eq!(
                qsh.len(),
                nsh,
                "GFN2 third-order gradient needs one charge per shell"
            );

            let dqdr = if dvshdr.is_some() {
                let dqdr = wfn
                    .dqshdr
                    .get(ISPIN)
                    .expect("GFN2 third-order Cartesian gradient needs shell-charge derivatives");
                assert_eq!(
                    dqdr.dim(),
                    (3, structure.natoms, nsh),
                    "GFN2 shell-charge Cartesian derivatives have the wrong shape"
                );
                Some(dqdr)
            } else {
                None
            };
            let dqdl = if dvshdl.is_some() {
                let dqdl = wfn
                    .dqshdL
                    .get(ISPIN)
                    .expect("GFN2 third-order strain gradient needs shell-charge derivatives");
                assert_eq!(
                    dqdl.dim(),
                    (3, 3, nsh),
                    "GFN2 shell-charge strain derivatives have the wrong shape"
                );
                Some(dqdl)
            } else {
                None
            };
            if let Some(dvshdr) = dvshdr.as_ref() {
                assert_eq!(
                    dvshdr.dim(),
                    (3, structure.natoms, nsh, pot.nspin),
                    "GFN2 third-order Cartesian potential derivatives have the wrong shape"
                );
            }
            if let Some(dvshdl) = dvshdl.as_ref() {
                assert_eq!(
                    dvshdl.dim(),
                    (3, 3, nsh, pot.nspin),
                    "GFN2 third-order strain potential derivatives have the wrong shape"
                );
            }

            for iat in 0..structure.natoms {
                let izp = structure.elements[iat].atomic_number() as usize - 1;
                let derivs = &self.hubbard_derivs[izp];
                let ii = self.ish_at[iat];

                for ish in 0..self.nsh_at[iat] {
                    let sh = ii + ish;
                    let factor = 2.0 * qsh[sh] * derivs[ish];

                    if let (Some(dqdr), Some(dvshdr)) = (dqdr, dvshdr.as_mut()) {
                        for ixyz in 0..3 {
                            for jat in 0..structure.natoms {
                                dvshdr[[ixyz, jat, sh, ISPIN]] += factor * dqdr[(ixyz, jat, sh)];
                            }
                        }
                    }

                    if let (Some(dqdl), Some(dvshdl)) = (dqdl, dvshdl.as_mut()) {
                        for ixyz in 0..3 {
                            for icol in 0..3 {
                                dvshdl[[ixyz, icol, sh, ISPIN]] += factor * dqdl[(ixyz, icol, sh)];
                            }
                        }
                    }
                }
            }
        } else {
            if pot.nspin == 0 {
                return;
            }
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
    use crate::electronic::ElectronicState;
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
        let mut wfn = ElectronicState::new(&BasisSet::default(), &structure).unwrap();
        wfn.qat[0][0] = 1.0;

        let mut energies = vec![0.0];
        third_order.energy(&wfn, &structure, &mut energies);

        // Expected energy: 1^3 * 0.3 / 3 = 0.1
        assert!((energies[0] - 0.1).abs() < 1e-12);
    }
}
