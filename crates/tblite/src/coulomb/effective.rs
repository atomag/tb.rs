use nalgebra::{Point3, Vector3};
use ndarray::Array1;

use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::multipole::MultipoleCoulomb;
use crate::scf::potential::Potential;
use crate::wavefunction::Wavefunction;
use mctc::io::Structure;

/// Effective Coulomb operator for xTB
///
/// Combines charge and multipole interactions with appropriate damping
pub struct EffectiveCoulomb {
    pub charge: ChargeCoulomb,
    pub multipole: Option<MultipoleCoulomb>,
    /// Use multipole expansion for interactions beyond this distance
    pub multipole_cutoff: f64,
}

impl EffectiveCoulomb {
    /// Create from GFN2 parameters
    pub fn from_gfn2() -> Self {
        Self {
            charge: ChargeCoulomb::from_gfn2(),
            multipole: Some(MultipoleCoulomb::from_gfn2()),
            multipole_cutoff: 15.0, // Bohr
        }
    }

    /// Compute total Coulomb energy
    pub fn energy(&self, wfn: &Wavefunction, structure: &Structure) -> f64 {
        // Sum charge-charge interactions
        let mut energy = self
            .charge
            .energy(wfn.qat[0].as_slice().unwrap(), &structure.positions);

        // Add multipole contributions if available
        if let Some(ref mp) = self.multipole {
            energy += mp.multipole_correction_energy(
                wfn.qat[0].as_slice().unwrap(),
                &(0..structure.natoms)
                    .map(|j| {
                        Vector3::new(
                            wfn.dpat[0][(0, j)],
                            wfn.dpat[0][(1, j)],
                            wfn.dpat[0][(2, j)],
                        )
                    })
                    .collect::<Vec<_>>(),
                &structure.positions,
            );
        }

        energy
    }

    /// Get Coulomb potential at each atom for SCF
    pub fn potential(&self, wfn: &Wavefunction, structure: &Structure) -> Array1<f64> {
        let nat = structure.natoms;
        let mut pot_vec = vec![0.0; nat];
        if wfn.qat.is_empty() || wfn.qat[0].len() < nat {
            return Array1::from_vec(pot_vec);
        }

        let charges = wfn.qat[0].as_slice().unwrap_or(&[]);
        let base = self.charge.potential(charges, &structure.positions);
        for (dst, src) in pot_vec.iter_mut().zip(base.iter()) {
            *dst += *src;
        }

        if let Some(ref mp) = self.multipole {
            let dipoles = (0..nat)
                .map(|j| {
                    Vector3::new(
                        wfn.dpat
                            .get(0)
                            .and_then(|d| d.get((0, j)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.dpat
                            .get(0)
                            .and_then(|d| d.get((1, j)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.dpat
                            .get(0)
                            .and_then(|d| d.get((2, j)))
                            .copied()
                            .unwrap_or(0.0),
                    )
                })
                .collect::<Vec<_>>();
            mp.accumulate_potential(
                charges,
                &dipoles,
                &structure.positions,
                &mut pot_vec,
                None,
                None,
            );
        }

        Array1::from_vec(pot_vec)
    }

    /// Add effective Coulomb contributions directly into the SCF potential container.
    pub fn accumulate_potential(
        &self,
        wfn: &Wavefunction,
        structure: &Structure,
        pot: &mut Potential,
    ) {
        if pot.nspin == 0 || pot.vat.nrows() == 0 {
            return;
        }

        let ispin = 0;
        let nat = structure.natoms.min(pot.vat.nrows());
        if wfn.qat.is_empty() || wfn.qat[ispin].len() < nat {
            return;
        }
        let charges = wfn.qat[ispin].as_slice().unwrap_or(&[]);

        let charge_pot = self.charge.potential(charges, &structure.positions);
        for iat in 0..nat.min(charge_pot.len()) {
            pot.vat[[iat, ispin]] += charge_pot[iat];
        }

        if let Some(ref mp) = self.multipole {
            let dipoles = (0..nat)
                .map(|iat| {
                    Vector3::new(
                        wfn.dpat
                            .get(ispin)
                            .and_then(|d| d.get((0, iat)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.dpat
                            .get(ispin)
                            .and_then(|d| d.get((1, iat)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.dpat
                            .get(ispin)
                            .and_then(|d| d.get((2, iat)))
                            .copied()
                            .unwrap_or(0.0),
                    )
                })
                .collect::<Vec<_>>();

            let mut vat = vec![0.0; nat];
            let mut vdp = vec![[0.0; 3]; nat];
            let mut vqp = vec![[0.0; 6]; nat];
            mp.accumulate_potential(
                charges,
                &dipoles,
                &structure.positions,
                &mut vat,
                Some(&mut vdp),
                Some(&mut vqp),
            );

            for iat in 0..nat {
                pot.vat[[iat, ispin]] += vat[iat];
                for ic in 0..3 {
                    pot.vdp[[ic, iat, ispin]] += vdp[iat][ic];
                }
                for ic in 0..6 {
                    pot.vqp[[ic, iat, ispin]] += vqp[iat][ic];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point3, Vector3};

    #[test]
    fn test_effective_coulomb_creation() {
        let coulomb = EffectiveCoulomb::from_gfn2();
        assert!((coulomb.charge.cutoff - 40.0).abs() < 1e-8);
        assert!((coulomb.charge.damp - 2.0).abs() < 1e-8);
        assert!(coulomb.multipole.is_some());
        assert!((coulomb.multipole_cutoff - 15.0).abs() < 1e-8);
    }

    #[test]
    fn test_accumulate_potential_writes_container_terms() {
        use crate::basis::BasisSet;
        use crate::scf::potential::Potential;
        use mctc::io::Element;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qat[0][0] = 0.2;
        wfn.qat[0][1] = -0.2;
        wfn.dpat[0][(0, 1)] = 0.1;

        let mut pot = Potential::new(&structure, &basis, 1, false);
        EffectiveCoulomb::from_gfn2().accumulate_potential(&wfn, &structure, &mut pot);

        assert!(pot.vat[[0, 0]].is_finite());
        assert!(pot.vat[[1, 0]].is_finite());
        assert!(pot.vdp[[0, 0, 0]].abs() > 0.0);
        assert!(pot.vqp[[0, 0, 0]].abs() > 0.0);
    }

    #[test]
    fn test_energy_does_not_double_count_charge_charge_term() {
        use mctc::io::Element;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let mut wfn = Wavefunction::default();
        wfn.qat = vec![ndarray::Array1::from(vec![0.3, -0.3])];
        wfn.dpat = vec![ndarray::Array2::zeros((3, 2))];
        wfn.qpat = vec![ndarray::Array2::zeros((5, 2))];

        let eff = EffectiveCoulomb::from_gfn2();
        let energy = eff.energy(&wfn, &structure);
        let charge_only = eff
            .charge
            .energy(wfn.qat[0].as_slice().unwrap(), &structure.positions);

        assert!((energy - charge_only).abs() < 1e-12);
    }
}
