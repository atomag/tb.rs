use nalgebra::{Point3, Vector3};
use ndarray::{Array1, Array2, Array2 as Array2_nd, Array4};

use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::ewald::{CoulombTerm, EwaldSummation};
use crate::coulomb::multipole::MultipoleCoulomb;
use crate::scf::potential::Potential;
use crate::wavefunction::Wavefunction;
use crate::wignerseitz::WignerSeitzCell;
use crate::xtb::gfn2::Gfn2Parameters;
use mctc::env::{Real, Result};
use mctc::io::Structure;

/// Harmonic average of two values
pub fn harmonic_average(gi: Real, gj: Real) -> Real {
    2.0 * gi * gj / (gi + gj)
}

/// Arithmetic average of two values
pub fn arithmetic_average(gi: Real, gj: Real) -> Real {
    0.5 * (gi + gj)
}

/// Geometric average of two values
pub fn geometric_average(gi: Real, gj: Real) -> Real {
    (gi * gj).sqrt()
}

/// Effective Coulomb operator for xTB
///
/// Combines charge and multipole interactions with appropriate damping
pub struct EffectiveCoulomb {
    pub charge: ChargeCoulomb,
    pub multipole: Option<MultipoleCoulomb>,
    /// Use multipole expansion for interactions beyond this distance
    pub multipole_cutoff: Real,
    /// Ewald summation for periodic systems (None for non-periodic)
    pub ewald: Option<EwaldSummation>,
    /// Wigner-Seitz cell for neighbor listing in periodic systems
    pub wignerseitz: Option<WignerSeitzCell>,
}

impl EffectiveCoulomb {
    /// Create from GFN2 parameters
    pub fn from_gfn2() -> Self {
        Self {
            charge: ChargeCoulomb::from_gfn2(),
            multipole: Some(MultipoleCoulomb::from_gfn2()),
            multipole_cutoff: 15.0, // Bohr
            ewald: None,            // Initialize as None, set later if periodic
            wignerseitz: None,
        }
    }

    /// Create from GFN1 defaults.
    pub fn from_gfn1() -> Self {
        Self {
            charge: ChargeCoulomb::from_gfn1(),
            multipole: None,
            multipole_cutoff: 15.0,
            ewald: None,
            wignerseitz: None,
        }
    }

    /// Create from IPEA1 defaults.
    pub fn from_ipea1() -> Self {
        Self {
            charge: ChargeCoulomb::from_ipea1(),
            multipole: None,
            multipole_cutoff: 15.0,
            ewald: None,
            wignerseitz: None,
        }
    }

    /// Create from GFN2 parameters struct with full Hubbard initialization
    pub fn from_gfn2_params(params: &Gfn2Parameters) -> Self {
        let mut charge = ChargeCoulomb::from_gfn2();
        charge.gexp = params.gexp;
        charge.set_hubbard_parameters(params.hubbard.clone());
        Self {
            charge,
            multipole: Some(MultipoleCoulomb::from_gfn2()),
            multipole_cutoff: 15.0, // Bohr
            ewald: None,
            wignerseitz: None,
        }
    }

    /// Create EffectiveCoulomb for periodic systems with Ewald summation
    pub fn new_for_periodic(structure: &Structure, accuracy: Real) -> Result<Self> {
        let mut this = Self::from_gfn2();

        if let Some(ref lattice) = structure.lattice {
            // Convert nalgebra Matrix3 to ndarray Array2 (columns as lattice vectors)
            let mut lattice_arr = Array2_nd::zeros((3, 3));
            for i in 0..3 {
                for j in 0..3 {
                    lattice_arr[(i, j)] = lattice.vectors[(i, j)];
                }
            }

            // Initialize Ewald summation
            let ewald = EwaldSummation::new(&lattice_arr, accuracy)?;
            this.ewald = Some(ewald);

            // Initialize Wigner-Seitz cell
            let ws = WignerSeitzCell::new(structure)?;
            this.wignerseitz = Some(ws);
        }

        Ok(this)
    }

    /// Enable periodic Ewald/Wigner-Seitz data on an existing Coulomb model.
    pub fn enable_periodic(&mut self, structure: &Structure, accuracy: Real) -> Result<()> {
        if let Some(ref lattice) = structure.lattice {
            let mut lattice_arr = Array2_nd::zeros((3, 3));
            for i in 0..3 {
                for j in 0..3 {
                    lattice_arr[(i, j)] = lattice.vectors[(i, j)];
                }
            }

            self.ewald = Some(EwaldSummation::new(&lattice_arr, accuracy)?);
            self.wignerseitz = Some(WignerSeitzCell::new(structure)?);
        }
        Ok(())
    }

    /// Compute Coulomb-only gradient dE/dR for the current model.
    pub fn gradient(&self, charges: &[Real], positions: &[Point3<Real>]) -> Vec<Vector3<Real>> {
        if let Some(ref ewald) = self.ewald {
            if let Ok(forces) = ewald.compute_forces::<CoulombTerm>(charges, positions) {
                // compute_forces returns -dE/dR; convert to gradient.
                return forces.into_iter().map(|f| -f).collect();
            }
        }

        self.charge
            .gradient(charges, positions)
            .into_iter()
            .map(|g| Vector3::new(g.x, g.y, g.z))
            .collect()
    }

    /// Compute Coulomb-only virial/stress-like tensor.
    ///
    /// For periodic Ewald this currently uses the standard virial from
    /// coordinates and Coulomb gradients.
    pub fn calculate_sigma(&self, charges: &[Real], positions: &[Point3<Real>]) -> Array2_nd<Real> {
        if self.ewald.is_none() {
            return self
                .charge
                .calculate_sigma(charges, positions)
                .unwrap_or_else(|_| Array2_nd::zeros((3, 3)));
        }

        let grad = self.gradient(charges, positions);
        let mut sigma = Array2_nd::zeros((3, 3));

        for (r, g) in positions.iter().zip(grad.iter()) {
            sigma[[0, 0]] += r.x * g.x;
            sigma[[0, 1]] += r.x * g.y;
            sigma[[0, 2]] += r.x * g.z;
            sigma[[1, 0]] += r.y * g.x;
            sigma[[1, 1]] += r.y * g.y;
            sigma[[1, 2]] += r.y * g.z;
            sigma[[2, 0]] += r.z * g.x;
            sigma[[2, 1]] += r.z * g.y;
            sigma[[2, 2]] += r.z * g.z;
        }

        sigma
    }

    /// Set Wigner-Seitz cell from a structure
    pub fn set_wignerseitz(&mut self, structure: &Structure) -> Result<()> {
        let ws = WignerSeitzCell::new(structure)?;
        self.wignerseitz = Some(ws);
        Ok(())
    }

    /// Set valence coordination numbers on the multipole Coulomb (if present)
    pub fn set_valence_cn(&mut self, valence_cn: &[Real]) {
        if let Some(ref mut mp) = self.multipole {
            mp.set_valence_cn(valence_cn);
        }
    }

    /// Set on-site XC kernels on the multipole Coulomb (if present)
    pub fn set_kernels(&mut self, dkernel: &[Real], qkernel: &[Real]) {
        if let Some(ref mut mp) = self.multipole {
            mp.set_kernels(dkernel, qkernel);
        }
    }

    /// Compute total Coulomb energy
    pub fn energy(&self, wfn: &Wavefunction, structure: &Structure) -> f64 {
        // Sum charge-charge interactions
        let energy = if let Some(ref ewald) = self.ewald {
            // Use Ewald summation for periodic systems
            match ewald.compute_energy::<CoulombTerm>(
                wfn.qat[0].as_slice().unwrap_or(&[]),
                &structure.positions,
            ) {
                Ok(e) => e,
                Err(_) => {
                    // Fall back to direct sum if Ewald fails
                    self.charge
                        .energy(wfn.qat[0].as_slice().unwrap_or(&[]), &structure.positions)
                }
            }
        } else {
            // Direct sum for non-periodic systems
            self.charge
                .energy(wfn.qat[0].as_slice().unwrap_or(&[]), &structure.positions)
        };

        // Add multipole contributions if available
        let mut total_energy = energy;
        if let Some(ref mp) = self.multipole {
            total_energy += mp.multipole_correction_energy(
                wfn.qat[0].as_slice().unwrap_or(&[]),
                &(0..structure.natoms)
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
                    .collect::<Vec<_>>(),
                &structure.positions,
            );
        }

        total_energy
    }

    /// Get Coulomb potential at each atom for SCF
    pub fn potential(&self, wfn: &Wavefunction, structure: &Structure) -> Array1<f64> {
        let nat = structure.natoms;
        let mut pot_vec = vec![0.0; nat];
        if wfn.qat.is_empty() || wfn.qat[0].len() < nat {
            return Array1::from_vec(pot_vec);
        }

        let charges = wfn.qat[0].as_slice().unwrap_or(&[]);
        let base = if let Some(ref ewald) = self.ewald {
            match ewald.compute_potential::<CoulombTerm>(charges, &structure.positions) {
                Ok(p) => p,
                Err(_) => self.charge.potential(charges, &structure.positions),
            }
        } else {
            self.charge.potential(charges, &structure.positions)
        };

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
                None,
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

        let charge_pot = if let Some(ref ewald) = self.ewald {
            match ewald.compute_potential::<CoulombTerm>(charges, &structure.positions) {
                Ok(p) => p,
                Err(_) => self.charge.potential(charges, &structure.positions),
            }
        } else {
            self.charge.potential(charges, &structure.positions)
        };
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
            let quadrupoles = (0..nat)
                .map(|iat| {
                    [
                        wfn.qpat
                            .get(ispin)
                            .and_then(|q| q.get((0, iat)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.qpat
                            .get(ispin)
                            .and_then(|q| q.get((1, iat)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.qpat
                            .get(ispin)
                            .and_then(|q| q.get((2, iat)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.qpat
                            .get(ispin)
                            .and_then(|q| q.get((3, iat)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.qpat
                            .get(ispin)
                            .and_then(|q| q.get((4, iat)))
                            .copied()
                            .unwrap_or(0.0),
                        wfn.qpat
                            .get(ispin)
                            .and_then(|q| q.get((5, iat)))
                            .copied()
                            .unwrap_or(0.0),
                    ]
                })
                .collect::<Vec<_>>();
            mp.accumulate_potential(
                charges,
                &dipoles,
                Some(&quadrupoles),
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
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3, Vector3};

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
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let mut wfn = Wavefunction::default();
        wfn.qat = vec![ndarray::Array1::from(vec![0.3, -0.3])];
        wfn.dpat = vec![ndarray::Array2::zeros((3, 2))];
        wfn.qpat = vec![ndarray::Array2::zeros((6, 2))];

        let eff = EffectiveCoulomb::from_gfn2();
        let energy = eff.energy(&wfn, &structure);
        let charge_only = eff
            .charge
            .energy(wfn.qat[0].as_slice().unwrap(), &structure.positions);

        assert!((energy - charge_only).abs() < 1e-12);
    }

    #[test]
    fn test_new_for_periodic_creates_ewald() {
        // Create a simple cubic lattice
        let lattice_matrix = Matrix3::new(10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0);
        let lattice = Lattice::new(lattice_matrix);

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);

        let result = EffectiveCoulomb::new_for_periodic(&structure, 1e-6);
        assert!(result.is_ok());
        let coulomb = result.unwrap();
        assert!(coulomb.ewald.is_some());
    }

    #[test]
    fn test_periodic_energy_calculation_completes() {
        // Create a simple cubic lattice
        let lattice_matrix = Matrix3::new(10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0);
        let lattice = Lattice::new(lattice_matrix);

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);

        let coulomb = EffectiveCoulomb::new_for_periodic(&structure, 1e-4).unwrap();
        let mut wfn = Wavefunction::default();
        wfn.qat = vec![ndarray::Array1::from(vec![0.5, -0.5])];
        wfn.dpat = vec![ndarray::Array2::zeros((3, 2))];

        // This should not panic
        let energy = coulomb.energy(&wfn, &structure);
        assert!(energy.is_finite());

        // Potential should also not panic
        let pot = coulomb.potential(&wfn, &structure);
        assert_eq!(pot.len(), 2);
        assert!(pot[0].is_finite());
        assert!(pot[1].is_finite());
    }

    #[test]
    fn test_wignerseitz_initialization() {
        // Create a simple cubic lattice
        let lattice_matrix = Matrix3::new(10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0);
        let lattice = Lattice::new(lattice_matrix);

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);

        let coulomb = EffectiveCoulomb::new_for_periodic(&structure, 1e-6).unwrap();
        assert!(coulomb.wignerseitz.is_some());
        let ws = coulomb.wignerseitz.unwrap();
        assert_eq!(ws.nat, 2);
        assert!(ws.ntr > 0);
    }
}
