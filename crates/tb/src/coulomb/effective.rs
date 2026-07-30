use nalgebra::{Point3, Vector3};
use ndarray::{Array1, Array2, Array2 as Array2_nd};

use crate::basis::BasisSet;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::ewald::{CoulombTerm, EwaldSummation};
use crate::coulomb::multipole::Multipole;
use crate::scf::info::{PotentialInfo, Resolution};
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

fn gather_atomic_dipoles_fortran(wfn: &Wavefunction, nat: usize, ispin: usize) -> Array2<f64> {
    let mut dpat = Array2::zeros((3, nat));
    for iat in 0..nat {
        dpat[[0, iat]] = wfn
            .dpat
            .get(ispin)
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        dpat[[1, iat]] = wfn
            .dpat
            .get(ispin)
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        dpat[[2, iat]] = wfn
            .dpat
            .get(ispin)
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
    }
    dpat
}

fn gather_atomic_quadrupoles_fortran(wfn: &Wavefunction, nat: usize, ispin: usize) -> Array2<f64> {
    let mut qpat = Array2::zeros((6, nat));
    for iat in 0..nat {
        for ic in 0..6 {
            qpat[[ic, iat]] = wfn
                .qpat
                .get(ispin)
                .and_then(|q| q.get((ic, iat)))
                .copied()
                .unwrap_or(0.0);
        }
    }
    qpat
}

fn borrowed_atomic_dipoles_fortran(
    wfn: &Wavefunction,
    nat: usize,
    ispin: usize,
) -> Option<&Array2<f64>> {
    let dipoles = wfn.dpat.get(ispin)?;
    if dipoles.nrows() >= 3 && dipoles.ncols() >= nat {
        Some(dipoles)
    } else {
        None
    }
}

fn borrowed_atomic_quadrupoles_fortran(
    wfn: &Wavefunction,
    nat: usize,
    ispin: usize,
) -> Option<&Array2<f64>> {
    let quadrupoles = wfn.qpat.get(ispin)?;
    if quadrupoles.nrows() >= 6 && quadrupoles.ncols() >= nat {
        Some(quadrupoles)
    } else {
        None
    }
}

fn dipoles_fortran_or_gather<'a>(
    wfn: &'a Wavefunction,
    nat: usize,
    ispin: usize,
    fallback: &'a mut Option<Array2<f64>>,
) -> &'a Array2<f64> {
    if let Some(dipoles) = borrowed_atomic_dipoles_fortran(wfn, nat, ispin) {
        dipoles
    } else {
        fallback.get_or_insert_with(|| gather_atomic_dipoles_fortran(wfn, nat, ispin))
    }
}

fn quadrupoles_fortran_or_gather<'a>(
    wfn: &'a Wavefunction,
    nat: usize,
    ispin: usize,
    fallback: &'a mut Option<Array2<f64>>,
) -> &'a Array2<f64> {
    if let Some(quadrupoles) = borrowed_atomic_quadrupoles_fortran(wfn, nat, ispin) {
        quadrupoles
    } else {
        fallback.get_or_insert_with(|| gather_atomic_quadrupoles_fortran(wfn, nat, ispin))
    }
}

/// Effective Coulomb operator for xTB
///
/// Combines charge and multipole interactions with appropriate damping
#[derive(Debug, Clone)]
pub struct EffectiveCoulomb {
    pub charge: ChargeCoulomb,
    pub multipole: Option<Multipole>,
    /// Whether this model needs atom-resolved GFN2 multipole SCF channels.
    pub uses_multipole_channels: bool,
    /// Use multipole expansion for interactions beyond this distance
    pub multipole_cutoff: Real,
    /// Ewald summation for periodic systems (None for non-periodic)
    pub ewald: Option<EwaldSummation>,
    /// Wigner-Seitz cell for neighbor listing in periodic systems
    pub wignerseitz: Option<WignerSeitzCell>,
}

impl EffectiveCoulomb {
    /// Return the active SCF channels used by the Coulomb model.
    pub fn variable_info(&self) -> PotentialInfo {
        let mut info = PotentialInfo::shell_resolved();
        if self.uses_multipole_channels || self.multipole.is_some() {
            info = info
                .with_dipole(Resolution::AtomResolved)
                .with_quadrupole(Resolution::AtomResolved);
        }
        info
    }

    /// Create from GFN2 defaults using system-specific static tables.
    pub fn from_gfn2(structure: &Structure) -> Self {
        let mut charge = ChargeCoulomb::from_gfn2();
        charge.set_gfn2_hubbard_for_structure(structure);
        Self {
            charge,
            multipole: None,
            uses_multipole_channels: true,
            multipole_cutoff: 15.0, // Bohr
            ewald: None,            // Initialize as None, set later if periodic
            wignerseitz: None,
        }
    }

    /// Create from GFN1 defaults.
    ///
    /// # ARCHIVED — UNMAINTAINED, INCOMPLETE
    ///
    /// See [`ChargeCoulomb::from_gfn1`]. No Hubbard tensor is installed, so
    /// this model cannot produce GFN1-xTB electrostatics.
    pub fn from_gfn1() -> Self {
        Self {
            charge: ChargeCoulomb::from_gfn1(),
            multipole: None,
            uses_multipole_channels: false,
            multipole_cutoff: 15.0,
            ewald: None,
            wignerseitz: None,
        }
    }

    /// Create from IPEA1 defaults.
    ///
    /// # ARCHIVED — UNMAINTAINED, INCOMPLETE
    ///
    /// See [`ChargeCoulomb::from_ipea1`]. No Hubbard tensor is installed, so
    /// this model cannot produce IPEA1-xTB electrostatics.
    pub fn from_ipea1() -> Self {
        Self {
            charge: ChargeCoulomb::from_ipea1(),
            multipole: None,
            uses_multipole_channels: false,
            multipole_cutoff: 15.0,
            ewald: None,
            wignerseitz: None,
        }
    }

    /// Create from GFN2 parameters struct with full Hubbard initialization
    pub fn from_gfn2_params(params: &Gfn2Parameters, structure: &Structure) -> Self {
        let mut charge = ChargeCoulomb::from_gfn2();
        charge.gexp = params.gexp;
        charge.set_hubbard_parameters_from_nested(&params.hubbard);
        charge.set_atom_types(
            structure
                .elements
                .iter()
                .map(|element| element.atomic_number() as usize)
                .collect(),
        );
        Self {
            charge,
            multipole: None,
            uses_multipole_channels: true,
            multipole_cutoff: 15.0, // Bohr
            ewald: None,
            wignerseitz: None,
        }
    }

    /// Create EffectiveCoulomb for periodic systems with Ewald summation
    pub fn new_for_periodic(structure: &Structure, accuracy: Real) -> Result<Self> {
        let mut this = Self::from_gfn2(structure);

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
            let nat = structure
                .natoms
                .min(wfn.qat.first().map(|q| q.len()).unwrap_or(0));
            let mut dipoles_storage = None;
            let mut quadrupoles_storage = None;
            let dipoles = dipoles_fortran_or_gather(wfn, nat, 0, &mut dipoles_storage);
            let quadrupoles = quadrupoles_fortran_or_gather(wfn, nat, 0, &mut quadrupoles_storage);
            let (e_aes, e_axc) =
                mp.energy_terms(wfn.qat[0].as_slice().unwrap_or(&[]), dipoles, quadrupoles);
            total_energy += e_aes + e_axc;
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
            let mut dipoles_storage = None;
            let mut quadrupoles_storage = None;
            let dipoles = dipoles_fortran_or_gather(wfn, nat, 0, &mut dipoles_storage);
            let quadrupoles = quadrupoles_fortran_or_gather(wfn, nat, 0, &mut quadrupoles_storage);
            mp.accumulate_atomic_potential(charges, dipoles, quadrupoles, &mut pot_vec);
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
            let mut dipoles_storage = None;
            let mut quadrupoles_storage = None;
            let dipoles = dipoles_fortran_or_gather(wfn, nat, ispin, &mut dipoles_storage);
            let quadrupoles =
                quadrupoles_fortran_or_gather(wfn, nat, ispin, &mut quadrupoles_storage);
            mp.accumulate_potential_into_potential(charges, dipoles, quadrupoles, pot, ispin);
        }
    }

    /// Compute shell-resolved Coulomb potential: V_sh = A_sh * q_sh
    ///
    /// This builds the shell-resolved Coulomb matrix and multiplies by
    /// shell-resolved charges to produce shell-resolved potentials.
    /// For CEH, the shell-resolved matrix uses element-specific Hubbard
    /// parameters with arithmetic averaging.
    ///
    /// Returns a vector of potentials indexed by shell `[nsh]`.
    pub fn compute_shell_resolved_potential(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_charges: &[Real],
    ) -> Vec<Real> {
        let nsh = basis.nsh;
        let mut vsh = vec![0.0; nsh];

        let gexp = self.charge.gexp;
        let rcut = self.charge.rcut;

        // Build shell-resolved Coulomb matrix and compute V_sh = A_sh * q_sh
        // This follows get_amat_0d in effective.f90 but computes potential directly
        let hubbard = match self.charge.hubbard {
            Some(ref h) => h,
            None => return vsh,
        };

        for iat in 0..structure.natoms {
            let ii = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let izp = self
                .charge
                .atom_types
                .as_ref()
                .map(|at| at[iat])
                .unwrap_or(0);

            for jat in 0..=iat {
                if jat < iat {
                    let jj = basis.ish_at[jat];
                    let nsh_j = basis.nsh_at[jat];
                    let jzp = self
                        .charge
                        .atom_types
                        .as_ref()
                        .map(|at| at[jat])
                        .unwrap_or(0);

                    let vec = structure.positions[jat] - structure.positions[iat];
                    let r = vec.norm();

                    if r < 1e-10 {
                        continue;
                    }

                    if r > rcut {
                        continue;
                    }

                    let r_g = r.powf(gexp);

                    // Compute gamma for each shell pair
                    for local_ish in 0..nsh_i {
                        let ish = ii + local_ish;
                        let _qi = shell_charges[ish];
                        for local_jsh in 0..nsh_j {
                            let jsh = jj + local_jsh;
                            let qj = shell_charges[jsh];

                            // Get averaged Hubbard parameter for this shell pair
                            let gam =
                                get_shell_pair_hubbard(hubbard, izp, jzp, local_ish, local_jsh);

                            // Compute gamma using Mataga-Nishimoto formula
                            let gamma = if (gexp - 1.0).abs() < 1e-10 {
                                // Mataga-Nishimoto kernel (gexp=1.0)
                                1.0 / (r + 1.0 / gam)
                            } else {
                                // General kernel
                                1.0 / (r_g + gam.powf(-gexp)).powf(1.0 / gexp)
                            };

                            // V_sh += A_sh * q_sh (symmetric contribution)
                            let contrib = gamma * qj;
                            vsh[ish] += contrib;
                            vsh[jsh] += contrib;
                        }
                    }
                } else {
                    // Same atom (iat == jat): on-site contributions
                    // Off-diagonal on-site: gam * q_jsh for jsh != ish
                    for local_ish in 0..nsh_i {
                        let ish = ii + local_ish;
                        let qi = shell_charges[ish];
                        for local_jsh in 0..local_ish {
                            let jsh = ii + local_jsh;
                            let qj = shell_charges[jsh];

                            let gam =
                                get_shell_pair_hubbard(hubbard, izp, izp, local_ish, local_jsh);

                            let contrib = gam * qj;
                            vsh[ish] += contrib;
                            vsh[jsh] += contrib;
                        }
                        // Diagonal on-site: gam * q_ish
                        let gam = get_shell_pair_hubbard(hubbard, izp, izp, local_ish, local_ish);
                        vsh[ish] += gam * qi;
                    }
                }
            }
        }

        vsh
    }
}

/// Get averaged Hubbard parameter for a shell pair
///
/// Uses arithmetic average of the two shell-specific Hubbard parameters.
fn get_shell_pair_hubbard(
    hubbard: &ndarray::Array4<Real>,
    izp: usize,
    jzp: usize,
    local_ish: usize,
    local_jsh: usize,
) -> Real {
    // Get individual shell Hubbard values
    let mshell = hubbard.shape()[0];
    let nzp = hubbard.shape()[2];

    let local_ish = local_ish.min(mshell.saturating_sub(1));
    let local_jsh = local_jsh.min(mshell.saturating_sub(1));
    let izp = izp.min(nzp.saturating_sub(1));
    let jzp = jzp.min(nzp.saturating_sub(1));

    let gam_i = hubbard[[local_ish, local_ish, izp, izp]];
    let gam_j = hubbard[[local_jsh, local_jsh, jzp, jzp]];

    // Arithmetic average
    0.5 * (gam_i + gam_j)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn test_effective_coulomb_creation() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let coulomb = EffectiveCoulomb::from_gfn2(&structure);
        assert!((coulomb.charge.cutoff - 40.0).abs() < 1e-8);
        assert!((coulomb.charge.damp - 2.0).abs() < 1e-8);
        assert!(coulomb.multipole.is_none());
        assert!(coulomb.uses_multipole_channels);
        assert_eq!(coulomb.variable_info().dipole, Resolution::AtomResolved);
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
        let mut coulomb = EffectiveCoulomb::from_gfn2(&structure);
        coulomb.multipole = Multipole::from_gfn2(&structure, None).ok();
        coulomb.accumulate_potential(&wfn, &structure, &mut pot);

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

        let eff = EffectiveCoulomb::from_gfn2(&structure);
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
