//! Explicit finite Coulomb RHF energy for external-space model experiments.
//!
//! Spin-summed P: F=h+J[P]-K[P]/2 and E=Enuc+Tr[P(h+F)]/2.
//! Chemists' ERIs have layout ((mu*n+nu)*n+ka)*n+la.
//! Source: PySCF scf.hf.energy_elec/get_veff; all four permutation
//! identities are checked before use. This dense research provider is
//! deliberately bounded; its integral generation and O(n^4) cost are counted.
use crate::error::{Error, Result};
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::Array2;

/// Geometry-owned all-electron Coulomb reference for restricted H/He systems.
/// Physical integrals must be generated at this geometry in the supplied AO
/// basis. This type provides no fitted energy or stored molecular state.
#[derive(Clone, Debug)]
pub struct PhysicalRHF {
    pub(crate) structure: Structure,
    pub(crate) overlap: Array2<f64>,
    hcore: Array2<f64>,
    eri: Vec<f64>,
    nuclear: f64,
}
fn invalid(s: &str) -> Error {
    Error::InvalidInput(format!("revgxtb physical RHF: {s}"))
}
fn symmetric(a: &Array2<f64>) -> bool {
    a.iter().all(|x| x.is_finite())
        && a.indexed_iter().all(|((i, j), v)| {
            (*v - a[[j, i]]).abs() <= 1e-11 * (1.0 + v.abs().max(a[[j, i]].abs()))
        })
}
impl PhysicalRHF {
    /// Validate raw S, h and Coulomb ERIs, with at most 48 real AOs.
    /// Only H/He are supported: no core/valence matching is implied for Li
    /// or heavier atoms. Nuclear energy is recomputed from the geometry.
    pub fn new(
        structure: Structure,
        overlap: Array2<f64>,
        hcore: Array2<f64>,
        eri: Vec<f64>,
    ) -> Result<Self> {
        let n = overlap.nrows();
        if n == 0
            || n > 48
            || overlap.dim() != (n, n)
            || hcore.dim() != (n, n)
            || n.checked_pow(4) != Some(eri.len())
            || !symmetric(&overlap)
            || !symmetric(&hcore)
            || eri.iter().any(|v| !v.is_finite())
            || structure.periodic != PeriodicBoundary::None
            || structure.natoms == 0
            || structure.natoms != structure.elements.len()
            || structure.natoms != structure.positions.len()
            || structure.elements.iter().any(|e| e.atomic_number() > 2)
            || structure
                .positions
                .iter()
                .any(|r| r.iter().any(|v| !v.is_finite()))
            || !structure.total_charge.is_finite()
            || structure.num_unpaired != 0
        {
            return Err(invalid(
                "requires finite H/He, real symmetric matrices and bounded Coulomb ERIs",
            ));
        }
        let electrons = structure
            .elements
            .iter()
            .map(|e| f64::from(e.atomic_number()))
            .sum::<f64>()
            - structure.total_charge;
        if electrons <= 0.
            || electrons > 2.0 * n as f64
            || (0.5 * electrons - (0.5 * electrons).round()).abs() > 1e-10
        {
            return Err(invalid(
                "requires a positive even integer closed-shell electron count",
            ));
        }
        let metric = nalgebra::DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
        if metric.cholesky().is_none() {
            return Err(invalid("non-positive-definite AO overlap"));
        }
        let index = |i, j, k, l| ((i * n + j) * n + k) * n + l;
        for i in 0..n {
            for j in 0..=i {
                for k in 0..=i {
                    let l_max = if k == i { j } else { k };
                    for l in 0..=l_max {
                        let a = eri[index(i, j, k, l)];
                        let tol = 1e-10 * (1.0 + a.abs());
                        for &(p0, q0) in &[(i, j), (j, i)] {
                            for &(r0, s0) in &[(k, l), (l, k)] {
                                let b1 = eri[index(p0, q0, r0, s0)];
                                let b2 = eri[index(r0, s0, p0, q0)];
                                if (a - b1).abs() > tol.max(1e-10 * (1.0 + b1.abs()))
                                    || (a - b2).abs() > tol.max(1e-10 * (1.0 + b2.abs()))
                                {
                                    return Err(invalid("Coulomb permutation symmetry violated"));
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut nuclear = 0.0;
        for i in 0..structure.natoms {
            for j in 0..i {
                let r = (structure.positions[i] - structure.positions[j]).norm();
                if !r.is_finite() || r <= 1e-10 {
                    return Err(invalid("coincident nuclei"));
                }
                nuclear += f64::from(structure.elements[i].atomic_number())
                    * f64::from(structure.elements[j].atomic_number())
                    / r;
            }
        }
        Ok(Self {
            structure,
            overlap,
            hcore,
            eri,
            nuclear,
        })
    }
    /// Physical AO dimension of this geometry-bound reference.
    pub fn dimension(&self) -> usize {
        self.overlap.nrows()
    }
    /// Explicit overlap metric, unchanged for all density evaluations.
    pub fn overlap(&self) -> &Array2<f64> {
        &self.overlap
    }
    /// Evaluate the same nonlinear electronic scalar and its exact AO derivative.
    /// No diagonalization or SCF is performed. Density must be symmetric and
    /// have the electron number of the H/He geometry; determinant constraints
    /// are enforced by the orbital chart in the matching layer.
    pub fn energy_fock(&self, p: &Array2<f64>) -> Result<(f64, Array2<f64>)> {
        let n = self.dimension();
        if p.dim() != (n, n) || !symmetric(p) {
            return Err(invalid("invalid spin-summed density"));
        }
        let electrons: f64 = self
            .structure
            .elements
            .iter()
            .map(|e| f64::from(e.atomic_number()))
            .sum::<f64>()
            - self.structure.total_charge;
        let trace: f64 = p.iter().zip(&self.overlap).map(|(p, s)| p * s).sum();
        if (trace - electrons).abs() > 1e-8 {
            return Err(invalid("density changes physical electron number"));
        }
        let mut f = self.hcore.clone();
        for i in 0..n {
            for j in 0..=i {
                let mut value = 0.0;
                let coulomb = &self.eri[(i * n + j) * n * n..(i * n + j + 1) * n * n];
                for k in 0..n {
                    let exchange = &self.eri[((i * n + k) * n + j) * n..((i * n + k) * n + j + 1) * n];
                    for l in 0..n {
                        value += p[[k, l]] * (coulomb[k * n + l] - 0.5 * exchange[l]);
                    }
                }
                f[[i, j]] += value;
                if i != j {
                    f[[j, i]] = f[[i, j]];
                }
            }
        }
        let e = self.nuclear
            + 0.5
                * p.iter()
                    .zip(self.hcore.iter().zip(&f))
                    .map(|(p, (h, f))| p * (h + f))
                    .sum::<f64>();
        if !e.is_finite() || !symmetric(&f) {
            return Err(invalid("nonfinite or asymmetric RHF evaluation"));
        }
        Ok((e, f))
    }
}
