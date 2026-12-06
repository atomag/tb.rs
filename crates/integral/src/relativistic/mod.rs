//! Kinetic-balance, spin-orbit, and nuclear magnetic integrals.
mod atomic;
mod one;
use crate::{Basis, IntegralError, Shell, ShellKind};
use ndarray::Array2;
pub use one::{ChargeModel, TENSOR_AXES};
use std::collections::BTreeMap;

/// Each contracted AO uses only the radial primitives of its shell.
pub struct PrimitiveMap {
    rows: usize,
    columns: Vec<Vec<(usize, f64)>>,
}
impl PrimitiveMap {
    pub fn columns(&self) -> impl ExactSizeIterator<Item = &[(usize, f64)]> {
        self.columns.iter().map(Vec::as_slice)
    }
    pub fn dense(&self) -> Array2<f64> {
        let mut matrix = Array2::zeros((self.rows, self.columns.len()));
        for (j, entries) in self.columns().enumerate() {
            for &(i, w) in entries {
                matrix[[i, j]] = w;
            }
        }
        matrix
    }
}

/// Preserve shell order and share primitives among general contractions.
pub fn primitive_map(basis: &Basis) -> Result<(Basis, PrimitiveMap), IntegralError> {
    let mut shells = Vec::new();
    let mut offsets = BTreeMap::new();
    let mut columns = Vec::with_capacity(basis.nao());
    let mut rows = 0;
    // Positive and negative zero denote the same coordinate.
    let bits = |x: f64| if x == 0. { 0 } else { x.to_bits() };
    for sh in basis.shells() {
        let center = sh.center();
        let mut radial = BTreeMap::new();
        for (&exp, &coef) in sh.exponents().iter().zip(sh.coefficients()) {
            let key = (
                center.map(bits),
                sh.l(),
                sh.kind() == ShellKind::Spherical,
                bits(exp),
            );
            let ordered = !exp.is_nan() && center.iter().all(|x| !x.is_nan());
            let row = match offsets.get(&key) {
                Some(&offset) if ordered => offset,
                _ => {
                    let start = rows;
                    shells.push(Shell::with_kind(
                        sh.l(),
                        center,
                        vec![exp],
                        vec![1.],
                        sh.kind(),
                    )?);
                    rows += sh.n_func();
                    if ordered {
                        offsets.insert(key, start);
                    }
                    start
                }
            };
            *radial.entry(row).or_insert(0.) += coef;
        }
        for k in 0..sh.n_func() {
            columns.push(
                radial
                    .iter()
                    .filter(|(_, w)| **w != 0.)
                    .map(|(&i, &w)| (i + k, w))
                    .collect(),
            );
        }
    }
    Ok((Basis::new(shells), PrimitiveMap { rows, columns }))
}

/// Return normalized primitive shells and the primitive-by-contracted AO matrix.
pub fn decontract_basis(basis: &Basis) -> Result<(Basis, Array2<f64>), IntegralError> {
    let (primitive, map) = primitive_map(basis)?;
    Ok((primitive, map.dense()))
}
