//! Cartesian derivatives of atomic coordination numbers.

use ndarray::{Array2, Array3, ArrayView3};

/// Each row contains pairs with a smaller atom index and a nonzero derivative.
pub type PairRows = Vec<Vec<(usize, [f64; 3])>>;

#[derive(Clone, Copy)]
pub enum CartesianDerivatives<'a> {
    Dense(ArrayView3<'a, f64>),
    Pairs(&'a PairRows),
}

impl<'a> From<ArrayView3<'a, f64>> for CartesianDerivatives<'a> {
    fn from(view: ArrayView3<'a, f64>) -> Self {
        Self::Dense(view)
    }
}

impl CartesianDerivatives<'_> {
    pub fn dim(self) -> (usize, usize, usize) {
        match self {
            Self::Dense(view) => view.dim(),
            Self::Pairs(rows) => (3, rows.len(), rows.len()),
        }
    }

    pub fn add_gradient(self, weights: &[f64], gradient: &mut Array2<f64>) {
        match self {
            Self::Pairs(rows) => {
                for (i, row) in rows.iter().enumerate() {
                    for &(j, derivative) in row {
                        let weight = weights[i] + weights[j];
                        for axis in 0..3 {
                            let change = weight * derivative[axis];
                            gradient[[i, axis]] += change;
                            gradient[[j, axis]] -= change;
                        }
                    }
                }
            }
            Self::Dense(view) => {
                for i in 0..gradient.nrows() {
                    for (j, &weight) in weights.iter().enumerate() {
                        for axis in 0..3 {
                            gradient[[i, axis]] += weight * view[[axis, i, j]];
                        }
                    }
                }
            }
        }
    }
}

pub fn pair_jacobian(rows: &PairRows) -> Array3<f64> {
    let mut values = Array3::zeros((3, rows.len(), rows.len()));
    for (i, row) in rows.iter().enumerate() {
        for &(j, d) in row {
            for axis in 0..3 {
                values[[axis, i, i]] += d[axis];
                values[[axis, j, j]] -= d[axis];
                values[[axis, i, j]] += d[axis];
                values[[axis, j, i]] -= d[axis];
            }
        }
    }
    values
}
