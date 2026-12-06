use super::*;
use crate::MetricFactor;

/// Stationary fit of b = B·D. All b derivatives include the requested density motion.
pub struct CubicFit {
    coeff: Vec<f64>,
    first: [Vec<f64>; 3],
}

fn product(matrix: &[f64], vector: &[f64]) -> Result<Vec<f64>, IntegralError> {
    let n = vector.len();
    if n == 0 || n.checked_mul(n) != Some(matrix.len()) {
        return Err(invalid("invalid dense cubic RI metric dimensions"));
    }
    Ok(matrix.chunks_exact(n).map(|row| dot(row, vector)).collect())
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl CubicFit {
    /// Solve Vc=b and Vc_i=b_i−V_i c for three displacement directions.
    /// All metric derivative matrices use full row-major storage.
    pub fn solve(
        factor: &MetricFactor,
        b: &[f64],
        db: [&[f64]; 3],
        dv: [&[f64]; 3],
    ) -> Result<Self, IntegralError> {
        let coeff = factor.solve(b)?;
        let mut first = std::array::from_fn(|_| Vec::new());
        for i in 0..3 {
            if db[i].len() != b.len() {
                return Err(invalid("invalid first cubic RI source length"));
            }
            let mut rhs = product(dv[i], &coeff)?;
            for (r, v) in rhs.iter_mut().zip(db[i]) {
                *r = v - *r;
            }
            first[i] = factor.solve(&rhs)?;
        }
        Ok(Self { coeff, first })
    }

    /// Third derivative of cᵀb−½cᵀVc. The second derivatives follow JK, KI, IJ order.
    /// The first metric derivatives must match the three directions used in the solve.
    pub fn contract(
        &self,
        b3: &[f64],
        v3: &[f64],
        b2: [&[f64]; 3],
        v2: [&[f64]; 3],
        v1: [&[f64]; 3],
    ) -> Result<f64, IntegralError> {
        let c = &self.coeff;
        if b3.len() != c.len() || b2.iter().any(|b| b.len() != c.len()) {
            return Err(invalid("invalid cubic RI source length"));
        }
        let mut out = dot(c, b3) - 0.5 * dot(c, &product(v3, c)?);
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            out += dot(&self.first[i], b2[i])
                - dot(&self.first[i], &product(v2[i], c)?)
                - dot(&self.first[j], &product(v1[i], &self.first[k])?);
        }
        Ok(out)
    }
}
