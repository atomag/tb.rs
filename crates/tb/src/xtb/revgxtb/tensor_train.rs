//! Functional tensor trains with analytic first and directional second derivatives.
//!
//! E(x)=G_0(x_0)...G_(d-1)(x_(d-1)); each core uses a Chebyshev expansion.
//! Forward/reverse contractions differentiate the same scalar. No finite differences,
//! per-evaluation allocation, denominator clipping or dense coefficient tensor occurs.
//! Format reference: Oseledets, SIAM J. Sci. Comput. 33, 2295 (2011),
//! doi:10.1137/090752286. Polynomial differentiation is the exact chain rule.
use crate::error::{Error, Result};

const MAX_RANK: usize = 32;
const MAX_MODES: usize = 16;
const MAX_ORDER: usize = 24;

/// One Chebyshev tensor core, laid out as (polynomial,left bond,right bond).
#[derive(Clone, Debug, PartialEq)]
pub struct TensorCore {
    left: usize,
    right: usize,
    order: usize,
    coefficients: Vec<f64>,
}
impl TensorCore {
    /// Validate a core. Boundary bonds and neighbor compatibility are checked by the train.
    pub fn new(left: usize, right: usize, order: usize, coefficients: Vec<f64>) -> Result<Self> {
        if left == 0 || right == 0 || left > MAX_RANK || right > MAX_RANK
            || order == 0 || order > MAX_ORDER
            || left.checked_mul(right).and_then(|n| n.checked_mul(order)) != Some(coefficients.len())
            || coefficients.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid core shape, rank, order or coefficient"));
        }
        Ok(Self { left, right, order, coefficients })
    }
}
/// A scalar electronic energy represented by a functional tensor train.
/// Coordinates are mapped to [-1,1] by (x-center)/scale. Out-of-domain inputs
/// are explicit errors; a data model must cover the full intended SCF path.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorTrain {
    cores: Vec<TensorCore>,
    centers: Vec<f64>,
    scales: Vec<f64>,
    rank: usize,
    cube_root_shift: Option<f64>,
}
fn invalid(s: &str) -> Error { Error::InvalidInput(format!("revgxtb tensor train: {s}")) }
fn polynomials(t: f64, inv_scale: f64, second: f64, n: usize) -> [[f64; MAX_ORDER]; 3] {
    let mut p = [[0.; MAX_ORDER]; 3];
    p[0][0] = 1.;
    if n > 1 { p[0][1] = t; p[1][1] = inv_scale; p[2][1] = second; }
    for j in 2..n {
        p[0][j] = 2.*t*p[0][j-1]-p[0][j-2];
        p[1][j] = 2.*inv_scale*p[0][j-1]+2.*t*p[1][j-1]-p[1][j-2];
        p[2][j] = 4.*inv_scale*p[1][j-1]+2.*second*p[0][j-1]+2.*t*p[2][j-1]-p[2][j-2];
    }
    p
}
impl TensorTrain {
    /// Construct an explicitly bounded train. No approximation is performed here.
    pub fn new(cores: Vec<TensorCore>, centers: Vec<f64>, scales: Vec<f64>) -> Result<Self> {
        let d = cores.len();
        if d == 0 || d > MAX_MODES || centers.len() != d || scales.len() != d
            || centers.iter().any(|v| !v.is_finite())
            || scales.iter().any(|v| !v.is_finite() || *v <= 0. || !(1./v).is_finite())
            || cores[0].left != 1 || cores[d-1].right != 1
            || cores.windows(2).any(|c| c[0].right != c[1].left) {
            return Err(invalid("incompatible train bonds or coordinate domains"));
        }
        let rank = cores.iter().map(|c| c.left.max(c.right)).max().unwrap_or(1);
        Ok(Self { cores, centers, scales, rank, cube_root_shift: None })
    }
    /// Use a smooth shifted cube-root coordinate chart on each declared domain.
    /// This changes the interpolation coordinate only. It neither clips occupations
    /// nor modifies target labels. The chain rule includes both chart derivatives.
    pub fn with_cube_root_coordinates(mut self, shift: f64) -> Result<Self> {
        if !shift.is_finite() || !(1e-8..=1.0).contains(&shift) {
            return Err(invalid("cube-root chart requires a finite positive shift"));
        }
        self.cube_root_shift=Some(shift);Ok(self)
    }
    /// Number of scalar input coordinates.
    pub fn dimensions(&self) -> usize { self.cores.len() }
    /// Stored scalar coefficient count; the full tensor is never materialized online.
    pub fn coefficient_count(&self) -> usize { self.cores.iter().map(|c| c.coefficients.len()).sum() }
    /// Maximum tensor bond dimension.
    pub fn max_rank(&self) -> usize { self.rank }
    /// Required scratch length for energy, gradient and Hessian-vector evaluation.
    pub fn workspace_len(&self) -> usize { 2*(self.dimensions()+1)*self.rank }
    /// Evaluate the scalar, its gradient and Hessian applied to `direction`.
    /// All buffers are caller-owned. `direction` may be zero to request only first
    /// derivatives. Output buffers are overwritten; values are checked before use.
    pub fn evaluate_into(&self, x: &[f64], direction: &[f64], work: &mut [f64],
        gradient: &mut [f64], hvp: &mut [f64]) -> Result<f64> {
        let d = self.dimensions();let r = self.rank;
        if x.len() != d || direction.len() != d || gradient.len() != d || hvp.len() != d
            || work.len() < self.workspace_len()
            || x.iter().chain(direction).any(|v| !v.is_finite()) {
            return Err(invalid("invalid evaluation buffers or input"));
        }
        let mut basis = [[[0.; MAX_ORDER]; 3]; MAX_MODES];
        for i in 0..d {
            let t = (x[i]-self.centers[i])/self.scales[i];
            if !t.is_finite() || t.abs() > 1.+1e-12 {
                return Err(invalid(&format!("coordinate {i} outside the declared model domain")));
            }
            let (coordinate,first,second)=if let Some(shift)=self.cube_root_shift {
                let u=0.5*(t+1.);let root=(u+shift).cbrt();
                let span=(1.+shift).cbrt()-shift.cbrt();
                let first=1./(3.*span*self.scales[i]*root*root);
                let second=-1./(9.*span*self.scales[i]*self.scales[i]*root.powi(5));
                (2.*(root-shift.cbrt())/span-1.,first,second)
            }else{(t,1./self.scales[i],0.)};
            basis[i] = polynomials(coordinate,first,second,self.cores[i].order);
        }
        let size = (d+1)*r;
        let (left, left_dot) = work[..2*size].split_at_mut(size);
        left.fill(0.);left_dot.fill(0.);left[0] = 1.;
        for (i, c) in self.cores.iter().enumerate() {
            let (prefix, tail) = left.split_at_mut((i+1)*r);
            let l = &prefix[i*r..i*r+c.left];let next = &mut tail[..c.right];
            let (prefix, tail) = left_dot.split_at_mut((i+1)*r);
            let dl = &prefix[i*r..i*r+c.left];let dn = &mut tail[..c.right];
            for (m, a) in c.coefficients.chunks_exact(c.left*c.right).enumerate() {
                let v = basis[i][0][m];let dv = basis[i][1][m]*direction[i];
                for ((&l, &dl), row) in l.iter().zip(dl).zip(a.chunks_exact(c.right)) {
                    let w = l*v;let dw = dl*v+l*dv;
                    for ((out,dout), &a) in next.iter_mut().zip(dn.iter_mut()).zip(row) {
                        *out += w*a;*dout += dw*a;
                    }
                }
            }
        }
        let energy = left[d*r];
        let mut right = [0.; MAX_RANK];let mut right_dot = [0.; MAX_RANK];right[0] = 1.;
        for i in (0..d).rev() {
            let c = &self.cores[i];let l = &left[i*r..i*r+c.left];let dl = &left_dot[i*r..i*r+c.left];
            let mut next = [0.; MAX_RANK];let mut next_dot = [0.; MAX_RANK];
            let mut g = 0.;let mut h = 0.;
            for (m,a) in c.coefficients.chunks_exact(c.left*c.right).enumerate() {
                let v = basis[i][0][m];let dv = basis[i][1][m];let ddv = basis[i][2][m];
                for (j,row) in a.chunks_exact(c.right).enumerate() {
                    let ar:f64 = row.iter().zip(&right).map(|(a,b)|a*b).sum();
                    let adr:f64 = row.iter().zip(&right_dot).map(|(a,b)|a*b).sum();
                    g += l[j]*dv*ar;
                    h += dl[j]*dv*ar+l[j]*(ddv*direction[i]*ar+dv*adr);
                    next[j] += v*ar;next_dot[j] += dv*direction[i]*ar+v*adr;
                }
            }
            gradient[i] = g;hvp[i] = h;right = next;right_dot = next_dot;
        }
        if !energy.is_finite() || gradient.iter().chain(hvp.iter()).any(|v| !v.is_finite()) {
            return Err(Error::Numerical("revgxtb tensor contraction overflow".into()));
        }
        Ok(energy)
    }
}
