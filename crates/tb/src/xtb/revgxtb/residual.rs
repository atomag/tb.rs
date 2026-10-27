//! Matched-density residual algebra: p=C D C^T and F_parent=C^T F_native C.
//! Both gradients and directional responses use the same fixed-geometry map.
//! Physical target operators must be supplied separately; this is no target builder.
use crate::error::{Error, Result};

fn invalid(message: &str) -> Error {
    Error::InvalidInput(format!("revgxtb residual: {message}"))
}
fn finite(values: &[f64]) -> bool { values.iter().all(|x|x.is_finite()) }

/// Fixed-geometry linear native-density pullback from a parent AO representation.
/// The caller verifies the metric convention of C when constructing the embedding.
/// Application uses caller-owned buffers, with no allocation or explicit inverse.
#[derive(Clone, Debug)]
pub struct DensityPullback {
    native: usize,
    parent: usize,
    coefficients: Vec<f64>,
}
impl DensityPullback {
    /// Construct a row-major C matrix of shape (native,parent).
    pub fn new(native: usize, parent: usize, coefficients: Vec<f64>) -> Result<Self> {
        if native == 0 || native > parent || native.checked_mul(parent) != Some(coefficients.len())
            || parent.checked_mul(parent).is_none() || !finite(&coefficients) {
            return Err(invalid("invalid density map"));
        }
        Ok(Self { native, parent, coefficients })
    }
    /// Number of scalar entries required in the reusable rectangular workspace.
    pub fn workspace_len(&self) -> usize { self.coefficients.len() }
    /// Apply p=C D C^T to a density or a directional density response.
    /// Input and output are row-major square matrices. All output entries are overwritten.
    pub fn density_into(&self, density: &[f64], work: &mut [f64], out: &mut [f64]) -> Result<()> {
        let n=self.parent;let m=self.native;
        if density.len()!=n*n || work.len()!=m*n || out.len()!=m*m || !finite(density) {
            return Err(invalid("density/work/output dimensions or values"));
        }
        for (c,w) in self.coefficients.chunks_exact(n).zip(work.chunks_exact_mut(n)) {
            w.fill(0.);
            for (&scale,row) in c.iter().zip(density.chunks_exact(n)) {
                for (v,&x) in w.iter_mut().zip(row) { *v+=scale*x; }
            }
        }
        for (w,row) in work.chunks_exact(n).zip(out.chunks_exact_mut(m)) {
            for (value,c) in row.iter_mut().zip(self.coefficients.chunks_exact(n)) {
                *value=w.iter().zip(c).map(|(a,b)|a*b).sum();
            }
        }
        if !finite(out) { return Err(invalid("density pullback overflow")); }
        Ok(())
    }
    /// Apply the exact adjoint C^T F C to a Fock or its directional response.
    /// This is the chain rule for the density map in `density_into`.
    pub fn fock_into(&self, fock: &[f64], work: &mut [f64], out: &mut [f64]) -> Result<()> {
        let n=self.parent;let m=self.native;
        if fock.len()!=m*m || work.len()!=m*n || out.len()!=n*n || !finite(fock) {
            return Err(invalid("Fock/work/output dimensions or values"));
        }
        for (row,w) in fock.chunks_exact(m).zip(work.chunks_exact_mut(n)) {
            w.fill(0.);
            for (&scale,c) in row.iter().zip(self.coefficients.chunks_exact(n)) {
                for (v,&x) in w.iter_mut().zip(c) { *v+=scale*x; }
            }
        }
        for (i,row) in out.chunks_exact_mut(n).enumerate() {
            row.fill(0.);
            for (c,w) in self.coefficients.chunks_exact(n).zip(work.chunks_exact(n)) {
                let scale=c[i];
                for (v,&x) in row.iter_mut().zip(w) { *v+=scale*x; }
            }
        }
        if !finite(out) { return Err(invalid("Fock adjoint overflow")); }
        Ok(())
    }
}

/// An energy/Fock evaluation at one explicitly identified point and representation.
/// Use a digest of geometry, parent density, mapping and target protocol as point_id.
/// The baseline Fock must already be lifted into the target's parent representation.
#[derive(Clone, Copy, Debug)]
pub struct MatchedEnergyFock<'a> {
    /// Identity of the evaluation point and the common matrix representation.
    pub point_id: [u8;32],
    /// Scalar energy in Hartree from the declared energy owner.
    pub energy_hartree: f64,
    /// Fock in the common parent representation, flattened consistently over spin.
    pub fock: &'a [f64],
}

/// Subtract the actual baseline energy and adjoint Fock at the identical point.
/// The result is DeltaE=E_target-E_base and DeltaF=F_target-F_base.
/// The function makes no approximation or physical certification of its inputs.
///
/// ```
/// use tb::xtb::revgxtb::{MatchedEnergyFock, complete_residual_into};
/// let target = MatchedEnergyFock { point_id:[1;32], energy_hartree:-2.0, fock:&[0.3] };
/// let base = MatchedEnergyFock { point_id:[1;32], energy_hartree:-1.5, fock:&[0.1] };
/// let mut delta = [0.0];
/// assert_eq!(complete_residual_into(target,base,&mut delta).unwrap(),-0.5);
/// assert!((delta[0]-0.2).abs()<1e-15);
/// ```
pub fn complete_residual_into(target: MatchedEnergyFock<'_>, base: MatchedEnergyFock<'_>, delta: &mut [f64]) -> Result<f64> {
    if target.point_id!=base.point_id { return Err(invalid("mixed density, geometry or metric provenance")); }
    if target.fock.is_empty() || target.fock.len()!=base.fock.len() || delta.len()!=target.fock.len()
        || !target.energy_hartree.is_finite() || !base.energy_hartree.is_finite()
        || !finite(target.fock) || !finite(base.fock) {
        return Err(invalid("invalid matched energy/Fock"));
    }
    let energy=target.energy_hartree-base.energy_hartree;
    for ((out,t),b) in delta.iter_mut().zip(target.fock).zip(base.fock) { *out=t-b; }
    if !energy.is_finite() || !finite(delta) { return Err(invalid("residual subtraction overflow")); }
    Ok(energy)
}
