//! Smooth, finite-domain Gamma exchange candidate.
//!
//! Provenance: van der Heide et al., PR Materials 7, 063802 (2023),
//! Section III.B and Appendix B, Eqs. 62-66; DFTB+ hybridxc.F90 poly5zero,
//! commit 811d3a9e134d8ef3d162672902c8d0a47cace12f.
//! Only the interaction domain transfers from DFTB. The full g-xTB density,
//! shell parameters, onsite terms and spin factors retain their existing owners.
//!
//! Fixed radii define one energy surface. Each new cell must satisfy
//! 2 Rc < min_{T != 0} |T|. No radius depends on the instantaneous cell.
//! The shell coefficient and its explicit geometry response use the same kernel.

use super::*;
use nalgebra::{Matrix3, Vector3};

pub mod diagnostics;

const MAX_CANDIDATES: usize = 32_768;

/// Fixed inner and outer radii, in bohr, for a C2 exchange truncation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Truncation {
    damping: f64,
    cutoff: f64,
}

impl Truncation {
    /// Require finite radii with 0 < damping < cutoff.
    pub fn new(damping: f64, cutoff: f64) -> Result<Self> {
        if !damping.is_finite()
            || !cutoff.is_finite()
            || damping <= 0.0
            || cutoff <= damping
            || !(1.0 / (cutoff - damping)).is_finite()
        {
            return Err(Error::InvalidInput(
                "Gamma exchange requires finite radii 0 < Rd < Rc, in bohr".into(),
            ));
        }
        Ok(Self { damping, cutoff })
    }

    /// Return the fixed radii (Rd, Rc), in bohr.
    pub fn radii(self) -> (f64, f64) {
        (self.damping, self.cutoff)
    }

    /// Largest cutoff in bohr up to the target that passes the cell-fit check.
    pub fn fitting_cutoff(structure: &Structure, target: f64) -> Result<f64> {
        if !target.is_finite() || target <= 0.0 {
            return Err(Error::InvalidInput("Gamma cutoff target must be finite and positive".into()));
        }
        Cell::from_structure(structure)?.fitting_cutoff(target)
    }

    /// Check the fixed cutoff against every nonzero lattice translation.
    pub fn validate_cell(self, structure: &Structure) -> Result<()> {
        Cell::new(structure, self).map(|_| ())
    }
}

#[cfg(feature="webgpu")]
pub(crate) fn boundary_polynomial(radii:Truncation, reference:f64, hardness:f64)->Result<[f64;3]> {
    Ok(Radial::new(radii,reference,hardness)?.polynomial)
}

pub(in crate::xtb::gxtb::exchange) struct Radial {
    radii: Truncation,
    reference: f64,
    hardness: f64,
    polynomial: [f64; 3],
}

impl Radial {
    pub(in crate::xtb::gxtb::exchange) fn new(
        radii: Truncation,
        reference: f64,
        hardness: f64,
    ) -> Result<Self> {
        let k = mulliken::Kernel::gxtb_2025_defaults();
        let width = radii.cutoff - radii.damping;
        let value =
            mfx_screened_gamma_from_effective_hardness(radii.damping, reference, hardness, k)?;
        let slope = width
            * mfx_screened_gamma_radial_derivative_from_effective_hardness(
                radii.damping,
                reference,
                hardness,
                k,
            )?;
        let curvature = width
            * width
            * mfx_screened_gamma_radial_second_derivative_from_effective_hardness(
                radii.damping,
                reference,
                hardness,
                k,
            )?;
        // With y=(Rc-r)/(Rc-Rd), y^3 enforces all three zero conditions at Rc.
        // This form avoids cancellation between nonzero terms near the cutoff.
        let polynomial = [
            10.0 * value + 4.0 * slope + 0.5 * curvature,
            -15.0 * value - 7.0 * slope - curvature,
            6.0 * value + 3.0 * slope + 0.5 * curvature,
        ];
        if polynomial.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical(
                "Gamma exchange boundary polynomial is nonfinite".into(),
            ));
        }
        // A wide interval can make a Hermite polynomial negative despite positive endpoint data.
        // Its sign inside support equals the sign of this quadratic in y.
        let [a, b, c] = polynomial;
        let mut minimum = a.min(value);
        if c > 0.0 {
            let vertex = -0.5 * b / c;
            if (0.0..1.0).contains(&vertex) {
                minimum = minimum.min(a + vertex * (b + vertex * c));
            }
        }
        if minimum < 0.0 {
            return Err(Error::InvalidInput(
                "Gamma exchange radii produce a negative Hermite interaction; increase Rd or reduce Rc-Rd".into(),
            ));
        }
        Ok(Self {
            radii,
            reference,
            hardness,
            polynomial,
        })
    }

    pub(in crate::xtb::gxtb::exchange) fn evaluate(&self, r: f64) -> Result<(f64, f64)> {
        if !r.is_finite() || r < 0.0 {
            return Err(Error::InvalidInput(
                "Gamma exchange distance is invalid".into(),
            ));
        }
        if r >= self.radii.cutoff {
            return Ok((0.0, 0.0));
        }
        if r <= self.radii.damping {
            let k = mulliken::Kernel::gxtb_2025_defaults();
            return Ok((
                mfx_screened_gamma_from_effective_hardness(r, self.reference, self.hardness, k)?,
                mfx_screened_gamma_radial_derivative_from_effective_hardness(
                    r,
                    self.reference,
                    self.hardness,
                    k,
                )?,
            ));
        }
        let width = self.radii.cutoff - self.radii.damping;
        let y = (self.radii.cutoff - r) / width;
        let [a, b, c] = self.polynomial;
        Ok((
            y.powi(3) * (a + y * (b + y * c)),
            -y * y * (3.0 * a + y * (4.0 * b + y * 5.0 * c)) / width,
        ))
    }

    pub(in crate::xtb::gxtb::exchange) fn second_derivative(&self, r: f64) -> Result<f64> {
        if !r.is_finite() || r < 0.0 {
            return Err(Error::InvalidInput(
                "Gamma exchange distance is invalid".into(),
            ));
        }
        if r >= self.radii.cutoff {
            return Ok(0.0);
        }
        if r <= self.radii.damping {
            return mfx_screened_gamma_radial_second_derivative_from_effective_hardness(
                r,
                self.reference,
                self.hardness,
                mulliken::Kernel::gxtb_2025_defaults(),
            );
        }
        let width = self.radii.cutoff - self.radii.damping;
        let y = (self.radii.cutoff - r) / width;
        let [a, b, c] = self.polynomial;
        Ok(y * (6.0 * a + y * (12.0 * b + y * 20.0 * c)) / (width * width))
    }
}

struct Cell {
    vectors: Matrix3<f64>,
    inverse: Matrix3<f64>,
    reciprocal_norm: [f64; 3],
}

impl Cell {
    fn new(structure: &Structure, radii: Truncation) -> Result<Self> {
        let cell = Self::from_structure(structure)?;
        if radii.cutoff > cell.fitting_cutoff(radii.cutoff)? {
            return Err(Error::InvalidInput(format!(
                "Gamma exchange cutoff Rc={} bohr violates 2 Rc < shortest lattice translation", radii.cutoff
            )));
        }
        Ok(cell)
    }

    fn from_structure(structure: &Structure) -> Result<Self> {
        if structure.periodic != PeriodicBoundary::Bulk
            || structure.natoms == 0
            || structure.positions.len() != structure.natoms
            || structure.elements.len() != structure.natoms
            || structure
                .positions
                .iter()
                .any(|p| p.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::InvalidInput(
                "Gamma exchange requires a finite nonempty bulk geometry".into(),
            ));
        }
        let vectors = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("Gamma exchange requires a lattice".into()))?
            .vectors;
        if vectors.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "Gamma exchange lattice is nonfinite".into(),
            ));
        }
        let inverse = vectors
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("Gamma exchange lattice is singular".into()))?;
        let reciprocal_norm = std::array::from_fn(|i| inverse.row(i).norm());
        if reciprocal_norm.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(Error::InvalidInput(
                "Gamma exchange reciprocal metric is invalid".into(),
            ));
        }
        Ok(Self { vectors, inverse, reciprocal_norm })
    }

    fn fitting_cutoff(&self, target: f64) -> Result<f64> {
        // If |L n| <= 2 Rc, each |n_i| <= |row_i(L^-1)| 2 Rc.
        // This finite search includes skew-cell combinations of basis vectors.
        let diameter_factor = 2.0 * (1.0 + 128.0 * f64::EPSILON);
        let diameter = target * diameter_factor;
        let (lo, hi) = self.bounds(Vector3::zeros(), diameter)?;
        let mut shortest = f64::INFINITY;
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    if [x, y, z] == [0; 3] {
                        continue;
                    }
                    let t = self.vectors * Vector3::new(x as f64, y as f64, z as f64);
                    shortest = shortest.min(t.norm());
                }
            }
        }
        if shortest > diameter {
            return Ok(target);
        }
        let limit = shortest / diameter_factor;
        Ok(if limit * diameter_factor < shortest { limit } else { limit.next_down() })
    }

    fn bounds(&self, f: Vector3<f64>, radius: f64) -> Result<([i32; 3], [i32; 3])> {
        let mut lo = [0; 3];
        let mut hi = [0; 3];
        let mut count = 1usize;
        for axis in 0..3 {
            let span = self.reciprocal_norm[axis] * radius + 32.0 * f64::EPSILON;
            if !span.is_finite() || span > MAX_CANDIDATES as f64 {
                return Err(Error::InvalidInput(
                    "Gamma exchange image search requires lattice reduction".into(),
                ));
            }
            lo[axis] = (f[axis] - span).ceil() as i32;
            hi[axis] = (f[axis] + span).floor() as i32;
            let width = (hi[axis] as i64 - lo[axis] as i64 + 1).max(0) as usize;
            count = count.checked_mul(width).ok_or_else(|| {
                Error::InvalidInput("Gamma exchange image search overflows".into())
            })?;
        }
        if count > MAX_CANDIDATES {
            return Err(Error::InvalidInput(
                "Gamma exchange image budget exceeded; reduce the lattice basis".into(),
            ));
        }
        Ok((lo, hi))
    }

    fn supported_image(&self, delta: Vector3<f64>, cutoff: f64) -> Result<Option<Vector3<f64>>> {
        let mut f = self.inverse * delta;
        if f.iter()
            .any(|x| !x.is_finite() || x.abs() >= (1_u64 << 40) as f64)
        {
            return Err(Error::InvalidInput(
                "Gamma exchange coordinates exceed the fractional precision budget".into(),
            ));
        }
        f.apply(|x| *x -= x.round());
        let (lo, hi) = self.bounds(f, cutoff)?;
        let mut image = None;
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let v = self.vectors * (f - Vector3::new(x as f64, y as f64, z as f64));
                    if v.norm() < cutoff {
                        if image.replace(v).is_some() {
                            return Err(Error::Numerical(
                                "Gamma exchange domain contains multiple images".into(),
                            ));
                        }
                    }
                }
            }
        }
        Ok(image)
    }

    fn nearest_distance(&self, delta: Vector3<f64>) -> Result<f64> {
        let mut f = self.inverse * delta;
        if f.iter()
            .any(|x| !x.is_finite() || x.abs() >= (1_u64 << 40) as f64)
        {
            return Err(Error::InvalidInput(
                "Gamma exchange coordinates exceed the fractional precision budget".into(),
            ));
        }
        f.apply(|x| *x -= x.round());
        let mut shortest = (self.vectors * f).norm();
        let radius = shortest + 64.0 * f64::EPSILON * shortest.max(1.0);
        let (lo, hi) = self.bounds(f, radius)?;
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let v = self.vectors * (f - Vector3::new(x as f64, y as f64, z as f64));
                    shortest = shortest.min(v.norm());
                }
            }
        }
        Ok(shortest)
    }
}

/// Integer image topology for the same fixed-radius operator used by `mfx`.
/// No density-dependent quantities or geometry derivatives are evaluated here.
#[cfg(feature = "webgpu")]
pub(crate) fn supported_pairs(
    structure: &Structure, radii: Truncation,
) -> Result<Vec<([usize; 2], [i32; 3])>> {
    let cell = Cell::new(structure, radii)?;
    let mut pairs = Vec::new();
    for i in 1..structure.natoms { for j in 0..i {
        let delta = structure.positions[i] - structure.positions[j];
        let Some(vector) = cell.supported_image(delta, radii.cutoff)? else { continue; };
        if vector.norm() < 1e-12 {
            return Err(Error::InvalidInput("Gamma exchange has overlapping periodic atoms".into()));
        }
        let fractional = cell.inverse * (delta-vector);
        let mut image = [0; 3];
        for a in 0..3 {
            let value = fractional[a].round();
            if !value.is_finite() || value < i32::MIN as f64 || value > i32::MAX as f64 {
                return Err(Error::InvalidInput("Gamma response image exceeds device index range".into()));
            }
            image[a] = value as i32;
        }
        pairs.push(([i,j], image));
    }}
    Ok(pairs)
}

pub(in crate::xtb::gxtb::exchange) fn for_each_supported_pair(
    structure: &Structure,
    radii: Truncation,
    mut emit: impl FnMut(usize, usize, Vector3<f64>, f64, f64) -> Result<()>,
) -> Result<()> {
    let cell = Cell::new(structure, radii)?;
    let references = gxtb_mfx_reference_distances_from_tables(structure)?;
    for i in 0..structure.natoms {
        for j in 0..=i {
            let delta = structure.positions[i] - structure.positions[j];
            let Some(vector) = cell.supported_image(delta, radii.cutoff)? else {
                continue;
            };
            let r = vector.norm();
            if i != j && r < 1.0e-12 {
                return Err(Error::InvalidInput(
                    "Gamma exchange has overlapping periodic atoms".into(),
                ));
            }
            emit(i, j, vector, r, references[[i, j]])?;
        }
    }
    Ok(())
}

/// Sum supported images and contract the matching geometry derivative.
/// This candidate requires independent physical acceptance before default use.
pub fn mfx(
    structure: &Structure,
    basis: &BasisSet,
    radii: Truncation,
    adjoint: Option<ArrayView2<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>)> {
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "Gamma exchange structure/basis extent mismatch".into(),
        ));
    }
    let weights = if let Some(a) = adjoint {
        if a.dim() != (basis.nao, basis.nao) || a.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "Gamma exchange AO adjoint is invalid".into(),
            ));
        }
        let mut w = Array2::<f64>::zeros((basis.nsh, basis.nsh));
        for ((mu, nu), &value) in a.indexed_iter() {
            w[[basis.ao2sh[mu], basis.ao2sh[nu]]] += value;
        }
        Some(w)
    } else {
        None
    };
    let mut gamma = Array2::zeros((basis.nsh, basis.nsh));
    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    for_each_supported_pair(structure, radii, |ia, ja, v, r, reference| {
        let mut radial = 0.0;
        for il in 0..basis.nsh_at[ia] {
            let ish = basis.ish_at[ia] + il;
            for jl in 0..basis.nsh_at[ja] {
                let jsh = basis.ish_at[ja] + jl;
                if jsh > ish {
                    continue;
                }
                let hard = pair_hardness(structure, basis, ish, jsh, ia == ja)?;
                let kernel = Radial::new(radii, reference, hard)?;
                let (value, derivative) = kernel.evaluate(r)?;
                gamma[[ish, jsh]] = value;
                gamma[[jsh, ish]] = value;
                if let Some(w) = &weights {
                    if ia != ja {
                        let weight = w[[ish, jsh]] + w[[jsh, ish]];
                        radial += weight * derivative / r;
                    }
                }
            }
        }
        for a in 0..3 {
            gradient[[ia, a]] += radial * v[a];
            gradient[[ja, a]] -= radial * v[a];
            for b in 0..3 {
                sigma[[a, b]] += radial * v[a] * v[b];
            }
        }
        Ok(())
    })?;
    if gamma
        .iter()
        .chain(gradient.iter())
        .chain(sigma.iter())
        .any(|x| !x.is_finite())
    {
        return Err(Error::Numerical(
            "Gamma exchange coefficient or response is nonfinite".into(),
        ));
    }
    Ok((gamma, gradient, sigma))
}

#[cfg(test)]
mod tests;
