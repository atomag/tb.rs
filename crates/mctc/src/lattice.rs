//! Real-space cutoff handling and cutoff functions
//!
//! Provides real-space cutoff handling and cutoff function implementations.
//!
//! Reference: tblite/src/tblite/cutoff.f90

use crate::env::{Error, Real, Result};
use crate::io::{Lattice, PeriodicBoundary, Structure};
use ndarray::{Array2, ArrayView2};
/// Thread-local counters for downstream allocation-contract tests.
#[cfg(any(test, feature = "test-instrumentation"))]
#[doc(hidden)]
pub mod testing {
    use std::cell::Cell;

    thread_local! {
        static CALLS: Cell<usize> = const { Cell::new(0) };
    }

    /// Reset vector-materialization calls on the current test thread.
    pub fn reset() {
        CALLS.with(|calls| calls.set(0));
    }

    /// Number of vector-materialization calls since the last reset.
    pub fn calls() -> usize {
        CALLS.with(Cell::get)
    }

    pub(super) fn record() {
        CALLS.with(|calls| calls.set(calls.get() + 1));
    }
}

/// Cutoff type enumeration
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CutoffType {
    /// Shifted cutoff
    Shifted,
    /// Smooth cutoff
    Smooth,
    /// Tapered cutoff
    Tapered,
}

impl Default for CutoffType {
    fn default() -> Self {
        Self::Shifted
    }
}

/// Cutoff function parameters
#[derive(Debug, Clone)]
pub struct Cutoff {
    /// Cutoff radius
    pub radius: f64,
    /// Cutoff type
    pub kind: CutoffType,
    /// Optional taper radius for smooth cutoffs
    pub taper_radius: Option<f64>,
}

impl Cutoff {
    /// Create a new cutoff function
    pub fn new(radius: f64, kind: CutoffType) -> Self {
        Self {
            radius,
            kind,
            taper_radius: None,
        }
    }

    /// Create a tapered cutoff function
    pub fn with_taper(radius: f64, taper_radius: f64) -> Self {
        Self {
            radius,
            kind: CutoffType::Tapered,
            taper_radius: Some(taper_radius),
        }
    }

    /// Evaluate cutoff function at distance r
    pub fn evaluate(&self, r: f64) -> f64 {
        if r >= self.radius {
            return 0.0;
        }

        match self.kind {
            CutoffType::Shifted => 1.0,
            CutoffType::Smooth => self.smooth_cutoff(r),
            CutoffType::Tapered => self.tapered_cutoff(r),
        }
    }

    /// Evaluate derivative of cutoff function at distance r
    pub fn derivative(&self, r: f64) -> f64 {
        if r >= self.radius || r < 0.0 {
            return 0.0;
        }

        match self.kind {
            CutoffType::Shifted => 0.0,
            CutoffType::Smooth => self.smooth_cutoff_derivative(r),
            CutoffType::Tapered => self.tapered_cutoff_derivative(r),
        }
    }

    /// Smooth cutoff function
    fn smooth_cutoff(&self, r: f64) -> f64 {
        let t = r / self.radius;
        let t3 = t * t * t;
        let t4 = t3 * t;
        let t5 = t4 * t;
        1.0 - 6.0 * t5 + 15.0 * t4 - 10.0 * t3
    }

    /// Derivative of smooth cutoff function
    fn smooth_cutoff_derivative(&self, r: f64) -> f64 {
        let t = r / self.radius;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        (-30.0 * t4 + 60.0 * t3 - 30.0 * t2) / self.radius
    }

    /// Tapered cutoff function
    fn tapered_cutoff(&self, r: f64) -> f64 {
        let r0 = self.taper_radius.unwrap_or(self.radius * 0.8);
        if r <= r0 {
            return 1.0;
        }

        let t = (r - r0) / (self.radius - r0);
        let t3 = t * t * t;
        let t4 = t3 * t;
        let t5 = t4 * t;
        1.0 - 6.0 * t5 + 15.0 * t4 - 10.0 * t3
    }

    /// Derivative of tapered cutoff function
    fn tapered_cutoff_derivative(&self, r: f64) -> f64 {
        let r0 = self.taper_radius.unwrap_or(self.radius * 0.8);
        if r <= r0 || r >= self.radius {
            return 0.0;
        }

        let dt = 1.0 / (self.radius - r0);
        let t = (r - r0) * dt;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        (-30.0 * t4 + 60.0 * t3 - 30.0 * t2) * dt
    }
}

impl Default for Cutoff {
    fn default() -> Self {
        Self::new(10.0, CutoffType::Shifted)
    }
}

/// Calculate cutoff weight at distance r
pub fn cutoff_weight(r: f64, radius: f64) -> f64 {
    Cutoff::new(radius, CutoffType::Shifted).evaluate(r)
}

/// Calculate smooth cutoff weight at distance r
pub fn smooth_cutoff_weight(r: f64, radius: f64) -> f64 {
    Cutoff::new(radius, CutoffType::Smooth).evaluate(r)
}

/// Calculate tapered cutoff weight at distance r
pub fn tapered_cutoff_weight(r: f64, radius: f64, taper_radius: f64) -> f64 {
    Cutoff::with_taper(radius, taper_radius).evaluate(r)
}

//============================================================================
// Lattice Point Generation
//============================================================================

/// Generate lattice points from repetitions
///
/// # Arguments
/// * `lat` - Lattice vectors [3, 3]
/// * `rep` - Repetitions of lattice points to generate `[3]`.
/// * `origin` - Include the origin in the generated lattice points
///
/// # Returns
/// * Generated lattice points [3, n_trans]
pub fn get_lattice_points_rep_3d(
    lat: ArrayView2<Real>,
    rep: &[isize; 3],
    origin: bool,
) -> Result<Array2<Real>> {
    let mut itr = 0;
    let n_points = if origin {
        (2 * rep[0] + 1) * (2 * rep[1] + 1) * (2 * rep[2] + 1)
    } else {
        (2 * rep[0] + 1) * (2 * rep[1] + 1) * (2 * rep[2] + 1) - 1
    } as usize;

    let mut trans = Array2::zeros((3, n_points));

    if origin {
        for ix in 0..=rep[0] {
            for iy in 0..=rep[1] {
                for iz in 0..=rep[2] {
                    let jx_iter = if ix > 0 { vec![1, -1] } else { vec![1] };
                    let jy_iter = if iy > 0 { vec![1, -1] } else { vec![1] };
                    let jz_iter = if iz > 0 { vec![1, -1] } else { vec![1] };

                    for &jx in &jx_iter {
                        for &jy in &jy_iter {
                            for &jz in &jz_iter {
                                let nx = ix as Real * jx as Real;
                                let ny = iy as Real * jy as Real;
                                let nz = iz as Real * jz as Real;

                                trans[[0, itr]] =
                                    nx * lat[[0, 0]] + ny * lat[[0, 1]] + nz * lat[[0, 2]];
                                trans[[1, itr]] =
                                    nx * lat[[1, 0]] + ny * lat[[1, 1]] + nz * lat[[1, 2]];
                                trans[[2, itr]] =
                                    nx * lat[[2, 0]] + ny * lat[[2, 1]] + nz * lat[[2, 2]];

                                itr += 1;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for ix in 0..=rep[0] {
            for iy in 0..=rep[1] {
                for iz in 0..=rep[2] {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }

                    let jx_iter = if ix > 0 { vec![1, -1] } else { vec![1] };
                    let jy_iter = if iy > 0 { vec![1, -1] } else { vec![1] };
                    let jz_iter = if iz > 0 { vec![1, -1] } else { vec![1] };

                    for &jx in &jx_iter {
                        for &jy in &jy_iter {
                            for &jz in &jz_iter {
                                let nx = ix as Real * jx as Real;
                                let ny = iy as Real * jy as Real;
                                let nz = iz as Real * jz as Real;

                                trans[[0, itr]] =
                                    nx * lat[[0, 0]] + ny * lat[[0, 1]] + nz * lat[[0, 2]];
                                trans[[1, itr]] =
                                    nx * lat[[1, 0]] + ny * lat[[1, 1]] + nz * lat[[1, 2]];
                                trans[[2, itr]] =
                                    nx * lat[[2, 0]] + ny * lat[[2, 1]] + nz * lat[[2, 2]];

                                itr += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(trans)
}

/// Create lattice points within a given cutoff
///
/// # Arguments
/// * `periodic` - Periodic dimensions `[3]`.
/// * `lat` - Lattice vectors [3, 3]
/// * `rthr` - Real space cutoff
///
/// # Returns
/// * Generated lattice points [3, n_trans]
pub fn get_lattice_points_cutoff(
    periodic: &[bool; 3],
    lat: ArrayView2<Real>,
    rthr: Real,
) -> Result<Array2<Real>> {
    if !periodic[0] && !periodic[1] && !periodic[2] {
        let mut trans = Array2::zeros((3, 1));
        trans[[0, 0]] = 0.0;
        trans[[1, 0]] = 0.0;
        trans[[2, 0]] = 0.0;
        return Ok(trans);
    }

    let mut rep = get_translations(lat.view(), rthr);
    for axis in 0..3 {
        if !periodic[axis] {
            rep[axis] = 0;
        }
    }
    get_lattice_points_rep_3d(lat, &rep, true)
}

pub fn periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

pub fn lattice_array(lattice: &Lattice) -> Array2<Real> {
    let mut lat = Array2::zeros((3, 3));
    for row in 0..3 {
        for col in 0..3 {
            lat[[row, col]] = lattice.vectors[(row, col)];
        }
    }
    lat
}

fn origin_lattice_points() -> Array2<Real> {
    let mut trans = Array2::zeros((3, 1));
    trans[[0, 0]] = 0.0;
    trans[[1, 0]] = 0.0;
    trans[[2, 0]] = 0.0;
    trans
}

pub fn lattice_points_for_structure_cutoff(
    structure: &Structure,
    cutoff: Real,
) -> Result<Array2<Real>> {
    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(origin_lattice_points());
    };

    let periodic = periodic_flags(structure.periodic);
    let lat = lattice_array(lattice);
    get_lattice_points_cutoff(&periodic, lat.view(), cutoff)
}

pub fn lattice_translations_for_cutoff(
    structure: &Structure,
    cutoff: Real,
) -> Result<Vec<[Real; 3]>> {
    #[cfg(any(test, feature = "test-instrumentation"))]
    testing::record();

    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    };
    lattice_translations_for_periodic_lattice(lattice, structure.periodic, cutoff)
}

/// Generate lattice translations whose actual vector norm is within `cutoff`.
///
/// `lattice_translations_for_cutoff` mirrors the Fortran repetition-box helper:
/// it returns every point in the required supercell.  Some callers then apply a
/// pair-distance cutoff themselves, but direct image-sum producers need a
/// bounded translation list.  This helper preserves the robust repetition bound
/// for skew cells and filters the returned vectors to the requested radius.
pub fn bounded_lattice_translations_for_cutoff(
    structure: &Structure,
    cutoff: Real,
) -> Result<Vec<[Real; 3]>> {
    if !cutoff.is_finite() || cutoff < 0.0 {
        return Err(Error::InvalidInput(format!(
            "lattice translation cutoff must be finite and non-negative, got {cutoff}"
        )));
    }
    let cutoff2 = cutoff * cutoff + 1.0e-12;
    Ok(lattice_translations_for_cutoff(structure, cutoff)?
        .into_iter()
        .filter(|translation| {
            translation[0] * translation[0]
                + translation[1] * translation[1]
                + translation[2] * translation[2]
                <= cutoff2
        })
        .collect())
}

pub fn lattice_translations_for_periodic_lattice(
    lattice: &Lattice,
    periodic: PeriodicBoundary,
    cutoff: Real,
) -> Result<Vec<[Real; 3]>> {
    let flags = periodic_flags(periodic);
    let lat = lattice_array(lattice);
    let points = get_lattice_points_cutoff(&flags, lat.view(), cutoff)?;
    Ok(points
        .columns()
        .into_iter()
        .map(|point| [point[0], point[1], point[2]])
        .collect())
}

/// Generate a supercell based on a realspace cutoff
///
/// Determines how many repetitions of the unit cell are needed in each
/// direction to ensure all interactions within the cutoff are included.
///
/// # Arguments
/// * `lat` - Lattice vectors [3, 3]
/// * `rthr` - Real space cutoff
///
/// # Returns
/// * Number of repetitions needed in each direction `[3]`.
pub fn get_translations(lat: ArrayView2<Real>, rthr: Real) -> [isize; 3] {
    let mut normx = [0.0; 3];
    let mut normy = [0.0; 3];
    let mut normz = [0.0; 3];

    // Find normals to the planes by cross products
    crossproduct(
        &[lat[[0, 1]], lat[[1, 1]], lat[[2, 1]]],
        &[lat[[0, 2]], lat[[1, 2]], lat[[2, 2]]],
        &mut normx,
    );
    crossproduct(
        &[lat[[0, 2]], lat[[1, 2]], lat[[2, 2]]],
        &[lat[[0, 0]], lat[[1, 0]], lat[[2, 0]]],
        &mut normy,
    );
    crossproduct(
        &[lat[[0, 0]], lat[[1, 0]], lat[[2, 0]]],
        &[lat[[0, 1]], lat[[1, 1]], lat[[2, 1]]],
        &mut normz,
    );

    // Normalize the normals
    let normx_len = (normx[0] * normx[0] + normx[1] * normx[1] + normx[2] * normx[2]).sqrt();
    let normy_len = (normy[0] * normy[0] + normy[1] * normy[1] + normy[2] * normy[2]).sqrt();
    let normz_len = (normz[0] * normz[0] + normz[1] * normz[1] + normz[2] * normz[2]).sqrt();

    normx[0] /= normx_len;
    normx[1] /= normx_len;
    normx[2] /= normx_len;

    normy[0] /= normy_len;
    normy[1] /= normy_len;
    normy[2] /= normy_len;

    normz[0] /= normz_len;
    normz[1] /= normz_len;
    normz[2] /= normz_len;

    // Cosine of angles between normals and lattice vectors
    let cos10 = normx[0] * lat[[0, 0]] + normx[1] * lat[[1, 0]] + normx[2] * lat[[2, 0]];
    let cos21 = normy[0] * lat[[0, 1]] + normy[1] * lat[[1, 1]] + normy[2] * lat[[2, 1]];
    let cos32 = normz[0] * lat[[0, 2]] + normz[1] * lat[[1, 2]] + normz[2] * lat[[2, 2]];

    let rep1 = (rthr / cos10.abs()).ceil() as isize;
    let rep2 = (rthr / cos21.abs()).ceil() as isize;
    let rep3 = (rthr / cos32.abs()).ceil() as isize;

    [rep1, rep2, rep3]
}

/// Wrap coordinates to central cell
///
/// Reference: tblite/cutoff.f90::wrap_to_central_cell
///
/// # Arguments
/// * `xyz` - Atomic coordinates to wrap [3, nat] (modified in-place)
/// * `lattice` - Lattice vectors [3, 3]
/// * `periodic` - Periodic dimensions `[3]`.
pub fn wrap_to_central_cell(
    xyz: &mut Array2<Real>,
    lattice: ArrayView2<Real>,
    periodic: &[bool; 3],
) {
    if !periodic[0] && !periodic[1] && !periodic[2] {
        return;
    }

    let invlat = matinv_3x3(lattice);
    let nat = xyz.shape()[1];

    for iat in 0..nat {
        let mut vec = [0.0; 3];
        vec[0] = invlat[[0, 0]] * xyz[[0, iat]]
            + invlat[[0, 1]] * xyz[[1, iat]]
            + invlat[[0, 2]] * xyz[[2, iat]];
        vec[1] = invlat[[1, 0]] * xyz[[0, iat]]
            + invlat[[1, 1]] * xyz[[1, iat]]
            + invlat[[1, 2]] * xyz[[2, iat]];
        vec[2] = invlat[[2, 0]] * xyz[[0, iat]]
            + invlat[[2, 1]] * xyz[[1, iat]]
            + invlat[[2, 2]] * xyz[[2, iat]];

        // The upstream fractional shift is valid only for active lattice
        // directions. Native lower-dimensional cells retain their transverse
        // fractional coordinates, consistently with the translation producer.
        for (axis, &active) in periodic.iter().enumerate() {
            if active {
                vec[axis] = shift_back_abc(vec[axis]);
            }
        }

        xyz[[0, iat]] =
            lattice[[0, 0]] * vec[0] + lattice[[0, 1]] * vec[1] + lattice[[0, 2]] * vec[2];
        xyz[[1, iat]] =
            lattice[[1, 0]] * vec[0] + lattice[[1, 1]] * vec[1] + lattice[[1, 2]] * vec[2];
        xyz[[2, iat]] =
            lattice[[2, 0]] * vec[0] + lattice[[2, 1]] * vec[1] + lattice[[2, 2]] * vec[2];
    }
}

/// Shift fractional coordinate to [0, 1)
///
/// Reference: tblite/cutoff.f90::shift_back_abc
///
/// # Arguments
/// * `r#in` - Fractional coordinate in (-∞, +∞)
///
/// # Returns
/// * Fractional coordinate in [0, 1)
fn shift_back_abc(r#in: Real) -> Real {
    const P_PBC_EPS: Real = 1.0e-14;
    let out;

    // Fortran code:
    // if(in < (0.0_wp - p_pbc_eps)) &
    //    out = in + real(ceiling(-in),wp)
    // if(in > (1.0_wp + p_pbc_eps)) &
    //    out = in - real(floor  ( in),wp)
    // if (abs(in - 1.0_wp) < p_pbc_eps) &
    //    out = in - 1.0_wp
    //
    // IMPORTANT: All checks use the ORIGINAL `in` value, not modified `out`!

    if r#in < (0.0 - P_PBC_EPS) {
        out = r#in + (-r#in).ceil();
    } else if r#in > (1.0 + P_PBC_EPS) {
        out = r#in - r#in.floor();
    } else if (r#in - 1.0).abs() < P_PBC_EPS {
        out = r#in - 1.0;
    } else {
        out = r#in;
    }

    out
}

/// Cross product for 3D vectors
///
/// # Arguments
/// * `a` - First vector `[3]`
/// * `b` - Second vector `[3]`
/// * `c` - Output vector `[3]` (cross product a × b)
fn crossproduct(a: &[Real; 3], b: &[Real; 3], c: &mut [Real; 3]) {
    c[0] = a[1] * b[2] - b[1] * a[2];
    c[1] = a[2] * b[0] - b[2] * a[0];
    c[2] = a[0] * b[1] - b[0] * a[1];
}

/// Inverse of a 3x3 matrix
///
/// Reference: tblite/cutoff.f90::matinv_3x3
///
/// # Arguments
/// * `mat` - Input matrix [3, 3]
///
/// # Returns
/// * Inverse matrix [3, 3]
fn matinv_3x3(mat: ArrayView2<Real>) -> Array2<Real> {
    let det = mat[[0, 0]] * (mat[[1, 1]] * mat[[2, 2]] - mat[[1, 2]] * mat[[2, 1]])
        - mat[[0, 1]] * (mat[[1, 0]] * mat[[2, 2]] - mat[[1, 2]] * mat[[2, 0]])
        + mat[[0, 2]] * (mat[[1, 0]] * mat[[2, 1]] - mat[[1, 1]] * mat[[2, 0]]);

    let inv_det = 1.0 / det;

    let mut inv = Array2::zeros((3, 3));

    // Cofactor matrix, transposed (adjugate matrix)
    inv[[0, 0]] = (mat[[1, 1]] * mat[[2, 2]] - mat[[1, 2]] * mat[[2, 1]]) * inv_det;
    inv[[0, 1]] = (mat[[0, 2]] * mat[[2, 1]] - mat[[0, 1]] * mat[[2, 2]]) * inv_det;
    inv[[0, 2]] = (mat[[0, 1]] * mat[[1, 2]] - mat[[0, 2]] * mat[[1, 1]]) * inv_det;

    inv[[1, 0]] = (mat[[1, 2]] * mat[[2, 0]] - mat[[1, 0]] * mat[[2, 2]]) * inv_det;
    inv[[1, 1]] = (mat[[0, 0]] * mat[[2, 2]] - mat[[0, 2]] * mat[[2, 0]]) * inv_det;
    inv[[1, 2]] = (mat[[0, 2]] * mat[[1, 0]] - mat[[0, 0]] * mat[[1, 2]]) * inv_det;

    inv[[2, 0]] = (mat[[1, 0]] * mat[[2, 1]] - mat[[1, 1]] * mat[[2, 0]]) * inv_det;
    inv[[2, 1]] = (mat[[0, 1]] * mat[[2, 0]] - mat[[0, 0]] * mat[[2, 1]]) * inv_det;
    inv[[2, 2]] = (mat[[0, 0]] * mat[[1, 1]] - mat[[0, 1]] * mat[[1, 0]]) * inv_det;

    inv
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;
    use ndarray::Array2;

    #[test]
    fn test_cutoff_basic() {
        let cutoff = Cutoff::default();
        assert_eq!(cutoff.radius, 10.0);
        assert_eq!(cutoff.kind, CutoffType::Shifted);
        assert_eq!(cutoff.taper_radius, None);

        let shifted = Cutoff::new(8.0, CutoffType::Shifted);
        assert_eq!(shifted.radius, 8.0);
        assert_eq!(shifted.kind, CutoffType::Shifted);

        let tapered = Cutoff::with_taper(10.0, 8.0);
        assert_eq!(tapered.radius, 10.0);
        assert_eq!(tapered.kind, CutoffType::Tapered);
        assert_eq!(tapered.taper_radius, Some(8.0));
    }

    #[test]
    fn test_cutoff_evaluate() {
        let cutoff = Cutoff::new(2.0, CutoffType::Shifted);
        assert_eq!(cutoff.evaluate(0.0), 1.0);
        assert_eq!(cutoff.evaluate(1.0), 1.0);
        assert_eq!(cutoff.evaluate(2.0), 0.0);
        assert_eq!(cutoff.evaluate(3.0), 0.0);

        let smooth = Cutoff::new(2.0, CutoffType::Smooth);
        assert!((smooth.evaluate(0.0) - 1.0).abs() < 1e-12);
        assert!(smooth.evaluate(1.0) > 0.0);
        assert_eq!(smooth.evaluate(2.0), 0.0);
    }

    #[test]
    fn test_cutoff_derivative() {
        let shifted = Cutoff::new(2.0, CutoffType::Shifted);
        assert_eq!(shifted.derivative(0.0), 0.0);
        assert_eq!(shifted.derivative(1.0), 0.0);
        assert_eq!(shifted.derivative(2.0), 0.0);

        let smooth = Cutoff::new(2.0, CutoffType::Smooth);
        assert_eq!(smooth.derivative(0.0), 0.0);
        assert!(smooth.derivative(1.0) < 0.0);
        assert_eq!(smooth.derivative(2.0), 0.0);
    }

    #[test]
    fn test_tapered_cutoff() {
        let tapered = Cutoff::with_taper(2.0, 1.5);

        assert_eq!(tapered.evaluate(0.0), 1.0);
        assert_eq!(tapered.evaluate(1.5), 1.0);
        assert!(tapered.evaluate(1.75) < 1.0);
        assert_eq!(tapered.evaluate(2.0), 0.0);

        assert_eq!(tapered.derivative(0.0), 0.0);
        assert_eq!(tapered.derivative(1.5), 0.0);
        assert!(tapered.derivative(1.75) < 0.0);
        assert_eq!(tapered.derivative(2.0), 0.0);
    }

    //========================================================================
    // Lattice Point Generation Tests
    //========================================================================

    #[test]
    fn test_get_translations_cubic() {
        // Simple cubic lattice with 5 Å lattice constant
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        // Need translations for 8 Å cutoff
        let rep = get_translations(lattice.view(), 8.0);

        // For cubic lattice with a=5, cutoff=8: need 2 repetitions (2*5=10 > 8)
        assert_eq!(rep, [2, 2, 2]);
    }

    #[test]
    fn test_crossproduct() {
        let a = [1.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0];
        let mut c = [0.0; 3];

        crossproduct(&a, &b, &mut c);

        assert!((c[0] - 0.0).abs() < 1e-10);
        assert!((c[1] - 0.0).abs() < 1e-10);
        assert!((c[2] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_matinv_3x3_cubic() {
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        let inv = matinv_3x3(lattice.view());

        // Inverse of diagonal matrix should have 1/5 on diagonal
        assert!((inv[[0, 0]] - 0.2).abs() < 1e-10);
        assert!((inv[[1, 1]] - 0.2).abs() < 1e-10);
        assert!((inv[[2, 2]] - 0.2).abs() < 1e-10);
        assert!((inv[[0, 1]] - 0.0).abs() < 1e-10);
        assert!((inv[[1, 0]] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_shift_back_abc() {
        // Test values wrap correctly to [0, 1)
        assert!((shift_back_abc(0.0) - 0.0).abs() < 1e-10);
        assert!((shift_back_abc(0.5) - 0.5).abs() < 1e-10);
        assert!((shift_back_abc(1.0) - 0.0).abs() < 1e-10);
        assert!((shift_back_abc(1.5) - 0.5).abs() < 1e-10);
        assert!((shift_back_abc(-0.5) - 0.5).abs() < 1e-10);
        assert!((shift_back_abc(-1.0) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_get_lattice_points_origin() {
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        let rep = [1, 1, 1];
        let points = get_lattice_points_rep_3d(lattice.view(), &rep, true).unwrap();

        // With rep = [1,1,1], we have (2*1+1)^3 = 27 points including origin
        assert_eq!(points.shape()[1], 27);

        // Check that origin is present
        let mut found_origin = false;
        for i in 0..points.shape()[1] {
            if points[[0, i]].abs() < 1e-10
                && points[[1, i]].abs() < 1e-10
                && points[[2, i]].abs() < 1e-10
            {
                found_origin = true;
                break;
            }
        }
        assert!(found_origin, "Origin should be in lattice points");
    }

    #[test]
    fn test_get_lattice_points_no_origin() {
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        let rep = [1, 1, 1];
        let points = get_lattice_points_rep_3d(lattice.view(), &rep, false).unwrap();

        // With rep = [1,1,1], no origin: 27 - 1 = 26 points
        assert_eq!(points.shape()[1], 26);

        // Check that origin is NOT present
        let mut found_origin = false;
        for i in 0..points.shape()[1] {
            if points[[0, i]].abs() < 1e-10
                && points[[1, i]].abs() < 1e-10
                && points[[2, i]].abs() < 1e-10
            {
                found_origin = true;
                break;
            }
        }
        assert!(!found_origin, "Origin should NOT be in lattice points");
    }

    #[test]
    fn test_get_lattice_points_cutoff_non_periodic() {
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        let periodic = [false, false, false];
        let points = get_lattice_points_cutoff(&periodic, lattice.view(), 10.0).unwrap();

        // Non-periodic should return just origin
        assert_eq!(points.shape()[1], 1);
        assert!((points[[0, 0]] - 0.0).abs() < 1e-10);
        assert!((points[[1, 0]] - 0.0).abs() < 1e-10);
        assert!((points[[2, 0]] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_get_lattice_points_cutoff_periodic() {
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        let periodic = [true, true, true];
        let points = get_lattice_points_cutoff(&periodic, lattice.view(), 8.0).unwrap();

        // Should have multiple points
        assert!(points.shape()[1] > 1);
    }

    #[test]
    fn lattice_translations_respect_periodic_dimensions() {
        let lattice = Lattice::new(Matrix3::new(5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0));

        let molecule =
            lattice_translations_for_periodic_lattice(&lattice, PeriodicBoundary::None, 8.0)
                .unwrap();
        let chain =
            lattice_translations_for_periodic_lattice(&lattice, PeriodicBoundary::Chain, 8.0)
                .unwrap();
        let slab = lattice_translations_for_periodic_lattice(&lattice, PeriodicBoundary::Slab, 8.0)
            .unwrap();
        let bulk = lattice_translations_for_periodic_lattice(&lattice, PeriodicBoundary::Bulk, 8.0)
            .unwrap();

        assert_eq!(molecule.len(), 1);
        assert_eq!(chain.len(), 5);
        assert_eq!(slab.len(), 25);
        assert_eq!(bulk.len(), 125);
    }

    #[test]
    fn test_wrap_to_central_cell() {
        let lattice =
            Array2::from_shape_vec((3, 3), vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0])
                .unwrap();

        let periodic = [true, true, true];

        // Create coordinates outside central cell
        let mut xyz = Array2::zeros((3, 2));
        xyz[[0, 0]] = 7.0; // Should wrap to 2.0
        xyz[[1, 0]] = -3.0; // Should wrap to 2.0
        xyz[[2, 0]] = 5.0; // Should wrap to 0.0
        xyz[[0, 1]] = 0.0;
        xyz[[1, 1]] = 0.0;
        xyz[[2, 1]] = 0.0;

        wrap_to_central_cell(&mut xyz, lattice.view(), &periodic);

        assert!((xyz[[0, 0]] - 2.0).abs() < 1e-10);
        assert!((xyz[[1, 0]] - 2.0).abs() < 1e-10);
        assert!((xyz[[2, 0]] - 0.0).abs() < 1e-10);
    }
}
