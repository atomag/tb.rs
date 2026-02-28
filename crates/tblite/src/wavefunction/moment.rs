//! Multipole moment calculations
//!
//! Reference: tblite/src/tblite/wavefunction/moment.f90

use mctc::env::Real;
use ndarray::{Array1, Array2};

/// Compute dipole moments
pub fn compute_dipoles(density: &Array2<Real>, dipole_integrals: &[Array2<Real>; 3]) -> [Real; 3] {
    let mut dipole = [0.0; 3];

    for i in 0..3 {
        for mu in 0..density.nrows() {
            for nu in 0..density.ncols() {
                dipole[i] += density[[mu, nu]] * dipole_integrals[i][[mu, nu]];
            }
        }
    }

    dipole
}

/// Compute quadrupole moments
pub fn compute_quadrupoles(
    density: &Array2<Real>,
    quadrupole_integrals: &[Array2<Real>; 6],
) -> [Real; 6] {
    let mut quadrupole = [0.0; 6];

    for i in 0..6 {
        for mu in 0..density.nrows() {
            for nu in 0..density.ncols() {
                quadrupole[i] += density[[mu, nu]] * quadrupole_integrals[i][[mu, nu]];
            }
        }
    }

    quadrupole
}

/// Compute shell populations and shell-resolved multipole tensors from AO matrices.
///
/// This follows the same diagonal Mulliken partitioning used by current
/// `Wavefunction::compute_charges`: diagonal elements of `P*S`, `P*D_i`,
/// and `P*Q_i` are accumulated by shell index.
pub fn compute_shell_multipoles(
    density: &Array2<Real>,
    overlap: &Array2<Real>,
    dipole_integrals: &[Array2<Real>; 3],
    quadrupole_integrals: &[Array2<Real>; 6],
    ao_to_shell: &[usize],
    n_shells: usize,
) -> (Array1<Real>, Array2<Real>, Array2<Real>) {
    let mut shell_population = Array1::zeros(n_shells);
    let mut shell_dipole = Array2::zeros((3, n_shells));
    let mut shell_quadrupole = Array2::zeros((6, n_shells));

    if density.nrows() == 0
        || density.ncols() == 0
        || overlap.nrows() == 0
        || overlap.ncols() == 0
        || density.nrows() != density.ncols()
        || overlap.nrows() != overlap.ncols()
        || density.ncols() != overlap.nrows()
    {
        return (shell_population, shell_dipole, shell_quadrupole);
    }

    let ps = density.dot(overlap);
    let pd = dipole_integrals
        .iter()
        .map(|m| density.dot(m))
        .collect::<Vec<_>>();
    let pq = quadrupole_integrals
        .iter()
        .map(|m| density.dot(m))
        .collect::<Vec<_>>();

    let max_ao = ps.nrows().min(ao_to_shell.len());
    for ao in 0..max_ao {
        let ish = ao_to_shell[ao];
        if ish >= n_shells {
            continue;
        }
        shell_population[ish] += ps[[ao, ao]];
        for i in 0..3 {
            shell_dipole[[i, ish]] += pd[i][[ao, ao]];
        }
        for i in 0..6 {
            shell_quadrupole[[i, ish]] += pq[i][[ao, ao]];
        }
    }

    (shell_population, shell_dipole, shell_quadrupole)
}

/// Build molecular dipole from site charges + intrinsic site dipoles.
///
/// `positions` must be shape `[nsite, 3]`, `dipoles` must be shape `[3, nsite]`.
/// The returned dipole is in Cartesian `(x, y, z)` order.
pub fn get_molecular_dipole_moment(
    charges: &Array1<Real>,
    positions: &Array2<Real>,
    dipoles: &Array2<Real>,
) -> [Real; 3] {
    let nsite = charges.len().min(positions.nrows()).min(dipoles.ncols());
    let mut dipole = [0.0; 3];
    for i in 0..nsite {
        for a in 0..3 {
            dipole[a] += charges[i] * positions[[i, a]] + dipoles[[a, i]];
        }
    }
    dipole
}

/// Build molecular quadrupole from site multipoles.
///
/// Cartesian output order: `(xx, xy, xz, yy, yz, zz)`.
/// `quadrupoles` must be shape `[6, nsite]` in the same component order.
pub fn get_molecular_quadrupole_moment(
    charges: &Array1<Real>,
    positions: &Array2<Real>,
    dipoles: &Array2<Real>,
    quadrupoles: &Array2<Real>,
) -> [Real; 6] {
    let nsite = charges
        .len()
        .min(positions.nrows())
        .min(dipoles.ncols())
        .min(quadrupoles.ncols());
    let mut q = [0.0; 6];
    for i in 0..nsite {
        let x = positions[[i, 0]];
        let y = positions[[i, 1]];
        let z = positions[[i, 2]];
        let dx = dipoles[[0, i]];
        let dy = dipoles[[1, i]];
        let dz = dipoles[[2, i]];
        let c = charges[i];

        q[0] += c * x * x + 2.0 * x * dx + quadrupoles[[0, i]];
        q[1] += c * x * y + x * dy + y * dx + quadrupoles[[1, i]];
        q[2] += c * x * z + x * dz + z * dx + quadrupoles[[2, i]];
        q[3] += c * y * y + 2.0 * y * dy + quadrupoles[[3, i]];
        q[4] += c * y * z + y * dz + z * dy + quadrupoles[[4, i]];
        q[5] += c * z * z + 2.0 * z * dz + quadrupoles[[5, i]];
    }
    q
}
