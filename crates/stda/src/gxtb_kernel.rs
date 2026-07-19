//! Source-derived finite-molecule g-xTB TDA response kernel.
//!
//! Production wiring is gated on complete response-owner coverage. This module
//! starts with the shell-resolved symmetrized Mulliken MO-pair descriptor used
//! by the paper MFX response (g-xTB SI Eq. 153).

use mctc::env::Real;
use ndarray::{Array2, Array3};

use tb::error::{Error, Result};

/// Build symmetrized shell Mulliken descriptors for two MO subspaces.
///
/// For left orbitals `p` and right orbitals `q`, this returns
///
/// `q[p,q,s] = sum(mu in s) { C(mu,p) (S Cq)(mu) + C(mu,q) (S Cp)(mu) }`.
///
/// Source: rendered `papers/gxtb-supporting-information.pdf`, PDF page 77,
/// Eq. 153. Projecting its four symmetric AO Fock terms onto MO pairs groups
/// the two left/right overlap populations into this shell descriptor. The
/// independent dense Eq. 153 projection test below pins that reduction before
/// it is used by the response operator.
pub(crate) fn shell_pair_descriptors(
    left: &Array2<Real>,
    right: &Array2<Real>,
    overlap: &Array2<Real>,
    ao_to_shell: &[usize],
    nsh: usize,
) -> Result<Array3<Real>> {
    let nao = left.nrows();
    if nao == 0 || left.ncols() == 0 || right.ncols() == 0 || nsh == 0 {
        return Err(Error::InvalidInput(
            "g-xTB response descriptors require non-empty AO, MO, and shell spaces".to_string(),
        ));
    }
    if right.nrows() != nao || overlap.dim() != (nao, nao) || ao_to_shell.len() != nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB response descriptor dimensions disagree: left={:?}, right={:?}, overlap={:?}, ao-shell map={}, expected AO dimension {nao}",
            left.dim(),
            right.dim(),
            overlap.dim(),
            ao_to_shell.len(),
        )));
    }
    if let Some((ao, &shell)) = ao_to_shell
        .iter()
        .enumerate()
        .find(|(_, shell)| **shell >= nsh)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB response AO {ao} maps to shell {shell}, outside 0..{nsh}"
        )));
    }
    if left.iter().chain(right.iter()).chain(overlap.iter()).any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB response descriptor inputs must be finite".to_string(),
        ));
    }

    let overlap_left = overlap.dot(left);
    let overlap_right = overlap.dot(right);
    let mut values = Array3::zeros((left.ncols(), right.ncols(), nsh));
    for mu in 0..nao {
        let shell = ao_to_shell[mu];
        for p in 0..left.ncols() {
            let left_mu_p = left[[mu, p]];
            let overlap_left_mu_p = overlap_left[[mu, p]];
            for q in 0..right.ncols() {
                values[[p, q, shell]] += left_mu_p * overlap_right[[mu, q]]
                    + right[[mu, q]] * overlap_left_mu_p;
            }
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use ndarray::{array, s, Array2, Array3};

    use super::shell_pair_descriptors;

    const TOL: f64 = 2.0e-13;

    fn assert_array3_close(actual: &Array3<f64>, expected: &Array3<f64>) {
        assert_eq!(actual.dim(), expected.dim());
        let max_error = actual
            .iter()
            .zip(expected.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_error <= TOL,
            "shell descriptor max error {max_error:.3e} exceeds {TOL:.3e}\nactual={actual:?}\nexpected={expected:?}"
        );
    }

    fn explicit_shell_pair_descriptors(
        left: &Array2<f64>,
        right: &Array2<f64>,
        overlap: &Array2<f64>,
        ao_to_shell: &[usize],
        nsh: usize,
    ) -> Array3<f64> {
        let mut values = Array3::zeros((left.ncols(), right.ncols(), nsh));
        for p in 0..left.ncols() {
            for q in 0..right.ncols() {
                for mu in 0..left.nrows() {
                    let shell = ao_to_shell[mu];
                    for nu in 0..left.nrows() {
                        values[[p, q, shell]] += overlap[[mu, nu]]
                            * (left[[mu, p]] * right[[nu, q]]
                                + right[[mu, q]] * left[[nu, p]]);
                    }
                }
            }
        }
        values
    }

    fn fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>, Vec<usize>) {
        let overlap = array![
            [1.00, 0.08, -0.03, 0.02],
            [0.08, 1.10, 0.05, -0.01],
            [-0.03, 0.05, 0.95, 0.07],
            [0.02, -0.01, 0.07, 1.05],
        ];
        let left = array![[0.7, -0.2], [0.1, 0.8], [-0.5, 0.3], [0.4, 0.1]];
        let right = array![[0.2, 0.6], [-0.7, 0.2], [0.4, -0.1], [0.3, 0.5]];
        (overlap, left, right, vec![0, 0, 1, 2])
    }

    #[test]
    fn shell_pair_descriptors_match_the_explicit_ao_definition_and_conserve_overlap() {
        let (overlap, left, right, ao_to_shell) = fixture();
        let actual =
            shell_pair_descriptors(&left, &right, &overlap, &ao_to_shell, 3).unwrap();
        let expected =
            explicit_shell_pair_descriptors(&left, &right, &overlap, &ao_to_shell, 3);
        assert_array3_close(&actual, &expected);

        let overlap_pairs = left.t().dot(&overlap).dot(&right);
        for p in 0..left.ncols() {
            for q in 0..right.ncols() {
                let shell_sum = actual.slice(s![p, q, ..]).sum();
                assert!((shell_sum - 2.0 * overlap_pairs[[p, q]]).abs() <= TOL);
            }
        }
    }

    #[test]
    fn shell_pair_descriptors_are_symmetric_and_gauge_covariant() {
        let (overlap, left, right, ao_to_shell) = fixture();
        let square = shell_pair_descriptors(&left, &left, &overlap, &ao_to_shell, 3).unwrap();
        for p in 0..left.ncols() {
            for q in 0..left.ncols() {
                for shell in 0..3 {
                    assert!((square[[p, q, shell]] - square[[q, p, shell]]).abs() <= TOL);
                }
            }
        }

        let left_rotation = array![[0.8, -0.6], [0.6, 0.8]];
        let right_rotation = array![[0.6, -0.8], [0.8, 0.6]];
        let original =
            shell_pair_descriptors(&left, &right, &overlap, &ao_to_shell, 3).unwrap();
        let rotated = shell_pair_descriptors(
            &left.dot(&left_rotation),
            &right.dot(&right_rotation),
            &overlap,
            &ao_to_shell,
            3,
        )
        .unwrap();

        let mut expected = Array3::zeros(rotated.dim());
        for shell in 0..3 {
            let shell_values: Array2<f64> = original.slice(s![.., .., shell]).to_owned();
            let transformed: Array2<f64> = left_rotation
                .t()
                .dot(&shell_values)
                .dot(&right_rotation);
            expected.slice_mut(s![.., .., shell]).assign(&transformed);
        }
        assert_array3_close(&rotated, &expected);
    }
}
