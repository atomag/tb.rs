use crate::Real;

use super::support::{disnan, dlassq, lsame};

pub(crate) fn dlanst(norm: char, n: usize, d: &[Real], e: &[Real]) -> Real {
    const ONE: Real = 1.0;
    const ZERO: Real = 0.0;

    let mut anorm = ZERO;
    if n == 0 {
        return anorm;
    }

    if lsame(norm, 'M') {
        anorm = d[n - 1].abs();
        for i in 0..n.saturating_sub(1) {
            let sum = d[i].abs();
            if anorm < sum || disnan(sum) {
                anorm = sum;
            }
            let sum = e[i].abs();
            if anorm < sum || disnan(sum) {
                anorm = sum;
            }
        }
    } else if lsame(norm, 'O') || norm == '1' || lsame(norm, 'I') {
        if n == 1 {
            anorm = d[0].abs();
        } else {
            anorm = d[0].abs() + e[0].abs();
            let sum = e[n - 2].abs() + d[n - 1].abs();
            if anorm < sum || disnan(sum) {
                anorm = sum;
            }
            for i in 1..n - 1 {
                let sum = d[i].abs() + e[i].abs() + e[i - 1].abs();
                if anorm < sum || disnan(sum) {
                    anorm = sum;
                }
            }
        }
    } else if lsame(norm, 'F') || lsame(norm, 'E') {
        let mut scale = ZERO;
        let mut sum = ONE;
        if n > 1 {
            dlassq(n - 1, e, 1, &mut scale, &mut sum)
                .expect("DLASSQ over tridiagonal off-diagonal");
            sum *= 2.0;
        }
        dlassq(n, d, 1, &mut scale, &mut sum).expect("DLASSQ over tridiagonal diagonal");
        anorm = scale * sum.sqrt();
    }
    anorm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlanst_max_norm() {
        let d = [1.0, -5.0, 3.0];
        let e = [2.0, -4.0];
        assert_eq!(dlanst('M', 3, &d, &e), 5.0);
    }

    #[test]
    fn test_dlanst_one_norm() {
        let d = [1.0, 2.0, 3.0];
        let e = [4.0, 5.0];
        assert_eq!(dlanst('1', 3, &d, &e), 11.0);
    }

    #[test]
    fn test_dlanst_frobenius_norm() {
        let d = [1.0, 2.0];
        let e = [2.0];
        let norm = dlanst('F', 2, &d, &e);
        assert!((norm - 3.605551275463989).abs() < 1e-12);
    }
}
