use crate::Real;

#[allow(dead_code)]
pub(crate) fn dlaev2(a: Real, b: Real, c: Real) -> (Real, Real, Real, Real) {
    const ONE: Real = 1.0;
    const TWO: Real = 2.0;
    const ZERO: Real = 0.0;
    const HALF: Real = 0.5;

    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab {
        adf * (ONE + (ab / adf).powi(2)).sqrt()
    } else if adf < ab {
        ab * (ONE + (adf / ab).powi(2)).sqrt()
    } else {
        ab * TWO.sqrt()
    };

    let (rt1, rt2, sgn1) = if sm < ZERO {
        let rt1 = HALF * (sm - rt);
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2, -1_i32)
    } else if sm > ZERO {
        let rt1 = HALF * (sm + rt);
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2, 1_i32)
    } else {
        (HALF * rt, -HALF * rt, 1_i32)
    };

    let (cs, sgn2) = if df >= ZERO {
        (df + rt, 1_i32)
    } else {
        (df - rt, -1_i32)
    };
    let acs = cs.abs();
    let (mut cs1, mut sn1) = if acs > ab {
        let ct = -tb / cs;
        let sn1 = ONE / (ONE + ct * ct).sqrt();
        (ct * sn1, sn1)
    } else if ab == ZERO {
        (ONE, ZERO)
    } else {
        let tn = -cs / tb;
        let cs1 = ONE / (ONE + tn * tn).sqrt();
        (cs1, tn * cs1)
    };

    if sgn1 == sgn2 {
        let tn = cs1;
        cs1 = -sn1;
        sn1 = tn;
    }

    (rt1, rt2, cs1, sn1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlaev2_matches_simple_symmetric_case() {
        let (rt1, rt2, cs1, sn1) = dlaev2(3.0, 1.0, 2.0);
        assert!((rt1 - 3.618033988749895).abs() < 1e-14);
        assert!((rt2 - 1.381966011250105).abs() < 1e-14);
        assert!((cs1 * cs1 + sn1 * sn1 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlaev2_handles_diagonal_case() {
        let (rt1, rt2, cs1, sn1) = dlaev2(5.0, 0.0, 2.0);
        assert_eq!(rt1, 5.0);
        assert_eq!(rt2, 2.0);
        assert_eq!(cs1.abs(), 1.0);
        assert_eq!(sn1, 0.0);
    }
}
