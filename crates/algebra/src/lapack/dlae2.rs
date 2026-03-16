use crate::Real;

#[allow(dead_code)]
pub(crate) fn dlae2(a: Real, b: Real, c: Real) -> (Real, Real) {
    let one = 1.0;
    let two: Real = 2.0;
    let zero = 0.0;
    let half = 0.5;

    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab {
        adf * (one + (ab / adf).powi(2)).sqrt()
    } else if adf < ab {
        ab * (one + (adf / ab).powi(2)).sqrt()
    } else {
        ab * two.sqrt()
    };
    if sm < zero {
        let rt1 = half * (sm - rt);
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2)
    } else if sm > zero {
        let rt1 = half * (sm + rt);
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2)
    } else {
        (half * rt, -half * rt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlae2_matches_simple_symmetric_case() {
        let (rt1, rt2) = dlae2(3.0, 1.0, 2.0);
        assert!((rt1 - 3.618033988749895).abs() < 1e-14);
        assert!((rt2 - 1.381966011250105).abs() < 1e-14);
    }

    #[test]
    fn test_dlae2_handles_zero_trace() {
        let (rt1, rt2) = dlae2(1.0, 0.0, -1.0);
        assert_eq!(rt1, 1.0);
        assert_eq!(rt2, -1.0);
    }
}
