use crate::Real;

pub(crate) fn dlarra(
    n: usize,
    d: &[Real],
    e: &mut [Real],
    e2: &mut [Real],
    spltol: Real,
    tnrm: Real,
    isplit: &mut [i32],
) -> (usize, i32) {
    const ZERO: Real = 0.0;

    let mut nsplit = 1usize;
    let info = 0_i32;
    if n == 0 {
        return (nsplit, info);
    }

    if spltol < ZERO {
        let tmp1 = spltol.abs() * tnrm;
        for i in 0..n - 1 {
            let eabs = e[i].abs();
            if eabs <= tmp1 {
                e[i] = ZERO;
                e2[i] = ZERO;
                isplit[nsplit - 1] = (i + 1) as i32;
                nsplit += 1;
            }
        }
    } else {
        for i in 0..n - 1 {
            let eabs = e[i].abs();
            if eabs <= spltol * d[i].abs().sqrt() * d[i + 1].abs().sqrt() {
                e[i] = ZERO;
                e2[i] = ZERO;
                isplit[nsplit - 1] = (i + 1) as i32;
                nsplit += 1;
            }
        }
    }
    isplit[nsplit - 1] = n as i32;
    (nsplit, info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarra_splits_small_off_diagonals() {
        let d = [4.0, 9.0, 16.0];
        let mut e = [1e-8, 2.0, 0.0];
        let mut e2 = [1e-16, 4.0, 0.0];
        let mut isplit = [0; 3];
        let (nsplit, info) = dlarra(3, &d, &mut e, &mut e2, 1e-3, 16.0, &mut isplit);
        assert_eq!(info, 0);
        assert_eq!(nsplit, 2);
        assert_eq!(isplit[..nsplit], [1, 3]);
        assert_eq!(e[0], 0.0);
        assert_eq!(e2[0], 0.0);
    }
}
