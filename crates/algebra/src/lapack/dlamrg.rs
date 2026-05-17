//! DLAMRG: merge two sorted sets into a single sorted index list.
//!
//! Translated from LAPACK's `dlamrg.f`.

use crate::Real;

#[allow(clippy::many_single_char_names)]
pub(crate) fn dlamrg(
    n1: usize,
    n2: usize,
    a: &[Real],
    dtrd1: isize,
    dtrd2: isize,
    index: &mut [usize],
) {
    let mut n1sv = n1 as isize;
    let mut n2sv = n2 as isize;
    let mut ind1;
    let mut ind2;
    let mut i = 0usize;

    if dtrd1 > 0 {
        ind1 = 1;
    } else {
        ind1 = n1 as isize;
    }
    if dtrd2 > 0 {
        ind2 = (1 + n1) as isize;
    } else {
        ind2 = (n1 + n2) as isize;
    }

    // while ( (N1SV > 0) & (N2SV > 0) )
    while n1sv > 0 && n2sv > 0 {
        if a[(ind1 - 1) as usize] <= a[(ind2 - 1) as usize] {
            index[i] = ind1 as usize;
            i += 1;
            ind1 += dtrd1;
            n1sv -= 1;
        } else {
            index[i] = ind2 as usize;
            i += 1;
            ind2 += dtrd2;
            n2sv -= 1;
        }
    }

    if n1sv == 0 {
        while n2sv > 0 {
            index[i] = ind2 as usize;
            i += 1;
            ind2 += dtrd2;
            n2sv -= 1;
        }
    } else {
        // N2SV == 0
        while n1sv > 0 {
            index[i] = ind1 as usize;
            i += 1;
            ind1 += dtrd1;
            n1sv -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::dlamrg;

    #[test]
    fn dlamrg_merges_two_ascending_segments() {
        let a = [1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
        let mut index = [0usize; 6];
        dlamrg(3, 3, &a, 1, 1, &mut index);
        assert_eq!(index, [1, 4, 2, 5, 3, 6]);
    }

    #[test]
    fn dlamrg_merges_first_descending_second_ascending() {
        let a = [5.0, 3.0, 1.0, 2.0, 4.0, 6.0];
        let mut index = [0usize; 6];
        dlamrg(3, 3, &a, -1, 1, &mut index);
        assert_eq!(index, [3, 4, 2, 5, 1, 6]);
    }

    #[test]
    fn dlamrg_merges_first_ascending_second_descending() {
        let a = [1.0, 3.0, 5.0, 6.0, 4.0, 2.0];
        let mut index = [0usize; 6];
        dlamrg(3, 3, &a, 1, -1, &mut index);
        assert_eq!(index, [1, 6, 2, 5, 3, 4]);
    }

    #[test]
    fn dlamrg_merges_two_descending_segments() {
        let a = [9.0, 5.0, 1.0, 8.0, 4.0];
        let mut index = [0usize; 5];
        dlamrg(3, 2, &a, -1, -1, &mut index);
        assert_eq!(index, [3, 5, 2, 4, 1]);
    }
}
