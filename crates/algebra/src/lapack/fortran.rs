use crate::Real;

pub(crate) struct FortranSlice<'a, T> {
    data: &'a [T],
}

impl<'a, T> FortranSlice<'a, T> {
    pub(crate) fn new(data: &'a [T]) -> Self {
        Self { data }
    }

    pub(crate) fn len1(&self) -> usize {
        self.data.len()
    }

    pub(crate) fn get1(&self, index: usize) -> &T {
        debug_assert!(index >= 1 && index <= self.data.len());
        &self.data[index - 1]
    }
}

pub(crate) struct FortranSliceMut<'a, T> {
    data: &'a mut [T],
}

impl<'a, T> FortranSliceMut<'a, T> {
    pub(crate) fn new(data: &'a mut [T]) -> Self {
        Self { data }
    }

    pub(crate) fn len1(&self) -> usize {
        self.data.len()
    }

    pub(crate) fn get1(&self, index: usize) -> &T {
        debug_assert!(index >= 1 && index <= self.data.len());
        &self.data[index - 1]
    }

    pub(crate) fn set1(&mut self, index: usize, value: T) {
        debug_assert!(index >= 1 && index <= self.data.len());
        self.data[index - 1] = value;
    }
}

pub(crate) fn lsame(lhs: char, rhs: char) -> bool {
    lhs.eq_ignore_ascii_case(&rhs)
}

pub(crate) fn dlamch_safe_min() -> Real {
    let one = 1.0_f64;
    let rnd = one;
    let eps = if one != rnd {
        f64::EPSILON
    } else {
        f64::EPSILON * 0.5
    };
    let tinyz = f64::MIN_POSITIVE;
    let small = one / f64::MAX;
    if small >= tinyz {
        small * (one + eps)
    } else {
        tinyz
    }
}

pub(crate) fn dlamch_precision() -> Real {
    let one = 1.0_f64;
    let rnd = one;
    if one != rnd {
        f64::EPSILON
    } else {
        f64::EPSILON * 0.5
    }
}

pub(crate) fn disnan(value: Real) -> bool {
    value.is_nan()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fortran_slice_is_one_based() {
        let values = [10, 20, 30];
        let slice = FortranSlice::new(&values);
        assert_eq!(*slice.get1(1), 10);
        assert_eq!(*slice.get1(3), 30);
        assert_eq!(slice.len1(), 3);
    }

    #[test]
    fn test_fortran_slice_mut_is_one_based() {
        let mut values = [10, 20, 30];
        let mut slice = FortranSliceMut::new(&mut values);
        slice.set1(2, 99);
        assert_eq!(*slice.get1(2), 99);
        assert_eq!(slice.len1(), 3);
    }

    #[test]
    fn test_lsame_matches_ascii_case_rules() {
        assert!(lsame('T', 't'));
        assert!(lsame('l', 'L'));
        assert!(!lsame('T', 'L'));
    }

    #[test]
    fn test_dlamch_values_are_positive() {
        assert!(dlamch_safe_min().is_sign_positive());
        assert!(dlamch_precision().is_sign_positive());
    }
}
