//! Cache types for dispersion interactions.
//!
//! Reference: tblite/src/tblite/disp/cache.f90

use mctc::env::Real;
use ndarray::{Array2, Array3, Array4};

/// Reusable data container for dispersion-related calculations.
///
/// This is the base cache type holding the scratch arrays used during
/// dispersion energy/gradient evaluations. The same arrays are reused
/// across SCC iterations to avoid repeated allocation.
#[derive(Debug, Clone, Default)]
pub struct DispersionCache {
    /// Dispersion matrix [mref, nat, mref, nat]
    pub dispmat: Array4<Real>,
    /// Weighted reference vectors [mref, nat, nref]
    pub gwvec: Array3<Real>,
    /// Derivative of weighted references w.r.t. charge [mref, nat, nref]
    pub dgwdq: Array3<Real>,
    /// Potential vectors [mref, nat, nref]
    pub vvec: Array3<Real>,
    /// Coordination numbers for each atom `[nat]`.
    pub cn: Array2<Real>,
    /// Derivative of CN w.r.t. positions [3, nat, nat]
    pub dcndr: Array3<Real>,
    /// Derivative of CN w.r.t. lattice [3, 3, nat]
    pub dcnd_l: Array3<Real>,
}

impl DispersionCache {
    /// Create a new empty dispersion cache
    pub fn new() -> Self {
        Self::default()
    }

    /// Resize the cache to fit a given system size.
    ///
    /// Reallocates all arrays to the required dimensions. Arrays that
    /// change size are reset to zero; existing data is not preserved
    /// (matching the `move_alloc` semantics of the Fortran original).
    pub fn resize(&mut self, natoms: usize, mref: usize, nref: usize) {
        let nat = natoms;
        let m = mref;
        let n = nref;

        self.dispmat = Array4::zeros((m, nat, m, nat));
        self.gwvec = Array3::zeros((m, nat, n));
        self.dgwdq = Array3::zeros((m, nat, n));
        self.vvec = Array3::zeros((m, nat, n));
        self.cn = Array2::zeros((nat, 1));
        self.dcndr = Array3::zeros((3, nat, nat));
        self.dcnd_l = Array3::zeros((3, 3, nat));
    }
}

/// Resize a list of dispersion caches to accommodate `n` entries.
///
/// Each entry in the list is resized to the given system dimensions.
/// If the list is too short it is extended; if too long the excess
/// entries are removed.
pub fn resize(list: &mut Vec<DispersionCache>, n: usize, natoms: usize, mref: usize, nref: usize) {
    list.truncate(n);
    for cache in list.iter_mut() {
        cache.resize(natoms, mref, nref);
    }
    while list.len() < n {
        let mut cache = DispersionCache::new();
        cache.resize(natoms, mref, nref);
        list.push(cache);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dispersion_cache_resize() {
        let mut cache = DispersionCache::new();

        // Resize to a small system
        cache.resize(3, 2, 1);
        assert_eq!(cache.dispmat.shape(), &[2, 3, 2, 3]);
        assert_eq!(cache.gwvec.shape(), &[2, 3, 1]);
        assert_eq!(cache.dgwdq.shape(), &[2, 3, 1]);
        assert_eq!(cache.vvec.shape(), &[2, 3, 1]);
        assert_eq!(cache.cn.shape(), &[3, 1]);
        assert_eq!(cache.dcndr.shape(), &[3, 3, 3]);
        assert_eq!(cache.dcnd_l.shape(), &[3, 3, 3]);

        // Resize to a larger system
        cache.resize(5, 4, 2);
        assert_eq!(cache.dispmat.shape(), &[4, 5, 4, 5]);
        assert_eq!(cache.gwvec.shape(), &[4, 5, 2]);
    }

    #[test]
    fn test_resize_list() {
        let mut list: Vec<DispersionCache> = Vec::new();

        // Grow the list
        resize(&mut list, 3, 4, 2, 1);
        assert_eq!(list.len(), 3);
        for cache in &list {
            assert_eq!(cache.dispmat.shape(), &[2, 4, 2, 4]);
        }

        // Shrink the list
        resize(&mut list, 1, 4, 2, 1);
        assert_eq!(list.len(), 1);

        // Grow again
        resize(&mut list, 2, 4, 2, 1);
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn test_dispersion_cache_clone() {
        let mut cache = DispersionCache::new();
        cache.resize(2, 1, 1);
        let cloned = cache.clone();
        assert_eq!(cloned.dispmat.shape(), cache.dispmat.shape());
    }
}
