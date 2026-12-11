//! Concrete dispatch for the D4 family. Dispatch stays outside numerical loops.
use super::{D4Model, D4SModel, DispersionModel, RevD4Model};
use crate::d4::{Real, Structure};
use ndarray::{Array2, Array3};

/// A D4-family reference model with explicit, unchanged charge-scaling semantics.
#[derive(Debug)]
pub enum Model {
    /// Standard D4: atom-local CN interpolation and exponential charge scaling.
    D4(D4Model),
    /// D4S: partner-species CN interpolation and exponential charge scaling.
    D4S(D4SModel),
    /// Revised D4: partner-species interpolation and tanh charge scaling.
    D4SRev(RevD4Model),
}

macro_rules! dispatch {
    ($owner:expr, $method:ident $(, $arg:expr)*) => {
        match $owner {
            Model::D4(m) => m.$method($($arg),*),
            Model::D4S(m) => m.$method($($arg),*),
            Model::D4SRev(m) => m.$method($($arg),*),
        }
    };
}

impl Model {
    /// Borrow a standard D4 model; other variants return `None`.
    #[inline]
    pub fn as_standard(&self) -> Option<&D4Model> {
        match self {
            Self::D4(m) => Some(m),
            _ => None,
        }
    }
}
impl From<D4Model> for Model {
    fn from(m: D4Model) -> Self {
        Self::D4(m)
    }
}
impl From<D4SModel> for Model {
    fn from(m: D4SModel) -> Self {
        Self::D4S(m)
    }
}
impl From<RevD4Model> for Model {
    fn from(m: RevD4Model) -> Self {
        Self::D4SRev(m)
    }
}

impl DispersionModel for Model {
    #[inline]
    fn ncoup(&self) -> usize {
        dispatch!(self, ncoup)
    }
    #[inline]
    fn unique_vec(&self) -> &[u8] {
        dispatch!(self, unique_vec)
    }
    #[inline]
    fn rcov(&self) -> &[Real] {
        dispatch!(self, rcov)
    }
    #[inline]
    fn en(&self) -> &[Real] {
        dispatch!(self, en)
    }
    #[inline]
    fn r4r2(&self) -> &[Real] {
        dispatch!(self, r4r2)
    }
    #[inline]
    fn c8_extrapolation_factor(&self, i: usize) -> Real {
        dispatch!(self, c8_extrapolation_factor, i)
    }
    #[inline]
    fn max_reference_count(&self) -> usize {
        dispatch!(self, max_reference_count)
    }
    #[inline]
    fn reference_count(&self, i: usize) -> usize {
        dispatch!(self, reference_count, i)
    }
    #[inline]
    fn reference_c6(&self, i: usize, j: usize, r: usize, s: usize) -> Real {
        dispatch!(self, reference_c6, i, j, r, s)
    }
    #[inline]
    fn reference_polarizability(&self, f: usize, r: usize, i: usize) -> Real {
        dispatch!(self, reference_polarizability, f, r, i)
    }
    #[inline]
    fn fill_reference_weights(
        &self,
        structure: &Structure,
        cn: &[Real],
        q: &[Real],
        weights: &mut Array3<Real>,
        dcn: Option<&mut Array3<Real>>,
        dq: Option<&mut Array3<Real>>,
    ) {
        dispatch!(
            self,
            fill_reference_weights,
            structure,
            cn,
            q,
            weights,
            dcn,
            dq
        )
    }
    #[inline]
    fn fill_atomic_c6(
        &self,
        structure: &Structure,
        weights: &Array3<Real>,
        dcn: Option<&Array3<Real>>,
        dq: Option<&Array3<Real>>,
        c6: &mut Array2<Real>,
        dc6dcn: Option<&mut Array2<Real>>,
        dc6dq: Option<&mut Array2<Real>>,
    ) {
        dispatch!(
            self,
            fill_atomic_c6,
            structure,
            weights,
            dcn,
            dq,
            c6,
            dc6dcn,
            dc6dq
        )
    }
}
