// SPDX-License-Identifier: LGPL-3.0-or-later
//! Owned q-vSZP basis data; geometry-dependent preparation stays in `tb`.
use mctc::env::Real;

/// Standalone q-vSZP coefficient-scaling parameters from `ref/qvSZP`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QvszpStandaloneScalingParameters {
    pub sqrt_cn: Real,
    pub charge_squared: Real,
    pub cn_charge: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpPrimitive {
    pub exponent: Real,
    pub coefficient: Real,
    pub charge_coefficient: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpShell {
    pub angular: usize,
    pub primitives: Vec<QvszpPrimitive>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpElementBasis {
    pub atomic_number: usize,
    pub scaling: QvszpStandaloneScalingParameters,
    pub shells: Vec<QvszpShell>,
}

#[cfg(test)]
mod tests {
    use crate::data::qvszp_basis_data::{basis_elements, BASIS_PRIMITIVES, BASIS_SHELLS, MAX_ELEM};

    #[test]
    fn canonical_basis_has_complete_ordered_finite_data() {
        let elements = basis_elements();
        assert_eq!(elements.len(), MAX_ELEM);
        assert_eq!(elements.iter().map(|e| e.shells.len()).sum::<usize>(), BASIS_SHELLS);
        assert_eq!(elements.iter().flat_map(|e| &e.shells).map(|s| s.primitives.len()).sum::<usize>(), BASIS_PRIMITIVES);
        for (index, element) in elements.iter().enumerate() {
            assert_eq!(element.atomic_number, index + 1);
            assert!(!element.shells.is_empty());
            let scaling = element.scaling;
            assert!([scaling.sqrt_cn, scaling.charge_squared, scaling.cn_charge].iter().all(|v| v.is_finite()));
            for shell in &element.shells {
                assert!(!shell.primitives.is_empty());
                for primitive in &shell.primitives {
                    assert!(primitive.exponent.is_finite() && primitive.exponent > 0.0);
                    assert!(primitive.coefficient.is_finite());
                    assert!(primitive.charge_coefficient.is_finite());
                }
            }
        }
    }
}
