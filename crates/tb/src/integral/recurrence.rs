#[cfg(all(test, feature = "fixtures"))]
use mctc::env::Real;
pub use ::integral::tblite::recurrence::form_product_gxtb_ordered;

#[cfg(all(test, feature = "fixtures"))]
mod tests {
    use super::*;
    use ::integral::tblite::recurrence::form_product;

    #[test]
    fn released_gxtb_f_derivative_form_product_matches_x86_boundary() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/gxtb/pbc_o12/ce2o3_a_type/released_f_derivative_form_product.json"
        ))
        .expect("parse released f-derivative form-product fixture");
        assert_eq!(
            fixture["provenance"]["binary_sha256"],
            "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
        );

        let values = |key: &str| -> Vec<Real> {
            fixture["call"][key]
                .as_array()
                .expect("captured form-product array")
                .iter()
                .map(|value| value.as_f64().expect("captured form-product real"))
                .collect()
        };
        let left = values("left_coefficients");
        let right = values("right_coefficients");
        let expected = values("output_after");
        let mut actual = [0.0; 9];
        form_product_gxtb_ordered(
            &left,
            &right,
            fixture["call"]["left_degree"]
                .as_u64()
                .expect("left degree") as usize,
            fixture["call"]["right_degree"]
                .as_u64()
                .expect("right degree") as usize,
            &mut actual,
        );

        for (index, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() <= 5.0e-12,
                "released g-xTB form product d[{index}]: actual={actual}, expected={expected}"
            );
        }

        let mut tblite_source = [0.0; 9];
        form_product(&left, &right, 4, 3, &mut tblite_source);
        assert!(
            (tblite_source[5] - expected[5]).abs() > 1.0,
            "the released-binary convention must remain distinct from ref/tblite d(6)=d(5)+..."
        );
    }
}
