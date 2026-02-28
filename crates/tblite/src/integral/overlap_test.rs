#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::type::{BasisSet, Cgto};
    use mctc::io::Structure;
    use mctc::io::Element;
    use ndarray::Array2;
    use nalgebra::Point3;

    #[test]
    fn test_s_s_overlap() {
        // Test case: H-H molecule at various distances
        // Create a simple structure with two H atoms
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Create a minimal basis set with s orbitals
        let basis = BasisSet {
            maxl: 0,
            nsh: 2,
            nao: 2,
            intcut: 1e-10,
            min_alpha: 0.1,
            nsh_id: vec![1, 1],
            nsh_at: vec![1, 1],
            nao_sh: vec![1, 1],
            iao_sh: vec![0, 1],
            ish_at: vec![0, 1],
            sh2type: vec![0, 0],
            ao2at: vec![0, 1],
            ao2sh: vec![0, 1],
            sh2at: vec![0, 1],
            cgtos: vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                }],
            ],
        };

        // Compute overlap matrix
        let overlap = compute_overlap(&basis, &structure, structure.lattice.as_ref()).unwrap();
        assert_eq!(overlap.shape(), (2, 2));
        assert!((overlap[[0, 0]] - 1.0).abs() < 1e-8); // Diagonal should be 1.0
        assert!((overlap[[1, 1]] - 1.0).abs() < 1e-8); // Diagonal should be 1.0
        assert!((overlap[[0, 1]] - overlap[[1, 0]]).abs() < 1e-8); // Matrix should be symmetric
        println!("H-H overlap matrix at 0.74 Å:");
        println!("{}", overlap);
    }

    #[test]
    fn test_screening() {
        // Test integral screening
        let cutoff = 1e-4;
        let alpha1 = 1.0;
        let alpha2 = 1.0;
        let r1 = 1.0; // Should not be screened
        let r2 = 25.0; // Should be screened

        let screen1 = integral_screening(r1, alpha1, alpha2, cutoff);
        let screen2 = integral_screening(r2, alpha1, alpha2, cutoff);

        assert!(screen1, "Integral at r=1.0 should not be screened");
        assert!(!screen2, "Integral at r=5.0 should be screened");
    }
}
