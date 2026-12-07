use atomio::density::{Field, GridSpec, Request};

#[test]
fn grid_and_request_contract() {
    // grid contract
    {
        let spec = GridSpec {
            origin: [1., 2., 3.],
            axes: [[0.5, 0., 0.], [0.1, 0.5, 0.], [0., 0.1, 0.5]],
            shape: [2, 3, 4],
        };
        assert_eq!(spec.len().unwrap(), 24);
        assert_eq!(spec.point(1), [1., 2.1, 3.5]);
        assert_eq!(spec.point(4), [1.1, 2.5, 3.]);
        assert_eq!(spec.point(12), [1.5, 2., 3.]);
        assert!(GridSpec {
            shape: [usize::MAX; 3],
            ..spec
        }
        .len()
        .is_err());
        assert!(GridSpec {
            shape: [0; 3],
            ..spec
        }
        .len()
        .is_err());
        assert!(GridSpec {
            axes: [[1.; 3]; 3],
            ..spec
        }
        .len()
        .is_err());
        assert!(GridSpec {
            origin: [f64::NAN; 3],
            ..spec
        }
        .len()
        .is_err());
    }
    // request dependencies
    {
        let request = Request::for_fields(&[Field::Elf, Field::Laplacian, Field::HessianXy]);
        assert!(request.elf && request.nci && request.hessian);
        assert!(!Request::for_fields(&[Field::Density]).nci);
        assert!(Request::needs_gradients(&[Field::ReducedGradient]));
        assert!(!Request::needs_gradients(&[Field::Density]));
    }
}
