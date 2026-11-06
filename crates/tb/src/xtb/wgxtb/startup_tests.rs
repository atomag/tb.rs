use super::*;

#[test]
fn fused_kernel_preserves_all_quartet_multiplicities() {
    for n in 1..=8 {
        let np = n * (n + 1) / 2;
        let nq = np * (np + 1) / 2;
        let full: Vec<_> = (0..nq)
            .map(|i| ((i * 17 % 71) as f64 - 35.0) / 73.0)
            .collect();
        let exchange: Vec<_> = (0..nq)
            .map(|i| ((i * 13 % 43) as f64 - 21.0) / 47.0)
            .collect();
        let mut g = vec![0.0; nq];
        for a in 0..n {
            for b in 0..=a {
                for c in 0..n {
                    for d in 0..=c {
                        let ab = ao_pair_idx(a, b);
                        let cd = ao_pair_idx(c, d);
                        if cd > ab {
                            continue;
                        }
                        let i = ao_pair_idx(ab, cd);
                        add_kernel_quartet(&mut g, 0, [a, b, c, d], full[i], -0.25 * exchange[i]);
                    }
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        let idx = |a, b, c, d| ao_pair_idx(ao_pair_idx(a, b), ao_pair_idx(c, d));
                        let expected = full[idx(a, b, c, d)]
                            - 0.25 * (exchange[idx(a, c, b, d)] + exchange[idx(a, d, b, c)]);
                        assert!(
                            (g[idx(a, b, c, d)] - expected).abs() < 5e-16,
                            "n={n} {a}{b}{c}{d}"
                        );
                    }
                }
            }
        }
    }
}

fn enlarged() -> EnlargedGaussianBasis {
    use mctc::io::Element;
    let structure = mctc::Structure::new(
        vec![Element::O, Element::H, Element::H, Element::ZN],
        vec![
            [0., 0., 0.].into(),
            [1.43, 0., 1.11].into(),
            [-1.43, 0., 1.11].into(),
            [12., 0., 0.].into(),
        ],
    )
    .unwrap();
    let native = crate::xtb::Gxtb::default().prepare(structure).unwrap();
    let mut basis = EnlargedGaussianBasis::from_native(&native, &[1.0], 86, Some(0.3)).unwrap();
    let streamed =
        EnlargedGaussianBasis::from_native_storage(&native, &[1.0], 86, Some(0.3), false).unwrap();
    assert!(streamed.eri.is_empty());
    assert_eq!(basis.eri_lr, streamed.eri_lr);
    basis.eri_source = streamed.eri_source;
    basis
}

#[test]
fn streamed_integrals_preserve_screening_orientation_and_symmetry() {
    let basis = enlarged();
    let n = basis.overlap.nrows();
    let source = basis.eri_source.as_ref().unwrap();
    let mut rows = vec![false; n * (n + 1) / 2];
    source
        .for_each_block(|indices, values| {
            for (r, &p) in indices.iter().enumerate() {
                rows[p] = true;
                for mu in 0..n {
                    for nu in 0..n {
                        let expected = basis.eri[ao_pair_idx(p, ao_pair_idx(mu, nu))];
                        assert_eq!(
                            values[(mu * indices.len() + r) * n + nu],
                            expected,
                            "pair={p} mu={mu} nu={nu}"
                        );
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    for (p, &present) in rows.iter().enumerate() {
        if !present {
            for q in 0..rows.len() {
                assert_eq!(basis.eri[ao_pair_idx(p, q)], 0.0);
            }
        }
    }
}

impl EriSource {
    pub(crate) fn test_fixture() -> (std::sync::Arc<Self>, Vec<f64>, usize) {
        let basis = enlarged();
        (basis.eri_source.unwrap(), basis.eri, basis.overlap.nrows())
    }
}
