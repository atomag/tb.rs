//! PySCF/libcint source pair: `pyscf/df/grad/rhf.py::get_j` calls
//! `int3c2e_ip1`; libcint generates that derivative from one 3-center
//! recurrence rather than four shifted value-integral builds.

use integral::engine::deriv::{accumulate_center_derivative, AxisDeriv};
use integral::engine::os_eri::{
    coulomb_shell_into, int3c2e_ip_batch4_into_scratch, EriBatch4Scratch, ShellRef,
};
use integral::math::am::n_cart;

#[derive(Clone)]
struct Shell {
    center: [f64; 3],
    l: usize,
    exps: Vec<f64>,
    coeffs: Vec<f64>,
}

impl Shell {
    fn view(&self) -> ShellRef<'_> {
        ShellRef {
            center: self.center,
            l: self.l,
            exps: &self.exps,
            coeffs: &self.coeffs,
        }
    }

    fn shifted(&self, l: usize, coeffs: Vec<f64>) -> Self {
        Self {
            center: self.center,
            l,
            exps: self.exps.clone(),
            coeffs,
        }
    }
}

fn reference(a: &Shell, b: &Shell, p: &Shell, d: &Shell, pos: usize) -> Vec<f64> {
    let shell = if pos == 0 { a } else { b };
    let weighted = shell
        .coeffs
        .iter()
        .zip(&shell.exps)
        .map(|(&c, &e)| 2.0 * e * c)
        .collect();
    let raised = shell.shifted(shell.l + 1, weighted);
    let quartet = if pos == 0 {
        [raised.view(), b.view(), p.view(), d.view()]
    } else {
        [a.view(), raised.view(), p.view(), d.view()]
    };
    let mut up = vec![0.0; quartet.iter().map(|s| n_cart(s.l)).product()];
    coulomb_shell_into(quartet[0], quartet[1], quartet[2], quartet[3], &mut up);

    let down = (shell.l > 0).then(|| {
        let lowered = shell.shifted(shell.l - 1, shell.coeffs.clone());
        let quartet = if pos == 0 {
            [lowered.view(), b.view(), p.view(), d.view()]
        } else {
            [a.view(), lowered.view(), p.view(), d.view()]
        };
        let mut values = vec![0.0; quartet.iter().map(|s| n_cart(s.l)).product()];
        coulomb_shell_into(quartet[0], quartet[1], quartet[2], quartet[3], &mut values);
        values
    });

    let dims = [n_cart(a.l), n_cart(b.l), n_cart(p.l), 1];
    let n = dims.iter().product::<usize>();
    let (outer, inner) = if pos == 0 {
        (1, dims[1] * dims[2])
    } else {
        (dims[0], dims[2])
    };
    let mut out = vec![0.0; 3 * n];
    for axis in 0..3 {
        accumulate_center_derivative(
            AxisDeriv {
                l: shell.l,
                cart_axis: axis,
                outer,
                inner,
            },
            1.0,
            &up,
            down.as_deref(),
            &mut out[axis * n..(axis + 1) * n],
        );
    }
    out
}

#[test]
fn fused_ip_matches_shifted_value_integrals() {
    let a = Shell {
        center: [0.1, -0.2, 0.3],
        l: 1,
        exps: vec![1.3, 0.45],
        coeffs: vec![0.7, -0.2],
    };
    let b = Shell {
        center: [-0.6, 0.4, -0.1],
        l: 1,
        exps: vec![0.9, 0.3],
        coeffs: vec![0.8, 0.25],
    };
    let aux: [Shell; 4] = std::array::from_fn(|lane| Shell {
        center: [0.2 * lane as f64, -0.1 * lane as f64, 0.5],
        l: 1,
        exps: vec![0.75 + 0.08 * lane as f64],
        coeffs: vec![1.0],
    });
    let dummy: [Shell; 4] = std::array::from_fn(|lane| Shell {
        center: aux[lane].center,
        l: 0,
        exps: vec![0.0],
        coeffs: vec![1.0],
    });
    let quartets =
        std::array::from_fn(|lane| [a.view(), b.view(), aux[lane].view(), dummy[lane].view()]);
    let n = n_cart(a.l) * n_cart(b.l) * n_cart(aux[0].l);
    let mut ga: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; 3 * n]);
    let mut gb: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; 3 * n]);
    let mut scratch = EriBatch4Scratch::default();
    {
        let [a0, a1, a2, a3] = &mut ga;
        let [b0, b1, b2, b3] = &mut gb;
        let mut out_a = [
            a0.as_mut_slice(),
            a1.as_mut_slice(),
            a2.as_mut_slice(),
            a3.as_mut_slice(),
        ];
        let mut out_b = [
            b0.as_mut_slice(),
            b1.as_mut_slice(),
            b2.as_mut_slice(),
            b3.as_mut_slice(),
        ];
        assert!(int3c2e_ip_batch4_into_scratch(
            &mut scratch,
            &quartets,
            &mut out_a,
            &mut out_b,
        ));
    }

    for lane in 0..4 {
        for (got, expected) in [
            (&ga[lane], reference(&a, &b, &aux[lane], &dummy[lane], 0)),
            (&gb[lane], reference(&a, &b, &aux[lane], &dummy[lane], 1)),
        ] {
            let worst = got
                .iter()
                .zip(expected)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(worst < 2e-11, "lane {lane} fused ip error: {worst:.3e}");
        }
    }
}
