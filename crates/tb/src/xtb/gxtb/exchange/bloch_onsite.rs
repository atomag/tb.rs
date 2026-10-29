//! Periodic onsite exchange from the existing released scalar contractions.
//! Provenance: kernel/handoff.rs::gxtb_get_kfock_scalar_response_from_prepared_products,
//! captured get_kfock shell-charge response at 0x1bd2412, SI155–159.
//! Local P, SP, SPS are their R=0 blocks, NOT values at k=0.

use super::bloch::{Matrix, Mesh};
use super::*;
use nalgebra::Complex;

pub(super) struct LocalResponse {
    pub energy: f64,
    pub p: Array2<f64>,
    pub a: Array2<f64>,
    pub b: Array2<f64>,
    pub charge: Array1<f64>,
}

fn local_scalar(
    basis: &BasisSet,
    p: &Array2<f64>,
    a: &Array2<f64>,
    b: &Array2<f64>,
    fields: &GxtbOnsiteExchangeCache,
) -> LocalResponse {
    let mut out = LocalResponse {
        energy: 0.0,
        p: Array2::zeros(p.dim()),
        a: Array2::zeros(p.dim()),
        b: Array2::zeros(p.dim()),
        charge: Array1::zeros(basis.nsh),
    };
    let spin = 0.5; // restricted spin-summed density
    for atom in 0..basis.nsh_at.len() {
        let first = basis.ish_at[atom];
        let shells = basis.nsh_at[atom];
        for t in 0..shells {
            let ts = first + t;
            let tr = basis.iao_sh[ts]..basis.iao_sh[ts] + basis.nao_sh[ts];
            for u in 0..shells {
                let us = first + u;
                let ur = basis.iao_sh[us]..basis.iao_sh[us] + basis.nao_sh[us];
                let lambda = fields.charge_scaled_lambda[[t, u, atom]];
                let tp = tr.clone().map(|i| p[[i, i]]).sum::<f64>();
                let up = ur.clone().map(|i| p[[i, i]]).sum::<f64>();
                let ta = tr.clone().map(|i| a[[i, i]]).sum::<f64>();
                let ua = ur.clone().map(|i| a[[i, i]]).sum::<f64>();
                let tb = tr.clone().map(|i| b[[i, i]]).sum::<f64>();
                let ub = ur.clone().map(|i| b[[i, i]]).sum::<f64>();
                let mut coefficient = -spin / 16.0 * (tp * ub + tb * up) - spin / 8.0 * ta * ua;
                for i in tr.clone() {
                    for j in ur.clone() {
                        coefficient -= spin / 8.0 * (a[[i, j]] * a[[i, j]] + p[[i, j]] * b[[i, j]]);
                        out.a[[i, j]] -= spin / 4.0 * lambda * a[[i, j]];
                        out.p[[i, j]] -= spin / 8.0 * lambda * b[[i, j]];
                        out.b[[i, j]] -= spin / 8.0 * lambda * p[[i, j]];
                    }
                }
                out.energy += lambda * coefficient;
                for i in tr.clone() {
                    out.p[[i, i]] -= spin / 16.0 * lambda * ub;
                    out.b[[i, i]] -= spin / 16.0 * lambda * up;
                    out.a[[i, i]] -= spin / 8.0 * lambda * ua;
                }
                for i in ur {
                    out.p[[i, i]] -= spin / 16.0 * lambda * tb;
                    out.b[[i, i]] -= spin / 16.0 * lambda * tp;
                    out.a[[i, i]] -= spin / 8.0 * lambda * ta;
                }
                for q in first..first + shells {
                    out.charge[q] += coefficient * fields.lambda_charge_derivative[[t, u, q]];
                }
            }
            let scale = fields.rotational_same_shell_scale[[t, atom]];
            let mut coefficient = 0.0;
            for i in tr.clone() {
                for j in tr.clone() {
                    coefficient += spin / 2.0 * (a[[i, j]] * a[[j, i]] + p[[i, j]] * b[[i, j]]);
                    out.a[[i, j]] += spin * scale * a[[j, i]];
                    out.p[[i, j]] += spin / 2.0 * scale * b[[i, j]];
                    out.b[[i, j]] += spin / 2.0 * scale * p[[i, j]];
                }
            }
            out.energy += scale * coefficient;
            for q in first..first + shells {
                out.charge[q] +=
                    coefficient * fields.rotational_same_shell_charge_derivative[[t, q]];
            }
        }
    }
    out
}

/// Restricted onsite contribution including its charge response. Real central
/// blocks admit time-reversal states; complex magnetic central blocks require
/// the complex extension of the captured onsite scalar and are rejected.
pub(super) fn evaluate(
    mesh: &Mesh,
    basis: &BasisSet,
    structure: &Structure,
    s: &[Matrix],
    p: &[Matrix],
    charges: ArrayView1<'_, f64>,
) -> Result<(f64, Vec<Matrix>, Array1<f64>)> {
    let a: Vec<_> = s.iter().zip(p).map(|(s, p)| s.dot(p)).collect();
    let b: Vec<_> = a.iter().zip(s).map(|(a, s)| a.dot(s)).collect();
    let real = |values: &[Matrix]| -> Result<Array2<f64>> {
        let block = mesh.image(values, [0; 3])?;
        if block
            .iter()
            .any(|v| v.im.abs() > 1e-11 * (1.0 + v.re.abs()))
        {
            return Err(Error::InvalidInput(format!(
                "periodic onsite exchange requires real central blocks (maximum imaginary component {:e})",
                block.iter().map(|v| v.im.abs()).fold(0.0, f64::max),
            )));
        }
        Ok(block.mapv(|v| v.re))
    };
    let p0 = real(p)?;
    let a0 = real(&a)?;
    let b0 = real(&b)?;
    let fields = gxtb_onsite_exchange_cache_from_shell_charges(structure, basis, charges)?;
    let response = local_scalar(basis, &p0, &a0, &b0, &fields);
    let cp = response.p.t().mapv(|x| Complex::new(x, 0.0));
    let ca = response.a.t().mapv(|x| Complex::new(x, 0.0));
    let cb = response.b.t().mapv(|x| Complex::new(x, 0.0));
    let fock = s
        .iter()
        .map(|s| {
            let raw = &cp + &ca.dot(s) + &s.dot(&cb).dot(s);
            (&raw + &raw.t().mapv(|v| v.conj())) * Complex::new(0.5, 0.0)
        })
        .collect();
    Ok((response.energy, fock, response.charge))
}

/// Explicit derivative with respect to overlap at fixed density and charges.
/// Onsite charge dependence is returned separately by `evaluate` and belongs
/// to the population potential, avoiding double counting that chain rule.
pub(super) fn overlap_response(
    mesh: &Mesh,
    basis: &BasisSet,
    structure: &Structure,
    s: &[Matrix],
    p: &[Matrix],
    charges: ArrayView1<'_, f64>,
) -> Result<Vec<Matrix>> {
    let a: Vec<_> = s.iter().zip(p).map(|(s, p)| s.dot(p)).collect();
    let b: Vec<_> = a.iter().zip(s).map(|(a, s)| a.dot(s)).collect();
    let real = |values: &[Matrix]| -> Result<Array2<f64>> {
        let block = mesh.image(values, [0; 3])?;
        if block
            .iter()
            .any(|v| v.im.abs() > 1e-11 * (1.0 + v.re.abs()))
        {
            return Err(Error::InvalidInput(
                "periodic onsite response requires real central blocks".into(),
            ));
        }
        Ok(block.mapv(|v| v.re))
    };
    let fields = gxtb_onsite_exchange_cache_from_shell_charges(structure, basis, charges)?;
    let response = local_scalar(basis, &real(p)?, &real(&a)?, &real(&b)?, &fields);
    let ca = response.a.t().mapv(|x| Complex::new(x, 0.0));
    let cb = response.b.t().mapv(|x| Complex::new(x, 0.0));
    Ok(s.iter()
        .zip(p)
        .map(|(s, p)| {
            let raw = p.dot(&ca) + p.dot(s).dot(&cb) + cb.dot(s).dot(p);
            (&raw + &raw.t().mapv(|v| v.conj())) * Complex::new(0.5, 0.0)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;
    #[test]
    fn onsite_bloch_scalar_matches_released_charge_response_and_density_derivative() {
        let structure = Structure::new(vec![Element::C], vec![Point3::origin()]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let n = basis.nao;
        let mesh = Mesh::new([3, 1, 1]).unwrap();
        let s: Vec<_> = (0..3)
            .map(|k| {
                Matrix::from_shape_fn((n, n), |(i, j)| {
                    Complex::new(
                        if i == j {
                            1.0
                        } else {
                            0.01 * ((i + j + 1) as f64).cos() * (1.0 + 0.1 * k as f64)
                        },
                        0.0,
                    )
                })
            })
            .collect();
        let p: Vec<_> = (0..3)
            .map(|k| {
                Matrix::from_shape_fn((n, n), |(i, j)| {
                    Complex::new(
                        if i == j {
                            0.6 + 0.01 * k as f64
                        } else {
                            0.02 * ((i + j + 1) as f64).sin()
                        },
                        0.0,
                    )
                })
            })
            .collect();
        let charges = Array1::from_elem(basis.nsh, 0.1);
        let (e, f, q) = evaluate(&mesh, &basis, &structure, &s, &p, charges.view()).unwrap();
        let expected = p
            .iter()
            .zip(&f)
            .map(|(p, f)| {
                p.indexed_iter()
                    .map(|((i, j), x)| (x * f[[j, i]]).re)
                    .sum::<f64>()
            })
            .sum::<f64>()
            / 3.0;
        assert!((expected - 2.0 * e).abs() < 1e-12);
        let h = 1e-5;
        let shifted = |sign: f64| {
            let p: Vec<_> = p
                .iter()
                .map(|a| a * Complex::new(1.0 + sign * h, 0.0))
                .collect();
            evaluate(&mesh, &basis, &structure, &s, &p, charges.view())
                .unwrap()
                .0
        };
        assert!(((shifted(1.0) - shifted(-1.0)) / (2.0 * h) - expected).abs() < 1e-10);
        for shell in 0..basis.nsh {
            let mut plus = charges.clone();
            plus[shell] += h;
            let mut minus = charges.clone();
            minus[shell] -= h;
            let fd = (evaluate(&mesh, &basis, &structure, &s, &p, plus.view())
                .unwrap()
                .0
                - evaluate(&mesh, &basis, &structure, &s, &p, minus.view())
                    .unwrap()
                    .0)
                / (2.0 * h);
            assert!(
                (fd - q[shell]).abs() < 1e-10,
                "onsite charge derivative {fd:e} != {:e}",
                q[shell]
            );
        }
        let one = Mesh::new([1, 1, 1]).unwrap();
        let sr = s[0].mapv(|x| x.re);
        let pr = p[0].mapv(|x| x.re);
        let mut table = gxtb_kfock_default_parameter_table(&structure, &basis).unwrap();
        table.density.fill(0.0);
        let original = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
            &structure,
            &basis,
            charges.view(),
        )
        .unwrap()
        .with_parameter_table(table);
        let reference = original
            .fock_matrix_for_density_with_nspin(&structure, &basis, sr.view(), pr.view(), 1)
            .unwrap();
        let (_, actual, _) =
            evaluate(&one, &basis, &structure, &s[..1], &p[..1], charges.view()).unwrap();
        let error = actual[0]
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a.re - b).abs())
            .fold(0.0, f64::max);
        assert!(error < 1e-12, "onsite Bloch/released Fock error {error:e}");
        let response = overlap_response(&mesh, &basis, &structure, &s, &p, charges.view()).unwrap();
        let expected = s
            .iter()
            .zip(&response)
            .map(|(s, g)| {
                s.indexed_iter()
                    .map(|((i, j), v)| (v * g[[j, i]]).re)
                    .sum::<f64>()
            })
            .sum::<f64>()
            / 3.0;
        let shifted_s = |sign: f64| {
            let s: Vec<_> = s
                .iter()
                .map(|s| s * Complex::new(1.0 + sign * h, 0.0))
                .collect();
            evaluate(&mesh, &basis, &structure, &s, &p, charges.view())
                .unwrap()
                .0
        };
        assert!(((shifted_s(1.0) - shifted_s(-1.0)) / (2.0 * h) - expected).abs() < 1e-10);
    }
}
