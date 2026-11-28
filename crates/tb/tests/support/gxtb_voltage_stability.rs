use ndarray::{Array1, Array2};
use tb::electronic::ElectronicState;
fn trace_ps(density: &Array2<f64>, overlap: &Array2<f64>) -> f64 {
    (0..overlap.nrows())
        .map(|mu| {
            (0..overlap.ncols())
                .map(|nu| density[[mu, nu]] * overlap[[nu, mu]])
                .sum::<f64>()
        })
        .sum()
}

fn frame(state: &ElectronicState, overlap: &Array2<f64>) -> Result<Vec<Array1<f64>>, String> {
    let nao = overlap.nrows();
    if nao == 0
        || overlap.ncols() != nao
        || !overlap.iter().all(|v| v.is_finite())
        || !matches!(state.nspin, 1 | 2)
        || state.density.len() != state.nspin
        || state.coeff.len() != state.nspin
        || state.emo.len() != state.nspin
    {
        return Err("invalid overlap or spin-channel dimensions".into());
    }
    let mut occupation = Vec::new();
    let mut metric_error = 0.0_f64;
    let mut reconstruction_error = 0.0_f64;
    for spin in 0..state.nspin {
        let coeff = &state.coeff[spin];
        let density = &state.density[spin];
        let occ = state
            .logical_occupation(spin)
            .ok_or_else(|| format!("missing logical occupations for channel {spin}"))?;
        if coeff.nrows() != nao
            || occ.len() != coeff.ncols()
            || state.emo[spin].len() != occ.len()
            || density.dim() != overlap.dim()
            || !coeff
                .iter()
                .chain(density.iter())
                .chain(occ.iter())
                .chain(state.emo[spin].iter())
                .all(|v| v.is_finite())
            || occ
                .iter()
                .any(|&f| f < -1e-12 || f > (if state.nspin == 1 { 2.0 } else { 1.0 }) + 1e-12)
        {
            return Err(format!(
                "invalid density/orbital/occupation data for channel {spin}"
            ));
        }
        let metric = coeff.t().dot(overlap).dot(coeff);
        for ((i, j), &value) in metric.indexed_iter() {
            metric_error = metric_error.max((value - if i == j { 1.0 } else { 0.0 }).abs());
        }
        for mu in 0..nao {
            for nu in 0..nao {
                let expected: f64 = (0..occ.len())
                    .map(|orb| occ[orb] * coeff[[mu, orb]] * coeff[[nu, orb]])
                    .sum();
                reconstruction_error =
                    reconstruction_error.max((density[[mu, nu]] - expected).abs());
            }
        }
        let n = trace_ps(density, overlap);
        if (n - occ.sum()).abs() > 1e-8 {
            return Err(format!(
                "Tr(P S) differs from occupations in channel {spin}: {n} vs {}",
                occ.sum()
            ));
        }
        occupation.push(occ);
    }
    if metric_error > 1e-8 || reconstruction_error > 1e-8 {
        return Err(format!(
            "orbital frame does not represent accepted density: C^TSC error={metric_error:e}, P reconstruction error={reconstruction_error:e}"
        ));
    }
    Ok(occupation)
}

// x' = cos(theta)x + sin(theta)y, y' = cos(theta)y - sin(theta)x.
// Delta P = (f_x-f_y) [sin^2(theta)(yy^T-xx^T) + sin(theta)cos(theta)(xy^T+yx^T)].
fn rotated_density(
    state: &ElectronicState,
    occupation: &Array1<f64>,
    spin: usize,
    occupied: usize,
    virtual_orbital: usize,
    angle: f64,
) -> Vec<Array2<f64>> {
    let mut result = state.density.clone();
    let coeff = &state.coeff[spin];
    let delta_occ = occupation[occupied] - occupation[virtual_orbital];
    let (s, c) = angle.sin_cos();
    for mu in 0..coeff.nrows() {
        let xm = coeff[[mu, occupied]];
        let ym = coeff[[mu, virtual_orbital]];
        for nu in 0..coeff.nrows() {
            let xn = coeff[[nu, occupied]];
            let yn = coeff[[nu, virtual_orbital]];
            result[spin][[mu, nu]] +=
                delta_occ * (s * s * (ym * yn - xm * xn) + s * c * (xm * yn + ym * xn));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, arr2};

    fn two_orbital_state() -> (ElectronicState, Array2<f64>) {
        let overlap = arr2(&[[1.0, 0.2], [0.2, 1.0]]);
        let a = 1.0 / 2.4_f64.sqrt();
        let b = 1.0 / 1.6_f64.sqrt();
        let mut state = ElectronicState::default();
        state.nocc = 2.0;
        state.nel = vec![1.0, 1.0];
        state.coeff = vec![arr2(&[[a, b], [a, -b]])];
        state.focc = vec![arr1(&[1.0, 0.0]), arr1(&[1.0, 0.0])];
        state.emo = vec![arr1(&[0.0, 1.0])];
        state.density = vec![Array2::from_elem((2, 2), 2.0 * a * a)];
        (state, overlap)
    }

    #[test]
    fn metric_orbital_rotation_preserves_density_occupations() {
        let (state, overlap) = two_orbital_state();
        let f = frame(&state, &overlap).unwrap();
        for angle in [-0.01, -0.005, 0.005, 0.01] {
            let actual = rotated_density(&state, &f[0], 0, 0, 1, angle);
            let (s, c) = angle.sin_cos();
            let orbital =
                state.coeff[0].column(0).mapv(|v| v * c) + state.coeff[0].column(1).mapv(|v| v * s);
            for mu in 0..2 {
                for nu in 0..2 {
                    assert!((actual[0][[mu, nu]] - 2.0 * orbital[mu] * orbital[nu]).abs() < 1e-14);
                }
            }
            assert!((trace_ps(&actual[0], &overlap) - 2.0).abs() < 1e-14);
        }
    }
}
