//! Factor the molecular AO Jacobian in D, D S, H = S D S / 2,
//! shell charge, multipole and exchange charge-response coordinates.
use super::*;
use crate::scf::f32_native::CpFeatures;

impl<const N: usize> Susceptibility<N> {
    pub(super) fn assemble_molecular(&self, kernel: ElectronicKernel<'_>) -> Result<()> {
        let Some(device) = &self.device else {
            return Ok(());
        };
        if self.pairs == 0 {
            return Ok(());
        }
        let input = kernel.input;
        let basis = input.basis;
        let a = basis.nao;
        let area = a * a;
        let mut orbitals = Vec::new();
        let mut indices = vec![N as u32];
        let mut factors = Vec::new();
        for spin in &self.spins {
            orbitals.extend(spin.coefficients.iter().copied());
        }
        for (s, spin) in self.spins.iter().enumerate() {
            for p in &spin.pairs {
                if p.i == p.j {
                    return Err(Error::UnsupportedProperty(
                        "GPU orbital transitions require integer occupations".into(),
                    ));
                }
                indices.extend([s as u32, p.i as u32, p.j as u32]);
                factors.push(p.factor);
            }
        }
        let offset = 3 * N * area;
        let channels = kernel.scc.device_channels();
        let mut projection =
            vec![Vec::new(); channels.iter().map(|k| k.nrows()).sum::<usize>() + 2 * basis.nsh];
        let mut weights = vec![Vec::new(); offset + projection.len()];
        let mut start = 0;
        for k in channels {
            for ((i, j), &v) in k.indexed_iter() {
                if v != 0. {
                    weights[offset + start + i].push((offset + start + j, v));
                }
            }
            start += k.nrows();
        }
        // The accepted GPU exchange metric can differ by f32 rounding
        // from the integral cache used for SCC populations.
        for i in 0..a {
            for s in 0..N {
                projection[start + basis.nsh + basis.ao2sh[i]]
                    .push(((3 * s + 1) * area + i * a + i, -1.));
            }
        }
        for shell in 0..basis.nsh {
            let mixed = offset + start + shell;
            weights[mixed + basis.nsh].push((mixed, 1.));
            weights[mixed].push((offset + shell, 1.));
        }
        for (r, row) in projection[..start].iter_mut().enumerate() {
            let field = kernel.scc.device_field::<N>(input.structure, r);
            for (s, f) in field.iter().enumerate() {
                for ((i, j), &v) in f.indexed_iter() {
                    if v != 0. {
                        row.push((3 * s * area + i * a + j, v));
                    }
                }
            }
        }
        let w = &kernel.exchange.response_weights;
        let fields = kernel
            .exchange_owner
            .kfock()
            .and_then(|k| k.live_cache_fields.as_ref())
            .ok_or_else(|| {
                Error::InvalidInput("missing exchange fields for GPU response".into())
            })?;
        let lambda = &fields.charge_scaled_lambda;
        let scale = if N == 1 { -0.25 } else { -0.5 };
        for s in 0..N {
            let (ref_ps, ref_h) = kernel.exchange.reference_products(s);
            let ref_d = &input.density[s];
            let d = 3 * s * area;
            let ps = d + area;
            let h = ps + area;
            for i in 0..a {
                for j in 0..a {
                    let k = i * a + j;
                    let v = scale * w.invariant[[i, j]];
                    weights[d + k].push((h + k, v));
                    weights[h + k].push((d + k, v));
                    weights[ps + k].push((ps + k, scale * w.density_overlap[[i, j]]));
                    weights[ps + k].push((ps + j * a + i, scale * w.overlap_density[[i, j]]));
                    let u = basis.ao2sh[i];
                    let t = basis.ao2sh[j];
                    let atom = basis.sh2at[u];
                    if atom == basis.sh2at[t] {
                        let base = basis.ish_at[atom];
                        let l = 0.5 * scale * lambda[[u - base, t - base, atom]];
                        let ii = i * a + i;
                        let jj = j * a + j;
                        weights[d + ii].push((h + jj, l));
                        weights[h + ii].push((d + jj, l));
                        weights[ps + ii].push((ps + jj, l));
                        // Mixed exchange derivatives use the same local
                        // products as the scalar shell potential tangent.
                        for r in base..base + basis.nsh_at[atom] {
                            let row = &mut projection[start + r];
                            let dl = 0.5
                                * scale
                                * fields.lambda_charge_derivative[[u - base, t - base, r]];
                            let dr = if u == t {
                                -2. * scale
                                    * fields.rotational_same_shell_charge_derivative[[u - base, r]]
                            } else {
                                0.
                            };
                            row.push((d + k, (dl + dr) * ref_h[[i, j]]));
                            row.push((h + k, (dl + dr) * ref_d[[i, j]]));
                            row.push((ps + k, dl * ref_ps[[i, j]] + dr * ref_ps[[j, i]]));
                            row.push((d + ii, dl * ref_h[[j, j]]));
                            row.push((h + ii, dl * ref_d[[j, j]]));
                            row.push((ps + ii, dl * ref_ps[[j, j]]));
                        }
                    }
                }
            }
        }
        device.assemble_features(CpFeatures {
            nao: a,
            orbitals,
            overlap: input.overlap,
            indices,
            factors,
            projection,
            weights,
        })
    }
}
