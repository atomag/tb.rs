//! Immutable GPU reference packing. No geometry-dependent coefficient is evaluated here.
use super::{DispersionModel, Model};

/// Species-compressed D4 reference input shared by the standalone and SCF GPU paths.
#[derive(Debug, Clone)]
pub struct PackedReferenceData {
    /// `[first_reference, reference_count, 0, 0]` for each species.
    pub species: Vec<[u32; 4]>,
    /// Exponential `[ga, eta*gc, zeff, 0]` or tanh `[a,b,c,d]` parameters.
    pub charge: Vec<[f32; 4]>,
    /// `[CN_reference, charge_reference, Gaussian_count, 0]` records.
    pub references: Vec<[f32; 4]>,
    /// Row-major species-pair interpolation widths.
    pub wf: Vec<f32>,
    /// Row-major global-reference C6 matrix.
    pub c6: Vec<f32>,
    /// Maximum active references per species.
    pub max_reference_count: u32,
    /// Shader charge-law code: 1=D4, 2=D4S, 3=revD4. Zero is reserved for SCF factorization.
    pub charge_law: u32,
}

impl Model {
    /// Pack immutable references for GPU evaluation, rejecting invalid extents or f32 overflow.
    ///
    /// Convert model fields before arithmetic. Packing leaves the CPU model unchanged.
    pub fn pack_reference_data(&self) -> Result<PackedReferenceData, &'static str> {
        let u = self.unique_vec().len();
        let m = self.max_reference_count();
        if u == 0 || u > 103 || m == 0 || m > 64 {
            return Err("D4 reference dimensions exceed the device contract");
        }
        let (cn, q, ngw) = match self {
            Self::D4(m) => (&m.cn[..], &m.q[..], &m.ngw[..]),
            Self::D4S(m) => (&m.cn[..], &m.q[..], &m.ngw[..]),
            Self::D4SRev(m) => (&m.cn[..], &m.q[..], &m.ngw[..]),
        };
        let charge_law = match self {
            Self::D4(_) => 1,
            Self::D4S(_) => 2,
            Self::D4SRev(_) => 3,
        };
        let mut out = PackedReferenceData {
            species: Vec::with_capacity(u),
            charge: Vec::with_capacity(u),
            references: Vec::with_capacity(u * m),
            wf: Vec::with_capacity(u * u),
            c6: Vec::new(),
            max_reference_count: m as u32,
            charge_law,
        };
        for i in 0..u {
            let count = self.reference_count(i);
            if count == 0 || count > m {
                return Err("invalid D4 reference count");
            }
            out.species
                .push([out.references.len() as u32, count as u32, 0, 0]);
            let p = match self {
                Self::D4(m) => [
                    m.ga as f32,
                    (*m.eta.get(i).ok_or("D4 hardness extent")? as f32) * (m.gc as f32),
                    *m.zeff.get(i).ok_or("D4 effective-charge extent")? as f32,
                    0.0,
                ],
                Self::D4S(m) => [
                    m.ga as f32,
                    (*m.eta.get(i).ok_or("D4S hardness extent")? as f32) * (m.gc as f32),
                    *m.zeff.get(i).ok_or("D4S effective-charge extent")? as f32,
                    0.0,
                ],
                Self::D4SRev(m) => m
                    .tanh_params
                    .get(i)
                    .ok_or("revD4 charge-parameter extent")?
                    .map(|x| x as f32),
            };
            if !p.iter().all(|x| x.is_finite()) {
                return Err("D4 reference input exceeds finite f32 range");
            }
            out.charge.push(p);
            for r in 0..count {
                let idx = i * m + r;
                let c = *cn.get(idx).ok_or("D4 reference CN extent")? as f32;
                let q = *q.get(idx).ok_or("D4 reference charge extent")? as f32;
                if !c.is_finite() || !q.is_finite() {
                    return Err("D4 reference input exceeds finite f32 range");
                }
                let g = *ngw.get(idx).ok_or("D4 Gaussian extent")?;
                if g == 0 || g > 64 {
                    return Err("D4 Gaussian multiplicity exceeds device contract");
                }
                out.references.push([c, q, g as f32, 0.0]);
            }
            for j in 0..u {
                let w = (match self {
                    Self::D4(m) => m.wf,
                    Self::D4S(m) => *m.wf.get(i * u + j).ok_or("D4S width extent")?,
                    Self::D4SRev(m) => *m.wf.get(i * u + j).ok_or("revD4 width extent")?,
                }) as f32;
                if !w.is_finite() || w <= 0.0 {
                    return Err("D4 interpolation width must be finite and positive in f32");
                }
                out.wf.push(w);
            }
        }
        let nr = out.references.len();
        out.c6
            .resize(nr.checked_mul(nr).ok_or("D4 C6 extent overflow")?, 0.0);
        for i in 0..u {
            let ni = self.reference_count(i);
            let row_off = out.species[i][0] as usize;
            for j in 0..u {
                let nj = self.reference_count(j);
                let col_off = out.species[j][0] as usize;
                let block = self.c6_block(i, j);
                for r in 0..ni {
                    let row = &block[r * m..r * m + nj];
                    let start = (row_off + r) * nr + col_off;
                    for (dst, &src) in out.c6[start..start + nj].iter_mut().zip(row) {
                        // Reject negative inputs even when narrowing would produce -0.
                        if src.is_sign_negative() && src.classify() != std::num::FpCategory::Zero {
                            return Err("negative D4 reference C6");
                        }
                        *dst = src as f32;
                        if !dst.is_finite() {
                            return Err("D4 reference input exceeds finite f32 range");
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}
