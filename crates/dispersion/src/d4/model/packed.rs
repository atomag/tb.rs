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
    /// Reference digits remain unchanged in the f64 model. This explicit packing is
    /// the only precision-narrowing boundary for the device reference tables.
    pub fn pack_reference_data(&self) -> Result<PackedReferenceData, &'static str> {
        let u = self.unique_vec().len();
        let m = self.max_reference_count();
        if u == 0 || u > 103 || m == 0 || m > 64 {
            return Err("D4 reference dimensions exceed the device contract");
        }
        let (cn, q, ngw) = match self {
            Self::D4(m) => (&m.cn, &m.q, &m.ngw),
            Self::D4S(m) => (&m.cn, &m.q, &m.ngw),
            Self::D4SRev(m) => (&m.cn, &m.q, &m.ngw),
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
                    m.ga,
                    *m.eta.get(i).ok_or("D4 hardness extent")? * m.gc,
                    *m.zeff.get(i).ok_or("D4 effective-charge extent")?,
                    0.0,
                ],
                Self::D4S(m) => [
                    m.ga,
                    *m.eta.get(i).ok_or("D4S hardness extent")? * m.gc,
                    *m.zeff.get(i).ok_or("D4S effective-charge extent")?,
                    0.0,
                ],
                Self::D4SRev(m) => *m
                    .tanh_params
                    .get(i)
                    .ok_or("revD4 charge-parameter extent")?,
            };
            out.charge.push(p.map(|x| x as f32));
            for r in 0..count {
                let c = *cn
                    .get(r)
                    .and_then(|row| row.get(i))
                    .ok_or("D4 reference CN extent")?;
                let q = *q
                    .get(r)
                    .and_then(|row| row.get(i))
                    .ok_or("D4 reference charge extent")?;
                let g = *ngw
                    .get(i)
                    .and_then(|row| row.get(r))
                    .ok_or("D4 Gaussian extent")?;
                if g == 0 || g > 64 {
                    return Err("D4 Gaussian multiplicity exceeds device contract");
                }
                out.references.push([c as f32, q as f32, g as f32, 0.0]);
            }
            for j in 0..u {
                let w = match self {
                    Self::D4(m) => m.wf,
                    Self::D4S(m) => *m
                        .wf
                        .get(i)
                        .and_then(|row| row.get(j))
                        .ok_or("D4S width extent")?,
                    Self::D4SRev(m) => *m
                        .wf
                        .get(i)
                        .and_then(|row| row.get(j))
                        .ok_or("revD4 width extent")?,
                };
                if w <= 0.0 {
                    return Err("D4 interpolation width must be positive");
                }
                out.wf.push(w as f32);
            }
        }
        let nr = out.references.len();
        out.c6
            .resize(nr.checked_mul(nr).ok_or("D4 C6 extent overflow")?, 0.0);
        for i in 0..u {
            for j in 0..u {
                for r in 0..self.reference_count(i) {
                    for s in 0..self.reference_count(j) {
                        let value = self.reference_c6(i, j, r, s);
                        if value < 0.0 {
                            return Err("negative D4 reference C6");
                        }
                        out.c6[(out.species[i][0] as usize + r) * nr
                            + out.species[j][0] as usize
                            + s] = value as f32;
                    }
                }
            }
        }
        if out
            .charge
            .iter()
            .flatten()
            .chain(out.references.iter().flatten())
            .chain(&out.wf)
            .chain(&out.c6)
            .any(|x| !x.is_finite())
        {
            return Err("D4 reference input exceeds finite f32 range");
        }
        Ok(out)
    }
}
