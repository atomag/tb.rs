//! Geometry-independent input for the resident g-xTB kernels.

use super::{data, set_refalpha_gxtb, CN_RADII, GAUSSIAN_COUNTS};
use crate::d4::data::wfpair::get_wfpair_val;
use crate::d4::model::d4::TRAPZD_WEIGHTS;
use crate::d4::Structure;

/// Active references in first-appearance order. The frequency rows are temporary.
#[derive(Debug)]
pub struct ResidentReferences {
    /// The shader reads one uint4 range and one float4 charge law per species.
    pub species: Vec<[u32; 8]>,
    /// Tanh parameters for each species.
    pub charge: Vec<[f32; 4]>,
    /// Transformed fourth moment for each species.
    pub moments: Vec<f32>,
    /// Covalent radius for each atom, in Bohr.
    pub radii: Vec<f32>,
    /// Species index for each atom in the prepared topology.
    pub owners: Vec<u32>,
    /// Number of active references across all species.
    pub reference_count: usize,
    /// Largest species reference count.
    pub max_reference_count: u32,
    /// Each reference stores `[CN, charge, Gaussian count, inverse charge denominator]`.
    /// Row-major widths and C6 follow the reference records.
    pub table: Vec<f32>,
}

impl ResidentReferences {
    /// Build the immutable shader input without constructing a CPU model.
    pub fn new(structure: &Structure) -> Result<Self, &'static str> {
        if structure.natoms == 0 || structure.natoms != structure.elements.len() {
            return Err("invalid resident revD4 atom count");
        }
        let mut indices = [usize::MAX; data::SUPPORTED_MAX_ELEM];
        let mut elements = [0; data::SUPPORTED_MAX_ELEM];
        let mut owners = Vec::with_capacity(structure.natoms);
        let mut radii = Vec::with_capacity(structure.natoms);
        let mut ns = 0;
        let mut nr = 0;
        for atom in &structure.elements {
            let z = usize::from(atom.atomic_number());
            if !(1..=data::SUPPORTED_MAX_ELEM).contains(&z) {
                return Err("unsupported resident revD4 element");
            }
            if indices[z - 1] == usize::MAX {
                indices[z - 1] = ns;
                elements[ns] = z;
                ns += 1;
                nr += data::REFN[z - 1];
            }
            owners.push(indices[z - 1] as u32);
            radii.push(CN_RADII[z - 1] as f32);
        }

        let mut species = Vec::with_capacity(ns);
        let mut charge = Vec::with_capacity(ns);
        let mut moments = Vec::with_capacity(ns);
        let mut max_reference_count = 0;
        let mut table = vec![0.0; 4 * nr + ns * ns + nr * nr];
        let (references, pairs) = table.split_at_mut(4 * nr);
        let (widths, c6) = pairs.split_at_mut(ns * ns);
        let mut aiw = vec![0.0_f32; nr * data::N_FREQ];
        let mut first = 0;
        for (i, &z) in elements[..ns].iter().enumerate() {
            let e = z - 1;
            let count = data::REFN[e];
            let params = data::TANH_PARAMS[e].map(|x| x as f32);
            let rcov = CN_RADII[e] as f32;
            let moment = (0.5 * data::R4_OVER_R2[e] as f32 * (z as f32).sqrt()).sqrt();
            if count == 0 || count > data::MAX_REF || !params.iter().all(|x| x.is_finite())
                || ![rcov, moment].iter().all(|&v| v.is_finite() && v > 0.0)
            {
                return Err("invalid resident revD4 species parameters");
            }
            let [a, b, c, d] = params;
            species.push([
                first as u32, count as u32, 0, 0,
                a.to_bits(), b.to_bits(), c.to_bits(), d.to_bits(),
            ]);
            charge.push(params);
            moments.push(moment);
            max_reference_count = max_reference_count.max(count as u32);
            for r in 0..count {
                let cn = data::REFCOVCN[e][r] as f32;
                let q = data::GXTBQ[e][r] as f32;
                let g = GAUSSIAN_COUNTS[e][r];
                if !cn.is_finite() || !q.is_finite() || !(1..=64).contains(&g) {
                    return Err("invalid resident revD4 reference");
                }
                // SI Eq. 167 uses the same denominator for every geometry and partner.
                // Fused operations avoid rounding the products before cancellation.
                let denominator = b.mul_add(c.mul_add(q, d).tanh(), a);
                if !denominator.is_finite() || denominator == 0.0 {
                    return Err("singular resident revD4 reference charge scale");
                }
                let inverse = denominator.recip();
                // WebGPU can flush a subnormal scale to zero.
                if !inverse.is_normal() {
                    return Err("invalid resident revD4 inverse charge scale");
                }
                references[4 * (first + r)..][..4].copy_from_slice(&[cn, q, g as f32, inverse]);
            }
            set_refalpha_gxtb(&mut aiw[first * data::N_FREQ..], e, count);
            first += count;
            for (j, &other) in elements[..=i].iter().enumerate() {
                let width = get_wfpair_val(z, other) as f32;
                if !width.is_finite() || width <= 0.0 {
                    return Err("invalid resident revD4 width");
                }
                widths[i * ns + j] = width;
                if i != j {
                    widths[j * ns + i] = width;
                }
            }
        }

        // The shader reads both orientations. Integrate each unordered pair once.
        let weights = TRAPZD_WEIGHTS.map(|w| w as f32);
        let rows = aiw.chunks_exact(data::N_FREQ);
        for (i, a) in rows.clone().enumerate() {
            for (j, b) in rows.clone().take(i + 1).enumerate() {
                let mut sum = 0.0;
                let mut correction = 0.0;
                for k in 0..data::N_FREQ {
                    let term = (a[k] * b[k]) * weights[k] - correction;
                    let next = sum + term;
                    correction = (next - sum) - term;
                    sum = next;
                }
                let value = (3.0 / core::f32::consts::PI) * sum;
                if !value.is_finite() || value < 0.0 {
                    return Err("invalid resident revD4 C6");
                }
                c6[i * nr + j] = value;
                if i != j {
                    c6[j * nr + i] = value;
                }
            }
        }
        Ok(Self {
            species,
            charge,
            moments,
            radii,
            owners,
            reference_count: nr,
            max_reference_count,
            table,
        })
    }
}
