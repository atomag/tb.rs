//! Periodic Gaussian EEQ interaction matrix.
//! Source: ref/multicharge/src/multicharge/model/eeq.f90, get_amat_3d.

use super::{get_eeq_eta, get_eeq_rad, SQRT_2_OVER_PI};
use mctc::io::Structure;
use nalgebra::{DMatrix, Matrix3, Vector3};
use std::{
    f64::consts::PI,
    sync::{Arc, OnceLock},
};

pub(crate) fn ewald_worker_count(work_items: usize, min_work: usize) -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if work_items > 0 && work_items >= min_work {
            std::thread::available_parallelism()
                .map(|p| p.get().min(16))
                .unwrap_or(1)
        } else {
            1
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (work_items, min_work);
        1
    }
}

pub(crate) fn translations(cell: &Matrix3<f64>, radius: f64) -> Option<Vec<Vector3<f64>>> {
    let inverse = cell.try_inverse()?;
    let bounds: [i32; 3] =
        std::array::from_fn(|axis| (radius * inverse.row(axis).norm()).ceil() as i32 + 1);
    let mut result = Vec::new();
    for i in -bounds[0]..=bounds[0] {
        for j in -bounds[1]..=bounds[1] {
            for k in -bounds[2]..=bounds[2] {
                result.push(cell * Vector3::new(i as f64, j as f64, k as f64));
            }
        }
    }
    Some(result)
}

pub(crate) fn eeq_radii(structure: &Structure) -> (Vec<f64>, f64) {
    let mut radii = Vec::with_capacity(structure.elements.len());
    let mut widest_radius = 0.0_f64;
    for element in &structure.elements {
        let radius = get_eeq_rad(element.atomic_number());
        widest_radius = widest_radius.max(radius);
        radii.push(radius);
    }
    (radii, widest_radius)
}

/// Cached cell- and maximum-EEQ-radius-dependent 3D Ewald setup.
///
/// In fixed-cell MD/annealing/NEMD, the cell matrix, inverse cell, Ewald
/// splitting parameter `alpha`, direct-space cutoff `direct_radius`, reciprocal
/// `G`-vectors, and Gaussian weights are invariant across steps. Only atomic
/// `positions` and structure-factor `phases` change per geometry update.
pub(crate) struct EwaldLatticeCache {
    pub(crate) cell: Matrix3<f64>,
    pub(crate) inverse: Matrix3<f64>,
    pub(crate) reciprocal: Matrix3<f64>,
    pub(crate) alpha: f64,
    pub(crate) widest_radius: f64,
    pub(crate) direct_radius: f64,
    pub(crate) reciprocal_terms: Arc<[(Vector3<f64>, f64)]>,
    pub(crate) reciprocal_sqrt_weights: Arc<[f64]>,
    pub(crate) reciprocal_hkl: Arc<[[i32; 3]]>,
    pub(crate) hkl_min: [i32; 3],
    pub(crate) hkl_max: [i32; 3],
    pub(crate) reciprocal_weight_sum: f64,
}

impl EwaldLatticeCache {
    pub(crate) fn new(structure: &Structure) -> Option<Self> {
        let cell = structure.lattice.as_ref()?.vectors;
        let widest_radius = structure
            .elements
            .iter()
            .map(|element| get_eeq_rad(element.atomic_number()))
            .fold(0.0, f64::max);
        Self::from_lattice(cell, widest_radius)
    }

    pub(crate) fn from_lattice(cell: Matrix3<f64>, widest_radius: f64) -> Option<Self> {
        let inverse = cell.try_inverse()?;
        let volume = cell.determinant().abs();
        if !volume.is_finite() || volume <= 0.0 || !widest_radius.is_finite() {
            return None;
        }
        let tail = (-1e-15_f64.ln()).sqrt();
        let alpha_cap = if widest_radius > 0.0 {
            1.0 / (2.0_f64.sqrt() * widest_radius)
        } else {
            f64::INFINITY
        };
        let alpha = (2.4 * PI.sqrt() / volume.cbrt()).min(alpha_cap);
        let direct_radius = tail / alpha;
        let reciprocal = 2.0 * PI * inverse.transpose();
        let reciprocal_radius = 2.0 * alpha * tail;
        let rec_inverse = reciprocal.try_inverse()?;
        let rec_bounds: [i32; 3] = std::array::from_fn(|axis| {
            (reciprocal_radius * rec_inverse.row(axis).norm()).ceil() as i32 + 1
        });
        let rec_r2 = reciprocal_radius.powi(2);
        let mut reciprocal_terms = Vec::new();
        let mut reciprocal_hkl = Vec::new();
        let mut hkl_min = [i32::MAX; 3];
        let mut hkl_max = [i32::MIN; 3];
        let mut reciprocal_weight_sum = 0.0;
        for h in -rec_bounds[0]..=rec_bounds[0] {
            for k in -rec_bounds[1]..=rec_bounds[1] {
                for l in -rec_bounds[2]..=rec_bounds[2] {
                    let vector =
                        reciprocal * Vector3::new(f64::from(h), f64::from(k), f64::from(l));
                    let squared = vector.norm_squared();
                    // cos(-G.r)=cos(G.r) and sin(-G.r)=-sin(G.r).
                    // G/-G therefore contribute identically to real charge matrices,
                    // Cartesian derivatives and the virial. Keep one sign per pair.
                    let positive_half = vector.x > 0.0
                        || (vector.x == 0.0
                            && (vector.y > 0.0 || (vector.y == 0.0 && vector.z > 0.0)));
                    if squared > 1e-20 && squared <= rec_r2 && positive_half {
                        let weight =
                            8.0 * PI / volume * (-squared / (4.0 * alpha * alpha)).exp() / squared;
                        reciprocal_terms.push((vector, weight));
                        reciprocal_hkl.push([h, k, l]);
                        reciprocal_weight_sum += weight;
                        let hkl = [h, k, l];
                        for axis in 0..3 {
                            hkl_min[axis] = hkl_min[axis].min(hkl[axis]);
                            hkl_max[axis] = hkl_max[axis].max(hkl[axis]);
                        }
                    }
                }
            }
        }
        if reciprocal_terms.is_empty() {
            hkl_min = [0; 3];
            hkl_max = [0; 3];
        }
        let reciprocal_sqrt_weights: Arc<[f64]> =
            reciprocal_terms.iter().map(|(_, w)| w.sqrt()).collect();
        let reciprocal_terms: Arc<[(Vector3<f64>, f64)]> = reciprocal_terms.into();
        let reciprocal_hkl: Arc<[[i32; 3]]> = reciprocal_hkl.into();
        Some(Self {
            cell,
            inverse,
            reciprocal,
            alpha,
            widest_radius,
            direct_radius,
            reciprocal_terms,
            reciprocal_sqrt_weights,
            reciprocal_hkl,
            hkl_min,
            hkl_max,
            reciprocal_weight_sum,
        })
    }

    pub(crate) fn matches_lattice(&self, cell: &Matrix3<f64>) -> bool {
        self.cell
            .iter()
            .zip(cell.iter())
            .all(|(&a, &b)| (a - b).abs() <= 1e-14)
    }

    pub(crate) fn matches_lattice_and_radius(
        &self,
        cell: &Matrix3<f64>,
        widest_radius: f64,
    ) -> bool {
        self.matches_lattice(cell) && (self.widest_radius - widest_radius).abs() <= 1e-14
    }
}

pub(crate) struct Ewald {
    pub(crate) alpha: f64,
    pub(crate) radii: Vec<f64>,
    pub(crate) positions: Vec<Vector3<f64>>,
    pub(crate) direct_radius: f64,
    pub(crate) cell: Matrix3<f64>,
    pub(crate) inverse: Matrix3<f64>,
    pub(crate) reciprocal_terms: Arc<[(Vector3<f64>, f64)]>,
    pub(crate) reciprocal_sqrt_weights: Arc<[f64]>,
    pub(crate) reciprocal_weight_sum: f64,
    pub(crate) phases: Vec<[f64; 2]>, // cos/sin(G.r_i) in reciprocal-major order
    // Fused single-pass direct-space caches:
    // - direct_matrix: N x N symmetric real-space Ewald image sum (including self-image diagonal)
    // - direct_grad: N*(N-1)/2 packed i < j via j*(j-1)/2 + i
    // - direct_virial: N*(N+1)/2 packed i <= j via j*(j+1)/2 + i, built only when virial is requested
    direct_matrix: Vec<f64>,
    direct_grad: Vec<[f64; 3]>,
    direct_virial: OnceLock<Option<Vec<[f64; 6]>>>,
}

// Enumerate exactly the lattice images within the real-space Ewald sphere.
// Reciprocal-lattice row norms bound the first two integer translations.
// With them fixed, the final integer interval follows from a quadratic root.
// The +/-1 guard retains floating-point cutoff-boundary images; the final
// Cartesian distance test is unchanged.
fn integer_bounds(center: f64, half_width: f64) -> Option<(i32, i32)> {
    let low = (center - half_width).ceil() - 1.0;
    let high = (center + half_width).floor() + 1.0;
    if !low.is_finite()
        || !high.is_finite()
        || low < f64::from(i32::MIN)
        || high > f64::from(i32::MAX)
    {
        return None;
    }
    Some((low as i32, high as i32))
}

pub(crate) fn visit_cell_images_indexed(
    cell: &Matrix3<f64>,
    inverse: &Matrix3<f64>,
    radius: f64,
    displacement: Vector3<f64>,
    mut visit: impl FnMut([i32; 3], Vector3<f64>, f64),
) -> Option<()> {
    let r2_max = radius * radius;
    let r2_guard = r2_max * (1.0 + 1.0e-12);
    let fractional = inverse * displacement;
    let (xmin, xmax) = integer_bounds(-fractional.x, radius * inverse.row(0).norm())?;
    let (ymin, ymax) = integer_bounds(-fractional.y, radius * inverse.row(1).norm())?;
    let a = cell.column(0).into_owned();
    let b = cell.column(1).into_owned();
    let c = cell.column(2).into_owned();
    let cc = c.dot(&c);
    if !cc.is_finite() || cc <= 0.0 {
        return None;
    }
    for ix in xmin..=xmax {
        let ax = displacement + a * f64::from(ix);
        for iy in ymin..=ymax {
            let base = ax + b * f64::from(iy);
            let bc = base.dot(&c);
            let discriminant = bc * bc - cc * (base.norm_squared() - r2_max);
            if !discriminant.is_finite() {
                return None;
            }
            if discriminant < 0.0 {
                continue;
            }
            let center = -bc / cc;
            let half_width = discriminant.sqrt() / cc;
            let (zmin, zmax) = integer_bounds(center, half_width)?;
            for iz in zmin..=zmax {
                let vector = base + c * f64::from(iz);
                let r2 = vector.norm_squared();
                if r2 > 1.0e-24 && r2 <= r2_guard {
                    let r = r2.sqrt();
                    if r > 1.0e-12 && r <= radius {
                        visit([ix, iy, iz], vector, r);
                    }
                }
            }
        }
    }
    Some(())
}

pub(crate) fn visit_direct_images_indexed(
    ewald: &Ewald,
    displacement: Vector3<f64>,
    visit: impl FnMut([i32; 3], Vector3<f64>, f64),
) -> Option<()> {
    visit_cell_images_indexed(
        &ewald.cell,
        &ewald.inverse,
        ewald.direct_radius,
        displacement,
        visit,
    )
}

#[cfg(test)]
fn visit_direct_images(
    ewald: &Ewald,
    displacement: Vector3<f64>,
    mut visit: impl FnMut(Vector3<f64>, f64),
) -> Option<()> {
    visit_direct_images_indexed(ewald, displacement, |_, vector, r| visit(vector, r))
}

/// Build separable 1D complex phase table `exp(i * m * (b_axis . r_j))` in index-major
/// order `table[(m - min_idx) * nat + j]`, requiring only 1 `sin_cos()` per atom (with
/// exact refresh every 32 steps for large `|m|`) plus unit-norm Newton correction.
fn build_axis_phase_table(
    b_axis: Vector3<f64>,
    positions: &[Vector3<f64>],
    min_idx: i32,
    max_idx: i32,
) -> Vec<[f64; 2]> {
    let nat = positions.len();
    let len = (max_idx - min_idx + 1) as usize;
    let mut table = vec![[0.0; 2]; len * nat];
    let max_abs = min_idx.unsigned_abs().max(max_idx.unsigned_abs()) as usize;
    for (i, position) in positions.iter().enumerate() {
        let theta = b_axis.dot(position);
        let (s1, c1) = theta.sin_cos();
        if min_idx <= 0 && 0 <= max_idx {
            table[(-min_idx) as usize * nat + i] = [1.0, 0.0];
        }
        let mut cm = 1.0_f64;
        let mut sm = 0.0_f64;
        for m in 1..=max_abs {
            let mi = m as i32;
            if m == 1 {
                cm = c1;
                sm = s1;
            } else if m % 32 == 0 {
                let (s, c) = (f64::from(mi) * theta).sin_cos();
                cm = c;
                sm = s;
            } else {
                let nc = cm * c1 - sm * s1;
                let ns = sm * c1 + cm * s1;
                let inv_norm = 0.5 * (3.0 - (nc * nc + ns * ns));
                cm = nc * inv_norm;
                sm = ns * inv_norm;
            }
            if mi >= min_idx && mi <= max_idx {
                table[(mi - min_idx) as usize * nat + i] = [cm, sm];
            }
            let neg_mi = -mi;
            if neg_mi >= min_idx && neg_mi <= max_idx {
                table[(neg_mi - min_idx) as usize * nat + i] = [cm, -sm];
            }
        }
    }
    table
}

fn combine_phase_chunk(
    phase_chunk: &mut [[f64; 2]],
    hkl_chunk: &[[i32; 3]],
    table_h: &[[f64; 2]],
    table_k: &[[f64; 2]],
    table_l: &[[f64; 2]],
    hkl_min: [i32; 3],
    nat: usize,
) {
    let [h_min, k_min, l_min] = hkl_min;
    for (row, &[h, k, l]) in phase_chunk.chunks_exact_mut(nat).zip(hkl_chunk.iter()) {
        let h_off = (h - h_min) as usize * nat;
        let k_off = (k - k_min) as usize * nat;
        let l_off = (l - l_min) as usize * nat;
        let h_row = &table_h[h_off..h_off + nat];
        let k_row = &table_k[k_off..k_off + nat];
        let l_row = &table_l[l_off..l_off + nat];
        for i in 0..nat {
            let [ch, sh] = h_row[i];
            let [ck, sk] = k_row[i];
            let [cl, sl] = l_row[i];
            let chk = ch * ck - sh * sk;
            let shk = sh * ck + ch * sk;
            row[i] = [chk * cl - shk * sl, shk * cl + chk * sl];
        }
    }
}

fn compute_phases(cache: &EwaldLatticeCache, positions: &[Vector3<f64>]) -> Vec<[f64; 2]> {
    let ng = cache.reciprocal_hkl.len();
    let nat = positions.len();
    let total = ng.saturating_mul(nat);
    if total == 0 {
        return Vec::new();
    }
    let table_h = build_axis_phase_table(
        cache.reciprocal.column(0).into_owned(),
        positions,
        cache.hkl_min[0],
        cache.hkl_max[0],
    );
    let table_k = build_axis_phase_table(
        cache.reciprocal.column(1).into_owned(),
        positions,
        cache.hkl_min[1],
        cache.hkl_max[1],
    );
    let table_l = build_axis_phase_table(
        cache.reciprocal.column(2).into_owned(),
        positions,
        cache.hkl_min[2],
        cache.hkl_max[2],
    );
    let hkl_min = cache.hkl_min;
    let reciprocal_hkl = &cache.reciprocal_hkl;

    let mut phases = vec![[0.0; 2]; total];
    let n_threads = ewald_worker_count(total, 4096).min(ng);
    if n_threads <= 1 {
        combine_phase_chunk(
            &mut phases,
            reciprocal_hkl,
            &table_h,
            &table_k,
            &table_l,
            hkl_min,
            nat,
        );
    } else {
        let rows_per_chunk = ng.div_ceil(n_threads);
        let table_h_ref = &table_h;
        let table_k_ref = &table_k;
        let table_l_ref = &table_l;
        std::thread::scope(|s| {
            for (phase_chunk, hkl_chunk) in phases
                .chunks_mut(rows_per_chunk * nat)
                .zip(reciprocal_hkl.chunks(rows_per_chunk))
            {
                s.spawn(move || {
                    combine_phase_chunk(
                        phase_chunk,
                        hkl_chunk,
                        table_h_ref,
                        table_k_ref,
                        table_l_ref,
                        hkl_min,
                        nat,
                    );
                });
            }
        });
    }
    phases
}

#[allow(clippy::too_many_arguments)]
fn eval_direct_pair_fused(
    cell: &Matrix3<f64>,
    inverse: &Matrix3<f64>,
    direct_radius: f64,
    alpha: f64,
    positions: &[Vector3<f64>],
    radii: &[f64],
    i: usize,
    j: usize,
    need_virial: bool,
) -> Option<(f64, [f64; 3], [f64; 6])> {
    let displacement = positions[j] - positions[i];
    let gamma = 1.0 / (radii[i] * radii[i] + radii[j] * radii[j]).sqrt();
    let two_over_sqrt_pi = 2.0 / PI.sqrt();
    let mut mat_val = 0.0;
    let mut grad = [0.0; 3];
    let mut vir = [0.0; 6];
    let compute_slope = i < j || need_virial;
    visit_cell_images_indexed(
        cell,
        inverse,
        direct_radius,
        displacement,
        |_, vector, r| {
            let inv_r = 1.0 / r;
            let ar = alpha * r;
            let gr = gamma * r;
            let value = (libm::erfc(ar) - libm::erfc(gr)) * inv_r;
            mat_val += value;
            if compute_slope {
                let slope = (two_over_sqrt_pi
                    * (gamma * (-(gr * gr)).exp() - alpha * (-(ar * ar)).exp())
                    - value)
                    * (inv_r * inv_r);
                if i < j {
                    grad[0] += slope * vector.x;
                    grad[1] += slope * vector.y;
                    grad[2] += slope * vector.z;
                }
                if need_virial {
                    vir[0] += slope * vector.x * vector.x;
                    vir[1] += slope * vector.x * vector.y;
                    vir[2] += slope * vector.x * vector.z;
                    vir[3] += slope * vector.y * vector.y;
                    vir[4] += slope * vector.y * vector.z;
                    vir[5] += slope * vector.z * vector.z;
                }
            }
        },
    )?;
    Some((mat_val, grad, vir))
}

#[allow(clippy::type_complexity)]
fn build_direct_caches(
    cell: &Matrix3<f64>,
    inverse: &Matrix3<f64>,
    direct_radius: f64,
    alpha: f64,
    positions: &[Vector3<f64>],
    radii: &[f64],
    need_virial: bool,
) -> Option<(Vec<f64>, Vec<[f64; 3]>, Option<Vec<[f64; 6]>>)> {
    let n = positions.len();
    let n_pairs = n * (n + 1) / 2;
    let mut direct_matrix = vec![0.0; n * n];
    let mut direct_grad = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    let mut direct_virial = need_virial.then(|| Vec::with_capacity(n_pairs));
    if n_pairs == 0 {
        return Some((direct_matrix, direct_grad, direct_virial));
    }

    let n_threads = ewald_worker_count(n, 48);
    if n_threads <= 1 {
        for j in 0..n {
            for i in 0..=j {
                let (val, grad, vir) = eval_direct_pair_fused(
                    cell,
                    inverse,
                    direct_radius,
                    alpha,
                    positions,
                    radii,
                    i,
                    j,
                    need_virial,
                )?;
                direct_matrix[i * n + j] = val;
                direct_matrix[j * n + i] = val;
                if i < j {
                    direct_grad.push(grad);
                }
                if let Some(ref mut v) = direct_virial {
                    v.push(vir);
                }
            }
        }
    } else {
        let pairs_ij: Vec<(usize, usize)> =
            (0..n).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
        let chunk_size = n_pairs.div_ceil(n_threads);
        let chunks_res: Vec<Option<Vec<(f64, [f64; 3], [f64; 6])>>> = std::thread::scope(|s| {
            let handles: Vec<_> = pairs_ij
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut sub = Vec::with_capacity(chunk.len());
                        for &(i, j) in chunk {
                            sub.push(eval_direct_pair_fused(
                                cell,
                                inverse,
                                direct_radius,
                                alpha,
                                positions,
                                radii,
                                i,
                                j,
                                need_virial,
                            )?);
                        }
                        Some(sub)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().ok().flatten())
                .collect()
        });
        let mut pair_idx = 0usize;
        for sub in chunks_res {
            for (val, grad, vir) in sub? {
                let (i, j) = pairs_ij[pair_idx];
                pair_idx += 1;
                direct_matrix[i * n + j] = val;
                direct_matrix[j * n + i] = val;
                if i < j {
                    direct_grad.push(grad);
                }
                if let Some(ref mut v) = direct_virial {
                    v.push(vir);
                }
            }
        }
    }
    Some((direct_matrix, direct_grad, direct_virial))
}

impl Ewald {
    pub(crate) fn from_cache(structure: &Structure, cache: &EwaldLatticeCache) -> Option<Self> {
        let cell = &structure.lattice.as_ref()?.vectors;
        let (radii, widest_radius) = eeq_radii(structure);
        if !cache.matches_lattice_and_radius(cell, widest_radius) {
            return None;
        }
        Self::from_cache_with_options(structure, cache, radii, true)
    }

    pub(crate) fn from_cache_with_options(
        structure: &Structure,
        cache: &EwaldLatticeCache,
        radii: Vec<f64>,
        need_virial: bool,
    ) -> Option<Self> {
        let positions: Vec<_> = structure
            .positions
            .iter()
            .map(|position| {
                let fractional = cache.inverse * position.coords;
                cache.cell * fractional.map(|value| value - value.floor())
            })
            .collect();
        let phases = compute_phases(cache, &positions);
        let (direct_matrix, direct_grad, virial_opt) = build_direct_caches(
            &cache.cell,
            &cache.inverse,
            cache.direct_radius,
            cache.alpha,
            &positions,
            &radii,
            need_virial,
        )?;
        let direct_virial = match virial_opt {
            Some(v) => OnceLock::from(Some(v)),
            None => OnceLock::new(),
        };
        Some(Self {
            alpha: cache.alpha,
            radii,
            positions,
            direct_radius: cache.direct_radius,
            cell: cache.cell,
            inverse: cache.inverse,
            reciprocal_terms: Arc::clone(&cache.reciprocal_terms),
            reciprocal_sqrt_weights: Arc::clone(&cache.reciprocal_sqrt_weights),
            reciprocal_weight_sum: cache.reciprocal_weight_sum,
            phases,
            direct_matrix,
            direct_grad,
            direct_virial,
        })
    }

    /// Exact diagonal of the EEQ Coulomb matrix `A[i, i] = A_direct[i, i] + diag_shift[i] + sum_G w_G`.
    pub(crate) fn coulomb_diagonal(&self, diag_shift: &[f64]) -> Vec<f64> {
        let n = self.positions.len();
        debug_assert_eq!(diag_shift.len(), n);
        debug_assert_eq!(self.direct_matrix.len(), n * n);
        let recip_diag = self.reciprocal_weight_sum;
        (0..n)
            .map(|i| self.direct_matrix[i * n + i] + diag_shift[i] + recip_diag)
            .collect()
    }

    /// Matrix-free Coulomb operator apply in `O(N^2 + N * N_G)`:
    /// `out = A_direct * v + diag_shift * v + C^T(C v) + S^T(S v)`.
    pub(crate) fn apply_coulomb_matvec(&self, diag_shift: &[f64], v: &[f64], out: &mut [f64]) {
        let n = self.positions.len();
        let ng = self.reciprocal_terms.len();
        debug_assert_eq!(diag_shift.len(), n);
        debug_assert_eq!(v.len(), n);
        debug_assert_eq!(out.len(), n);
        debug_assert_eq!(self.direct_matrix.len(), n * n);
        debug_assert_eq!(self.reciprocal_sqrt_weights.len(), ng);

        for i in 0..n {
            let row = &self.direct_matrix[i * n..(i + 1) * n];
            let mut acc = diag_shift[i] * v[i];
            for j in 0..n {
                acc += row[j] * v[j];
            }
            out[i] = acc;
        }

        if ng == 0 || n == 0 {
            return;
        }

        let phases = &self.phases;
        let sqrt_weights = &self.reciprocal_sqrt_weights;
        let eval_chunk = |k_start: usize, sw_chunk: &[f64], acc: &mut [f64]| {
            for (offset, &sw) in sw_chunk.iter().enumerate() {
                let phase_row = &phases[(k_start + offset) * n..(k_start + offset + 1) * n];
                let mut vc = 0.0;
                let mut vs = 0.0;
                for i in 0..n {
                    let [c, s] = phase_row[i];
                    let vi = v[i];
                    vc += c * vi;
                    vs += s * vi;
                }
                let w = sw * sw;
                let wvc = w * vc;
                let wvs = w * vs;
                for i in 0..n {
                    let [c, s] = phase_row[i];
                    acc[i] += wvc * c + wvs * s;
                }
            }
        };

        let work = ng.saturating_mul(n);
        let n_threads = ewald_worker_count(work, 65_536).min(work / 32_768).min(ng);
        if n_threads <= 1 {
            eval_chunk(0, sqrt_weights, out);
        } else {
            let chunk_size = ng.div_ceil(n_threads);
            let partials: Vec<Vec<f64>> = std::thread::scope(|s| {
                let handles: Vec<_> = sqrt_weights
                    .chunks(chunk_size)
                    .enumerate()
                    .map(|(chunk_idx, sw_chunk)| {
                        let k_start = chunk_idx * chunk_size;
                        s.spawn(move || {
                            let mut local = vec![0.0; n];
                            eval_chunk(k_start, sw_chunk, &mut local);
                            local
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("ewald matvec worker panicked"))
                    .collect()
            });
            for local in partials {
                for (dst, src) in out.iter_mut().zip(local) {
                    *dst += src;
                }
            }
        }
    }

    fn compute_direct_virial(&self) -> Option<Vec<[f64; 6]>> {
        let n = self.positions.len();
        let n_pairs = n * (n + 1) / 2;
        if n_pairs == 0 {
            return Some(Vec::new());
        }
        let eval_vir = |i: usize, j: usize| -> Option<[f64; 6]> {
            let displacement = self.positions[j] - self.positions[i];
            let gamma =
                1.0 / (self.radii[i] * self.radii[i] + self.radii[j] * self.radii[j]).sqrt();
            let two_over_sqrt_pi = 2.0 / PI.sqrt();
            let mut vir = [0.0; 6];
            visit_cell_images_indexed(
                &self.cell,
                &self.inverse,
                self.direct_radius,
                displacement,
                |_, vector, r| {
                    let inv_r = 1.0 / r;
                    let ar = self.alpha * r;
                    let gr = gamma * r;
                    let value = (libm::erfc(ar) - libm::erfc(gr)) * inv_r;
                    let slope = (two_over_sqrt_pi
                        * (gamma * (-(gr * gr)).exp() - self.alpha * (-(ar * ar)).exp())
                        - value)
                        * (inv_r * inv_r);
                    vir[0] += slope * vector.x * vector.x;
                    vir[1] += slope * vector.x * vector.y;
                    vir[2] += slope * vector.x * vector.z;
                    vir[3] += slope * vector.y * vector.y;
                    vir[4] += slope * vector.y * vector.z;
                    vir[5] += slope * vector.z * vector.z;
                },
            )?;
            Some(vir)
        };

        let n_threads = ewald_worker_count(n, 48);
        if n_threads <= 1 {
            let mut out = Vec::with_capacity(n_pairs);
            for j in 0..n {
                for i in 0..=j {
                    out.push(eval_vir(i, j)?);
                }
            }
            Some(out)
        } else {
            let pairs_ij: Vec<(usize, usize)> =
                (0..n).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
            let chunk_size = n_pairs.div_ceil(n_threads);
            let chunks_res: Vec<Option<Vec<[f64; 6]>>> = std::thread::scope(|s| {
                let handles: Vec<_> = pairs_ij
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut sub = Vec::with_capacity(chunk.len());
                            for &(i, j) in chunk {
                                sub.push(eval_vir(i, j)?);
                            }
                            Some(sub)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().ok().flatten())
                    .collect()
            });
            let mut out = Vec::with_capacity(n_pairs);
            for sub in chunks_res {
                out.extend(sub?);
            }
            Some(out)
        }
    }

    /// Contract `-z^T (dA) q` using cached direct-space derivatives and reciprocal phases.
    /// Skips virial accumulation (and direct virial computation) when `need_virial == false`.
    pub(crate) fn contract_coulomb_derivatives_with_virial(
        &self,
        charges: &[f64],
        adjoint: &[f64],
        need_virial: bool,
        gradient: &mut [Vector3<f64>],
        virial: &mut Matrix3<f64>,
    ) -> Option<()> {
        let n = self.positions.len();
        if charges.len() != n || adjoint.len() < n || gradient.len() != n {
            return None;
        }
        if self.direct_grad.len() != n * n.saturating_sub(1) / 2 {
            return None;
        }

        // 1. Direct-space gradient contraction over packed i < j cache (zero image loops).
        let mut grad_idx = 0usize;
        for j in 0..n {
            let qj = charges[j];
            let zj = adjoint[j];
            let mut gj = Vector3::zeros();
            for i in 0..j {
                let weight = -(adjoint[i] * qj + zj * charges[i]);
                let dg = self.direct_grad[grad_idx];
                grad_idx += 1;
                let wx = weight * dg[0];
                let wy = weight * dg[1];
                let wz = weight * dg[2];
                gj.x += wx;
                gj.y += wy;
                gj.z += wz;
                gradient[i].x -= wx;
                gradient[i].y -= wy;
                gradient[i].z -= wz;
            }
            gradient[j] += gj;
        }

        // 2. Direct-space virial contraction over packed i <= j cache (only when requested).
        if need_virial {
            let vir_pairs = self
                .direct_virial
                .get_or_init(|| self.compute_direct_virial())
                .as_ref()?;
            let mut v_acc = [0.0_f64; 6];
            let mut vir_idx = 0usize;
            for j in 0..n {
                let qj = charges[j];
                let zj = adjoint[j];
                for i in 0..j {
                    let weight = -(adjoint[i] * qj + zj * charges[i]);
                    let dv = vir_pairs[vir_idx];
                    vir_idx += 1;
                    for m in 0..6 {
                        v_acc[m] += weight * dv[m];
                    }
                }
                let weight_diag = -zj * qj;
                let dv = vir_pairs[vir_idx];
                vir_idx += 1;
                for m in 0..6 {
                    v_acc[m] += weight_diag * dv[m];
                }
            }
            virial[(0, 0)] += v_acc[0];
            virial[(0, 1)] += v_acc[1];
            virial[(1, 0)] += v_acc[1];
            virial[(0, 2)] += v_acc[2];
            virial[(2, 0)] += v_acc[2];
            virial[(1, 1)] += v_acc[3];
            virial[(1, 2)] += v_acc[4];
            virial[(2, 1)] += v_acc[4];
            virial[(2, 2)] += v_acc[5];
        }

        // 3. Reciprocal-space contraction (skipping virial tensor terms when !need_virial).
        let alpha = self.alpha;
        let inv_2alpha2 = 0.5 / alpha.powi(2);
        let reciprocal_terms = &self.reciprocal_terms;
        let phases = &self.phases;
        let ng = reciprocal_terms.len();
        let eval_recip_chunk = |k_start: usize,
                                terms_chunk: &[(Vector3<f64>, f64)],
                                grad_acc: &mut [Vector3<f64>],
                                virial_acc: &mut Matrix3<f64>| {
            for (offset, (vector, coefficient)) in terms_chunk.iter().enumerate() {
                let phase_row = &phases[(k_start + offset) * n..(k_start + offset + 1) * n];
                let mut qc = 0.0;
                let mut qs = 0.0;
                let mut zc = 0.0;
                let mut zs = 0.0;
                for i in 0..n {
                    let [c, s] = phase_row[i];
                    qc += charges[i] * c;
                    qs += charges[i] * s;
                    zc += adjoint[i] * c;
                    zs += adjoint[i] * s;
                }
                if need_virial {
                    let rho = zc * qc + zs * qs;
                    *virial_acc -= coefficient
                        * rho
                        * ((2.0 / vector.norm_squared() + inv_2alpha2)
                            * vector
                            * vector.transpose()
                            - Matrix3::identity());
                }
                for i in 0..n {
                    let [c, s] = phase_row[i];
                    let weight = coefficient
                        * ((adjoint[i] * qc + charges[i] * zc) * s
                            - (adjoint[i] * qs + charges[i] * zs) * c);
                    grad_acc[i] += weight * vector;
                }
            }
        };
        let n_recip_threads = ewald_worker_count(ng.saturating_mul(n), 4096).min(ng);
        if n_recip_threads <= 1 || ng == 0 || n == 0 {
            eval_recip_chunk(0, reciprocal_terms, gradient, virial);
        } else {
            let chunk_size = ng.div_ceil(n_recip_threads);
            let partials: Vec<(Vec<Vector3<f64>>, Matrix3<f64>)> = std::thread::scope(|s| {
                let handles: Vec<_> = reciprocal_terms
                    .chunks(chunk_size)
                    .enumerate()
                    .map(|(chunk_idx, term_chunk)| {
                        let k_start = chunk_idx * chunk_size;
                        s.spawn(move || {
                            let mut local_grad = vec![Vector3::zeros(); n];
                            let mut local_virial = Matrix3::zeros();
                            eval_recip_chunk(
                                k_start,
                                term_chunk,
                                &mut local_grad,
                                &mut local_virial,
                            );
                            (local_grad, local_virial)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().ok())
                    .collect::<Option<Vec<_>>>()
            })?;
            for (local_grad, local_virial) in partials {
                for (g, lg) in gradient.iter_mut().zip(local_grad) {
                    *g += lg;
                }
                if need_virial {
                    *virial += local_virial;
                }
            }
        }
        // Alpha derivatives add a constant matrix. Their contraction vanishes
        // because the fixed-charge adjoint satisfies sum(z_atomic) = 0.
        Some(())
    }
}

#[allow(dead_code)]
pub(super) fn ewald(structure: &Structure) -> Option<Ewald> {
    let cache = EwaldLatticeCache::new(structure)?;
    Ewald::from_cache(structure, &cache)
}

pub(super) fn fill_coulomb_matrix(
    structure: &Structure,
    matrix: &mut DMatrix<f64>,
    ewald: &Ewald,
) -> Option<()> {
    let Ewald {
        alpha,
        radii,
        reciprocal_terms,
        reciprocal_sqrt_weights,
        phases,
        direct_matrix,
        ..
    } = ewald;
    let alpha = *alpha;
    let n = structure.natoms;
    if direct_matrix.len() != n * n || radii.len() != n {
        return None;
    }
    let ng = reciprocal_terms.len();

    // 1. Reciprocal structure-factor Gram product: C^T C + S^T S via SIMD GEMM.
    if ng > 0 && n > 0 {
        debug_assert_eq!(reciprocal_sqrt_weights.len(), ng);
        let mut c_data = vec![0.0; ng * n];
        let mut s_data = vec![0.0; ng * n];
        for i in 0..n {
            let col_off = i * ng;
            for k in 0..ng {
                let sw = reciprocal_sqrt_weights[k];
                let [c, s] = phases[k * n + i];
                c_data[col_off + k] = sw * c;
                s_data[col_off + k] = sw * s;
            }
        }
        let c_mat = DMatrix::from_vec(ng, n, c_data);
        let s_mat = DMatrix::from_vec(ng, n, s_data);
        let gram = if ewald_worker_count(ng.saturating_mul(n), 4096) >= 2 {
            let (mut gram_c, gram_s) = std::thread::scope(|s| {
                let h = s.spawn(|| s_mat.tr_mul(&s_mat));
                let gram_c = c_mat.tr_mul(&c_mat);
                Some((gram_c, h.join().ok()?))
            })?;
            gram_c += gram_s;
            gram_c
        } else {
            let mut gram = c_mat.tr_mul(&c_mat);
            gram += s_mat.tr_mul(&s_mat);
            gram
        };
        for i in 0..n {
            for j in 0..=i {
                let v = gram[(i, j)];
                matrix[(i, j)] = v;
                matrix[(j, i)] = v;
            }
        }
    } else {
        for i in 0..n {
            for j in 0..=i {
                matrix[(i, j)] = 0.0;
                matrix[(j, i)] = 0.0;
            }
        }
    }

    // 2. Add cached single-pass real-space Ewald sums + atomic self-energy diagonal.
    let self_shift = 2.0 * alpha / PI.sqrt();
    for i in 0..n {
        for j in 0..i {
            let total = matrix[(i, j)] + direct_matrix[i * n + j];
            matrix[(i, j)] = total;
            matrix[(j, i)] = total;
        }
        let diag_extra = get_eeq_eta(structure.elements[i].atomic_number())
            + SQRT_2_OVER_PI / radii[i]
            - self_shift;
        matrix[(i, i)] += direct_matrix[i * n + i] + diag_extra;
    }
    Some(())
}

#[cfg(test)]
mod pair_image_bounds_tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn analytic_image_ranges_match_full_skew_lattice_enumeration() {
        let cell = Matrix3::from_columns(&[
            Vector3::new(9.0, 0.5, 0.0),
            Vector3::new(2.3, 8.5, 0.4),
            Vector3::new(1.1, 2.0, 7.7),
        ]);
        let inverse = cell.try_inverse().unwrap();
        let radius = 25.0;
        let ewald = Ewald {
            alpha: 0.17,
            radii: Vec::new(),
            positions: Vec::new(),
            direct_radius: radius,
            cell,
            inverse,
            reciprocal_terms: Arc::from([]),
            reciprocal_sqrt_weights: Arc::from([]),
            reciprocal_weight_sum: 0.0,
            phases: Vec::new(),
            direct_matrix: Vec::new(),
            direct_grad: Vec::new(),
            direct_virial: OnceLock::new(),
        };
        let extent = ewald.cell.column_iter().map(|col| col.norm()).sum::<f64>();
        let old_images = translations(&ewald.cell, radius + extent).unwrap();
        for displacement in [
            Vector3::zeros(),
            Vector3::new(3.1, -2.8, 1.5),
            Vector3::new(-8.3, 6.2, -6.1),
            Vector3::new(2.6, 8.9, 6.5),
            Vector3::new(-0.01, 0.03, 0.99),
        ] {
            let index = |cart: Vector3<f64>| {
                let f = ewald.inverse * (cart - displacement);
                (f.x.round() as i32, f.y.round() as i32, f.z.round() as i32)
            };
            let old: BTreeSet<_> = old_images
                .iter()
                .filter_map(|t| {
                    let vector = displacement + t;
                    let r = vector.norm();
                    (r > 1.0e-12 && r <= radius).then(|| index(vector))
                })
                .collect();
            let mut new = BTreeSet::new();
            visit_direct_images(&ewald, displacement, |vector, _| {
                assert!(new.insert(index(vector)), "image visited twice");
            })
            .unwrap();
            assert_eq!(
                new, old,
                "skew-cell translation range must preserve all images"
            );
        }
    }
}
