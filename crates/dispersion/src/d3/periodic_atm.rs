// SPDX-License-Identifier: LGPL-3.0-or-later
//! Periodic image-triplet tasks; arithmetic and multiplicities follow `atm.rs`.
//! Geometry is rebuilt on every call. No atomic floating-point accumulation.
//! Image rows are flat SoA (`dx, dy, dz, r2, ir, power`); basis-pair `sqrt|c6|`
//! and `dc6/c6` are tabulated once per evaluation, and each `k` segment runs the
//! shared SymPy-verified fixed-lane stack micro-kernels of `atm.rs` with zero
//! per-task heap allocations and hoisted `c9` (one division per triangle).
use super::{atm, execution::Execution, model::D3Model, Result};
use mctc::{env::Real, io::Structure};
use std::ops::Range;

const CANDIDATES_PER_TASK: usize = 65_536;

/// Flat SoA list of the images (j <= i, translation) within the cutoff of atom i.
#[derive(Default)]
struct Images {
    atom: Vec<u32>,
    translation: Vec<u32>,
    dx: Vec<Real>,
    dy: Vec<Real>,
    dz: Vec<Real>,
    r2: Vec<Real>,
    ir: Vec<Real>,
    /// Pair damping factor `(r0_ij / r_ij)^((alp + 2) / 3)`.
    power: Vec<Real>,
}
impl Images {
    #[inline]
    fn len(&self) -> usize {
        self.r2.len()
    }
    #[inline]
    fn vector(&self, m: usize) -> [Real; 3] {
        [self.dx[m], self.dy[m], self.dz[m]]
    }
}

/// Array-of-structs view of one image, for regression tests only.
#[cfg(test)]
#[derive(Clone, Copy)]
struct Image {
    vector: [Real; 3],
    r2: Real,
    translation: usize,
    power: Real,
}
#[cfg(test)]
impl Images {
    fn iter(&self) -> ImageIter<'_> {
        ImageIter {
            images: self,
            next: 0,
        }
    }
}
#[cfg(test)]
struct ImageIter<'a> {
    images: &'a Images,
    next: usize,
}
#[cfg(test)]
impl Iterator for ImageIter<'_> {
    type Item = Image;
    fn next(&mut self) -> Option<Image> {
        let m = self.next;
        (m < self.images.len()).then(|| {
            self.next += 1;
            Image {
                vector: self.images.vector(m),
                r2: self.images.r2[m],
                translation: self.images.translation[m] as usize,
                power: self.images.power[m],
            }
        })
    }
}
#[cfg(test)]
impl<'a> IntoIterator for &'a Images {
    type Item = Image;
    type IntoIter = ImageIter<'a>;
    fn into_iter(self) -> ImageIter<'a> {
        self.iter()
    }
}

struct Row {
    images: Images,
    offsets: Vec<usize>,
    // Translation-major: neighboring basis-atom pairs occupy adjacent f64 lanes.
    powers: Vec<Real>,
    // Thin cells index the image powers directly by translation rank.
    presence: Vec<u64>,
    // Word zero starts at rank zero. Each pair has at most 512 translations.
    prefix: Vec<u16>,
}

impl Row {
    #[inline]
    fn cached_power(&self, k: usize, translation: usize, words: usize) -> Real {
        if self.presence.is_empty() {
            return self.powers[translation * (self.offsets.len() - 1) + k];
        }
        let word = translation / 64;
        let mask = self.presence[k * words + word];
        let bit = 1u64 << (translation % 64);
        if mask & bit == 0 {
            return 0.0;
        }
        let prior = if word == 0 {
            0
        } else {
            usize::from(self.prefix[k * (words - 1) + word - 1])
        };
        let rank = prior + (mask & (bit - 1)).count_ones() as usize;
        self.images.power[self.offsets[k] + rank]
    }
}
struct Task {
    center: usize,
    images: Range<usize>,
    work: usize,
}

pub(super) struct AtmResult {
    pub energies: Vec<Real>,
    pub dedcn: Vec<Real>,
    pub gradient: Vec<[Real; 3]>,
    pub sigma: [[Real; 3]; 3],
}
impl AtmResult {
    fn zero<const D: bool>(n: usize) -> Self {
        Self {
            energies: vec![0.0; n],
            dedcn: if D { vec![0.0; n] } else { Vec::new() },
            gradient: if D { vec![[0.0; 3]; n] } else { Vec::new() },
            sigma: [[0.0; 3]; 3],
        }
    }
    fn add_slice<const D: bool>(&mut self, data: &[Real]) {
        let n = self.energies.len();
        for (a, b) in self.energies.iter_mut().zip(&data[..n]) {
            *a += b;
        }
        if D {
            for (a, b) in self.dedcn.iter_mut().zip(&data[n..2 * n]) {
                *a += b;
            }
            for (a, b) in self
                .gradient
                .as_flattened_mut()
                .iter_mut()
                .zip(&data[2 * n..5 * n])
            {
                *a += b;
            }
            for r in 0..3 {
                for c in 0..3 {
                    self.sigma[r][c] += data[5 * n + 3 * r + c];
                }
            }
        }
    }
}
struct Accumulator<'a> {
    energies: &'a mut [Real],
    dedcn: &'a mut [Real],
    gradient: &'a mut [[Real; 3]],
    sigma: &'a mut [[Real; 3]],
}
impl<'a> Accumulator<'a> {
    fn from_slice<const D: bool>(data: &'a mut [Real], n: usize) -> Self {
        let (energies, data) = data.split_at_mut(n);
        let (dedcn, data) = data.split_at_mut(if D { n } else { 0 });
        let (gradient, data) = data.split_at_mut(if D { 3 * n } else { 0 });
        let (sigma, _) = data.split_at_mut(if D { 9 } else { 0 });
        Self {
            energies,
            dedcn,
            gradient: gradient.as_chunks_mut::<3>().0,
            sigma: sigma.as_chunks_mut::<3>().0,
        }
    }
}
#[inline]
fn norm2(v: [Real; 3]) -> Real {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

fn neighbors(
    i: usize,
    mol: &Structure,
    translations: &[[Real; 3]],
    cutoff2: Real,
    model: &D3Model,
    power_exponent: Real,
    cache: bool,
) -> Row {
    let mut images = Images::default();
    let mut offsets = Vec::with_capacity(i + 2);
    offsets.push(0);
    let compact = mol.periodic != mctc::io::PeriodicBoundary::Bulk;
    let words = translations.len().div_ceil(64);
    let mut presence = if cache && compact {
        vec![0; (i + 1) * words]
    } else {
        Vec::new()
    };
    let mut prefix = if cache && compact {
        Vec::with_capacity((i + 1) * words.saturating_sub(1))
    } else {
        Vec::new()
    };
    let mut powers = if cache && !compact {
        vec![0.0; (i + 1) * translations.len()]
    } else {
        Vec::new()
    };
    let origin = mol.positions[i];
    for j in 0..=i {
        let p = mol.positions[j];
        let r0 = (4.0 / 3.0) * model.vdw_radius(j, i);
        for (translation, t) in translations.iter().enumerate() {
            if cache && compact && translation != 0 && translation % 64 == 0 {
                prefix.push((images.len() - offsets[j]) as u16);
            }
            let v = [
                p.x + t[0] - origin.x,
                p.y + t[1] - origin.y,
                p.z + t[2] - origin.z,
            ];
            let r2 = norm2(v);
            if r2 <= cutoff2 && r2 >= Real::EPSILON {
                let ir = 1.0 / r2.sqrt();
                let power = atm::pair_power(r0 * ir, power_exponent);
                if cache && compact {
                    presence[j * words + translation / 64] |= 1u64 << (translation % 64);
                } else if cache {
                    powers[translation * (i + 1) + j] = power;
                }
                images.atom.push(j as u32);
                images.translation.push(translation as u32);
                images.dx.push(v[0]);
                images.dy.push(v[1]);
                images.dz.push(v[2]);
                images.r2.push(r2);
                images.ir.push(ir);
                images.power.push(power);
            }
        }
        offsets.push(images.len());
    }
    Row {
        images,
        offsets,
        powers,
        presence,
        prefix,
    }
}

// Bounded translation-difference lookup: rows/columns are existing image IDs.
// Larger or ill-conditioned image boxes retain the combined power expression.
fn translation_differences(mol: &Structure, translations: &[[Real; 3]]) -> Option<Vec<usize>> {
    let nt = translations.len();
    if nt == 0 || nt > 512 {
        return None;
    }
    let bytes_per_pair = if mol.periodic == mctc::io::PeriodicBoundary::Bulk {
        8 * nt
    } else {
        let words = nt.div_ceil(64);
        8 * words + 2 * (words - 1)
    };
    let bytes = mol
        .natoms
        .checked_mul(mol.natoms.checked_add(1)?)?
        .checked_div(2)?
        .checked_mul(bytes_per_pair)?;
    if bytes > 64 * 1024 * 1024 {
        return None;
    }
    let inverse = mol.lattice.as_ref()?.vectors.try_inverse()?;
    let mut labels = Vec::with_capacity(nt);
    let mut lower = [i32::MAX; 3];
    let mut upper = [i32::MIN; 3];
    for t in translations {
        let f = inverse * nalgebra::Vector3::from(*t);
        let mut key = [0_i32; 3];
        for c in 0..3 {
            let rounded = f[c].round();
            if !rounded.is_finite() || rounded.abs() > 1_000_000.0 || (f[c] - rounded).abs() > 1e-7
            {
                return None;
            }
            key[c] = rounded as i32;
            lower[c] = lower[c].min(key[c]);
            upper[c] = upper[c].max(key[c]);
        }
        labels.push(key);
    }
    let dims = std::array::from_fn::<_, 3, _>(|c| (upper[c] - lower[c] + 1) as usize);
    let volume = dims[0].checked_mul(dims[1])?.checked_mul(dims[2])?;
    if volume > 4096 {
        return None;
    }
    let index = |key: [i32; 3]| {
        let p = [key[0] - lower[0], key[1] - lower[1], key[2] - lower[2]];
        if (0..3).any(|c| p[c] < 0 || p[c] as usize >= dims[c]) {
            None
        } else {
            Some((p[0] as usize * dims[1] + p[1] as usize) * dims[2] + p[2] as usize)
        }
    };
    let mut grid = vec![usize::MAX; volume];
    for (t, &label) in labels.iter().enumerate() {
        let slot = &mut grid[index(label)?];
        if *slot != usize::MAX {
            return None;
        }
        *slot = t;
    }
    let mut differences = Vec::with_capacity(nt * nt);
    for j in &labels {
        for k in &labels {
            let key = [k[0] - j[0], k[1] - j[1], k[2] - j[2]];
            differences.push(index(key).map_or(usize::MAX, |p| grid[p]));
        }
    }
    Some(differences)
}

#[cfg(test)]
#[inline]
fn geometry(
    rij2: Real,
    rik2: Real,
    rjk2: Real,
    r0: Real,
    exponent: Real,
    cached_power: Real,
) -> (Real, Real, Real, Real) {
    let squared = rij2 * rik2 * rjk2;
    let product = squared.sqrt();
    let cubed = squared * product;
    let fifth = cubed * squared;
    let power = if cached_power.is_finite() && cached_power > 0.0 {
        cached_power
    } else {
        (r0 / product).powf(exponent / 3.0)
    };
    let damping = 1.0 / (1.0 + 6.0 * power);
    let angular = 0.375 * (rij2 + rjk2 - rik2) * (rij2 - rjk2 + rik2) * (-rij2 + rjk2 + rik2)
        / fifth
        + 1.0 / cubed;
    (angular, damping, fifth, power)
}
/// Geometry for one evaluation only; never retained across coordinate/cell updates.
pub(super) struct Prepared {
    n: usize,
    nt: usize,
    s9: Real,
    alp: Real,
    cutoff2: Real,
    cartesian_multiplicity: bool,
    rows: Vec<Row>,
    differences: Vec<usize>,
    tasks: Vec<Task>,
}

pub(super) fn prepare(
    s9: Real,
    alp: Real,
    cartesian_multiplicity: bool,
    mol: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    execution: &Execution,
) -> Result<Prepared> {
    let mut plan = Prepared {
        n: mol.natoms,
        nt: translations.len(),
        s9,
        alp,
        cutoff2: cutoff * cutoff,
        cartesian_multiplicity,
        rows: Vec::new(),
        differences: Vec::new(),
        tasks: Vec::new(),
    };
    if s9.abs() < Real::EPSILON {
        return Ok(plan);
    }
    #[cfg(test)]
    let started = std::time::Instant::now();
    plan.differences = translation_differences(mol, translations).unwrap_or_default();
    let cached = !plan.differences.is_empty();
    plan.rows = execution.map(plan.n, |i| {
        neighbors(
            i,
            mol,
            translations,
            plan.cutoff2,
            model,
            (alp + 2.0) / 3.0,
            cached,
        )
    })?;
    for (i, row) in plan.rows.iter().enumerate() {
        let mut start = 0;
        let mut work = 0;
        for end in 0..row.images.len() {
            work += row.offsets[row.images.atom[end] as usize + 1];
            if work >= CANDIDATES_PER_TASK {
                plan.tasks.push(Task {
                    center: i,
                    images: start..end + 1,
                    work,
                });
                start = end + 1;
                work = 0;
            }
        }
        if start < row.images.len() {
            plan.tasks.push(Task {
                center: i,
                images: start..row.images.len(),
                work,
            });
        }
    }
    // Keep each center's image rows cache-local; heavy centers enter first.
    // Candidate-count packet boundaries and reduction order are worker independent.
    plan.tasks
        .sort_by_key(|t| (std::cmp::Reverse(t.center), std::cmp::Reverse(t.work)));
    #[cfg(test)]
    if std::env::var_os("D3_PROFILE_PERIODIC").is_some() {
        eprintln!(
            "ATM_PREP T={} ms={} tasks={}",
            execution.threads,
            started.elapsed().as_secs_f64() * 1e3,
            plan.tasks.len()
        );
    }
    Ok(plan)
}

impl Prepared {
    pub(super) fn evaluate<const D: bool>(
        self,
        model: &D3Model,
        c6: &[Real],
        dc6: &[Real],
        execution: &Execution,
    ) -> Result<AtmResult> {
        let n = self.n;
        let mut result = AtmResult::zero::<D>(n);
        if self.tasks.is_empty() {
            return Ok(result);
        }
        #[cfg(test)]
        let started = std::time::Instant::now();
        let used = if D { 5 * n + 9 } else { n };
        // A full 128-byte guard separates packet writes for any base alignment.
        let stride = used.div_ceil(16) * 16 + 16;
        let count = self.tasks.len().checked_mul(stride).ok_or_else(|| {
            super::Error::InvalidInput("periodic D3 scratch size overflow".into())
        })?;
        let mut scratch = vec![0.0; count];
        let pairs = PairTable::new::<D>(n, c6, dc6, execution)?;
        let kernel = kernel::Kernel {
            n,
            nt: self.nt,
            s9: self.s9,
            exponent: self.alp + 2.0,
            third: (self.alp + 2.0) / 3.0,
            cutoff2: self.cutoff2,
            cartesian_multiplicity: self.cartesian_multiplicity,
            cached: !self.differences.is_empty(),
            rows: &self.rows,
            differences: &self.differences,
            model,
            pairs: &pairs,
        };
        execution.for_each_chunk_mut(&mut scratch, stride, |index, storage| {
            #[cfg(test)]
            let task_start = std::time::Instant::now();
            kernel.evaluate::<D>(&self.tasks[index], storage);
            #[cfg(test)]
            {
                storage[used] = task_start.elapsed().as_secs_f64();
                #[cfg(not(target_arch = "wasm32"))]
                {
                    storage[used + 1] = rayon::current_thread_index().unwrap_or(0) as f64;
                }
            }
        })?;
        #[cfg(test)]
        let computed = started.elapsed().as_secs_f64();
        #[cfg(test)]
        let mut busy = vec![0.0; execution.threads];
        #[cfg(test)]
        for part in scratch.chunks(stride) {
            busy[(part[used + 1] as usize).min(execution.threads - 1)] += part[used];
        }
        for partial in scratch.chunks(stride) {
            result.add_slice::<D>(partial);
        }
        #[cfg(test)]
        if std::env::var_os("D3_PROFILE_PERIODIC").is_some() {
            eprintln!(
                "WORKER_BUSY_MS {:?}",
                busy.iter().map(|v| v * 1e3).collect::<Vec<_>>()
            );
            eprintln!(
                "ATM_STAGE D={D} T={} kernel_ms={} reduce_ms={} tasks={}",
                execution.threads,
                computed * 1e3,
                (started.elapsed().as_secs_f64() - computed) * 1e3,
                self.tasks.len()
            );
        }
        Ok(result)
    }
}

/// Basis-pair C6 data in packed lower-triangular order `a (a + 1) / 2 + b`, a >= b:
/// `sc6 = sqrt|c6_ab|`, `dlog = [dc6_ab / c6_ab, dc6_ba / c6_ab]` (derivatives only).
/// Removes the sqrt and all six `dc6/c6` divisions from the triangle loop.
struct PairTable {
    sc6: Vec<Real>,
    dlog: Vec<[Real; 2]>,
}
impl PairTable {
    fn new<const D: bool>(
        n: usize,
        c6: &[Real],
        dc6: &[Real],
        execution: &Execution,
    ) -> Result<Self> {
        let mut ranges = super::execution::pair_row_ranges(n);
        ranges.sort_by_key(|r| r.start);
        let blocks = execution.map(ranges.len(), |block| {
            let rows = ranges[block].clone();
            let size = tri(rows.end) - tri(rows.start);
            let mut sc6 = Vec::with_capacity(size);
            let mut dlog = Vec::with_capacity(if D { size } else { 0 });
            for a in rows {
                for b in 0..=a {
                    let value = c6[a * n + b];
                    sc6.push(value.abs().sqrt());
                    if D {
                        dlog.push(atm::pair_dlog(value, dc6[a * n + b], dc6[b * n + a]));
                    }
                }
            }
            (sc6, dlog)
        })?;
        let (sc6, dlog): (Vec<_>, Vec<_>) = blocks.into_iter().unzip();
        Ok(Self {
            sc6: sc6.concat(),
            dlog: dlog.concat(),
        })
    }
}
#[inline]
fn tri(a: usize) -> usize {
    a * (a + 1) / 2
}

mod kernel;
#[cfg(test)]
mod tests;
