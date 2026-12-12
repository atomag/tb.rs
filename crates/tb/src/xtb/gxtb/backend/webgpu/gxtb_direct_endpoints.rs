//! Reverse shell windows without expanding individual gradient and strain components.
use super::*;
use crate::basis::BasisSet;

pub(super) struct Window {
    pub(super) pairs: wgpu::Buffer,
    pub(super) records: wgpu::Buffer,
    pub(super) endpoints: Option<Molecular>,
}

pub(super) struct Molecular {
    // Shell owners and exclusive H0 column ends are needed only while recording.
    owners: Vec<usize>,
    pub(super) ends: Vec<usize>,
    table: wgpu::Buffer,
}

impl Molecular {
    pub(super) fn new(
        build: &mut Recorder<'_>, basis: &BasisSet, projectors: &[[u32; 4]],
    ) -> Result<Self> {
        let nat = basis.ish_at.len();
        if basis.nsh == 0 || basis.sh2at.len() != basis.nsh || basis.nsh_at.len() != nat {
            return Err(Error::InvalidInput("inconsistent molecular shell counts".into()));
        }
        let mut owners = basis.sh2at.clone();
        owners.extend(projectors.iter().map(|s| s[0] as usize));
        let mut table = Vec::with_capacity(4 * nat + basis.nsh);
        let mut proj = basis.nsh;
        let mut next = 0;
        for atom in 0..nat {
            let start = basis.ish_at[atom];
            let length = basis.nsh_at[atom];
            if start != next || length == 0 || length > basis.nsh - next
                || basis.sh2at[start..start + length].iter().any(|&i| i != atom)
            {
                return Err(Error::InvalidInput("unordered molecular shell owners".into()));
            }
            let end = start + length;
            next = end;
            let first = proj;
            while proj < owners.len() && owners[proj] == atom {
                proj += 1;
            }
            table.extend([u32n(start)?, u32n(end)?, u32n(first)?, u32n(proj)?]);
        }
        if next != basis.nsh || proj != owners.len() {
            return Err(Error::InvalidInput("incomplete molecular shell or projector intervals".into()));
        }
        let mut ends = Vec::with_capacity(basis.nsh);
        let mut total = 0usize;
        for &atom in &basis.sh2at {
            // Each column ends after the complete onsite block of its owner.
            let height = table[4 * atom + 1];
            table.push(height);
            total = total.checked_add(height as usize)
                .ok_or_else(|| Error::InvalidInput("finite shell extent overflow".into()))?;
            ends.push(total);
        }
        Ok(Self { owners, ends, table: build.storage("molecular shell intervals", &table)? })
    }

    // Each column starts at row zero. After the first partial column, all row
    // intervals form one prefix. The column owners form a third interval.
    fn window(&self, first: usize, count: usize, acp: bool) -> Result<([u32; 4], [u32; 4])> {
        let nsh = self.ends.len();
        let locate = |k| {
            if acp {
                (nsh + k / nsh, k % nsh, nsh)
            } else {
                let col = self.ends.partition_point(|&end| end <= k);
                let base = if col == 0 { 0 } else { self.ends[col - 1] };
                (col, k - base, self.ends[col] - base)
            }
        };
        let (col, row, height) = locate(first);
        let (last, tail, _) = locate(first + count - 1);
        let prefix = if last == col {
            0
        } else if last == col + 1 {
            tail + 1
        } else if acp {
            nsh
        } else {
            // H0 column heights never decrease.
            (self.ends[last - 1] - self.ends[last - 2]).max(tail + 1)
        };
        let mut spans = [
            (0, if prefix == 0 { 0 } else { self.owners[prefix - 1] + 1 }),
            (self.owners[row], self.owners[if col == last { tail } else { height - 1 }] + 1),
            (self.owners[col], self.owners[last] + 1),
        ];
        spans.sort_unstable();
        let mut starts = [0; 4];
        let mut limits = [0; 4];
        let mut previous = 0;
        let mut groups = 0;
        for (slot, (lo, hi)) in spans.into_iter().enumerate() {
            let begin = lo.max(previous);
            groups += hi.saturating_sub(begin);
            starts[slot] = u32n(begin)?;
            limits[slot] = u32n(groups)?;
            previous = previous.max(hi);
        }
        starts[3] = u32n(nsh)?;
        limits[3] = u32n(self.owners.len())?;
        Ok((starts, limits))
    }
}

// Image counts vary by shell pair. Keep one run per contiguous endpoint
// interval, including inactive image slots to preserve the reduction order.
fn image_runs(domain: &image_directory::Domain, first: usize, count: usize) -> Result<(usize, Vec<u32>)> {
    use std::collections::BTreeMap;
    let mut routes = BTreeMap::<usize, Vec<u32>>::new();
    if count > 1024 {
        return Err(Error::InvalidInput("image window exceeds endpoint encoding".into()));
    }
    for (start, end, [row, col]) in domain.owner_runs(first, count) {
        let mut add = |atom, mask: u32| {
            let runs = routes.entry(atom).or_default();
            // Two ten-bit inclusive indices and two endpoint bits.
            if let Some(prev) = runs.last_mut() {
                if *prev >> 20 == mask && ((*prev >> 10) & 1023) + 1 == start {
                    *prev = (mask << 20) | ((end - 1) << 10) | (*prev & 1023);
                    return;
                }
            }
            runs.push((mask << 20) | ((end - 1) << 10) | start);
        };
        if row == col {
            add(row, 3);
        } else {
            add(row, 1);
            add(col, 2);
        }
    }
    let groups = routes.len();
    let mut words = vec![0; 3 * groups];
    for (slot, (atom, runs)) in routes.into_iter().enumerate() {
        let begin = u32n(words.len())?;
        words.extend(runs);
        let end = u32n(words.len())?;
        words[3 * slot..3 * slot + 3].copy_from_slice(&[u32n(atom)?, begin, end]);
    }
    Ok((groups, words))
}

pub(super) fn gather(
    build: &mut Recorder<'_>, scratch: &Window, rows: Rows, output: &wgpu::Buffer,
    first: usize, count: usize, acp: bool, domain: Option<&image_directory::Domain>,
) -> Result<()> {
    let (table, starts, limits) = match (&scratch.endpoints, domain) {
        (Some(layout), None) => {
            let (starts, limits) = layout.window(first, count, acp)?;
            (layout.table.clone(), starts, limits)
        }
        (None, Some(domain)) => {
            let (groups, words) = image_runs(domain, first, count)?;
            (build.storage("image endpoint runs", &words)?, [0; 4], [0, 0, u32n(groups)?, 0])
        }
        _ => return Err(Error::InvalidInput("inconsistent integral window topology".into())),
    };
    let params = build.uniform("integral endpoint gather", &[
        [u32n(count)?, limits[2], u32n(rows.nat)?, 0],
        [u32n(rows.post_gradient)?, u32n(rows.post_sigma)?, u32n(rows.post_cn)?, u32n(rows.normal_qeff)?],
        [u32n(rows.h0_qeff)?, u32n(rows.anisotropy_adjoint)?, u32::from(acp), 0],
        starts, limits,
    ]);
    let status = build.status.clone();
    build.workgroups("gxtb_response_h0_gather_main", &[
        (0, &params), (1, &table), (2, &scratch.pairs), (3, &scratch.records),
        (4, output), (5, &status),
    ], limits[2] as usize + 3)
}

#[cfg(test)]
pub(crate) fn assert_molecular_windows(context: &WebGpuContext) -> Result<()> {
    let mut basis = BasisSet::default();
    let mut projectors = Vec::new();
    for (atom, count) in [2, 1, 3, 4, 1, 2].into_iter().enumerate() {
        basis.ish_at.push(basis.nsh);
        basis.nsh_at.push(count);
        basis.sh2at.extend(std::iter::repeat_n(atom, count));
        basis.nsh += count;
        projectors.extend([[atom as u32, 0, 1, 0]; 2]);
    }
    let rows = Rows::new(basis.ish_at.len())?;
    let mut build = Recorder::new(context)?;
    let window = Window {
        pairs: build.output::<[u32; 8]>("test pair window", 73)?,
        records: build.output::<[f32; 40]>("test endpoint records", 73)?,
        endpoints: Some(Molecular::new(&mut build, &basis, &projectors)?),
    };
    let output = build.output::<[f32; 2]>("test endpoint rows", rows.len)?;
    // Use a direct enumeration independent of the column directory. The first
    // and last columns can both be partial. A later window crosses lane 63.
    for acp in [false, true] {
        let mut tasks = Vec::new();
        let cols = if acp { basis.nsh..basis.nsh + projectors.len() } else { 0..basis.nsh };
        for col in cols {
            let j = if acp { projectors[col - basis.nsh][0] as usize } else { basis.sh2at[col] };
            for (row, &i) in basis.sh2at.iter().enumerate() {
                if acp || i <= j {
                    tasks.push((row, col, i, j));
                }
            }
        }
        let width = if acp { 32 } else { 40 };
        for (first, count) in [(2, 73), (tasks.len() - 16, 5), (tasks.len() - 3, 3)] {
            let mut expected = vec![[0.0f32; 2]; rows.len];
            if acp {
                // ACP must leave the H0 charge and field adjoints untouched.
                // Including either in the compensated sum would set the error flag.
                expected[rows.h0_qeff..].fill([f32::INFINITY, 0.0]);
            }
            context.write_buffer(&output, 0, bytemuck::cast_slice(&expected));
            let mut pairs = Vec::new();
            let mut records = vec![0.0f32; width * count];
            for (k, &(row, col, i, j)) in tasks[first..first + count].iter().enumerate() {
                pairs.push([row as u32, col as u32, 32, 0, 0, 0, 0, 0]);
                let mut route = |src: usize, dst: usize| {
                    let v = (width * k + src + 1) as f32;
                    records[width * k + src] = v;
                    expected[dst][0] += v;
                };
                for (side, atom) in (if acp { [i, j] } else { [j, i] }).into_iter().enumerate() {
                    for a in 0..3 {
                        route(4 * side + a, rows.post_gradient + 3 * atom + a);
                        if !acp { route(32 + 4 * side + a, rows.anisotropy_adjoint + 3 * atom + a); }
                    }
                    if !acp || side == 1 { route(24 + side, rows.post_cn + atom); }
                    if !acp || side == 0 { route(28 + side, rows.normal_qeff + atom); }
                    if !acp { route(30 + side, rows.h0_qeff + atom); }
                }
                for a in 0..3 {
                    for b in 0..3 { route(12 + 4 * a + b, rows.post_sigma + 3 * a + b); }
                }
            }
            context.write_buffer(&window.pairs, 0, bytemuck::cast_slice(&pairs));
            context.write_buffer(&window.records, 0, bytemuck::cast_slice(&records));
            gather(&mut build, &window, rows, &output, first, count, acp, None)?;
            let mut encoder = context.device.create_command_encoder(&Default::default());
            build.steps.last().unwrap().encode(context, &mut encoder);
            context.submit(encoder.finish());
            assert_eq!(context.readback::<[f32; 2]>(&output, rows.len, "window rows")?,
                expected, "acp={acp} first={first} count={count}");
        }
    }
    assert_eq!(context.readback::<u32>(&build.status, 1, "window status")?, [0]);
    Ok(())
}
