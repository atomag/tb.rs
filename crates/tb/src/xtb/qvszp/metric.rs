//! Cartesian AO overlap derivatives with moving q-vSZP contractions.

use super::*;
use crate::integral::overlap::{
    cgto_pair_screened, overlap_curvature_cgto,
    overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered, overlap_grad_cgto_gxtb_ordered,
};
use crate::periodic_pair::PeriodicPairList;
use ndarray::s;
use std::borrow::Cow;
use std::ops::Range;

pub struct MolecularMetricResponse {
    /// AO overlap derivative matrices in atom-major nuclear coordinate order.
    pub first: Vec<Array2<Real>>,
    /// Contraction of the AO weights with each second overlap derivative.
    pub weighted_second: Array2<Real>,
}

pub(crate) struct NuclearMetricResponse {
    pub(crate) first: MetricTangents,
    pub(crate) weighted_second: Array2<Real>,
    pub(crate) charge_derivatives: AtomicChargeDerivatives,
    pub(crate) basis_derivatives: MolecularBasisDerivatives,
}

/// Fixed-basis Cartesian and descriptor derivatives of one overlap block.
struct MetricBlock {
    atoms: [usize; 2],
    shells: [usize; 2],
    row: usize,
    col: usize,
    mirror: bool,
    first: [Array2<Real>; 5],
    population: Vec<OverlapCurvatureBlock>,
}

/// The Cartesian derivatives are local at fixed descriptor charges.
/// Store the descriptor Jacobian separately and expand a single direction on demand.
pub(crate) struct MetricTangents {
    nao: usize,
    descriptor: Array2<Real>,
    blocks: Vec<MetricBlock>,
    incident_blocks: Vec<Vec<usize>>,
}

/// Symmetric support of an overlap matrix and its Cartesian tangent.
/// Adjacent atoms with the same nonzero support share a tile.
pub(crate) struct MetricProductSupport(Vec<(Range<usize>, Vec<Range<usize>>)>);

impl MetricProductSupport {
    pub(crate) fn from_overlap(basis: &BasisSet, overlap: ArrayView2<'_, Real>) -> Option<Self> {
        let offsets = Self::atom_offsets(basis);
        let nat = offsets.len() - 1;
        let mut included = Array2::from_elem((nat, nat), false);
        for i in 0..nat {
            let rows = offsets[i]..offsets[i + 1];
            for j in 0..=i {
                let cols = offsets[j]..offsets[j + 1];
                let active = overlap.slice(s![rows.clone(), cols.clone()]).iter()
                    .chain(overlap.slice(s![cols, rows.clone()]).iter())
                    .any(|&v| v != 0.0);
                included[[i, j]] = active;
                included[[j, i]] = active;
            }
        }
        included.iter().any(|&active| !active).then(|| Self::from_atom_support(&offsets, &included))
    }

    fn atom_offsets(basis: &BasisSet) -> Vec<usize> {
        basis.ish_at.iter().map(|&s| basis.iao_sh[s])
            .chain(std::iter::once(basis.nao)).collect()
    }

    fn from_atom_support(offsets: &[usize], included: &Array2<bool>) -> Self {
        let n = included.nrows();
        let mut tile_rows = Vec::new();
        let mut start = 0;
        while start < n {
            let row = included.row(start);
            let end = (start + 1..n).find(|&i| included.row(i) != row).unwrap_or(n);
            let mut cols = Vec::new();
            let mut begin = None;
            for (j, active) in row.iter().copied().chain(std::iter::once(false)).enumerate() {
                if active {
                    begin.get_or_insert(j);
                } else if let Some(i) = begin.take() {
                    cols.push(offsets[i]..offsets[j]);
                }
            }
            tile_rows.push((offsets[start]..offsets[end], cols));
            start = end;
        }
        Self(tile_rows)
    }

    /// Multiply by an overlap tangent using its exact tile support.
    pub(crate) fn right_product(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        let mut out = Array2::zeros((lhs.nrows(), rhs.ncols()));
        self.add_right_product(&mut out, lhs, rhs, 1.0)?;
        Ok(out)
    }

    pub(crate) fn add_right_product(
        &self,
        out: &mut Array2<Real>,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
        alpha: Real,
    ) -> Result<()> {
        // Group by destination columns to avoid repeated writes to wide panels.
        for (cols, support) in &self.0 {
            let mut target = out.slice_mut(s![.., cols.clone()]);
            for rows in support {
                algebra::blas::gemm_view(
                    alpha,
                    lhs.slice(s![.., rows.clone()]),
                    rhs.slice(s![rows.clone(), cols.clone()]),
                    1.0,
                    target.view_mut(),
                ).map_err(|error| Error::Linalg(error.to_string()))?;
            }
        }
        Ok(())
    }

    pub(crate) fn add_left_product(
        &self,
        out: &mut Array2<Real>,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
        alpha: Real,
    ) -> Result<()> {
        for (rows, columns) in &self.0 {
            for cols in columns {
                algebra::blas::gemm_view(
                    alpha, lhs.slice(s![rows.clone(), cols.clone()]), rhs.slice(s![cols.clone(), ..]),
                    1.0, out.slice_mut(s![rows.clone(), ..]),
                ).map_err(|error| Error::Linalg(error.to_string()))?;
            }
        }
        Ok(())
    }

    pub(crate) fn add_overlap_column_scale(
        &self,
        mut target: ndarray::ArrayViewMut2<'_, Real>,
        overlap: ArrayView2<'_, Real>,
        scales: ndarray::ArrayView1<'_, Real>,
        prefactor: Real,
    ) {
        for (rows, columns) in &self.0 {
            for cols in columns {
                ndarray::Zip::from(target.slice_mut(s![rows.clone(), cols.clone()]))
                    .and(overlap.slice(s![rows.clone(), cols.clone()]))
                    .and_broadcast(scales.slice(s![cols.clone()]))
                    .for_each(|target, &overlap, &scale| *target += prefactor * scale * overlap);
            }
        }
    }

    pub(crate) fn left_product(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        let mut out = Array2::zeros((lhs.nrows(), rhs.ncols()));
        self.add_left_product(&mut out, lhs, rhs, 1.0)?;
        Ok(out)
    }

    pub(crate) fn product(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        let mut out = Array2::zeros((lhs.nrows(), rhs.ncols()));
        self.add_product(&mut out, lhs, rhs)?;
        Ok(out)
    }

    pub(crate) fn add_product(
        &self,
        out: &mut Array2<Real>,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<()> {
        let inner = 0..lhs.ncols();
        self.add_product_on_inner(out, lhs, rhs, std::slice::from_ref(&inner))
    }

    pub(crate) fn add_product_on_inner(
        &self,
        out: &mut Array2<Real>,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
        inner: &[Range<usize>],
    ) -> Result<()> {
        for (rows, columns) in &self.0 {
            for cols in columns {
                let mut target = out.slice_mut(s![rows.clone(), cols.clone()]);
                for k in inner {
                    algebra::blas::gemm_view(
                        1.0, lhs.slice(s![rows.clone(), k.clone()]), rhs.slice(s![k.clone(), cols.clone()]),
                        1.0, target.view_mut(),
                    ).map_err(|error| Error::Linalg(error.to_string()))?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn row_support(&self, row: usize) -> &[Range<usize>] {
        self.0.iter().find(|(rows, _)| rows.contains(&row)).map_or(&[], |(_, cols)| cols)
    }

    /// Multiply by a metric tangent with support on one atom's rows and columns.
    pub(crate) fn right_atom_product(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
        atom: Range<usize>,
    ) -> Result<Array2<Real>> {
        let mut out = Array2::zeros((lhs.nrows(), rhs.ncols()));
        for cols in self.row_support(atom.start) {
            let error = |error: algebra::Error| Error::Linalg(error.to_string());
            algebra::blas::gemm_view(
                1.0, lhs.slice(s![.., atom.clone()]), rhs.slice(s![atom.clone(), cols.clone()]),
                1.0, out.slice_mut(s![.., cols.clone()]),
            ).map_err(error)?;
            for span in [cols.start..cols.end.min(atom.start), cols.start.max(atom.end)..cols.end] {
                if !span.is_empty() {
                    algebra::blas::gemm_view(
                        1.0, lhs.slice(s![.., span.clone()]), rhs.slice(s![span, atom.clone()]),
                        1.0, out.slice_mut(s![.., atom.clone()]),
                    ).map_err(error)?;
                }
            }
        }
        Ok(out)
    }
}

impl MetricTangents {
    pub(crate) fn len(&self) -> usize {
        self.descriptor.ncols()
    }

    pub(crate) fn product_support(&self, basis: &BasisSet) -> MetricProductSupport {
        let n = basis.ish_at.len();
        let mut included = Array2::from_elem((n, n), false);
        for block in &self.blocks {
            let [i, j] = block.atoms;
            if !included[[i, j]] && block.first.iter().flatten().any(|&v| v != 0.0) {
                included[[i, j]] = true;
                included[[j, i]] = true;
            }
        }
        MetricProductSupport::from_atom_support(&MetricProductSupport::atom_offsets(basis), &included)
    }

    pub(crate) fn direction(&self, x: usize) -> Array2<Real> {
        let mut out = self.local_direction(x);
        for block in &self.blocks {
            for (slot, atom) in [block.atoms[1], block.atoms[0]].into_iter().enumerate() {
                block.add(&mut out, &block.first[3 + slot], self.descriptor[[atom, x]]);
            }
        }
        out
    }

    /// Return a tangent before the descriptor Jacobian.
    /// Local coordinates list Cartesian positions before descriptor charges.
    pub(crate) fn local_direction(&self, coordinate: usize) -> Array2<Real> {
        let mut out = Array2::zeros((self.nao, self.nao));
        let dof = self.len();
        let atom = if coordinate < dof { coordinate / 3 } else { coordinate - dof };
        for &index in &self.incident_blocks[atom] {
            let block = &self.blocks[index];
            let [i, j] = block.atoms;
            if coordinate < dof {
                let scale = Real::from(atom == i) - Real::from(atom == j);
                block.add(&mut out, &block.first[coordinate % 3], scale);
            } else {
                if atom == j {
                    block.add(&mut out, &block.first[3], 1.0);
                }
                if atom == i {
                    block.add(&mut out, &block.first[4], 1.0);
                }
            }
        }
        out
    }

    pub(crate) fn contract(&self, weights: ArrayView2<'_, Real>) -> Array1<Real> {
        self.contract_with(|i, j| weights[[i, j]])
    }

    pub(crate) fn contract_with(&self, weight: impl Fn(usize, usize) -> Real) -> Array1<Real> {
        let [gradient] = self.contract_panel(|i, j| [weight(i, j)]);
        gradient
    }

    pub(crate) fn contract_local_with(&self, weight: impl Fn(usize, usize) -> Real) -> Array1<Real> {
        let [local] = self.contract_local_panel(|i, j| [weight(i, j)]);
        local
    }

    pub(crate) fn contract_panel<const W: usize>(
        &self, weights: impl Fn(usize, usize) -> [Real; W],
    ) -> [Array1<Real>; W] {
        let dof = self.len();
        self.contract_local_panel(weights).map(|local| {
            &local.slice(s![..dof]) + &self.descriptor.t().dot(&local.slice(s![dof..]))
        })
    }

    fn contract_local_panel<const W: usize>(
        &self, weights: impl Fn(usize, usize) -> [Real; W],
    ) -> [Array1<Real>; W] {
        let dof = self.len();
        let mut local = std::array::from_fn(|_| Array1::zeros(dof + self.descriptor.nrows()));
        for block in &self.blocks {
            let [i, j] = block.atoms;
            for (output, value) in local.iter_mut().zip(block.contract(&weights)) {
                if i != j {
                    for axis in 0..3 {
                        output[3 * i + axis] += value[axis];
                        output[3 * j + axis] -= value[axis];
                    }
                }
                output[dof + j] += value[3];
                output[dof + i] += value[4];
            }
        }
        local
    }

    pub(crate) fn add_local_curvature(&self, local: &Array2<Real>, target: &mut Array2<Real>) -> Result<()> {
        let d = self.len();
        let multiply = |left, right| algebra::blas::gemm_views(left, right)
            .map_err(|error| Error::Linalg(error.to_string()));
        let descriptor = self.descriptor.view();
        *target += &local.slice(s![..d, ..d]);
        *target += &multiply(descriptor.t(), local.slice(s![d.., ..d]))?;
        *target += &multiply(local.slice(s![..d, d..]), descriptor)?;
        let product = multiply(local.slice(s![d.., d..]), descriptor)?;
        *target += &algebra::blas::gemm_views(descriptor.t(), product.view())
            .map_err(|error| Error::Linalg(error.to_string()))?;
        Ok(())
    }

    pub(crate) fn shell_charge_derivatives(
        &self,
        density: ArrayView2<'_, Real>,
        nsh: usize,
    ) -> Array2<Real> {
        let mut cartesian = Array2::zeros((nsh, self.len()));
        let mut descriptor = Array2::zeros((nsh, self.descriptor.nrows()));
        for block in &self.blocks {
            let [i, j] = block.atoms;
            let [ket, bra] = block.shells;
            let mut value = [0.0; 5];
            for (result, derivative) in value.iter_mut().zip(&block.first) {
                for ((a, b), &v) in derivative.indexed_iter() {
                    *result -= density[[block.row + a, block.col + b]] * v;
                }
            }
            for shell in std::iter::once(ket).chain(block.mirror.then_some(bra)) {
                if i != j {
                    for axis in 0..3 {
                        cartesian[[shell, 3 * i + axis]] += value[axis];
                        cartesian[[shell, 3 * j + axis]] -= value[axis];
                    }
                }
                descriptor[[shell, j]] += value[3];
                descriptor[[shell, i]] += value[4];
            }
        }
        cartesian + descriptor.dot(&self.descriptor)
    }

    /// Contract the second Mulliken derivative before applying the descriptor map.
    pub(crate) fn add_shell_curvature(
        &self,
        channel: usize,
        weights: ndarray::ArrayView1<'_, Real>,
        descriptor: &NuclearDescriptorResponse,
        target: &mut Array2<Real>,
    ) -> Result<()> {
        let mut curvature = OverlapCurvature::new(descriptor.first.nrows());
        for block in &self.blocks {
            let [ket, bra] = block.shells;
            let mut weight = -weights[ket];
            if block.mirror {
                weight -= weights[bra];
            }
            curvature.add(block.atoms, &block.population[channel], weight);
        }
        curvature.project(&descriptor.first, target);
        descriptor.add_curvature(curvature.descriptor_weights.view(), target)
    }

    pub(crate) fn add_atomic_curvature(
        &self,
        basis: &BasisSet,
        weights: ndarray::ArrayView1<'_, Real>,
        descriptor: &NuclearDescriptorResponse,
        target: &mut Array2<Real>,
    ) -> Result<()> {
        let shell = Array1::from_iter(basis.sh2at.iter().map(|&atom| weights[atom]));
        self.add_shell_curvature(0, shell.view(), descriptor, target)
    }
}

impl MetricBlock {
    fn add(&self, out: &mut Array2<Real>, block: &Array2<Real>, scale: Real) {
        if scale == 0.0 {
            return;
        }
        let (nr, nc) = block.dim();
        let r = self.row..self.row + nr;
        let c = self.col..self.col + nc;
        out.slice_mut(s![r.clone(), c.clone()]).scaled_add(scale, block);
        if self.mirror {
            out.slice_mut(s![c, r]).scaled_add(scale, &block.t());
        }
    }

    fn contract<const W: usize>(&self, weights: &impl Fn(usize, usize) -> [Real; W]) -> [[Real; 5]; W] {
        let mut out = [[0.0; 5]; W];
        for ((i, j), _) in self.first[0].indexed_iter() {
            let (row, col) = (self.row + i, self.col + j);
            let mut w = weights(row, col);
            if self.mirror {
                for (value, reverse) in w.iter_mut().zip(weights(col, row)) {
                    *value += reverse;
                }
            }
            for (source, derivative) in self.first.iter().enumerate() {
                let value = derivative[[i, j]];
                for (lane, weight) in out.iter_mut().zip(w) {
                    lane[source] += weight * value;
                }
            }
        }
        out
    }
}

pub(crate) struct MolecularBasisDerivatives {
    pub descriptors: NuclearDescriptorResponse,
    pub shells: Vec<Vec<Cgto>>,
}

pub(crate) struct AtomicChargeDerivatives {
    pub first: Array2<Real>,
}

struct OverlapCurvatureBlock {
    second: [[Real; 5]; 5],
    charge_first: [Real; 2],
}

struct OverlapCurvature {
    cartesian: Array2<Real>,
    mixed: Array2<Real>,
    descriptor: Array2<Real>,
    descriptor_weights: Array1<Real>,
}

impl OverlapCurvature {
    fn new(n: usize) -> Self {
        Self {
            cartesian: Array2::zeros((3 * n, 3 * n)),
            mixed: Array2::zeros((n, 3 * n)),
            descriptor: Array2::zeros((n, n)),
            descriptor_weights: Array1::zeros(n),
        }
    }

    fn add(&mut self, [i, j]: [usize; 2], block: &OverlapCurvatureBlock, scale: Real) {
        let values = &block.second;
        for (a, atom) in [j, i].into_iter().enumerate() {
            self.descriptor_weights[atom] += scale * block.charge_first[a];
            for (b, partner) in [j, i].into_iter().enumerate() {
                self.descriptor[[atom, partner]] += scale * values[3 + a][3 + b];
            }
            for b in 0..3 {
                let value = scale * values[3 + a][b];
                self.mixed[[atom, 3 * i + b]] += value;
                self.mixed[[atom, 3 * j + b]] -= value;
            }
        }
        if i != j {
            for a in 0..3 {
                for b in 0..3 {
                    let value = scale * values[a][b];
                    self.cartesian[[3 * i + a, 3 * i + b]] += value;
                    self.cartesian[[3 * j + a, 3 * j + b]] += value;
                    self.cartesian[[3 * i + a, 3 * j + b]] -= value;
                    self.cartesian[[3 * j + a, 3 * i + b]] -= value;
                }
            }
        }
    }

    fn project(&self, descriptor_first: &Array2<Real>, target: &mut Array2<Real>) {
        let mixed = descriptor_first.t().dot(&self.mixed);
        *target += &self.cartesian;
        *target += &mixed;
        *target += &mixed.t();
        *target += &descriptor_first.t().dot(&self.descriptor.dot(descriptor_first));
    }
}

/// Differentiate the Gamma AO metric of a normal or H0 q-vSZP basis.
/// Each shell pair depends on five scalars: three separations and two charges.
/// Contract the AO weights before transforming the curvature to nuclear coordinates.
pub fn cartesian_metric_response(
    structure: &Structure,
    basis: &BasisSet,
    descriptor: &MolecularDescriptorResponse,
    h0: bool,
    weights: &Array2<Real>,
) -> Result<MolecularMetricResponse> {
    let n = structure.natoms;
    if descriptor.second.dim() != (n, 3 * n, 3 * n) {
        return Err(Error::InvalidInput("invalid AO metric response input".into()));
    }
    let response = metric_derivatives(
        structure, basis, &descriptor.effective, &descriptor.first, h0, weights, &[], None, true,
        |w, h| { descriptor.add_curvature(w, h); Ok(()) },
    )?;
    let tangents = response.first.expect("requested overlap tangents");
    Ok(MolecularMetricResponse {
        first: (0..tangents.len()).map(|x| tangents.direction(x)).collect(),
        weighted_second: response.weighted_second,
    })
}

/// The extra contractions give the second derivatives of shell charges at
/// fixed AO density. Each column shell owns its Mulliken charge contribution.
pub(crate) fn metric_and_populations(
    structure: &Structure,
    basis: &BasisSet,
    descriptor: &NuclearDescriptorResponse,
    h0: bool,
    weights: &Array2<Real>,
    density: &[Array2<Real>],
    hessian_requested: bool,
) -> Result<NuclearMetricResponse> {
    let response = metric_derivatives(
        structure, basis, &descriptor.effective, &descriptor.first, h0, weights, density, None, hessian_requested,
        |w, h| descriptor.add_curvature(w, h),
    )?;
    Ok(NuclearMetricResponse {
            first: response.first.expect("requested overlap tangents"),
            weighted_second: response.weighted_second,
            charge_derivatives: response.charge_derivatives.ok_or_else(|| {
                Error::InvalidInput("metric response requires a density channel".into())
            })?,
            basis_derivatives: MolecularBasisDerivatives {
                descriptors: descriptor.clone(),
                shells: response.shells,
            },
    })
}

pub(crate) fn molecular_metric_curvature(
    structure: &Structure,
    basis: &BasisSet,
    moving: &MolecularBasisDerivatives,
    weights: &Array2<Real>,
) -> Result<Array2<Real>> {
    Ok(metric_derivatives(
        structure,
        basis,
        &moving.descriptors.effective,
        &moving.descriptors.first,
        false,
        weights,
        &[],
        Some(&moving.shells),
        true,
        |w, h| moving.descriptors.add_curvature(w, h),
    )?
    .weighted_second)
}

struct MetricDerivatives {
    first: Option<MetricTangents>,
    weighted_second: Array2<Real>,
    charge_derivatives: Option<AtomicChargeDerivatives>,
    shells: Vec<Vec<Cgto>>,
}

fn metric_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    effective: &Array1<Real>,
    descriptor_first: &Array2<Real>,
    h0: bool,
    weights: &Array2<Real>,
    density: &[Array2<Real>],
    prepared_shells: Option<&[Vec<Cgto>]>,
    hessian_requested: bool,
    add_curvature: impl FnOnce(ndarray::ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
) -> Result<MetricDerivatives> {
    let n = structure.natoms;
    let d = 3 * n;
    if structure.elements.len() != n
        || structure.positions.len() != n
        || effective.len() != n
        || descriptor_first.dim() != (n, d)
        || (hessian_requested && weights.dim() != (basis.nao, basis.nao))
        || weights.iter().any(|v| !v.is_finite())
        || basis.nsh_at.len() != n
        || density
            .iter()
            .any(|p| p.dim() != (basis.nao, basis.nao) || p.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::InvalidInput(
            "invalid AO metric response input".into(),
        ));
    }
    let shells = match prepared_shells {
        Some(shells) => Cow::Borrowed(shells),
        None if !hessian_requested => Cow::Owned(nuclear_shells(structure, basis, effective, h0, false)?),
        None => Cow::Owned(molecular_shell_derivatives(
            structure, basis, effective, h0,
        )?),
    };
    let mut first = prepared_shells.is_none().then(|| MetricTangents {
        nao: basis.nao,
        descriptor: descriptor_first.clone(),
        blocks: Vec::new(),
        incident_blocks: vec![Vec::new(); n],
    });
    let mut curvature = hessian_requested.then(|| OverlapCurvature::new(n));
    let cutoff = basis.realspace_cutoff(None);
    let cutoff2 = cutoff * cutoff;
    let pairs = PeriodicPairList::new(structure, cutoff)?;
    for pair in pairs.pairs() {
        let i = pair.iat;
        let j = pair.jat;
        let v = pair.displacement(structure);
        let r2 = v.iter().map(|a| a * a).sum::<Real>();
        if r2 == cutoff2 {
            return Err(Error::InvalidInput(
                "AO metric curvature is undefined at the pair cutoff".into(),
            ));
        }
        let central = pair.is_central_self();
        for ket in basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i] {
            let ii = basis.iao_sh[ket];
            let (ci, ci_q) = (&shells[ket][0], &shells[ket][1]);
            let end = if central {
                ket + 1
            } else {
                basis.ish_at[j] + basis.nsh_at[j]
            };
            for bra in basis.ish_at[j]..end {
                let jj = basis.iao_sh[bra];
                let (cj, cj_q) = (&shells[bra][0], &shells[bra][1]);
                if cgto_pair_screened(cj, ci, r2, basis.intcut) {
                    continue;
                }
                let mirror = i != j || (central && bra != ket);
                let (_, ds, dbra, dket) =
                    overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
                        cj,
                        ci,
                        cj_q,
                        ci_q,
                        r2,
                        &v,
                        basis.intcut,
                    )?;
                let pair_shape = dbra.dim();
                let population = if let Some(curvature) = &mut curvature {
                    let w = Array2::from_shape_fn(pair_shape, |(a, b)| {
                        weights[[jj + a, ii + b]]
                            + if mirror {
                                weights[[ii + b, jj + a]]
                            } else {
                                0.
                            }
                    });
                    let mut local = ndarray::Array4::zeros((5, 5, pair_shape.0, pair_shape.1));
                    if i != j {
                        let h = overlap_curvature_cgto(cj, ci, v, basis.intcut)?;
                        for a in 0..3 {
                            for b in 0..3 {
                                local
                                    .slice_mut(s![a, b, .., ..])
                                    .assign(&h[a][b]);
                            }
                        }
                        for (slot, left, right) in [(3, cj_q, ci), (4, cj, ci_q)] {
                            let (_, mixed) =
                                overlap_grad_cgto_gxtb_ordered(left, right, r2, &v, basis.intcut);
                            for a in 0..3 {
                                local.slice_mut(s![a, slot, .., ..]).assign(&mixed[a]);
                                local.slice_mut(s![slot, a, .., ..]).assign(&mixed[a]);
                            }
                        }
                    }
                    for (a, b, left, right) in
                        [(3, 3, &shells[bra][2], ci), (4, 4, cj, &shells[ket][2]), (3, 4, cj_q, ci_q)]
                    {
                        let val = overlap_cgto(left, right, r2, &v, basis.intcut);
                        local.slice_mut(s![a, b, .., ..]).assign(&val);
                        local.slice_mut(s![b, a, .., ..]).assign(&val);
                    }
                    let contract = |weight: ArrayView2<'_, Real>| {
                        let inner = |block: ArrayView2<'_, Real>| {
                            block.iter().zip(&weight).map(|(v, w)| v * w).sum::<Real>()
                        };
                        OverlapCurvatureBlock {
                            second: std::array::from_fn(|a| std::array::from_fn(|b| {
                                inner(local.slice(s![a, b, .., ..]))
                            })),
                            charge_first: [inner(dbra.view()), inner(dket.view())],
                        }
                    };
                    curvature.add([i, j], &contract(w.view()), 1.0);
                    density.iter().map(|p|contract(p.slice(s![jj..jj + pair_shape.0, ii..ii + pair_shape.1]))).collect()
                } else { Vec::new() };
                if let Some(first) = &mut first {
                    let index = first.blocks.len();
                    first.incident_blocks[i].push(index);
                    if i != j {
                        first.incident_blocks[j].push(index);
                    }
                    let [x, y, z] = ds;
                    first.blocks.push(MetricBlock {
                        atoms: [i, j], shells: [ket, bra], row: jj, col: ii, mirror,
                        first: [x, y, z, dbra, dket],
                        population,
                    });
                }
            }
        }
    }
    let mut weighted_second = Array2::zeros(if hessian_requested { (d, d) } else { (0, 0) });
    if let Some(curvature) = curvature {
        curvature.project(descriptor_first, &mut weighted_second);
        add_curvature(curvature.descriptor_weights.view(), &mut weighted_second)?;
    }
    let charge_derivatives = if let (Some(density), Some(tangents)) =
        (density.first(), first.as_ref())
    {
        let qsh = tangents.shell_charge_derivatives(density.view(), basis.nsh);
        let mut charges = AtomicChargeDerivatives {
            first: Array2::zeros((n, d)),
        };
        for (s, &i) in basis.sh2at.iter().enumerate() {
            charges.first.row_mut(i).scaled_add(1.0, &qsh.row(s));
        }
        Some(charges)
    } else {
        None
    };
    if weighted_second
        .iter()
        .chain(first.iter().flat_map(|t| &t.blocks).flat_map(|b| b.first.iter().flatten()))
        .any(|v| !v.is_finite())
    {
        return Err(Error::Numerical("nonfinite AO metric response".into()));
    }
    Ok(MetricDerivatives {
        first,
        weighted_second,
        charge_derivatives,
        shells: if density.is_empty() { Vec::new() } else { shells.into_owned() },
    })
}

pub(crate) fn molecular_shell_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    effective: &Array1<Real>,
    h0: bool,
) -> Result<Vec<Vec<Cgto>>> {
    nuclear_shells(structure, basis, effective, h0, true)
}

pub(crate) fn nuclear_shells(
    structure: &Structure, basis: &BasisSet, effective: &Array1<Real>, h0: bool, hessian_requested: bool,
) -> Result<Vec<Vec<Cgto>>> {
    if effective.len() != structure.natoms || basis.nsh_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "invalid molecular shell derivatives".into(),
        ));
    }
    let table = gxtb_qvszp_basis_table();
    let mut shells = Vec::with_capacity(basis.nsh);
    for (i, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        let descriptors = if h0 {
            table.gxtb_h0_element_shell_descriptors(z)?
        } else {
            table.gxtb_element_shell_descriptors(z)?
        };
        if descriptors.len() != basis.nsh_at[i] {
            return Err(Error::InvalidInput(
                "q-vSZP metric shell count mismatch".into(),
            ));
        }
        for (local, desc) in descriptors.iter().enumerate() {
            let response = if hessian_requested {
                Vec::from(desc.normalized_charge_response(effective[i])?)
            } else {
                Vec::from(desc.shell_and_tangent(effective[i])?.0)
            };
            let sh = basis.ish_at[i] + local;
            let live = &basis.cgtos[local * basis.nsh_id.len() + basis.sh2type[sh]][0];
            if response[0].angular != live.angular
                || response[0].exponents != live.exponents
                || response[0].coefficients.len() != live.coefficients.len()
                || response[0]
                    .coefficients
                    .iter()
                    .zip(&live.coefficients)
                    .any(|(v, w)| (v - w).abs() > 1e-12)
            {
                return Err(Error::InvalidInput(
                    "q-vSZP descriptors differ from the active AO basis".into(),
                ));
            }
            shells.push(response);
        }
    }
    Ok(shells)
}
