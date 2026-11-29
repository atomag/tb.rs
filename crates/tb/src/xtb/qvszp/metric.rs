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
    position_blocks: Vec<Vec<usize>>,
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
        for (rows, columns) in &self.0 {
            let left = lhs.slice(s![rows.clone(), ..]);
            for cols in columns {
                algebra::blas::gemm_view(1.0, left, rhs.slice(s![.., cols.clone()]),
                    1.0, out.slice_mut(s![rows.clone(), cols.clone()]))
                    .map_err(|error| Error::Linalg(error.to_string()))?;
            }
        }
        Ok(())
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
        let mut out = Array2::zeros((self.nao, self.nao));
        let (atom, axis) = (x / 3, x % 3);
        for &index in &self.position_blocks[atom] {
            let block = &self.blocks[index];
            let scale = if atom == block.atoms[0] { 1.0 } else { -1.0 };
            block.add(&mut out, &block.first[axis], scale);
        }
        for block in &self.blocks {
            for (slot, atom) in [block.atoms[1], block.atoms[0]].into_iter().enumerate() {
                block.add(&mut out, &block.first[3 + slot], self.descriptor[[atom, x]]);
            }
        }
        out
    }

    pub(crate) fn contract(&self, weights: ArrayView2<'_, Real>) -> Array1<Real> {
        self.contract_with(|i, j| weights[[i, j]])
    }

    pub(crate) fn contract_with(&self, weight: impl Fn(usize, usize) -> Real) -> Array1<Real> {
        let mut cartesian = Array1::zeros(self.len());
        let mut descriptor = Array1::zeros(self.descriptor.nrows());
        for block in &self.blocks {
            let value = block.contract(&weight);
            let [i, j] = block.atoms;
            if i != j {
                for axis in 0..3 {
                    cartesian[3 * i + axis] += value[axis];
                    cartesian[3 * j + axis] -= value[axis];
                }
            }
            descriptor[j] += value[3];
            descriptor[i] += value[4];
        }
        cartesian + self.descriptor.t().dot(&descriptor)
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

    fn contract(&self, weight: &impl Fn(usize, usize) -> Real) -> [Real; 5] {
        let mut out = [0.0; 5];
        for ((i, j), _) in self.first[0].indexed_iter() {
            let (row, col) = (self.row + i, self.col + j);
            let weight = weight(row, col)
                + if self.mirror { weight(col, row) } else { 0.0 };
            for (result, derivative) in out.iter_mut().zip(&self.first) {
                *result += weight * derivative[[i, j]];
            }
        }
        out
    }
}

pub(crate) struct MolecularBasisDerivatives {
    pub descriptors: NuclearDescriptorResponse,
    pub shells: Vec<[Cgto; 3]>,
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
        structure, basis, &descriptor.effective, &descriptor.first, h0, weights, &[], None,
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
) -> Result<NuclearMetricResponse> {
    let response = metric_derivatives(
        structure, basis, &descriptor.effective, &descriptor.first, h0, weights, density, None,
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
        |w, h| moving.descriptors.add_curvature(w, h),
    )?
    .weighted_second)
}

struct MetricDerivatives {
    first: Option<MetricTangents>,
    weighted_second: Array2<Real>,
    charge_derivatives: Option<AtomicChargeDerivatives>,
    shells: Vec<[Cgto; 3]>,
}

fn metric_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    effective: &Array1<Real>,
    descriptor_first: &Array2<Real>,
    h0: bool,
    weights: &Array2<Real>,
    density: &[Array2<Real>],
    prepared_shells: Option<&[[Cgto; 3]]>,
    add_curvature: impl FnOnce(ndarray::ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
) -> Result<MetricDerivatives> {
    let n = structure.natoms;
    let d = 3 * n;
    if structure.elements.len() != n
        || structure.positions.len() != n
        || effective.len() != n
        || descriptor_first.dim() != (n, d)
        || weights.dim() != (basis.nao, basis.nao)
        || weights.iter().any(|v| !v.is_finite())
        || basis.nsh_at.len() != n
        || density
            .iter()
            .any(|p| p.dim() != weights.dim() || p.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::InvalidInput(
            "invalid AO metric response input".into(),
        ));
    }
    let shells = match prepared_shells {
        Some(shells) => Cow::Borrowed(shells),
        None => Cow::Owned(molecular_shell_derivatives(
            structure, basis, effective, h0,
        )?),
    };
    let mut first = prepared_shells.is_none().then(|| MetricTangents {
        nao: basis.nao,
        descriptor: descriptor_first.clone(),
        blocks: Vec::new(),
        position_blocks: vec![Vec::new(); n],
    });
    let mut curvature = OverlapCurvature::new(n);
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
            let [ci, ci_q, ci_qq] = &shells[ket];
            let end = if central {
                ket + 1
            } else {
                basis.ish_at[j] + basis.nsh_at[j]
            };
            for bra in basis.ish_at[j]..end {
                let jj = basis.iao_sh[bra];
                let [cj, cj_q, cj_qq] = &shells[bra];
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
                    [(3, 3, cj_qq, ci), (4, 4, cj, ci_qq), (3, 4, cj_q, ci_q)]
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
                if let Some(first) = &mut first {
                    let index = first.blocks.len();
                    if i != j {
                        first.position_blocks[i].push(index);
                        first.position_blocks[j].push(index);
                    }
                    let population = density.iter().map(|p| {
                        contract(p.slice(s![jj..jj + pair_shape.0, ii..ii + pair_shape.1]))
                    }).collect();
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
    let mut weighted_second = Array2::zeros((d, d));
    curvature.project(descriptor_first, &mut weighted_second);
    add_curvature(curvature.descriptor_weights.view(), &mut weighted_second)?;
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
) -> Result<Vec<[Cgto; 3]>> {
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
            let response = desc.normalized_charge_response(effective[i])?;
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
