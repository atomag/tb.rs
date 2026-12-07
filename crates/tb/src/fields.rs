//! Shared field evaluation for GFN2, CPU g-xTB, and retained WebGPU g-xTB states.
use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::integral::overlap::{
    solid_harmonic_values, solid_harmonic_values_and_gradients, MSAO,
};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use mctc::lattice::{get_translations, lattice_array, periodic_flags};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, ArrayViewMut2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    Density,
    SpinDensity,
    KineticEnergyDensity,
    Orbital { spin: usize, band: usize },
}

pub use atomio::density::GaussianPrimitive;

/// Export field geometry without reading density matrices or orbital coefficients.
pub fn gaussian_primitives(structure: &Structure, basis: &BasisSet) -> Result<Vec<GaussianPrimitive>> {
    let shells = collect_density_shells(structure, basis)?;
    let mut output = Vec::new();
    for shell in shells {
        let (powers, rows) = crate::integral::overlap::solid_harmonic_transform(shell.angular)?;
        for (&exponent, &coefficient) in shell.exponents.iter().zip(shell.coefficients) {
            if coefficient == 0.0 { continue; }
            output.push(GaussianPrimitive { center: shell.center, exponent, ao_start: shell.ao_offset,
                nao: MSAO[shell.angular], powers: powers.clone(), transform: rows.iter().map(|v| coefficient * v).collect() });
        }
    }
    Ok(output)
}

#[cfg(feature = "webgpu")]
pub use atomio_device::RawDensity as ResidentDensity;

#[derive(Debug, Clone)]
struct PeriodicFieldLattice {
    vectors: [[Real; 3]; 3],
    inv_vectors: [[Real; 3]; 3],
    periodic_axes: [bool; 3],
    /// Cartesian lattice translations `(T, |T|)` sorted by ascending `|T|`.
    translations: Vec<([Real; 3], Real)>,
}

impl PeriodicFieldLattice {
    fn new(structure: &Structure, shells: &[DensityShell<'_>]) -> Result<Option<Self>> {
        if structure.periodic == PeriodicBoundary::None {
            return Ok(None);
        }
        let lattice = structure.lattice.as_ref().ok_or_else(|| {
            Error::InvalidInput("periodic structure is missing lattice vectors".into())
        })?;
        if !lattice.vectors.iter().all(|value| value.is_finite())
            || !lattice.volume.is_finite()
            || lattice.volume <= 1.0e-12
        {
            return Err(Error::InvalidInput(
                "periodic structure has invalid or singular lattice vectors".into(),
            ));
        }
        let inv_matrix = lattice.vectors.try_inverse().ok_or_else(|| {
            Error::InvalidInput("periodic lattice vectors are singular".into())
        })?;
        if !inv_matrix.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "periodic lattice inverse contains non-finite entries".into(),
            ));
        }
        let periodic_axes = periodic_flags(structure.periodic);
        let max_shell_cutoff = shells
            .iter()
            .map(|shell| (36.0 / shell.min_exponent).sqrt())
            .fold(0.0_f64, Real::max);
        let lat = lattice_array(lattice);
        let mut rep = get_translations(lat.view(), max_shell_cutoff);
        for axis in 0..3 {
            if periodic_axes[axis] {
                rep[axis] = rep[axis].saturating_add(1);
            } else {
                rep[axis] = 0;
            }
        }
        let vectors = [
            [
                lattice.vectors[(0, 0)],
                lattice.vectors[(1, 0)],
                lattice.vectors[(2, 0)],
            ],
            [
                lattice.vectors[(0, 1)],
                lattice.vectors[(1, 1)],
                lattice.vectors[(2, 1)],
            ],
            [
                lattice.vectors[(0, 2)],
                lattice.vectors[(1, 2)],
                lattice.vectors[(2, 2)],
            ],
        ];
        let inv_vectors = [
            [inv_matrix[(0, 0)], inv_matrix[(0, 1)], inv_matrix[(0, 2)]],
            [inv_matrix[(1, 0)], inv_matrix[(1, 1)], inv_matrix[(1, 2)]],
            [inv_matrix[(2, 0)], inv_matrix[(2, 1)], inv_matrix[(2, 2)]],
        ];
        let rx = i32::try_from(rep[0])
            .map_err(|_| Error::InvalidInput("periodic lattice repetition exceeds i32".into()))?;
        let ry = i32::try_from(rep[1])
            .map_err(|_| Error::InvalidInput("periodic lattice repetition exceeds i32".into()))?;
        let rz = i32::try_from(rep[2])
            .map_err(|_| Error::InvalidInput("periodic lattice repetition exceeds i32".into()))?;
        let cap = ((2 * rx + 1) as usize)
            .saturating_mul((2 * ry + 1) as usize)
            .saturating_mul((2 * rz + 1) as usize);
        let mut translations = Vec::with_capacity(cap);
        for ix in -rx..=rx {
            for iy in -ry..=ry {
                for iz in -rz..=rz {
                    let t = [
                        ix as Real * vectors[0][0]
                            + iy as Real * vectors[1][0]
                            + iz as Real * vectors[2][0],
                        ix as Real * vectors[0][1]
                            + iy as Real * vectors[1][1]
                            + iz as Real * vectors[2][1],
                        ix as Real * vectors[0][2]
                            + iy as Real * vectors[1][2]
                            + iz as Real * vectors[2][2],
                    ];
                    let norm = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                    translations.push((t, norm));
                }
            }
        }
        translations.sort_by(|a, b| a.1.total_cmp(&b.1));
        Ok(Some(Self {
            vectors,
            inv_vectors,
            periodic_axes,
            translations,
        }))
    }

    #[inline]
    fn wrap_displacement(&self, point: [Real; 3], center: [Real; 3]) -> [Real; 3] {
        let mut delta = [
            point[0] - center[0],
            point[1] - center[1],
            point[2] - center[2],
        ];
        let mut shifts = [0.0; 3];
        for axis in 0..3 {
            if self.periodic_axes[axis] {
                let frac = self.inv_vectors[axis][0] * delta[0]
                    + self.inv_vectors[axis][1] * delta[1]
                    + self.inv_vectors[axis][2] * delta[2];
                shifts[axis] = frac.round();
            }
        }
        for axis in 0..3 {
            if shifts[axis] != 0.0 {
                delta[0] -= shifts[axis] * self.vectors[axis][0];
                delta[1] -= shifts[axis] * self.vectors[axis][1];
                delta[2] -= shifts[axis] * self.vectors[axis][2];
            }
        }
        delta
    }

    #[inline]
    fn shell_is_active_at_point(&self, point: [Real; 3], shell: &DensityShell<'_>) -> bool {
        let d_min = self.wrap_displacement(point, shell.center);
        let d_min_r2 = d_min[0] * d_min[0] + d_min[1] * d_min[1] + d_min[2] * d_min[2];
        if shell.min_exponent * d_min_r2 <= 36.0 {
            return true;
        }
        let max_r = (36.0 / shell.min_exponent).sqrt();
        let max_t_norm = d_min_r2.sqrt() + max_r;
        for &(t, t_norm) in &self.translations {
            if t_norm > max_t_norm {
                break;
            }
            let dx = d_min[0] - t[0];
            let dy = d_min[1] - t[1];
            let dz = d_min[2] - t[2];
            if shell.min_exponent * (dx * dx + dy * dy + dz * dz) <= 36.0 {
                return true;
            }
        }
        false
    }

    #[inline]
    fn accumulate_shell_values(
        &self,
        point: [Real; 3],
        shell: &DensityShell<'_>,
        ao_offset: usize,
        ao_values: &mut [Real],
    ) -> Result<()> {
        let count = MSAO[shell.angular];
        let out = &mut ao_values[ao_offset..ao_offset + count];
        out.fill(0.0);
        let d_min = self.wrap_displacement(point, shell.center);
        let d_min_norm = (d_min[0] * d_min[0] + d_min[1] * d_min[1] + d_min[2] * d_min[2]).sqrt();
        let max_r = (36.0 / shell.min_exponent).sqrt();
        let max_t_norm = d_min_norm + max_r;
        let mut image_values = [0.0; 9];
        for &(t, t_norm) in &self.translations {
            if t_norm > max_t_norm {
                break;
            }
            let dx = d_min[0] - t[0];
            let dy = d_min[1] - t[1];
            let dz = d_min[2] - t[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if shell.min_exponent * r2 > 36.0 {
                continue;
            }
            let radial = contracted_radial(shell.exponents, shell.coefficients, r2);
            solid_harmonic_values(shell.angular, [dx, dy, dz], radial, &mut image_values[..count])?;
            for idx in 0..count {
                out[idx] += image_values[idx];
            }
        }
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn accumulate_shell_values_and_gradients(
        &self,
        point: [Real; 3],
        shell: &DensityShell<'_>,
        ao_offset: usize,
        ao_values: &mut [Real],
        gx_values: &mut [Real],
        gy_values: &mut [Real],
        gz_values: &mut [Real],
    ) -> Result<()> {
        let count = MSAO[shell.angular];
        let out = &mut ao_values[ao_offset..ao_offset + count];
        let out_gx = &mut gx_values[ao_offset..ao_offset + count];
        let out_gy = &mut gy_values[ao_offset..ao_offset + count];
        let out_gz = &mut gz_values[ao_offset..ao_offset + count];
        out.fill(0.0);
        out_gx.fill(0.0);
        out_gy.fill(0.0);
        out_gz.fill(0.0);
        let d_min = self.wrap_displacement(point, shell.center);
        let d_min_norm = (d_min[0] * d_min[0] + d_min[1] * d_min[1] + d_min[2] * d_min[2]).sqrt();
        let max_r = (36.0 / shell.min_exponent).sqrt();
        let max_t_norm = d_min_norm + max_r;
        let mut img_val = [0.0; 9];
        let mut img_gx = [0.0; 9];
        let mut img_gy = [0.0; 9];
        let mut img_gz = [0.0; 9];
        for &(t, t_norm) in &self.translations {
            if t_norm > max_t_norm {
                break;
            }
            let dx = d_min[0] - t[0];
            let dy = d_min[1] - t[1];
            let dz = d_min[2] - t[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if shell.min_exponent * r2 > 36.0 {
                continue;
            }
            let (radial, d_radial) =
                contracted_radial_and_derivative(shell.exponents, shell.coefficients, r2);
            solid_harmonic_values_and_gradients(
                shell.angular,
                [dx, dy, dz],
                radial,
                d_radial,
                &mut img_val[..count],
                &mut img_gx[..count],
                &mut img_gy[..count],
                &mut img_gz[..count],
            )?;
            for idx in 0..count {
                out[idx] += img_val[idx];
                out_gx[idx] += img_gx[idx];
                out_gy[idx] += img_gy[idx];
                out_gz[idx] += img_gz[idx];
            }
        }
        Ok(())
    }
}

/// Geometry/basis setup and density packing are reused for all point blocks.
/// Orbital-only requests do not pack density matrices.
pub struct FieldEvaluator<'a> {
    structure: &'a Structure,
    shells: Vec<DensityShell<'a>>,
    periodic: Option<PeriodicFieldLattice>,
    state: &'a ElectronicState,
    nao: usize,
    total: Option<Array2<Real>>,
    spin: Option<Array2<Real>>,
    orbitals: Vec<((usize, usize), Vec<Real>)>,
}

impl<'a> FieldEvaluator<'a> {
    pub fn new(
        structure: &'a Structure,
        basis: &'a BasisSet,
        state: &'a ElectronicState,
    ) -> Result<Self> {
        validate_field_structure(structure)?;
        if basis.nao() == 0 {
            return Err(Error::InvalidInput(
                "cannot evaluate fields with an empty basis".into(),
            ));
        }
        let shells = collect_density_shells(structure, basis)?;
        let periodic = PeriodicFieldLattice::new(structure, &shells)?;
        Ok(Self {
            structure,
            shells,
            periodic,
            state,
            nao: basis.nao(),
            total: None,
            spin: None,
            orbitals: Vec::new(),
        })
    }

    pub(crate) fn structure(&self) -> &'a Structure {
        self.structure
    }

    fn prepare(&mut self, kinds: &[FieldKind]) -> Result<()> {
        for &kind in kinds {
            match kind {
                FieldKind::Density | FieldKind::KineticEnergyDensity if self.total.is_none() => {
                    if self.state.density.is_empty() {
                        return Err(Error::InvalidInput(
                            "cannot evaluate fields without density channels".into(),
                        ));
                    }
                    self.total = Some(density_matrix(&self.state.density, self.nao, &[])?);
                }
                FieldKind::SpinDensity if self.spin.is_none() => {
                    self.spin = Some(spin_density_matrix(self.state, self.nao)?);
                }
                FieldKind::Orbital { spin, band } => {
                    if !self.orbitals.iter().any(|(key, _)| *key == (spin, band)) {
                        let coefficients = self
                            .state
                            .coeff
                            .get(spin)
                            .filter(|c| c.nrows() == self.nao && band < c.ncols())
                            .ok_or_else(|| {
                                Error::InvalidInput(
                                    "orbital spin, band, or AO dimensions are invalid".into(),
                                )
                            })?;
                        if band >= self.state.solved_orbital_count(spin) {
                            return Err(Error::InvalidInput(
                                "orbital band was not solved; take the state from the calculation's state()".into(),
                            ));
                        }
                        self.orbitals
                            .push(((spin, band), coefficients.column(band).to_vec()));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn evaluate_points(
        &mut self,
        kinds: &[FieldKind],
        points: &[[Real; 3]],
    ) -> Result<Vec<Vec<Real>>> {
        if points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "field coordinates must be finite".into(),
            ));
        }
        self.prepare(kinds)?;
        let mut outputs: Vec<_> = kinds
            .iter()
            .map(|_| Vec::with_capacity(points.len()))
            .collect();
        if kinds.is_empty() {
            return Ok(outputs);
        }
        let precomputed_tau = if kinds.contains(&FieldKind::KineticEnergyDensity) {
            let (rho, _, tau) = self.evaluate_density_gradient_and_tau_inner(points, true)?;
            if kinds
                .iter()
                .all(|k| matches!(k, FieldKind::Density | FieldKind::KineticEnergyDensity))
            {
                return Ok(kinds
                    .iter()
                    .map(|k| match k {
                        FieldKind::Density => rho.clone(),
                        FieldKind::KineticEnergyDensity => tau.clone(),
                        _ => unreachable!(),
                    })
                    .collect());
            }
            Some((rho, tau))
        } else {
            None
        };
        let selected: Vec<_> = kinds
            .iter()
            .filter_map(|kind| match kind {
                FieldKind::Orbital { spin, band } => Some((*spin, *band)),
                _ => None,
            })
            .collect();
        let selected_orbitals: Vec<&[Real]> = selected
            .iter()
            .map(|target| {
                self.orbitals
                    .iter()
                    .find(|(key, _)| key == target)
                    .expect("prepared orbital")
                    .1
                    .as_slice()
            })
            .collect();
        let mut active_shells = Vec::with_capacity(self.shells.len());
        let mut active_aos = Vec::with_capacity(self.nao);
        let n_selected_orbitals = selected_orbitals.len();
        let needs_density = kinds
            .iter()
            .any(|k| matches!(k, FieldKind::Density | FieldKind::SpinDensity));
        let mut ao_buf = vec![0.0; 256 * self.nao];
        let mut density_active_buf = if needs_density {
            vec![0.0; self.nao * self.nao]
        } else {
            Vec::new()
        };
        let mut contracted_buf = if needs_density {
            vec![0.0; 256 * self.nao]
        } else {
            Vec::new()
        };
        let mut coeff_buf = if n_selected_orbitals > 0 {
            vec![0.0; self.nao * n_selected_orbitals]
        } else {
            Vec::new()
        };
        let mut orbital_out_buf = if n_selected_orbitals > 0 {
            vec![0.0; 256 * n_selected_orbitals]
        } else {
            Vec::new()
        };
        // Bound AO and spatially restricted contraction workspaces independently of the grid size.
        for block in points.chunks(256) {
            let mut bbox_min = [Real::INFINITY; 3];
            let mut bbox_max = [Real::NEG_INFINITY; 3];
            if self.periodic.is_none() {
                for point in block {
                    for axis in 0..3 {
                        bbox_min[axis] = bbox_min[axis].min(point[axis]);
                        bbox_max[axis] = bbox_max[axis].max(point[axis]);
                    }
                }
            }
            active_shells.clear();
            active_aos.clear();
            for (shell_idx, shell) in self.shells.iter().enumerate() {
                if let Some(periodic) = &self.periodic {
                    if !block
                        .iter()
                        .any(|&point| periodic.shell_is_active_at_point(point, shell))
                    {
                        continue;
                    }
                } else {
                    let mut box_r2 = 0.0;
                    for axis in 0..3 {
                        let c = shell.center[axis];
                        let d = if c < bbox_min[axis] {
                            bbox_min[axis] - c
                        } else if c > bbox_max[axis] {
                            c - bbox_max[axis]
                        } else {
                            0.0
                        };
                        box_r2 += d * d;
                    }
                    if shell.min_exponent * box_r2 > 36.0 {
                        continue;
                    }
                    if !block.iter().any(|point| {
                        let dx = point[0] - shell.center[0];
                        let dy = point[1] - shell.center[1];
                        let dz = point[2] - shell.center[2];
                        shell.min_exponent * (dx * dx + dy * dy + dz * dz) <= 36.0
                    }) {
                        continue;
                    }
                }
                let compact_offset = active_aos.len();
                let count = MSAO[shell.angular];
                active_shells.push((shell_idx, compact_offset));
                active_aos.extend(shell.ao_offset..shell.ao_offset + count);
            }
            let n_pts = block.len();
            if active_aos.is_empty() {
                for (kind, output) in kinds.iter().zip(&mut outputs) {
                    if matches!(kind, FieldKind::KineticEnergyDensity)
                        || (matches!(kind, FieldKind::Density) && precomputed_tau.is_some())
                    {
                        continue;
                    }
                    output.extend(std::iter::repeat_n(0.0, n_pts));
                }
                continue;
            }
            let n_active = active_aos.len();
            let ao_slice = &mut ao_buf[..n_pts * n_active];
            for (point, row_slice) in block.iter().zip(ao_slice.chunks_exact_mut(n_active)) {
                for &(shell_idx, compact_offset) in &active_shells {
                    let shell = &self.shells[shell_idx];
                    if let Some(periodic) = &self.periodic {
                        periodic.accumulate_shell_values(
                            *point,
                            shell,
                            compact_offset,
                            row_slice,
                        )?;
                        continue;
                    }
                    let dx = point[0] - shell.center[0];
                    let dy = point[1] - shell.center[1];
                    let dz = point[2] - shell.center[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    let count = MSAO[shell.angular];
                    if shell.min_exponent * r2 > 36.0 {
                        row_slice[compact_offset..compact_offset + count].fill(0.0);
                        continue;
                    }
                    let radial = contracted_radial(shell.exponents, shell.coefficients, r2);
                    fill_shell_values(
                        shell.angular,
                        compact_offset,
                        [dx, dy, dz],
                        radial,
                        row_slice,
                    )?;
                }
            }
            let ao = ArrayView2::from_shape((n_pts, n_active), ao_slice)
                .expect("valid AO block shape");
            if n_selected_orbitals > 0 {
                let coeff_slice = &mut coeff_buf[..n_active * n_selected_orbitals];
                for (i, &ao_idx) in active_aos.iter().enumerate() {
                    let row = &mut coeff_slice[i * n_selected_orbitals..(i + 1) * n_selected_orbitals];
                    for (col, orb) in selected_orbitals.iter().enumerate() {
                        row[col] = orb[ao_idx];
                    }
                }
                let coefficients =
                    ArrayView2::from_shape((n_active, n_selected_orbitals), coeff_slice)
                        .expect("valid coefficient shape");
                let mut orbitals_out = ArrayViewMut2::from_shape(
                    (n_pts, n_selected_orbitals),
                    &mut orbital_out_buf[..n_pts * n_selected_orbitals],
                )
                .expect("valid orbital output shape");
                general_mat_mul(1.0, &ao, &coefficients, 0.0, &mut orbitals_out);
            }
            let mut orbital_column = 0;
            for (kind, output) in kinds.iter().zip(&mut outputs) {
                let density = match kind {
                    FieldKind::Density if precomputed_tau.is_some() => continue,
                    FieldKind::Density => self.total.as_ref(),
                    FieldKind::SpinDensity => self.spin.as_ref(),
                    FieldKind::KineticEnergyDensity => continue,
                    FieldKind::Orbital { .. } => {
                        let orbitals_out = ArrayView2::from_shape(
                            (n_pts, n_selected_orbitals),
                            &orbital_out_buf[..n_pts * n_selected_orbitals],
                        )
                        .expect("valid orbital output shape");
                        output.extend(orbitals_out.column(orbital_column).iter().copied());
                        orbital_column += 1;
                        continue;
                    }
                }
                .expect("prepared density");
                let density_slice = &mut density_active_buf[..n_active * n_active];
                if let Some(full_slice) = density.as_slice_memory_order() {
                    let nao = self.nao;
                    for (i, &ao_i) in active_aos.iter().enumerate() {
                        let src_row = &full_slice[ao_i * nao..(ao_i + 1) * nao];
                        let dst_row = &mut density_slice[i * n_active..(i + 1) * n_active];
                        for (j, &ao_j) in active_aos.iter().enumerate() {
                            dst_row[j] = src_row[ao_j];
                        }
                    }
                } else {
                    for (i, &ao_i) in active_aos.iter().enumerate() {
                        let dst_row = &mut density_slice[i * n_active..(i + 1) * n_active];
                        for (j, &ao_j) in active_aos.iter().enumerate() {
                            dst_row[j] = density[[ao_i, ao_j]];
                        }
                    }
                }
                let density_active =
                    ArrayView2::from_shape((n_active, n_active), density_slice)
                        .expect("valid active density shape");
                let contracted_slice = &mut contracted_buf[..n_pts * n_active];
                let mut contracted =
                    ArrayViewMut2::from_shape((n_pts, n_active), contracted_slice)
                        .expect("valid contracted shape");
                general_mat_mul(1.0, &ao, &density_active, 0.0, &mut contracted);
                output.extend(
                    ao_slice
                        .chunks_exact(n_active)
                        .zip(contracted_slice.chunks_exact(n_active))
                        .map(|(a, p)| a.iter().zip(p).map(|(a, p)| a * p).sum::<Real>()),
                );
            }
        }
        if let Some((rho, tau)) = precomputed_tau {
            for (kind, output) in kinds.iter().zip(&mut outputs) {
                match kind {
                    FieldKind::Density => *output = rho.clone(),
                    FieldKind::KineticEnergyDensity => *output = tau.clone(),
                    _ => {}
                }
            }
        }
        Ok(outputs)
    }

    /// Evaluate the total electron density $\rho(\mathbf{r})$ and its Cartesian gradient
    /// $\nabla\rho(\mathbf{r})$ at points in Bohr.
    pub fn evaluate_density_and_gradient_points(
        &mut self,
        points: &[[Real; 3]],
    ) -> Result<(Vec<Real>, Vec<[Real; 3]>)> {
        let (rho, grad, _) = self.evaluate_density_gradient_and_tau_inner(points, false)?;
        Ok((rho, grad))
    }

    /// Evaluate the total electron density $\rho(\mathbf{r})$, its Cartesian gradient
    /// $\nabla\rho(\mathbf{r})$, and the positive-definite kinetic energy density
    /// $\tau(\mathbf{r}) = \frac{1}{2}\sum_{\mu\nu} P_{\mu\nu}\nabla\phi_\mu(\mathbf{r})\cdot\nabla\phi_\nu(\mathbf{r})$
    /// at points in Bohr.
    pub fn evaluate_density_gradient_and_tau_points(
        &mut self,
        points: &[[Real; 3]],
    ) -> Result<(Vec<Real>, Vec<[Real; 3]>, Vec<Real>)> {
        self.evaluate_density_gradient_and_tau_inner(points, true)
    }

    fn evaluate_density_gradient_and_tau_inner(
        &mut self,
        points: &[[Real; 3]],
        compute_tau: bool,
    ) -> Result<(Vec<Real>, Vec<[Real; 3]>, Vec<Real>)> {
        if points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "field coordinates must be finite".into(),
            ));
        }
        self.prepare(&[FieldKind::Density])?;
        let density = self.total.as_ref().expect("prepared total density");
        let mut rho_out = Vec::with_capacity(points.len());
        let mut grad_out = Vec::with_capacity(points.len());
        let mut tau_out = Vec::with_capacity(if compute_tau { points.len() } else { 0 });
        if points.is_empty() {
            return Ok((rho_out, grad_out, tau_out));
        }
        let mut active_shells = Vec::with_capacity(self.shells.len());
        let mut active_aos = Vec::with_capacity(self.nao);
        let mut vg_buf = vec![0.0; 4 * 256 * self.nao];
        let mut density_active_buf = vec![0.0; self.nao * self.nao];
        let mut contracted_buf = vec![0.0; 4 * 256 * self.nao];
        for block in points.chunks(256) {
            let mut bbox_min = [Real::INFINITY; 3];
            let mut bbox_max = [Real::NEG_INFINITY; 3];
            if self.periodic.is_none() {
                for point in block {
                    for axis in 0..3 {
                        bbox_min[axis] = bbox_min[axis].min(point[axis]);
                        bbox_max[axis] = bbox_max[axis].max(point[axis]);
                    }
                }
            }
            active_shells.clear();
            active_aos.clear();
            for (shell_idx, shell) in self.shells.iter().enumerate() {
                if let Some(periodic) = &self.periodic {
                    if !block
                        .iter()
                        .any(|&point| periodic.shell_is_active_at_point(point, shell))
                    {
                        continue;
                    }
                } else {
                    let mut box_r2 = 0.0;
                    for axis in 0..3 {
                        let c = shell.center[axis];
                        let d = if c < bbox_min[axis] {
                            bbox_min[axis] - c
                        } else if c > bbox_max[axis] {
                            c - bbox_max[axis]
                        } else {
                            0.0
                        };
                        box_r2 += d * d;
                    }
                    if shell.min_exponent * box_r2 > 36.0 {
                        continue;
                    }
                    if !block.iter().any(|point| {
                        let dx = point[0] - shell.center[0];
                        let dy = point[1] - shell.center[1];
                        let dz = point[2] - shell.center[2];
                        shell.min_exponent * (dx * dx + dy * dy + dz * dz) <= 36.0
                    }) {
                        continue;
                    }
                }
                let compact_offset = active_aos.len();
                let count = MSAO[shell.angular];
                active_shells.push((shell_idx, compact_offset));
                active_aos.extend(shell.ao_offset..shell.ao_offset + count);
            }
            let n_pts = block.len();
            if active_aos.is_empty() {
                rho_out.extend(std::iter::repeat_n(0.0, n_pts));
                grad_out.extend(std::iter::repeat_n([0.0; 3], n_pts));
                if compute_tau {
                    tau_out.extend(std::iter::repeat_n(0.0, n_pts));
                }
                continue;
            }
            let n_active = active_aos.len();
            let vg_slice = &mut vg_buf[..4 * n_pts * n_active];
            for (point, pt_chunk) in block.iter().zip(vg_slice.chunks_exact_mut(4 * n_active)) {
                let (phi_row, rest) = pt_chunk.split_at_mut(n_active);
                let (gx_row, rest) = rest.split_at_mut(n_active);
                let (gy_row, gz_row) = rest.split_at_mut(n_active);
                for &(shell_idx, compact_offset) in &active_shells {
                    let shell = &self.shells[shell_idx];
                    if let Some(periodic) = &self.periodic {
                        periodic.accumulate_shell_values_and_gradients(
                            *point,
                            shell,
                            compact_offset,
                            phi_row,
                            gx_row,
                            gy_row,
                            gz_row,
                        )?;
                        continue;
                    }
                    let dx = point[0] - shell.center[0];
                    let dy = point[1] - shell.center[1];
                    let dz = point[2] - shell.center[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    let count = MSAO[shell.angular];
                    if shell.min_exponent * r2 > 36.0 {
                        phi_row[compact_offset..compact_offset + count].fill(0.0);
                        gx_row[compact_offset..compact_offset + count].fill(0.0);
                        gy_row[compact_offset..compact_offset + count].fill(0.0);
                        gz_row[compact_offset..compact_offset + count].fill(0.0);
                        continue;
                    }
                    let (radial, d_radial) =
                        contracted_radial_and_derivative(shell.exponents, shell.coefficients, r2);
                    solid_harmonic_values_and_gradients(
                        shell.angular,
                        [dx, dy, dz],
                        radial,
                        d_radial,
                        &mut phi_row[compact_offset..compact_offset + count],
                        &mut gx_row[compact_offset..compact_offset + count],
                        &mut gy_row[compact_offset..compact_offset + count],
                        &mut gz_row[compact_offset..compact_offset + count],
                    )?;
                }
            }
            let density_slice = &mut density_active_buf[..n_active * n_active];
            if let Some(full_slice) = density.as_slice_memory_order() {
                let nao = self.nao;
                for (i, &ao_i) in active_aos.iter().enumerate() {
                    let src_row = &full_slice[ao_i * nao..(ao_i + 1) * nao];
                    let dst_row = &mut density_slice[i * n_active..(i + 1) * n_active];
                    for (j, &ao_j) in active_aos.iter().enumerate() {
                        dst_row[j] = src_row[ao_j];
                    }
                }
            } else {
                for (i, &ao_i) in active_aos.iter().enumerate() {
                    let dst_row = &mut density_slice[i * n_active..(i + 1) * n_active];
                    for (j, &ao_j) in active_aos.iter().enumerate() {
                        dst_row[j] = density[[ao_i, ao_j]];
                    }
                }
            }
            let density_active = ArrayView2::from_shape((n_active, n_active), density_slice)
                .expect("valid active density shape");
            let n_rows = if compute_tau { 4 * n_pts } else { n_pts };
            if compute_tau {
                let vg_view = ArrayView2::from_shape((4 * n_pts, n_active), vg_slice)
                    .expect("valid vg block shape");
                let c_slice = &mut contracted_buf[..4 * n_pts * n_active];
                let mut c_view = ArrayViewMut2::from_shape((4 * n_pts, n_active), c_slice)
                    .expect("valid contracted block shape");
                general_mat_mul(1.0, &vg_view, &density_active, 0.0, &mut c_view);
                for (vg_pt, c_pt) in vg_slice
                    .chunks_exact(4 * n_active)
                    .zip(c_slice.chunks_exact(4 * n_active))
                {
                    let phi = &vg_pt[..n_active];
                    let gx = &vg_pt[n_active..2 * n_active];
                    let gy = &vg_pt[2 * n_active..3 * n_active];
                    let gz = &vg_pt[3 * n_active..4 * n_active];
                    let c_phi = &c_pt[..n_active];
                    let c_gx = &c_pt[n_active..2 * n_active];
                    let c_gy = &c_pt[2 * n_active..3 * n_active];
                    let c_gz = &c_pt[3 * n_active..4 * n_active];
                    let mut rho = 0.0;
                    let mut dx = 0.0;
                    let mut dy = 0.0;
                    let mut dz = 0.0;
                    let mut tau2 = 0.0;
                    for i in 0..n_active {
                        let w = c_phi[i];
                        rho += phi[i] * w;
                        dx += 2.0 * gx[i] * w;
                        dy += 2.0 * gy[i] * w;
                        dz += 2.0 * gz[i] * w;
                        tau2 += gx[i] * c_gx[i] + gy[i] * c_gy[i] + gz[i] * c_gz[i];
                    }
                    rho_out.push(rho);
                    grad_out.push([dx, dy, dz]);
                    tau_out.push(0.5 * tau2);
                }
            } else {
                let _ = n_rows;
                let c_slice = &mut contracted_buf[..n_pts * n_active];
                for (vg_pt, c_phi) in vg_slice
                    .chunks_exact(4 * n_active)
                    .zip(c_slice.chunks_exact_mut(n_active))
                {
                    let phi = &vg_pt[..n_active];
                    let gx = &vg_pt[n_active..2 * n_active];
                    let gy = &vg_pt[2 * n_active..3 * n_active];
                    let gz = &vg_pt[3 * n_active..4 * n_active];
                    for i in 0..n_active {
                        let p_row = &density_slice[i * n_active..(i + 1) * n_active];
                        let mut sum = 0.0;
                        for j in 0..n_active {
                            sum += p_row[j] * phi[j];
                        }
                        c_phi[i] = sum;
                    }
                    let mut rho = 0.0;
                    let mut dx = 0.0;
                    let mut dy = 0.0;
                    let mut dz = 0.0;
                    for i in 0..n_active {
                        let w = c_phi[i];
                        rho += phi[i] * w;
                        dx += 2.0 * gx[i] * w;
                        dy += 2.0 * gy[i] * w;
                        dz += 2.0 * gz[i] * w;
                    }
                    rho_out.push(rho);
                    grad_out.push([dx, dy, dz]);
                }
            }
        }
        Ok((rho_out, grad_out, tau_out))
    }
}

/// Retained spatial orbitals and separate occupations at one electronic k point.
pub struct RestrictedSpinBlock<'a> {
    pub weight: Real,
    pub real: ArrayView2<'a, Real>,
    pub imaginary: Option<ArrayView2<'a, Real>>,
    pub alpha: ndarray::ArrayView1<'a, Real>,
    pub beta: ndarray::ArrayView1<'a, Real>,
}

/// Sum the real Hermitian spin projectors with the supplied Brillouin-zone weights.
pub fn restricted_spin_projector<'a>(
    nao: usize,
    blocks: impl IntoIterator<Item = RestrictedSpinBlock<'a>>,
) -> Result<Array2<Real>> {
    let mut spin = Array2::zeros((nao, nao));
    let mut weight_sum = 0.;
    let mut block_count = 0_usize;
    for block in blocks {
        let bands = block.real.ncols();
        if block.real.nrows() != nao
            || block.alpha.len() != bands
            || block.beta.len() != bands
            || block
                .imaginary
                .as_ref()
                .is_some_and(|c| c.dim() != block.real.dim())
            || !block.weight.is_finite()
            || block.weight < 0.
        {
            return Err(Error::InvalidInput(
                "invalid restricted spin orbital dimensions or k-point weight".into(),
            ));
        }
        weight_sum += block.weight;
        block_count += 1;
        for band in 0..bands {
            let occupation = block.weight * (block.alpha[band] - block.beta[band]);
            if occupation == 0. {
                continue;
            }
            for coeff in std::iter::once(&block.real).chain(block.imaginary.as_ref()) {
                let orbital = coeff.column(band);
                for mu in 0..nao {
                    let amplitude = occupation * orbital[mu];
                    for nu in 0..=mu {
                        spin[(mu, nu)] += amplitude * orbital[nu];
                    }
                }
            }
        }
    }
    // Bound the rounding of the normalized weights and their positive sum.
    let weight_error = (block_count as f64 + 2.) * Real::EPSILON * weight_sum.max(1.);
    if !weight_sum.is_finite() || (weight_sum - 1.).abs() > weight_error
        || spin.iter().any(|v: &Real| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "invalid weighted restricted spin projector".into(),
        ));
    }
    for mu in 0..nao {
        for nu in 0..mu {
            spin[(nu, mu)] = spin[(mu, nu)];
        }
    }
    Ok(spin)
}

/// Build the spin matrix from a retained molecular or Gamma-point state.
pub fn spin_density_matrix(state: &ElectronicState, nao: usize) -> Result<Array2<Real>> {
    match state.density.as_slice() {
        [_, _] => density_matrix(&state.density, nao, &[1., -1.]),
        [_] => {
            let ([coeff], [alpha, beta]) = (state.coeff.as_slice(), state.focc.as_slice()) else {
                return Err(Error::InvalidInput(
                    "restricted spin density needs spatial orbitals and two occupation channels"
                        .into(),
                ));
            };
            restricted_spin_projector(
                nao,
                [RestrictedSpinBlock {
                    weight: 1.,
                    real: coeff.view(),
                    imaginary: None,
                    alpha: alpha.view(),
                    beta: beta.view(),
                }],
            )
        }
        _ => Err(Error::InvalidInput(
            "invalid spin density channel count".into(),
        )),
    }
}

fn density_matrix(channels: &[Array2<Real>], nao: usize, weights: &[Real]) -> Result<Array2<Real>> {
    let mut matrix = Array2::zeros((nao, nao));
    let out = matrix
        .as_slice_memory_order_mut()
        .expect("fresh Array2 is contiguous");
    for (ispin, density) in channels.iter().enumerate() {
        let weight = weights.get(ispin).copied().unwrap_or(1.0);
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "density channel {ispin} has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        let slice = density.as_slice_memory_order().ok_or_else(|| {
            Error::InvalidInput(format!(
                "density channel {ispin} is not contiguous in memory order"
            ))
        })?;
        for mu in 0..nao {
            let row_mu = &slice[mu * nao..(mu + 1) * nao];
            out[mu * nao + mu] += weight * row_mu[mu];
            for nu in mu + 1..nao {
                let value = 0.5 * weight * (row_mu[nu] + slice[nu * nao + mu]);
                out[mu * nao + nu] += value;
                out[nu * nao + mu] += value;
            }
        }
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn spin_projector_uses_k_weights_and_complex_orbitals() {
        let real = ndarray::array![[1., 0.], [0., 1.]];
        let imaginary = ndarray::array![[0., 1.], [1., 0.]];
        let alpha = ndarray::array![1., 0.25];
        let beta = ndarray::array![0., 0.75];
        let block = |weight, imaginary| RestrictedSpinBlock {
            weight,
            real: real.view(),
            imaginary,
            alpha: alpha.view(),
            beta: beta.view(),
        };
        let matrix =
            restricted_spin_projector(2, [block(0.25, None), block(0.75, Some(imaginary.view()))])
                .unwrap();
        assert_eq!(matrix, ndarray::array![[0.625, 0.], [0., 0.25]]);
    }

    #[test]
    fn batched_fields_match_scalar() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Iron],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 3.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();
        let mut state = ElectronicState::new(&basis, &structure).unwrap();
        state.density = (0..2)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(mu, nu)| {
                    ((mu + 2 * nu + spin + 1) as Real).sin() / nao as Real
                })
            })
            .collect();
        state.coeff = (0..2)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(mu, nu)| {
                    ((2 * mu + nu + spin + 1) as Real).cos()
                })
            })
            .collect();
        let points = (0..2051)
            .map(|i| {
                [
                    (i % 17) as Real * 0.7 - 5.0,
                    (i % 19) as Real * 0.6 - 5.0,
                    if i % 3 == 0 {
                        60.0
                    } else {
                        (i % 23) as Real * 0.5 - 5.0
                    },
                ]
            })
            .collect::<Vec<_>>();
        let kinds = [
            FieldKind::Density,
            FieldKind::SpinDensity,
            FieldKind::Orbital { spin: 0, band: 1 },
            FieldKind::Orbital { spin: 1, band: 0 },
        ];
        let actual = FieldEvaluator::new(&structure, &basis, &state)
            .unwrap()
            .evaluate_points(&kinds, &points)
            .unwrap();
        let shells = collect_density_shells(&structure, &basis).unwrap();
        let mut ao = vec![0.0; nao];
        for (index, point) in points.into_iter().enumerate() {
            // Keep the unscreened scalar path as an independent contraction reference.
            for shell in &shells {
                let delta = std::array::from_fn(|axis| point[axis] - shell.center[axis]);
                let r2 = delta.iter().map(|x| x * x).sum();
                fill_shell_values(
                    shell.angular,
                    shell.ao_offset,
                    delta,
                    contracted_radial(shell.exponents, shell.coefficients, r2),
                    &mut ao,
                )
                .unwrap();
            }
            let channel = |spin: usize| -> Real {
                (0..nao)
                    .map(|mu| {
                        (0..nao)
                            .map(|nu| ao[mu] * state.density[spin][[mu, nu]] * ao[nu])
                            .sum::<Real>()
                    })
                    .sum()
            };
            let expected = [
                channel(0) + channel(1),
                channel(0) - channel(1),
                (0..nao).map(|mu| ao[mu] * state.coeff[0][[mu, 1]]).sum(),
                (0..nao).map(|mu| ao[mu] * state.coeff[1][[mu, 0]]).sum(),
            ];
            for (values, expected) in actual.iter().zip(expected) {
                assert!((values[index] - expected).abs() <= 1.0e-11 * (1.0 + expected.abs()));
            }
        }
    }

    #[test]
    fn screening_clears_shell_values() {
        let shell = DensityShell {
            center: [0.0; 3],
            angular: 3,
            ao_offset: 0,
            exponents: &[1.0],
            coefficients: &[1.0],
            min_exponent: 1.0,
        };
        let mut ao = vec![1.0; MSAO[3]];
        evaluate_ao_values(&[shell], [1.0e200, 0.0, 0.0], &mut ao).unwrap();
        assert!(ao.iter().all(|&value| value == 0.0));
    }
    #[test]
    fn density_quadratic_form_preserves_full_matrix_semantics() {
        let matrix = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let packed = pack_density_channels(&[matrix], 2).unwrap();
        let ao_values = [5.0, 7.0];
        let expected = 5.0 * (1.0 * 5.0 + 2.0 * 7.0) + 7.0 * (3.0 * 5.0 + 4.0 * 7.0);

        let actual = density_quadratic_form(&packed, &ao_values, 2);

        assert_eq!(actual, expected);
    }

    #[test]
    fn shell_values_follow_integral_ao_order() {
        let mut p_values = vec![0.0; 3];
        fill_shell_values(1, 0, [2.0, 3.0, 5.0], 7.0, &mut p_values).unwrap();
        assert_eq!(p_values, vec![21.0, 35.0, 14.0]);

        let mut d_values = vec![0.0; 5];
        fill_shell_values(2, 0, [2.0, 3.0, 5.0], 1.0, &mut d_values).unwrap();
        let sqrt_3 = 1.732_050_807_568_877_2;
        let half_sqrt_3 = 0.866_025_403_784_438_6;
        let expected_d = [
            sqrt_3 * 2.0 * 3.0,
            sqrt_3 * 3.0 * 5.0,
            -0.5 * 4.0 - 0.5 * 9.0 + 25.0,
            sqrt_3 * 2.0 * 5.0,
            half_sqrt_3 * 4.0 - half_sqrt_3 * 9.0,
        ];
        for (actual, expected) in d_values.iter().zip(expected_d) {
            assert!((actual - expected).abs() <= 1.0e-12);
        }

        let mut f_values = vec![0.0; 7];
        fill_shell_values(3, 0, [2.0, 3.0, 5.0], 1.0, &mut f_values).unwrap();
        let sqrt_3_8 = (3.0_f64 / 8.0).sqrt();
        let sqrt_5_8 = (5.0_f64 / 8.0).sqrt();
        let sqrt_6 = 6.0_f64.sqrt();
        let sqrt_15 = 15.0_f64.sqrt();
        let sqrt_15_4 = (15.0_f64 / 4.0).sqrt();
        let sqrt_45_8 = (45.0_f64 / 8.0).sqrt();
        let expected = [
            -sqrt_5_8 * 3.0_f64.powi(3) + sqrt_45_8 * 2.0_f64.powi(2) * 3.0,
            sqrt_15 * 2.0 * 3.0 * 5.0,
            -sqrt_3_8 * 3.0_f64.powi(3) - sqrt_3_8 * 2.0_f64.powi(2) * 3.0
                + sqrt_6 * 3.0 * 5.0_f64.powi(2),
            5.0_f64.powi(3) - 1.5 * 2.0_f64.powi(2) * 5.0 - 1.5 * 3.0_f64.powi(2) * 5.0,
            -sqrt_3_8 * 2.0_f64.powi(3) - sqrt_3_8 * 2.0 * 3.0_f64.powi(2)
                + sqrt_6 * 2.0 * 5.0_f64.powi(2),
            sqrt_15_4 * 2.0_f64.powi(2) * 5.0 - sqrt_15_4 * 3.0_f64.powi(2) * 5.0,
            sqrt_5_8 * 2.0_f64.powi(3) - sqrt_45_8 * 2.0 * 3.0_f64.powi(2),
        ];
        for (actual, expected) in f_values.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1.0e-12);
        }
    }

    #[test]
    fn periodic_fields_are_lattice_translation_invariant_across_chain_slab_and_bulk() {
        use mctc::io::Lattice;
        use nalgebra::Matrix3;

        let base = Structure::new(
            vec![Element::Carbon, Element::Hydrogen],
            vec![Point3::new(0.2, -0.3, 0.4), Point3::new(1.9, 0.5, -0.2)],
        )
        .unwrap();
        let vectors = Matrix3::new(
            4.5, 0.6, -0.4, //
            0.0, 4.8, 0.5, //
            0.0, 0.0, 5.1,
        );
        let lattice = Lattice::new(vectors);
        for (periodic, shifts) in [
            (PeriodicBoundary::Chain, vec![[1, 0, 0], [-2, 0, 0]]),
            (
                PeriodicBoundary::Slab,
                vec![[1, 0, 0], [0, -1, 0], [2, -1, 0]],
            ),
            (
                PeriodicBoundary::Bulk,
                vec![[1, 0, 0], [0, 1, 0], [0, 0, -1], [1, -2, 1]],
            ),
        ] {
            let structure = base.clone().with_lattice(lattice.clone(), periodic);
            let basis = BasisSet::new_gfn2(&structure).unwrap();
            let nao = basis.nao();
            let mut state = ElectronicState::new(&basis, &structure).unwrap();
            state.density = vec![Array2::from_shape_fn((nao, nao), |(mu, nu)| {
                if mu == nu {
                    0.4
                } else {
                    0.05 * ((mu + nu + 1) as Real).sin()
                }
            })];
            state.coeff = vec![Array2::from_shape_fn((nao, nao), |(mu, nu)| {
                ((2 * mu + nu + 1) as Real).cos()
            })];
            let points = vec![
                [0.1, 0.2, 0.3],
                [2.25, -1.1, 1.7],
                [4.49, 2.39, -2.54],
            ];
            let kinds = [
                FieldKind::Density,
                FieldKind::Orbital { spin: 0, band: 0 },
            ];
            let mut evaluator = FieldEvaluator::new(&structure, &basis, &state).unwrap();
            let reference = evaluator.evaluate_points(&kinds, &points).unwrap();
            for shift in shifts {
                let t = [
                    shift[0] as Real * vectors[(0, 0)]
                        + shift[1] as Real * vectors[(0, 1)]
                        + shift[2] as Real * vectors[(0, 2)],
                    shift[0] as Real * vectors[(1, 0)]
                        + shift[1] as Real * vectors[(1, 1)]
                        + shift[2] as Real * vectors[(1, 2)],
                    shift[0] as Real * vectors[(2, 0)]
                        + shift[1] as Real * vectors[(2, 1)]
                        + shift[2] as Real * vectors[(2, 2)],
                ];
                let shifted_points: Vec<[Real; 3]> = points
                    .iter()
                    .map(|p| [p[0] + t[0], p[1] + t[1], p[2] + t[2]])
                    .collect();
                let shifted = evaluator.evaluate_points(&kinds, &shifted_points).unwrap();
                for (ref_field, shifted_field) in reference.iter().zip(&shifted) {
                    for (&a, &b) in ref_field.iter().zip(shifted_field) {
                        assert!(
                            (a - b).abs() <= 1.0e-12 * (1.0 + a.abs()),
                            "periodic={periodic:?} shift={shift:?} mismatch: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn periodic_unit_cell_density_integrates_to_valence_electron_count() {
        use crate::xtb::gfn2::Gfn2;
        use crate::xtb::singlepoint::ScfOptions;
        use mctc::io::Lattice;
        use nalgebra::Matrix3;

        let vectors = Matrix3::identity() * 5.0;
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap()
        .with_lattice(Lattice::new(vectors), PeriodicBoundary::Bulk);
        let mut calc = Gfn2::default().prepare(structure.clone()).unwrap();
        calc.energy(&ScfOptions::default()).unwrap();
        let n = 16usize;
        let mut points = Vec::with_capacity(n * n * n);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    points.push([
                        (ix as Real + 0.5) * 5.0 / n as Real,
                        (iy as Real + 0.5) * 5.0 / n as Real,
                        (iz as Real + 0.5) * 5.0 / n as Real,
                    ]);
                }
            }
        }
        let values = evaluate_density_points(
            calc.structure(),
            calc.basis(),
            calc.state().unwrap(),
            &points,
            false,
        )
        .unwrap();
        let dv = 125.0 / (n * n * n) as Real;
        let integrated_electrons: Real = values.iter().sum::<Real>() * dv;
        assert!(
            (integrated_electrons - 2.0).abs() <= 1.0e-3,
            "integrated periodic electrons = {integrated_electrons}, expected 2.0"
        );
    }
}

struct DensityShell<'a> {
    center: [Real; 3],
    angular: usize,
    ao_offset: usize,
    exponents: &'a [Real],
    coefficients: &'a [Real],
    min_exponent: Real,
}

fn collect_density_shells<'a>(
    structure: &Structure,
    basis: &'a BasisSet,
) -> Result<Vec<DensityShell<'a>>> {
    let nao = basis.nao();
    let ntypes = basis.nsh_id.len();
    if ntypes == 0 {
        return Err(Error::InvalidInput(
            "basis has no element types for cube density".to_string(),
        ));
    }
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "basis atom-shell mapping does not match structure".to_string(),
        ));
    }

    let mut shells = Vec::with_capacity(basis.nsh());
    let mut ao_covered = vec![false; nao];
    for iat in 0..structure.natoms {
        let shell_start = basis.ish_at[iat];
        let atom_shells = basis.nsh_at[iat];
        for local_ish in 0..atom_shells {
            let ish = shell_start + local_ish;
            let shell_type = *basis.sh2type.get(ish).ok_or_else(|| {
                Error::InvalidInput(format!("basis missing shell type for shell {ish}"))
            })?;
            let cgto_index = local_ish
                .checked_mul(ntypes)
                .and_then(|base| base.checked_add(shell_type))
                .ok_or_else(|| {
                    Error::InvalidInput(format!("basis CGTO index overflow for shell {ish}"))
                })?;
            let cgto = basis
                .cgtos
                .get(cgto_index)
                .and_then(|entries| entries.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!("basis missing CGTO data for shell {ish}"))
                })?;
            if cgto.angular > 4 {
                return Err(Error::InvalidInput(format!(
                    "cube density supports spherical shells through g; shell {ish} has l={}",
                    cgto.angular
                )));
            }
            if cgto.exponents.len() < cgto.nprim || cgto.coefficients.len() < cgto.nprim {
                return Err(Error::InvalidInput(format!(
                    "basis CGTO data for shell {ish} is shorter than nprim={}",
                    cgto.nprim
                )));
            }
            let nfunc = *basis.nao_sh.get(ish).ok_or_else(|| {
                Error::InvalidInput(format!("basis missing AO count for shell {ish}"))
            })?;
            if nfunc != MSAO[cgto.angular] {
                return Err(Error::InvalidInput(format!(
                    "basis shell {ish} has {nfunc} AOs, expected {} for l={}",
                    MSAO[cgto.angular], cgto.angular
                )));
            }
            let ao_offset = *basis.iao_sh.get(ish).ok_or_else(|| {
                Error::InvalidInput(format!("basis missing AO offset for shell {ish}"))
            })?;
            if ao_offset + nfunc > nao {
                return Err(Error::InvalidInput(format!(
                    "basis shell {ish} AO range exceeds basis size"
                )));
            }
            for iao in ao_offset..ao_offset + nfunc {
                if ao_covered[iao] {
                    return Err(Error::InvalidInput(format!(
                        "basis shell {ish} overlaps AO index {iao}"
                    )));
                }
                ao_covered[iao] = true;
            }

            shells.push(DensityShell {
                center: [
                    structure.positions[iat].x,
                    structure.positions[iat].y,
                    structure.positions[iat].z,
                ],
                angular: cgto.angular,
                ao_offset,
                exponents: &cgto.exponents[..cgto.nprim],
                coefficients: &cgto.coefficients[..cgto.nprim],
                min_exponent: cgto.exponents[..cgto.nprim]
                    .iter()
                    .copied()
                    .fold(Real::INFINITY, Real::min),
            });
        }
    }
    if shells.len() != basis.nsh() {
        return Err(Error::InvalidInput(format!(
            "collected {} basis shells, expected {}",
            shells.len(),
            basis.nsh()
        )));
    }
    if let Some((iao, _)) = ao_covered
        .iter()
        .enumerate()
        .find(|(_, covered)| !**covered)
    {
        return Err(Error::InvalidInput(format!(
            "basis shell coverage misses AO index {iao}"
        )));
    }
    Ok(shells)
}

#[cfg(test)]
fn evaluate_ao_values(
    shells: &[DensityShell<'_>],
    point: [Real; 3],
    ao_values: &mut [Real],
) -> Result<()> {
    for shell in shells {
        let dx = point[0] - shell.center[0];
        let dy = point[1] - shell.center[1];
        let dz = point[2] - shell.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        // Match the radial screen in wgxtb/gaussian_integrals.rs.
        if shell.min_exponent * r2 > 36.0 {
            ao_values[shell.ao_offset..shell.ao_offset + MSAO[shell.angular]].fill(0.0);
            continue;
        }
        let radial = contracted_radial(shell.exponents, shell.coefficients, r2);
        fill_shell_values(
            shell.angular,
            shell.ao_offset,
            [dx, dy, dz],
            radial,
            ao_values,
        )?;
    }
    Ok(())
}

#[inline]
fn contracted_radial(exponents: &[Real], coefficients: &[Real], r2: Real) -> Real {
    let mut value = 0.0;
    for idx in 0..exponents.len() {
        let arg = exponents[idx] * r2;
        if arg <= 42.0 {
            value += coefficients[idx] * (-arg).exp();
        }
    }
    value
}

#[inline]
fn contracted_radial_and_derivative(
    exponents: &[Real],
    coefficients: &[Real],
    r2: Real,
) -> (Real, Real) {
    let mut value = 0.0;
    let mut deriv = 0.0;
    for idx in 0..exponents.len() {
        let alpha = exponents[idx];
        let arg = alpha * r2;
        if arg <= 42.0 {
            let term = coefficients[idx] * (-arg).exp();
            value += term;
            deriv -= 2.0 * alpha * term;
        }
    }
    (value, deriv)
}

fn fill_shell_values(
    angular: usize,
    ao_offset: usize,
    delta: [Real; 3],
    radial: Real,
    ao_values: &mut [Real],
) -> Result<()> {
    let count = MSAO
        .get(angular)
        .copied()
        .ok_or_else(|| Error::InvalidInput(format!("unsupported cube shell l={angular}")))?;
    let end = ao_offset
        .checked_add(count)
        .filter(|end| *end <= ao_values.len())
        .ok_or_else(|| Error::InvalidInput("cube shell AO range exceeds output".to_string()))?;
    solid_harmonic_values(angular, delta, radial, &mut ao_values[ao_offset..end])?;
    Ok(())
}

#[cfg(test)]
fn pack_density_channels(channels: &[Array2<Real>], nao: usize) -> Result<Vec<Real>> {
    pack_density_channels_weighted(channels, nao, &[])
}

/// Pack spin channels into a symmetric triangular density with per-channel
/// weights (empty weights = all 1.0, i.e. the total density). Weights of
/// [1, -1] yield the spin density matrix ρ↑ − ρ↓.
#[cfg(test)]
fn pack_density_channels_weighted(
    channels: &[Array2<Real>],
    nao: usize,
    weights: &[Real],
) -> Result<Vec<Real>> {
    let mut packed = vec![0.0; nao * (nao + 1) / 2];
    for (ispin, density) in channels.iter().enumerate() {
        let weight = weights.get(ispin).copied().unwrap_or(1.0);
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "density channel {ispin} has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        let slice = density.as_slice_memory_order().ok_or_else(|| {
            Error::InvalidInput(format!(
                "density channel {ispin} is not contiguous in memory order"
            ))
        })?;
        let mut packed_idx = 0usize;
        for mu in 0..nao {
            let row_mu = &slice[mu * nao..(mu + 1) * nao];
            packed[packed_idx] += weight * row_mu[mu];
            packed_idx += 1;
            for nu in mu + 1..nao {
                packed[packed_idx] += weight * (row_mu[nu] + slice[nu * nao + mu]);
                packed_idx += 1;
            }
        }
    }
    Ok(packed)
}

#[cfg(test)]
fn density_quadratic_form(packed_density: &[Real], ao_values: &[Real], nao: usize) -> Real {
    let mut total = 0.0;
    let mut packed_idx = 0usize;
    for mu in 0..nao {
        let phi_mu = ao_values[mu];
        total += packed_density[packed_idx] * phi_mu * phi_mu;
        packed_idx += 1;
        for nu in mu + 1..nao {
            total += packed_density[packed_idx] * phi_mu * ao_values[nu];
            packed_idx += 1;
        }
    }
    total
}

pub(crate) fn validate_structure_atoms(structure: &Structure) -> Result<()> {
    if structure.elements.len() != structure.natoms || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "structure atom arrays do not match natoms={}",
            structure.natoms
        )));
    }
    Ok(())
}

/// Evaluate the retained density at Cartesian points in Bohr.
pub fn evaluate_density_points(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    points: &[[Real; 3]],
    spin: bool,
) -> Result<Vec<Real>> {
    let kind = if spin {
        FieldKind::SpinDensity
    } else {
        FieldKind::Density
    };
    Ok(FieldEvaluator::new(structure, basis, wfn)?
        .evaluate_points(&[kind], points)?
        .remove(0))
}

/// Evaluate the retained density and its Cartesian gradient at points in Bohr.
pub fn evaluate_density_and_gradient_points(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    points: &[[Real; 3]],
) -> Result<(Vec<Real>, Vec<[Real; 3]>)> {
    FieldEvaluator::new(structure, basis, wfn)?.evaluate_density_and_gradient_points(points)
}

/// Evaluate the retained density, its Cartesian gradient, and the positive-definite kinetic energy
/// density $\tau(\mathbf{r})$ at points in Bohr.
pub fn evaluate_density_gradient_and_tau_points(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    points: &[[Real; 3]],
) -> Result<(Vec<Real>, Vec<[Real; 3]>, Vec<Real>)> {
    FieldEvaluator::new(structure, basis, wfn)?.evaluate_density_gradient_and_tau_points(points)
}

/// Evaluate one signed molecular orbital at Cartesian points in Bohr.
pub fn evaluate_orbital_points(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    points: &[[Real; 3]],
    spin: usize,
    band: usize,
) -> Result<Vec<Real>> {
    Ok(FieldEvaluator::new(structure, basis, wfn)?
        .evaluate_points(&[FieldKind::Orbital { spin, band }], points)?
        .remove(0))
}

/// Validate field structure and basis support without evaluating a grid or
/// opening an output file.
pub fn validate_field_basis(structure: &Structure, basis: &BasisSet) -> Result<()> {
    validate_field_structure(structure)?;
    collect_density_shells(structure, basis).map(|_| ())
}

fn validate_field_structure(structure: &Structure) -> Result<()> {
    validate_structure_atoms(structure)?;
    if structure.periodic != PeriodicBoundary::None {
        let lattice = structure.lattice.as_ref().ok_or_else(|| {
            Error::InvalidInput("periodic structure is missing lattice vectors".into())
        })?;
        if !lattice.vectors.iter().all(|value| value.is_finite())
            || !lattice.volume.is_finite()
            || lattice.volume <= 1.0e-12
            || lattice.vectors.try_inverse().is_none()
        {
            return Err(Error::InvalidInput(
                "periodic structure has invalid or singular lattice vectors".into(),
            ));
        }
    }
    Ok(())
}
