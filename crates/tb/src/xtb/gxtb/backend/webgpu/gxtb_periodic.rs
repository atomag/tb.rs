//! Geometry-static periodic lowering. SCF-dependent contractions stay on device.
#[cfg(test)]
#[path = "pbc_kernel_tests.rs"]
mod tests;
use super::gxtb_prepared::{integral_tiles::IntegralTiles, GxtbOneElectronResident};
use super::*;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{Model, PreparedSystem};
use std::sync::Arc;

fn narrow(values: impl IntoIterator<Item = f64>, label: &str) -> Result<Vec<f32>> {
    values
        .into_iter()
        .map(|value| {
            let packed = value as f32;
            if packed.is_finite() {
                Ok(packed)
            } else {
                Err(Error::InvalidInput(format!(
                    "periodic {label} exceeds finite f32 range"
                )))
            }
        })
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PeriodicH0EhtShellGpu {
    level_cn: [f32; 4],
    polynomial: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PeriodicH0GroupGpu {
    shell_meta: [u32; 4],
    ao_meta: [u32; 4],
    atom_meta: [u32; 4],
    scales: [f32; 4],
}

struct PeriodicH0Inputs {
    shells: Vec<[u32; 4]>,
    primitives: Vec<[f32; 4]>,
    eht_shells: Vec<PeriodicH0EhtShellGpu>,
    groups: Vec<PeriodicH0GroupGpu>,
    hscale_rows: Vec<[f32; 4]>,
    onsite: Vec<super::super::GxtbH0OnsiteF32>,
}

struct PeriodicGeometryPacked {
    minimum_distance_squared: Vec<f64>,
    data: Vec<[f32; 4]>,
    ranges: Vec<u32>,
}

struct PeriodicGeometryResident {
    minimum_distance_squared: Vec<f64>,
    data: wgpu::Buffer,
    ranges: wgpu::Buffer,
}

fn periodic_atom_ao_start(basis: &crate::basis::BasisSet, atom: usize) -> Result<usize> {
    let shell = *basis.ish_at.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing shell start for atom {atom}"
        ))
    })?;
    basis.iao_sh.get(shell).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing AO start for atom {atom}"
        ))
    })
}

fn periodic_atom_ao_dimension(basis: &crate::basis::BasisSet, atom: usize) -> Result<usize> {
    let shell_start = *basis.ish_at.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing shell start for atom {atom}"
        ))
    })?;
    let shell_count = *basis.nsh_at.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "periodic basis is missing shell count for atom {atom}"
        ))
    })?;
    let mut dimension = 0usize;
    for shell in shell_start..shell_start + shell_count {
        dimension = dimension
            .checked_add(*basis.nao_sh.get(shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "periodic basis is missing AO count for shell {shell}"
                ))
            })?)
            .ok_or_else(|| {
                Error::InvalidInput("periodic atom AO dimension overflows usize".into())
            })?;
    }
    Ok(dimension)
}

fn periodic_h0_inputs_f32(
    structure: &mctc::io::Structure,
    state: &crate::xtb::gxtb::environment::AtomicEnvironment,
    basis: &crate::basis::BasisSet,
) -> Result<PeriodicH0Inputs> {
    use crate::xtb::h0::CoreHamiltonian;
    let nat = structure.natoms;
    if structure.periodic != mctc::io::PeriodicBoundary::Bulk
        || nat == 0
        || structure.lattice.is_none()
        || basis.nsh == 0
        || basis.sh2at.len() != basis.nsh
        || basis.iao_sh.len() != basis.nsh
        || basis.sh2type.len() != basis.nsh
        || basis.ish_at.len() != nat
        || basis.nsh_at.len() != nat
    {
        return Err(Error::InvalidInput(
            "invalid periodic H0 basis or geometry".into(),
        ));
    }
    let internal_cn = state.coordination_numbers().internal();
    if internal_cn.len() != nat {
        return Err(Error::InvalidInput(
            "periodic H0 internal-CN extent disagrees with atom count".into(),
        ));
    }
    let h0 = CoreHamiltonian::new_gxtb(structure, basis)?;
    let mut shells = Vec::with_capacity(basis.nsh);
    let mut primitives = Vec::<[f32; 4]>::new();
    let mut eht_shells = Vec::with_capacity(basis.nsh);
    let mut onsite = Vec::with_capacity(basis.nsh);
    let ntyp_basis = basis.nsh_id.len().max(1);

    for atom in 0..nat {
        let type_index = basis.atom_types[atom];
        let shell_start = basis.ish_at[atom];
        let shell_count = basis.nsh_at[atom];
        if shell_count == 0 || shell_count > 4 {
            return Err(Error::InvalidInput(format!(
                "periodic H0 atom {atom} has unsupported shell count {shell_count}"
            )));
        }
        for local_shell in 0..shell_count {
            let global_shell = shell_start + local_shell;
            let shell_type = basis.sh2type[global_shell];
            let cgto = basis
                .cgtos
                .get(local_shell * ntyp_basis + shell_type)
                .and_then(|values| values.first())
                .ok_or_else(|| Error::InvalidInput("missing periodic H0 CGTO".into()))?;
            if cgto.angular != local_shell
                || cgto.angular > 3
                || cgto.nprim == 0
                || cgto.exponents.len() < cgto.nprim
                || cgto.coefficients.len() < cgto.nprim
                || basis.nao_sh[global_shell] != 2 * cgto.angular + 1
            {
                return Err(Error::InvalidInput(format!(
                    "periodic H0 atom {atom} shell {local_shell} violates contiguous s/p/d/f layout"
                )));
            }
            let primitive_offset = primitives.len();
            for primitive in 0..cgto.nprim {
                let exponent = cgto.exponents[primitive];
                let coefficient = cgto.coefficients[primitive];
                let exponent_high = exponent as f32;
                let coefficient_high = coefficient as f32;
                if !exponent_high.is_finite()
                    || exponent_high <= 0.0
                    || !coefficient_high.is_finite()
                {
                    return Err(Error::InvalidInput(
                        "periodic H0 primitive exceeds finite native precision".into(),
                    ));
                }
                primitives.push([
                    exponent_high,
                    coefficient_high,
                    (exponent - f64::from(exponent_high)) as f32,
                    (coefficient - f64::from(coefficient_high)) as f32,
                ]);
            }
            shells.push([
                to_u32(primitive_offset, "periodic H0 primitive offset")?,
                to_u32(cgto.nprim, "periodic H0 primitive count")?,
                to_u32(cgto.angular, "periodic H0 angular momentum")?,
                to_u32(atom, "periodic H0 atom index")?,
            ]);

            let base_level = h0.selfenergy[[local_shell, type_index]];
            let cn_coefficient = h0.kcn[[local_shell, type_index]];
            let mut coefficients = [0.0_f32; 6];
            for (index, value) in [base_level, cn_coefficient, internal_cn[atom]]
                .into_iter()
                .enumerate()
            {
                let high = value as f32;
                coefficients[index * 2] = high;
                coefficients[index * 2 + 1] = (value - f64::from(high)) as f32;
            }
            onsite.push(super::super::GxtbH0OnsiteF32 {
                coefficients,
                ao_range: [
                    to_u32(basis.iao_sh[global_shell], "periodic H0 AO start")?,
                    to_u32(basis.nao_sh[global_shell], "periodic H0 AO count")?,
                ],
            });
            eht_shells.push(PeriodicH0EhtShellGpu {
                level_cn: [
                    base_level as f32,
                    cn_coefficient as f32,
                    internal_cn[atom] as f32,
                    h0.rad[type_index] as f32,
                ],
                polynomial: [
                    h0.shpoly[[local_shell, type_index]] as f32,
                    h0.shpoly2[[local_shell, type_index]] as f32,
                    h0.shpoly4[[local_shell, type_index]] as f32,
                    0.0,
                ],
            });
        }
    }
    if shells.len() != basis.nsh || !basis.intcut.is_finite() || basis.intcut <= 0.0 {
        return Err(Error::InvalidInput(
            "periodic H0 shell extent or integral cutoff disagrees".into(),
        ));
    }

    let nat_plus_one = nat
        .checked_add(1)
        .ok_or_else(|| Error::InvalidInput("periodic H0 atom count overflows usize".into()))?;
    let owner_count = nat
        .checked_mul(nat_plus_one)
        .and_then(|value| value.checked_div(2))
        .ok_or_else(|| Error::InvalidInput("periodic H0 owner count overflows usize".into()))?;
    let mut groups = Vec::with_capacity(owner_count);
    let mut hscale_rows = Vec::with_capacity(owner_count * 4);
    for col_atom in 0..nat {
        for row_atom in 0..=col_atom {
            let row_shell_count = basis.nsh_at[row_atom];
            let col_shell_count = basis.nsh_at[col_atom];
            let row_type = basis.atom_types[row_atom];
            let col_type = basis.atom_types[col_atom];
            groups.push(PeriodicH0GroupGpu {
                shell_meta: [
                    to_u32(basis.ish_at[row_atom], "periodic H0 row shell start")?,
                    to_u32(row_shell_count, "periodic H0 row shell count")?,
                    to_u32(basis.ish_at[col_atom], "periodic H0 column shell start")?,
                    to_u32(col_shell_count, "periodic H0 column shell count")?,
                ],
                ao_meta: [
                    to_u32(
                        periodic_atom_ao_start(basis, row_atom)?,
                        "periodic H0 row AO start",
                    )?,
                    to_u32(
                        periodic_atom_ao_start(basis, col_atom)?,
                        "periodic H0 column AO start",
                    )?,
                    to_u32(
                        periodic_atom_ao_dimension(basis, row_atom)?,
                        "periodic H0 row AO dimension",
                    )?,
                    to_u32(
                        periodic_atom_ao_dimension(basis, col_atom)?,
                        "periodic H0 column AO dimension",
                    )?,
                ],
                atom_meta: [
                    to_u32(row_atom, "periodic H0 row atom")?,
                    to_u32(col_atom, "periodic H0 column atom")?,
                    u32::from(row_atom != col_atom),
                    0,
                ],
                scales: [
                    h0.ksig[[row_type, col_type]] as f32,
                    h0.kpi[[row_type, col_type]] as f32,
                    h0.kdel[[row_type, col_type]] as f32,
                    0.0,
                ],
            });
            for local_row in 0..4 {
                let mut row = [0.0_f32; 4];
                if local_row < row_shell_count {
                    for local_col in 0..col_shell_count {
                        row[local_col] =
                            h0.hscale[[local_row, local_col, row_type, col_type]] as f32;
                    }
                }
                hscale_rows.push(row);
            }
        }
    }
    if groups.len() != owner_count || hscale_rows.len() != owner_count * 4 {
        return Err(Error::InvalidInput(
            "periodic H0 compact owner tables have inconsistent extent".into(),
        ));
    }
    Ok(PeriodicH0Inputs {
        shells,
        primitives,
        eht_shells,
        groups,
        hscale_rows,
        onsite,
    })
}

fn periodic_geometry_packed_f32(
    structure: &mctc::io::Structure,
    field: ndarray::ArrayView2<'_, f64>,
    cutoff: f64,
) -> Result<PeriodicGeometryPacked> {
    use crate::periodic_pair::PeriodicPairList;
    let nat = structure.natoms;
    if nat == 0
        || structure.periodic != mctc::io::PeriodicBoundary::Bulk
        || structure.lattice.is_none()
        || field.dim() != (nat, 3)
        || field.iter().any(|value| !value.is_finite())
        || !cutoff.is_finite()
        || cutoff <= 0.0
    {
        return Err(Error::InvalidInput(
            "invalid periodic resident geometry".into(),
        ));
    }
    let pairs = PeriodicPairList::new(structure, cutoff)?;
    let images = crate::periodic_pair::lattice_images_for_structure_cutoff(structure, cutoff)?;
    let image_words = images.len().div_ceil(u32::BITS as usize);
    let mut data = Vec::<[f32; 4]>::with_capacity(1 + 3 * nat + 2 * images.len());
    data.push([nat as f32, 0.0, 0.0, 0.0]);
    for atom in 0..nat {
        let values = narrow(field.row(atom).iter().copied(), "H1 field")?;
        data.push([values[0], values[1], values[2], 0.0]);
    }
    let mut append_twofold = |values: [f64; 3]| -> Result<()> {
        let high = narrow(values, "periodic coordinate")?;
        data.push([high[0], high[1], high[2], 0.0]);
        data.push([
            (values[0] - f64::from(high[0])) as f32,
            (values[1] - f64::from(high[1])) as f32,
            (values[2] - f64::from(high[2])) as f32,
            0.0,
        ]);
        Ok(())
    };
    for position in &structure.positions {
        append_twofold([position.x, position.y, position.z])?;
    }
    for image in images {
        let pair = crate::periodic_pair::PeriodicPair {
            iat: 0,
            jat: 0,
            translation_index: 0,
            image,
            multiplicity: 1.0,
        };
        append_twofold(pair.cartesian_translation(structure))?;
    }
    let range_header = nat
        .checked_mul(nat_plus_one(nat)?)
        .ok_or_else(|| Error::InvalidInput("periodic image range header overflows usize".into()))?;
    // Headers contain a half-open range of membership words for each atom
    // pair. One bit selects an image from the shared canonical image table.
    let range_len = (range_header/2).checked_mul(image_words)
        .and_then(|n|n.checked_add(range_header))
        .ok_or_else(||Error::InvalidInput("periodic image bitset extent overflows usize".into()))?;
    let mut ranges = vec![0_u32; range_len];
    let mut minimum_distance_squared = vec![f64::INFINITY; nat * nat];
    for pair in pairs.pairs() {
        let shift = pair.cartesian_translation(structure);
        let a = structure.positions[pair.iat];
        let b = structure.positions[pair.jat];
        let r2 = (a.x - b.x - shift[0]).powi(2)
            + (a.y - b.y - shift[1]).powi(2)
            + (a.z - b.z - shift[2]).powi(2);
        let i = pair.iat * nat + pair.jat;
        minimum_distance_squared[i] = minimum_distance_squared[i].min(r2);
        minimum_distance_squared[pair.jat * nat + pair.iat] = minimum_distance_squared[i];
        let owner = pair.iat * (pair.iat + 1) + 2 * pair.jat;
        let start = range_header + (owner/2)*image_words;
        ranges[owner] = to_u32(start,"periodic image bitset start")?;
        ranges[owner+1] = to_u32(start+image_words,"periodic image bitset end")?;
        let image = pair.translation_index;
        ranges[start+image/32] |= 1u32 << (image%32);
    }
    Ok(PeriodicGeometryPacked {
        data,
        ranges,
        minimum_distance_squared,
    })
}

#[inline]
fn nat_plus_one(nat: usize) -> Result<usize> {
    nat.checked_add(1)
        .ok_or_else(|| Error::InvalidInput("periodic atom count overflows usize".into()))
}
impl WebGpuContext {
    /// Source: integral/multipole.rs and ref/tblite integral/multipole.f90.
    /// Only shell primitives and canonical atom/image metadata cross this boundary.
    /// The shared WGSL recurrence owns all dense overlap/multipole/H1 outputs.
    fn periodic_integrals_f32(
        &self,
        structure: &mctc::io::Structure,
        basis: &crate::basis::BasisSet,
        geometry: &PeriodicGeometryResident,
    ) -> Result<(
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        Option<Arc<IntegralTiles>>,
    )> {
        let nat = structure.natoms;
        let n = basis.nao();
        if nat == 0
            || n == 0
            || n > super::block_jacobi::MAX_BLOCK_JACOBI_N
            || structure.periodic != mctc::io::PeriodicBoundary::Bulk
            || structure.lattice.is_none()
            || basis.sh2at.len() != basis.nsh
            || basis.iao_sh.len() != basis.nsh
            || basis.sh2type.len() != basis.nsh
            || basis.ish_at.len() != nat
        {
            return Err(Error::InvalidInput(
                "invalid periodic resident integral geometry or extent".into(),
            ));
        }
        let mut shells = Vec::<[u32; 4]>::with_capacity(basis.nsh);
        let mut primitives = Vec::<[f32; 4]>::new();
        let mut starts = Vec::with_capacity(basis.nsh);
        let mut minimum = Vec::with_capacity(basis.nsh);
        let mut next_ao = 0usize;
        for shell in 0..basis.nsh {
            let atom = basis.sh2at[shell];
            if atom >= nat
                || shell < basis.ish_at[atom]
                || (shell > 0 && atom < basis.sh2at[shell - 1])
                || basis.iao_sh[shell] != next_ao
            {
                return Err(Error::InvalidInput(
                    "periodic integral shell ownership is not contiguous".into(),
                ));
            }
            let local = shell - basis.ish_at[atom];
            let cgto = basis
                .cgtos
                .get(local * basis.nsh_id.len() + basis.sh2type[shell])
                .and_then(|values| values.first())
                .ok_or_else(|| Error::InvalidInput("missing periodic CGTO".into()))?;
            if cgto.angular > 3
                || cgto.nprim == 0
                || cgto.exponents.len() < cgto.nprim
                || cgto.coefficients.len() < cgto.nprim
                || basis.nao_sh[shell] != 2 * cgto.angular + 1
            {
                return Err(Error::InvalidInput(
                    "periodic resident CGTO requires supported s/p/d/f shells".into(),
                ));
            }
            shells.push([
                to_u32(primitives.len(), "primitive offset")?,
                to_u32(cgto.nprim, "primitive count")?,
                cgto.angular as u32,
                atom as u32,
            ]);
            minimum.push(
                cgto.exponents[..cgto.nprim]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min),
            );
            starts.push(to_u32(next_ao, "periodic AO start")?);
            next_ao += basis.nao_sh[shell];
            for primitive in 0..cgto.nprim {
                let exponent = cgto.exponents[primitive];
                let coefficient = cgto.coefficients[primitive];
                let exponent_high = exponent as f32;
                let coefficient_high = coefficient as f32;
                if !exponent_high.is_finite()
                    || exponent_high <= 0.0
                    || !coefficient_high.is_finite()
                {
                    return Err(Error::InvalidInput(
                        "periodic primitive exceeds finite native precision".into(),
                    ));
                }
                primitives.push([
                    exponent_high,
                    coefficient_high,
                    (exponent - f64::from(exponent_high)) as f32,
                    (coefficient - f64::from(coefficient_high)) as f32,
                ]);
            }
        }
        if next_ao != n || !basis.intcut.is_finite() || basis.intcut <= 0.0 {
            return Err(Error::InvalidInput(
                "periodic AO extent or integral cutoff disagrees".into(),
            ));
        }
        let shell_pairs = basis.nsh.checked_mul(basis.nsh).ok_or_else(|| {
            Error::InvalidInput("periodic shell-pair extent overflows usize".into())
        })?;
        let params = self.create_uniform(
            "periodic multipole parameters",
            &[
                to_u32(basis.nsh, "periodic shell count")?,
                to_u32(shell_pairs, "periodic shell pairs")?,
                (basis.intcut as f32).to_bits(),
                to_u32(n, "periodic AO count")?,
            ],
        );
        let integral_tiles = IntegralTiles::from_shells(
            n,
            &basis.iao_sh,
            &basis.nao_sh,
            &minimum,
            basis.intcut,
            |r, c| geometry.minimum_distance_squared[basis.sh2at[r] * nat + basis.sh2at[c]],
        )?
        .map(Arc::new);
        let records = integral_tiles
            .as_ref()
            .map_or(n * n, |tiles| tiles.record_count);
        let shells = self.create_storage("periodic CGTO shell metadata", &shells)?;
        let primitives = self.create_storage("periodic CGTO primitives", &primitives)?;
        let starts = self.create_storage("periodic AO starts", &starts)?;
        let overlap = self.create_output::<f32>("device periodic overlap", n * n)?;
        let integrals = self.create_output::<[f32; 10]>("device periodic multipoles", records)?;
        let h1 = self.create_output::<f32>("device periodic H1", n * n)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if let Some(tiles) = integral_tiles.as_ref() {
            self.write_buffer(&integrals, 0, bytemuck::cast_slice(&tiles.prefix()));
            encoder.clear_buffer(&integrals, (tiles.header_records * 40) as u64, None);
            encoder.clear_buffer(&overlap, 0, None);
            encoder.clear_buffer(&h1, 0, None);
        }
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_periodic_multipole_h1_main")?,
            &[
                (0, &params),
                (1, &shells),
                (2, &primitives),
                (3, &starts),
                (5, &overlap),
                (6, &geometry.data),
                (7, &integrals),
                (8, &geometry.ranges),
                (9, &h1),
            ],
            linear_workgroups_2d(to_u32(shell_pairs, "periodic dispatch")?),
        );
        self.submit(encoder.finish());
        Ok((overlap, integrals, h1, integral_tiles))
    }

    fn periodic_h0_f32(
        &self,
        basis: &crate::basis::BasisSet,
        inputs: &PeriodicH0Inputs,
        geometry: &PeriodicGeometryResident,
        dense_eht: &wgpu::Buffer,
    ) -> Result<()> {
        let n = basis.nao();
        let owner_count = inputs.groups.len();
        if n == 0
            || inputs.shells.len() != basis.nsh
            || inputs.eht_shells.len() != basis.nsh
            || owner_count == 0
            || inputs.hscale_rows.len() != owner_count * 4
            || !basis.intcut.is_finite()
            || basis.intcut <= 0.0
        {
            return Err(Error::InvalidInput(
                "periodic compact H0 inputs have inconsistent extent".into(),
            ));
        }
        let params = self.create_uniform(
            "periodic compact H0 parameters",
            &[
                to_u32(basis.nsh, "periodic H0 shell count")?,
                to_u32(owner_count, "periodic H0 owner count")?,
                (basis.intcut as f32).to_bits(),
                to_u32(n, "periodic H0 AO count")?,
            ],
        );
        let shells = self.create_storage("periodic H0 CGTO shells", &inputs.shells)?;
        let primitives = self.create_storage("periodic H0 CGTO primitives", &inputs.primitives)?;
        let eht_shells = self.create_storage("periodic H0 EHT shells", &inputs.eht_shells)?;
        let groups = self.create_storage("periodic H0 owner metadata", &inputs.groups)?;
        let hscale_rows = self.create_storage("periodic H0 hscale rows", &inputs.hscale_rows)?;
        self.dispatch(
            find_kernel("gxtb_periodic_h0_accumulate_main")?,
            &[
                (0, &params),
                (1, &shells),
                (2, &primitives),
                (3, &eht_shells),
                (4, &groups),
                (5, &hscale_rows),
                (6, &geometry.data),
                (7, &geometry.ranges),
                (8, dense_eht),
            ],
            linear_workgroups_2d(to_u32(owner_count, "periodic H0 dispatch")?),
        );
        Ok(())
    }

    pub(super) fn prepare_periodic_one_electron_f32(
        &self,
        structure: &mctc::io::Structure,
        state: &crate::xtb::gxtb::environment::AtomicEnvironment,
        h0_basis: &crate::basis::BasisSet,
        basis: &crate::basis::BasisSet,
    ) -> Result<GxtbOneElectronResident> {
        use crate::xtb::h0::gxtb_h0_anisotropy_field;
        let n = basis.nao();
        if n == 0 || h0_basis.nao() != n {
            return Err(Error::InvalidInput(
                "periodic H0 and SCF AO extents disagree".into(),
            ));
        }
        let field = gxtb_h0_anisotropy_field(structure)?;
        let packed_geometry =
            periodic_geometry_packed_f32(structure, field.view(), basis.realspace_cutoff(None))?;
        let geometry = PeriodicGeometryResident {
            data: self.create_storage("periodic fields and images", &packed_geometry.data)?,
            ranges: self.create_storage("periodic atom image ranges", &packed_geometry.ranges)?,
            minimum_distance_squared: packed_geometry.minimum_distance_squared,
        };

        let h0_inputs = periodic_h0_inputs_f32(structure, state, h0_basis)?;
        let dense_eht = self.gxtb_h0_onsite_f32(n, &h0_inputs.onsite)?;
        self.periodic_h0_f32(h0_basis, &h0_inputs, &geometry, &dense_eht)?;

        let (overlap, integrals, h1, integral_tiles) =
            self.periodic_integrals_f32(structure, basis, &geometry)?;
        let params = self.create_uniform(
            "periodic Hamiltonian sum",
            &[0_u32, 0, 0, to_u32(n, "AO extent")?],
        );
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("periodic Hamiltonian extent overflows usize".into())
        })?;
        self.dispatch(
            find_kernel("gxtb_periodic_h0_h1_sum_main")?,
            &[(0, &params), (9, &h1), (10, &dense_eht)],
            linear_workgroups_2d(div_ceil(to_u32(square, "Hamiltonian extent")?, 64)),
        );
        let (atoms,shells,projectors)=super::super::gxtb_acp_prepared_inputs_f32(structure,state,basis)?;
        let positions=structure.positions.iter().map(|p|[p.x as f32,p.y as f32,p.z as f32]).collect::<Vec<_>>();
        let model=crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables())?;
        let images=model.periodic_projector_images(structure,basis)?.into_iter().map(|r|r.map(|x|x as f32)).collect::<Vec<_>>();
        let acp=self.gxtb_acp_from_qvszp_images_buffer_f32(&atoms,&positions,&shells,&projectors,basis.intcut as f32,&images)?;
        self.dispatch(find_kernel("gxtb_periodic_h0_h1_sum_main")?,
            &[(0,&params),(9,&h1),(10,&acp.hamiltonian)],
            linear_workgroups_2d(div_ceil(to_u32(square,"Hamiltonian extent")?,64)));
        Ok(GxtbOneElectronResident {
            nao: n,
            hamiltonian: h1,
            overlap,
            integrals,
            integral_tiles,
        })
    }
    /// Upload the maintained image-complete Gamma-point geometry exactly once.
    /// The explicit CPU geometry producer owns lattice sums; no SCF density is
    /// passed to this boundary and no device matrix is read back here.
    pub(crate) fn upload_gxtb_periodic_one_electron(
        &self,
        prepared: &PreparedSystem,
    ) -> Result<GxtbOneElectronResident> {
        let integrals = &prepared.scf_integrals;
        let h0 = &prepared.one_electron.hamiltonian;
        let n = prepared.acp_basis.nao();
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("periodic one-electron extent overflows usize".into())
        })?;
        if n == 0 || h0.dim() != (n, n) || integrals.overlap.dim() != (n, n) {
            return Err(Error::InvalidInput(
                "periodic one-electron geometry shapes disagree".into(),
            ));
        }
        let h0 = narrow(h0.iter().copied(), "Hamiltonian")?;
        let overlap = narrow(integrals.overlap.iter().copied(), "overlap")?;
        let mut packed = vec![[0.0_f32; 10]; square];
        for row in 0..n {
            for col in 0..n {
                let s = integrals.overlap[[row, col]] as f32;
                if !s.is_finite() {
                    return Err(Error::InvalidInput(
                        "periodic multipole integral exceeds finite f32 range".into(),
                    ));
                }
                packed[row * n + col][0] = s;
            }
        }
        for block in &integrals.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    let out = &mut packed[row * n + col];
                    for axis in 0..3 {
                        out[1 + axis] +=
                            integrals.dipole_value(block, axis, row_offset, col_offset) as f32;
                    }
                    for axis in 0..6 {
                        out[4 + axis] +=
                            integrals.quadrupole_value(block, axis, row_offset, col_offset) as f32;
                    }
                    if out[1..].iter().any(|value| !value.is_finite()) {
                        return Err(Error::InvalidInput(
                            "periodic multipole integral exceeds finite f32 range".into(),
                        ));
                    }
                }
            }
        }
        Ok(GxtbOneElectronResident {
            nao: n,
            hamiltonian: self.create_mutable_readback_storage("periodic image-complete H0", &h0)?,
            overlap: self
                .create_mutable_readback_storage("periodic image-complete overlap", &overlap)?,
            integrals: self
                .create_mutable_readback_storage("periodic image-complete integrals", &packed)?,
            integral_tiles: None,
        })
    }

    /// Use the same complete lattice-image repulsion matrix as the CPU owner.
    pub(super) fn upload_gxtb_periodic_repulsion(
        &self,
        model: &Model,
        prepared: &PreparedSystem,
    ) -> Result<wgpu::Buffer> {
        // Delegate counting to the physical model owner. The low-level
        // update_repulsion_cache entry is a released double-diagonal audit.
        let mut cache = model.new_cache();
        model.update_repulsion(prepared.state.repulsion_input(), &mut cache)?;
        let matrix = narrow(cache.repulsion.matrix.iter().copied(), "repulsion lattice kernel")?;
        Ok(self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("periodic image-complete repulsion kernel"),
            contents: bytemuck::cast_slice(&matrix),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        }))
    }

    pub(crate) fn gxtb_periodic_tb_static_f32(
        &self,
        structure: &mctc::io::Structure,
        basis: &crate::basis::BasisSet,
        shell_hardness: &[f32],
        reference_shell_charge: &[f32],
        rcut: f32,
        screening: f32,
        tb3_translations: ndarray::ArrayView2<'_, f64>,
    ) -> Result<(wgpu::Buffer, u64, u64, u64)> {
        let nsh = basis.nsh;
        let nat = structure.natoms;
        let shell_square = nsh.checked_mul(nsh).ok_or_else(|| {
            Error::InvalidInput("periodic TB shell extent overflows usize".into())
        })?;
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk
            || nsh == 0
            || nat == 0
            || basis.sh2at.len() != nsh
            || shell_hardness.len() != nsh
            || reference_shell_charge.len() != nsh
            || shell_hardness
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || reference_shell_charge
                .iter()
                .any(|value| !value.is_finite())
            || !rcut.is_finite()
            || rcut <= 1.0
            || !screening.is_finite()
            || screening < 0.0
            || tb3_translations.ncols() != 3
            || tb3_translations.iter().any(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(
                "periodic TB compact static inputs are inconsistent".into(),
            ));
        }
        for (shell, &atom) in basis.sh2at.iter().enumerate() {
            if atom >= nat {
                return Err(Error::InvalidInput(format!(
                    "periodic TB shell {shell} maps outside {nat} atoms"
                )));
            }
        }

        let geometry = crate::coulomb::shell::periodic_shell_coulomb_geometry_f32(structure)?;
        let pair_count = nat.checked_mul(nat).ok_or_else(|| {
            Error::InvalidInput("periodic TB atom-pair extent overflows usize".into())
        })?;
        if geometry.positions.len() != nat
            || geometry.pair_offsets.len() != pair_count + 1
            || !geometry.alpha.is_finite()
            || geometry.alpha <= 0.0
            || !geometry.volume.is_finite()
            || geometry.volume <= 0.0
        {
            return Err(Error::InvalidInput(
                "periodic TB compact geometry has inconsistent extent or Ewald parameters".into(),
            ));
        }

        let mut fdata = Vec::<[f32; 4]>::new();
        let positions_offset = fdata.len();
        fdata.extend_from_slice(&geometry.positions);
        let append_scalars = |target: &mut Vec<[f32; 4]>, values: &[f32]| -> usize {
            let offset = target.len();
            for chunk in values.chunks(4) {
                let mut packed = [0.0_f32; 4];
                packed[..chunk.len()].copy_from_slice(chunk);
                target.push(packed);
            }
            offset
        };
        let hardness_offset = append_scalars(&mut fdata, shell_hardness);
        let reference_offset = append_scalars(&mut fdata, reference_shell_charge);
        let direct_offset = fdata.len();
        let direct_count = geometry.direct_translations.len();
        fdata.extend_from_slice(&geometry.direct_translations);
        let reciprocal_offset = fdata.len();
        let reciprocal_count = geometry.reciprocal_translations.len();
        fdata.extend_from_slice(&geometry.reciprocal_translations);
        let ws_offset = fdata.len();
        fdata.extend_from_slice(&geometry.ws_translations);
        let tb3_translations_offset = fdata.len();
        if tb3_translations.nrows() == 0 {
            fdata.push([0.0; 4]);
        } else {
            for row in tb3_translations.rows() {
                let packed = [row[0] as f32, row[1] as f32, row[2] as f32, 0.0];
                if packed[..3].iter().any(|value| !value.is_finite()) {
                    return Err(Error::InvalidInput(
                        "periodic TB3 translation exceeds finite f32 range".into(),
                    ));
                }
                fdata.push(packed);
            }
        }
        let tb3_translation_count = tb3_translations.nrows().max(1);

        let mut idata = geometry.pair_offsets;
        let pair_offset_base = 0usize;
        let image_index_base = idata.len();
        idata.extend_from_slice(&geometry.image_indices);
        let shell_atom_base = idata.len();
        for &atom in &basis.sh2at {
            idata.push(to_u32(atom, "periodic TB shell atom")?);
        }

        let storage_alignment = self.device.limits().min_storage_buffer_offset_alignment as usize;
        let float_alignment = storage_alignment.div_ceil(size_of::<f32>()).max(1);
        let offsite_offset = 0usize;
        let second_offset = nsh
            .checked_add(float_alignment - 1)
            .and_then(|value| value.checked_div(float_alignment))
            .and_then(|value| value.checked_mul(float_alignment))
            .ok_or_else(|| {
                Error::InvalidInput("periodic TB static alignment overflows usize".into())
            })?;
        let tau_offset = second_offset
            .checked_add(shell_square)
            .and_then(|value| value.checked_add(float_alignment - 1))
            .and_then(|value| value.checked_div(float_alignment))
            .and_then(|value| value.checked_mul(float_alignment))
            .ok_or_else(|| {
                Error::InvalidInput("periodic TB3 static alignment overflows usize".into())
            })?;
        let output_count = tau_offset.checked_add(shell_square).ok_or_else(|| {
            Error::InvalidInput("periodic TB static output extent overflows usize".into())
        })?;

        let params = [
            [
                to_u32(nsh, "periodic TB shell count")?,
                to_u32(nat, "periodic TB atom count")?,
                to_u32(offsite_offset, "periodic TB offsite offset")?,
                to_u32(second_offset, "periodic TB second-order offset")?,
            ],
            [
                to_u32(positions_offset, "periodic TB positions offset")?,
                to_u32(hardness_offset, "periodic TB hardness offset")?,
                to_u32(reference_offset, "periodic TB reference-charge offset")?,
                to_u32(direct_offset, "periodic TB direct offset")?,
            ],
            [
                to_u32(direct_count, "periodic TB direct count")?,
                to_u32(reciprocal_offset, "periodic TB reciprocal offset")?,
                to_u32(reciprocal_count, "periodic TB reciprocal count")?,
                to_u32(ws_offset, "periodic TB Wigner-Seitz offset")?,
            ],
            [
                to_u32(pair_offset_base, "periodic TB pair-offset base")?,
                to_u32(image_index_base, "periodic TB image-index base")?,
                to_u32(shell_atom_base, "periodic TB shell-atom base")?,
                0,
            ],
            [
                geometry.alpha.to_bits(),
                geometry.volume.to_bits(),
                rcut.to_bits(),
                screening.to_bits(),
            ],
            [
                to_u32(tb3_translations_offset, "periodic TB3 translations offset")?,
                to_u32(tb3_translation_count, "periodic TB3 translation count")?,
                to_u32(tau_offset, "periodic TB3 tau offset")?,
                0,
            ],
        ];
        let params = self.create_uniform("periodic TB static producer parameters", &params);
        let fdata = self.create_storage("periodic TB compact geometry values", &fdata)?;
        let idata = self.create_storage("periodic TB compact topology", &idata)?;
        let output = self.create_output::<f32>("periodic TB static operators", output_count)?;
        self.dispatch(
            find_kernel("gxtb_periodic_tb2_static_main")?,
            &[(0, &params), (1, &fdata), (2, &idata), (3, &output)],
            [
                div_ceil(to_u32(shell_square, "periodic TB2 pair count")?, 64),
                1,
                1,
            ],
        );
        self.dispatch(
            find_kernel("gxtb_periodic_tb1_static_main")?,
            &[(0, &params), (1, &fdata), (2, &idata), (3, &output)],
            [div_ceil(to_u32(nsh, "periodic TB1 shell count")?, 64), 1, 1],
        );
        Ok((
            output,
            (offsite_offset * size_of::<f32>()) as u64,
            (second_offset * size_of::<f32>()) as u64,
            (tau_offset * size_of::<f32>()) as u64,
        ))
    }

    pub(crate) fn gxtb_periodic_aes_kernel_f32(
        &self,
        structure: &mctc::io::Structure,
        reference_distances: &[f32],
        dipole_response: &[f32],
        damping: super::super::GxtbAesDampingF32,
        weights: super::super::GxtbAesWeightsF32,
    ) -> Result<wgpu::Buffer> {
        let nat = structure.natoms;
        let pair_count = nat.checked_mul(nat).ok_or_else(|| {
            Error::InvalidInput("periodic AES pair extent overflows usize".into())
        })?;
        let output_count = pair_count.checked_mul(72).ok_or_else(|| {
            Error::InvalidInput("periodic AES operator extent overflows usize".into())
        })?;
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk
            || nat == 0
            || reference_distances.len() != pair_count
            || dipole_response.len() != nat
            || reference_distances.iter().any(|value| !value.is_finite())
            || dipole_response.iter().any(|value| !value.is_finite())
            || damping
                .amplitudes
                .into_iter()
                .chain(damping.slopes)
                .chain([
                    weights.charge_dipole,
                    weights.dipole_dipole,
                    weights.charge_quadrupole,
                    weights.dipole_quadrupole,
                    weights.quadrupole_quadrupole,
                ])
                .any(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(
                "periodic AES compact static inputs are inconsistent".into(),
            ));
        }

        let geometry = crate::coulomb::multipole::periodic_multipole_geometry_f32(structure)?;
        if !geometry.alpha.is_finite()
            || geometry.alpha <= 0.0
            || !geometry.volume.is_finite()
            || geometry.volume <= 0.0
            || geometry.pair_offsets.len() != pair_count + 1
            || geometry.positions.len() != nat
        {
            return Err(Error::InvalidInput(
                "periodic AES compact geometry has inconsistent extent or Ewald parameters".into(),
            ));
        }

        let mut fdata = Vec::<[f32; 4]>::new();
        let positions_offset = fdata.len();
        fdata.extend_from_slice(&geometry.positions);
        let mut append_scalars = |values: &[f32]| -> usize {
            let offset = fdata.len();
            for chunk in values.chunks(4) {
                let mut packed = [0.0_f32; 4];
                packed[..chunk.len()].copy_from_slice(chunk);
                fdata.push(packed);
            }
            offset
        };
        let reference_offset = append_scalars(reference_distances);
        let response_offset = append_scalars(dipole_response);
        let direct_offset = fdata.len();
        let direct_count = geometry.direct_translations.len();
        fdata.extend_from_slice(&geometry.direct_translations);
        let reciprocal_offset = fdata.len();
        let reciprocal_count = geometry.reciprocal_translations.len();
        fdata.extend_from_slice(&geometry.reciprocal_translations);
        let ws_offset = fdata.len();
        fdata.extend_from_slice(&geometry.ws_translations);
        // Same independently bounded support as the physical CPU DQ/QQ owner.
        let higher_owner=crate::xtb::gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(structure)?;
        let higher_images=higher_owner.higher_rank_images(structure)?;
        let higher_offset=fdata.len();
        fdata.extend(higher_images.iter().map(|r|[r[0] as f32,r[1] as f32,r[2] as f32,0.0]));

        let mut idata = geometry.pair_offsets;
        let image_base = idata.len();
        idata.extend_from_slice(&geometry.image_indices);
        let params = [
            [
                to_u32(nat, "periodic AES atom count")?,
                to_u32(positions_offset, "periodic AES positions offset")?,
                to_u32(reference_offset, "periodic AES reference offset")?,
                to_u32(response_offset, "periodic AES response offset")?,
            ],
            [
                to_u32(direct_offset, "periodic AES direct offset")?,
                to_u32(direct_count, "periodic AES direct count")?,
                to_u32(reciprocal_offset, "periodic AES reciprocal offset")?,
                to_u32(reciprocal_count, "periodic AES reciprocal count")?,
            ],
            [
                to_u32(ws_offset, "periodic AES Wigner-Seitz offset")?,
                to_u32(image_base, "periodic AES image-index base")?,
                0,
                0,
            ],
            [
                geometry.alpha.to_bits(),
                geometry.volume.to_bits(),
                damping.amplitudes[0].to_bits(),
                damping.amplitudes[1].to_bits(),
            ],
            [
                damping.slopes[0].to_bits(),
                damping.slopes[1].to_bits(),
                weights.charge_dipole.to_bits(),
                weights.dipole_dipole.to_bits(),
            ],
            [weights.charge_quadrupole.to_bits(), 0, 0, 0],
            [to_u32(higher_offset,"AES higher image offset")?,to_u32(higher_images.len(),"AES higher image count")?,damping.amplitudes[2].to_bits(),damping.amplitudes[3].to_bits()],
            [damping.slopes[2].to_bits(),damping.slopes[3].to_bits(),weights.dipole_quadrupole.to_bits(),weights.quadrupole_quadrupole.to_bits()],
        ];
        let params = self.create_uniform("periodic AES static producer parameters", &params);
        let fdata = self.create_storage("periodic AES compact geometry values", &fdata)?;
        let idata = self.create_storage("periodic AES compact image topology", &idata)?;
        let output = self.create_output::<f32>("periodic Ewald AES operator", output_count)?;
        self.dispatch(
            find_kernel("gxtb_periodic_aes_static_main")?,
            &[(0, &params), (1, &fdata), (2, &idata), (3, &output)],
            [
                div_ceil(to_u32(pair_count, "periodic AES pair count")?, 64),
                1,
                1,
            ],
        );
        Ok(output)
    }

    pub(crate) fn prepare_gxtb_periodic_aes_f32(
        &self,
        structure: &mctc::io::Structure,
        reference_distances: &[f32],
        dipole_response: &[f32],
        damping: super::super::GxtbAesDampingF32,
        weights: super::super::GxtbAesWeightsF32,
    ) -> Result<()> {
        let kernel = self.gxtb_periodic_aes_kernel_f32(
            structure,
            reference_distances,
            dipole_response,
            damping,
            weights,
        )?;
        let mut retained = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = retained.as_mut().ok_or_else(|| {
            Error::InvalidInput("periodic AES requires a prepared potential owner".into())
        })?;
        if potential.atom_count != structure.natoms {
            return Err(Error::InvalidInput(
                "periodic AES atom count disagrees with potential".into(),
            ));
        }
        potential.periodic_aes = Some(kernel);
        Ok(())
    }

    pub(crate) fn install_gxtb_periodic_aes(&self, kernel: &[f32], nat: usize) -> Result<()> {
        let extent = nat
            .checked_mul(nat)
            .and_then(|value| value.checked_mul(72))
            .ok_or_else(|| Error::InvalidInput("periodic AES extent overflows usize".into()))?;
        if nat == 0 || kernel.len() != extent || kernel.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "periodic AES kernel extent or values are invalid".into(),
            ));
        }
        let mut retained = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = retained.as_mut().ok_or_else(|| {
            Error::InvalidInput("periodic AES requires a prepared potential owner".into())
        })?;
        if potential.atom_count != nat {
            return Err(Error::InvalidInput(
                "periodic AES atom count disagrees with potential".into(),
            ));
        }
        potential.periodic_aes = Some(self.create_storage("periodic Ewald AES operator", kernel)?);
        Ok(())
    }
}
