use super::super::{gxtb_periodic::PeriodicBasis, gxtb_resident_response::Step};
use super::*;
use crate::xtb::gxtb_xtb_param_data as table;

#[derive(Debug)]
pub(in crate::scf::f32_native::webgpu) struct PeriodicAcp {
    pub(in crate::scf::f32_native::webgpu) response_shells: Vec<[u32; 4]>,
    pub(in crate::scf::f32_native::webgpu) owners: Vec<[u32; 4]>,
    pub(in crate::scf::f32_native::webgpu) minimum: Vec<f64>,
    pub(in crate::scf::f32_native::webgpu) images: Vec<[f64; 3]>,
    pub(in crate::scf::f32_native::webgpu) positions: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) geometry:wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) prepared_primitives: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) overlap: wgpu::Buffer,
    pub(in crate::scf::f32_native::webgpu) weights: wgpu::Buffer,
    shared_primitives: bool,
    steps: [Step; 3],
}

impl PeriodicAcp {
    pub(in crate::scf::f32_native::webgpu) fn encode(
        &self,
        context: &WebGpuContext,
        basis: &PeriodicBasis,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if !self.shared_primitives {
            encoder.copy_buffer_to_buffer(&basis.response, 0, &self.prepared_primitives, 0, basis.response.size());
        }
        for step in &self.steps {
            step.encode(context, encoder);
        }
    }
}

impl WebGpuContext {
    pub(in crate::scf::f32_native::webgpu) fn prepare_periodic_acp(
        &self,
        structure: &mctc::io::Structure,
        basis: &crate::basis::BasisSet,
        normal: &PeriodicBasis,
        geometry: &wgpu::Buffer,
        positions: &wgpu::Buffer,
        hamiltonian: &wgpu::Buffer,
        status: &wgpu::Buffer,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<PeriodicAcp> {
        let finite = structure.periodic == mctc::io::PeriodicBoundary::None;
        let mut shells = normal.layout.clone();
        let mut offsets = basis
            .iao_sh
            .iter()
            .map(|&v| to_u32(v, "ACP AO offset"))
            .collect::<Result<Vec<_>>>()?;
        let mut minimum = normal.minimum.clone();
        let mut levels = Vec::new();
        let mut projectors = Vec::new();
        for (atom, element) in structure.elements.iter().enumerate() {
            let z = usize::from(element.atomic_number()).wrapping_sub(1);
            let channels = *table::ACP_NCHANNELS.get(z)
                .ok_or_else(|| Error::InvalidInput("missing periodic ACP parameters".into()))?;
            for channel in 0..channels {
                let angular = to_u32(table::ACP_ANGULAR[z][channel], "ACP angular momentum")?;
                let exponent = table::ACP_EXPONENT[z][channel];
                let index = to_u32(atom, "ACP atom index")?;
                shells.push([
                    to_u32(normal.nprim + projectors.len(), "ACP primitive offset")?,
                    1,
                    angular,
                    index,
                ]);
                offsets.push(to_u32(levels.len(), "ACP magnetic offset")?);
                if finite {
                    let [high, low] = super::super::gxtb_periodic::packed_words(exponent);
                    projectors.push([high, low, 0.0, 0.0]);
                } else {
                    minimum.push(exponent);
                    let exponent = exponent as f32;
                    projectors.push([exponent, gxtb_acp_primitive_normalization_f32(angular, exponent)?, 0.0, 0.0]);
                }
                for _ in 0..2 * angular + 1 {
                    levels.push([
                        table::ACP_LEVEL[z][channel] as f32,
                        index as f32,
                        table::CN_AVERAGE[z] as f32,
                        table::ACP_COEFFICIENT_CN_SCALE as f32,
                    ]);
                }
            }
        }
        let images = if finite {
            vec![[0.0; 3]]
        } else {
            let ao = minimum[..basis.nsh].iter().copied().fold(f64::INFINITY, f64::min);
            let aux = minimum[basis.nsh..].iter().copied().fold(f64::INFINITY, f64::min);
            let radius = (basis.intcut * (ao.recip() + aux.recip())).sqrt();
            cell_images(structure, radius)?
        };
        let translations = images
            .iter()
            .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32, if finite { 1.0 } else { 0.0 }])
            .collect::<Vec<_>>();
        let naux = to_u32(levels.len(), "ACP auxiliary extent")?;
        let nao = to_u32(basis.nao(), "ACP AO extent")?;
        let values = nao
            .checked_mul(naux)
            .ok_or_else(|| Error::InvalidInput("ACP overlap extent overflow".into()))?;
        let nsh = to_u32(basis.nsh, "ACP AO shell count")?;
        let pair_count = nsh
            .checked_mul(to_u32(projectors.len(), "ACP projector count")?)
            .ok_or_else(|| Error::InvalidInput("ACP pair count overflow".into()))?;
        let count = normal.nprim + projectors.len();
        let prepare = self.create_uniform(
            "periodic ACP projection extents",
            &OverlapParamsGpu {
                shell_count: to_u32(shells.len(), "ACP shell count")?,
                pair_count,
                primitive_count: to_u32(count, "ACP primitives")?,
                value_count: values,
                ao_shell_count: nsh,
                naux,
                image_count: to_u32(images.len(), "ACP images")?,
                intcut: basis.intcut as f32,
            },
        );
        let response_shells = shells.iter().map(|v| [v[3], v[0], v[1], v[2]]).collect();
        let owners = shells
            .iter()
            .zip(&offsets)
            .map(|(v, &offset)| [v[3], offset, 2 * v[2] + 1, 0])
            .collect();
        let shell_buffer = self.create_storage("periodic ACP combined shells", &shells)?;
        let offsets = self.create_storage("periodic ACP shell offsets", &offsets)?;
        let shifts = self.create_storage("periodic ACP projector images", &translations)?;
        let prepared_primitives = if finite {
            // The normal basis writes only the prefix. Each projector owns one tail record.
            if normal.response.size() != 16 * count as u64 {
                return Err(Error::InvalidInput("finite ACP primitive extent mismatch".into()));
            }
            normal.response.clone()
        } else {
            self.create_output::<[f32; 4]>("periodic ACP response primitives", count)?
        };
        self.write_buffer(
            &prepared_primitives,
            16 * normal.nprim as u64,
            bytemuck::cast_slice(&projectors),
        );
        if finite {
            let extent = to_u32(projectors.len(), "finite ACP projector count")?;
            let shape = self.create_uniform("finite ACP template dimensions", &[extent, nsh, 0, 0]);
            Step::new(self, "gxtb_finite_acp_templates_main", &[
                (0, &shape), (2, &shell_buffer), (7, &prepared_primitives), (8, status),
            ], linear_workgroups_2d(div_ceil(extent, 64)))?.encode(self, encoder);
        }
        let overlap =
            self.create_output::<f32>("periodic ACP response overlap", values as usize)?;
        let level_params = self.create_uniform(
            "periodic ACP level dimensions",
            &[naux, to_u32(structure.natoms, "ACP atoms")?, 0, 0],
        );
        let levels = self.create_storage("periodic ACP immutable levels", &levels)?;
        let weights =
            self.create_output::<[f32; 4]>("periodic ACP response weights", naux as usize)?;
        let contract =
            self.create_uniform("periodic ACP Hamiltonian dimensions", &[nao, naux, 1, 0]);
        let steps = [
            Step::new(
                self,
                "gxtb_overlap_shell_pair_positions_main",
                &[
                    (0, &prepare),
                    (1, &shell_buffer),
                    (2, &prepared_primitives),
                    (3, &offsets),
                    (4, if finite { geometry } else { positions }),
                    (5, &overlap),
                    (6, &shifts),
                ],
                linear_workgroups_2d(pair_count),
            )?,
            Step::new(
                self,
                "gxtb_periodic_acp_weights_main",
                &[
                    (0, &level_params),
                    (1, &levels),
                    (2, &weights),
                    (3, geometry),
                ],
                linear_workgroups_2d(div_ceil(naux, 64)),
            )?,
            Step::new(
                self,
                "gxtb_acp_hamiltonian_from_weight_output_main",
                &[
                    (0, &contract),
                    (1, &overlap),
                    (2, &weights),
                    (3, hamiltonian),
                ],
                [div_ceil(nao, 8), div_ceil(nao, 8), 1],
            )?,
        ];
        Ok(PeriodicAcp {
            response_shells,
            owners,
            minimum,
            images,
            positions: positions.clone(),
            geometry:geometry.clone(),
            prepared_primitives,
            overlap,
            weights,
            shared_primitives: finite,
            steps,
        })
    }
}
fn cell_images(structure: &mctc::io::Structure, radius: f64) -> Result<Vec<[f64; 3]>> {
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing periodic ACP cell".into()))?;
    let inverse = lattice
        .vectors
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("singular periodic ACP cell".into()))?;
    let mut repeat = [0isize; 3];
    let mut count = 1usize;
    for axis in 0..3 {
        let row = inverse.row(axis);
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for point in &structure.positions {
            let value = (row * point.coords)[0];
            lo = lo.min(value);
            hi = hi.max(value);
        }
        let extent = (hi - lo).max(1.0 + 2.0e-14);
        let bound = (radius * row.norm() + extent).ceil();
        if !bound.is_finite() || !(0.0..=2_000_000.0).contains(&bound) {
            return Err(Error::InvalidInput(
                "invalid periodic ACP image extent".into(),
            ));
        }
        repeat[axis] = bound as isize;
        count = count
            .checked_mul(2 * bound as usize + 1)
            .filter(|&v| v <= 2_000_000)
            .ok_or_else(|| {
                Error::InvalidInput("periodic ACP image support exceeds capacity".into())
            })?;
    }
    let lat = mctc::lattice::lattice_array(lattice);
    let points = mctc::lattice::get_lattice_points_rep_3d(lat.view(), &repeat, true)?;
    Ok(points
        .columns()
        .into_iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect())
}
