use super::*;
use crate::periodic_pair::lattice_images_for_structure_cutoff;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Channel {
    counts: [u32; 4],
    law: [f32; 4],
    cell: [[f32; 4]; 3],
}

pub(super) fn append(
    build: &mut Recorder<'_>,
    structure: &Structure,
    images: &wgpu::Buffer,
    positions: &wgpu::Buffer,
    d4: &Domain,
    d4_cutoff: f32,
    cell: [[f32; 4]; 3],
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<()> {
    let nat = structure.natoms;
    let params = build.uniform(
        "CN response adjoint parameters",
        &[
            [u32n(nat)?, u32n(rows.len)?, 0, 0],
            [
                u32n(rows.pre_cn)?,
                u32n(rows.post_cn)?,
                u32n(rows.d4_cn)?,
                0,
            ],
        ],
    );
    let atoms = build.output::<GeometryAtom>("CN response device adjoints", nat)?;
    let status = build.status.clone();
    build.invocations(
        "gxtb_response_adjoint_pack_main",
        &[
            (0, &params),
            (1, output),
            (2, positions),
            (3, &atoms),
            (4, &status),
        ],
        nat,
    )?;

    let internal_radii = structure
        .elements
        .iter()
        .map(|e| {
            let z = usize::from(e.atomic_number());
            crate::xtb::gxtb_xtb_param_data::CN_RCOV[z - 1]
        })
        .collect::<Vec<_>>();

    let internal = Domain::from_images(build, images, &internal_radii)?;
    for (channel, domain, cutoff, steepness, gradient) in [
        (0, &internal, 25.0, 2.068, rows.pre_gradient),
        (1, &internal, 25.0, 2.068, rows.post_gradient),
        (2, d4, d4_cutoff, 7.5, rows.pre_gradient),
    ] {
        domain.append(
            build,
            &atoms,
            cell,
            channel,
            cutoff,
            steepness,
            gradient,
            rows.post_sigma,
            output,
        )?;
    }
    Ok(())
}

pub(super) struct Domain {
    radii: wgpu::Buffer,
    images: wgpu::Buffer,
    records: wgpu::Buffer,
    nat: usize,
    count: u32,
}
impl Domain {
    pub(super) fn rev_d4(build: &mut Recorder<'_>, structure: &Structure, radius:f64) -> Result<Self> {
        let images = lattice_images_for_structure_cutoff(structure, radius)?
            .into_iter()
            .map(|v| [v[0], v[1], v[2], 0])
            .collect::<Vec<_>>();
        let radii = structure
            .elements
            .iter()
            .map(|e| (4.0 / 3.0) * mctc::data::covalent_radius_full(usize::from(e.atomic_number())))
            .collect::<Vec<_>>();
        Self::new(build, &images, &radii)
    }

    pub(super) fn pack_geometry(
        &self,
        build: &mut Recorder<'_>,
        cell: [[f32; 4]; 3],
        geometry: &wgpu::Buffer,
        cutoff:f32,
        atoms: &wgpu::Buffer,
    ) -> Result<()> {
        let params = build.uniform(
            "periodic dispersion coordination parameters",
            &Channel {
                counts: [u32n(self.nat)?, self.count, 0, 0],
                law: [
                    cutoff*cutoff,
                    7.5,
                    0.0,
                    0.0,
                ],
                cell,
            },
        );
        let status = build.status.clone();
        build.workgroups(
            "gxtb_response_geometry_atoms_main",
            &[
                (0, &params),
                (2, &self.radii),
                (3, &self.images),
                (6, &status),
                (7, geometry),
                (8, atoms),
            ],
            self.nat,
        )
    }
    pub(super) fn new(
        build: &mut Recorder<'_>,
        images: &[[i32; 4]],
        radii: &[f64],
    ) -> Result<Self> {
        let images = build.storage("CN integer stencil", images)?;
        Self::from_images(build, &images, radii)
    }
    pub(super) fn from_images(build: &mut Recorder<'_>, images: &wgpu::Buffer, radii: &[f64]) -> Result<Self> {
        let values = radii.iter().map(|&v| v as f32).collect::<Vec<_>>();
        if values.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(Error::InvalidInput("invalid CN response radii".into()));
        }
        Ok(Self {
            nat: radii.len(),
            count: u32n((images.size() / 16) as usize)?,
            radii: build.storage("CN species radii", &values)?,
            images: images.clone(),
            records: build.output::<[f32; 32]>("CN atom strain records", radii.len())?,
        })
    }
    pub(super) fn append(
        &self,
        build: &mut Recorder<'_>,
        atoms: &wgpu::Buffer,
        cell: [[f32; 4]; 3],
        channel: u32,
        cutoff: f32,
        steepness: f32,
        gradient: usize,
        sigma: usize,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let params = build.uniform(
            "CN atom derivative parameters",
            &Channel {
                counts: [u32n(self.nat)?, self.count, channel, u32n(gradient)?],
                law: [cutoff * cutoff, steepness, 0.0, 0.0],
                cell,
            },
        );
        let status = build.status.clone();
        build.workgroups(
            "gxtb_cn_atom_gradient_main",
            &[
                (0, &params),
                (1, atoms),
                (2, &self.radii),
                (3, &self.images),
                (4, &self.records),
                (5, output),
                (6, &status),
            ],
            self.nat,
        )?;
        let sigma_params = build.uniform(
            "CN strain row parameters",
            &[u32n(self.nat)?, u32n(sigma)?, 0, 0],
        );
        build.workgroups(
            "gxtb_response_cn_sigma_main",
            &[
                (0, &sigma_params),
                (1, &self.records),
                (2, output),
                (3, &status),
            ],
            3,
        )
    }
}
