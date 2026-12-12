use super::*;
use crate::periodic_pair::lattice_images_for_structure_cutoff;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Channel {
    counts: [u32; 4],
    // Squared cutoff, steepness, split molecular coordinates, rounding mask.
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

// The finite caller supplies the original high/low geometry. D4 owns
// its own response, and the descriptor reverse pass owns basis CN.
pub(super) fn append_finite(
    build: &mut Recorder<'_>,
    structure: &Structure,
    images: &wgpu::Buffer,
    positions: &wgpu::Buffer,
    rows: Rows,
    output: &wgpu::Buffer,
) -> Result<()> {
    let n = rows.nat;
    if structure.periodic != mctc::io::PeriodicBoundary::None
        || structure.natoms != n || structure.elements.len() != n || images.size() != 16
        || positions.size() < (1 + 3 * n) as u64 * 16 || output.size() < rows.len as u64 * 8
    {
        return Err(Error::InvalidInput("invalid molecular internal CN layout".into()));
    }
    let radii = structure
        .elements
        .iter()
        .map(|e| {
            let z = usize::from(e.atomic_number());
            crate::xtb::gxtb_xtb_param_data::CN_RCOV
                .get(z.wrapping_sub(1))
                .map(|&value| value as f32)
                .ok_or_else(|| Error::InvalidInput("missing internal CN radius".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    let domain = Domain::from_packed_radii(build, images, &radii)?;
    let params = build.uniform("finite internal CN adjoints", &Channel {
        counts: [u32n(n)?, u32n(rows.pre_cn)?, u32n(rows.post_cn)?, u32n(rows.pre_gradient)?],
        law: [625.0, 2.068, 1.0, 0.0],
        cell: [[0.0; 4]; 3],
    });
    let status = build.status.clone();
    build.workgroups("gxtb_finite_internal_cn_main", &[
        (0, &params), (2, &domain.radii), (3, images), (4, &domain.records),
        (5, output), (6, &status), (7, positions),
    ], n)?;
    domain.append_sigma(build, rows.post_sigma, output)
}

pub(super) struct Domain {
    radii: wgpu::Buffer,
    images: wgpu::Buffer,
    records: wgpu::Buffer,
    nat: usize,
    count: u32,
}
impl Domain {
    pub(super) fn finite_d4(
        records: wgpu::Buffer,
        radii: &wgpu::Buffer,
        images: &wgpu::Buffer,
        nat: usize,
    ) -> Self {
        Self {
            radii: radii.clone(),
            images: images.clone(),
            records,
            nat,
            count: 1,
        }
    }

    pub(super) fn rev_d4(
        build: &mut Recorder<'_>,
        structure: &Structure,
        radius: f64,
        radii: &wgpu::Buffer,
    ) -> Result<Self> {
        let images = lattice_images_for_structure_cutoff(structure, radius)?
            .into_iter()
            .map(|v| [v[0], v[1], v[2], 0])
            .collect::<Vec<_>>();
        Ok(Self {
            nat: structure.natoms,
            count: u32n(images.len())?,
            radii: radii.clone(),
            images: build.storage("CN integer stencil", &images)?,
            records: build.output::<[f32; 32]>("CN atom strain records", structure.natoms)?,
        })
    }

    pub(super) fn pack_geometry(
        &self,
        build: &mut Recorder<'_>,
        cell: [[f32; 4]; 3],
        geometry: &wgpu::Buffer,
        cutoff: f32,
        atoms: &wgpu::Buffer,
    ) -> Result<()> {
        pack_geometry(build, cell, geometry, cutoff, atoms, &self.radii, &self.images)
    }

    pub(super) fn from_images(build: &mut Recorder<'_>, images: &wgpu::Buffer, radii: &[f64]) -> Result<Self> {
        let values = radii.iter().map(|&v| v as f32).collect::<Vec<_>>();
        Self::from_packed_radii(build, images, &values)
    }

    fn from_packed_radii(build: &mut Recorder<'_>, images: &wgpu::Buffer, radii: &[f32]) -> Result<Self> {
        if radii.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(Error::InvalidInput("invalid CN response radii".into()));
        }
        Ok(Self {
            nat: radii.len(),
            count: u32n((images.size() / 16) as usize)?,
            radii: build.storage("CN species radii", radii)?,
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
        let split = if channel == 2 && cell == [[0.0; 4]; 3] { 1.0 } else { 0.0 };
        let mut cell = cell;
        if split != 0.0 {
            cell[0][3] = cutoff;
        }
        let params = build.uniform(
            "CN atom derivative parameters",
            &Channel {
                counts: [u32n(self.nat)?, self.count, channel, u32n(gradient)?],
                law: [cutoff * cutoff, steepness, split, 0.0],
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
        self.append_sigma(build, sigma, output)
    }

    fn append_sigma(&self, build: &mut Recorder<'_>, sigma: usize, output: &wgpu::Buffer) -> Result<()> {
        let status = build.status.clone();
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

// The finite SCF needs only the forward CN pass. It has no strain records.
pub(super) fn pack_geometry(
    build: &mut Recorder<'_>,
    cell: [[f32; 4]; 3],
    geometry: &wgpu::Buffer,
    cutoff: f32,
    atoms: &wgpu::Buffer,
    radii: &wgpu::Buffer,
    images: &wgpu::Buffer,
) -> Result<()> {
    let nat = (radii.size() / size_of::<f32>() as u64) as usize;
    let count = (images.size() / size_of::<[i32; 4]>() as u64) as usize;
    let split = if cell == [[0.0; 4]; 3] { 1.0 } else { 0.0 };
    let mut cell = cell;
    if split != 0.0 {
        cell[0][3] = cutoff;
    }
    let params = build.uniform(
        "D4 coordination parameters",
        &Channel {
            counts: [u32n(nat)?, u32n(count)?, 0, 0],
            law: [cutoff * cutoff, 7.5, split, 0.0],
            cell,
        },
    );
    let status = build.status.clone();
    build.workgroups(
        "gxtb_response_geometry_atoms_main",
        &[
            (0, &params),
            (2, radii),
            (3, images),
            (6, &status),
            (7, geometry),
            (8, atoms),
        ],
        nat,
    )
}
