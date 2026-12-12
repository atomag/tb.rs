//! Geometry-owned EEQBC primal/transpose solves and q-vSZP reverse chain.
use super::*;
use mctc::io::PeriodicBoundary;
use crate::xtb::{gxtb_xtb_param_data as table, qvszp_ncoord_data as basis_cn};
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_effective_charge_parameters,
    qvszp_coordination_covalent_radius,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EeqParams {
    counts: [u32; 4],
    ranges: [u32; 4],
    global_values: [f32; 4],
    options: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EeqPair {
    topology: [u32; 4],
    values: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LuParams {
    counts: [u32; 4],
    values: [f32; 4],
}

#[derive(Debug)]
pub(super) struct Descriptors {
    pub(super) geometry: wgpu::Buffer,
    molecular: bool,
    pub(super) positions: wgpu::Buffer,
    pub(super) basis_atoms: [wgpu::Buffer; 2],
    params: wgpu::Buffer,
    atoms: wgpu::Buffer,
    pairs: wgpu::Buffer,
    images: wgpu::Buffer,
    pub(super) states: wgpu::Buffer,
    couplings: wgpu::Buffer,
    matrix: wgpu::Buffer,
    records: wgpu::Buffer,
    lu: Option<(wgpu::Buffer, wgpu::Buffer)>,
    pub(super) cn: wgpu::Buffer,
    constants: wgpu::Buffer,
}
impl Descriptors {
    pub(super) fn prepare(
        build: &mut Recorder<'_>,
        model: &Model,
        structure: &Structure,
        cell: [[f32; 4]; 3],
        cn: &wgpu::Buffer,
        geometry: &wgpu::Buffer,
    ) -> Result<Self> {
        if model.eeqbc_fragment_spec().is_some() {
            return Err(Error::InvalidInput(
                "resident GPU EEQBC-Fragment charge response is unavailable; use CPU f64".into(),
            ));
        }
        let nat = structure.natoms;
        let extent = nat
            .checked_add(1)
            .ok_or_else(|| Error::InvalidInput("EEQ extent overflow".into()))?;
        let parameters = model.eeqbc2025_parameters();
        let global = parameters.global;
        let molecular = structure.periodic == PeriodicBoundary::None;
        let sparse = molecular && nat >=
            crate::multicharge::eeqbc2025::Eeqbc2025Model::EEQBC_PCG_MIN_NATOMS;
        let square = if sparse { 0 } else { product(extent, extent)? };
        if nat == 0 || structure.elements.len() != nat || model.atomic_numbers().len() != nat
            || geometry.size() < (1 + 3 * nat) as u64 * 16 || cn.size() < nat as u64 * 8
            || square as u64 * 4 > u64::from(build.context.device.limits().max_storage_buffer_binding_size)
        {
            return Err(Error::InvalidInput("invalid EEQBC descriptor layout".into()));
        }
        let species = model.unique_atomic_numbers();
        let pair_slots = if molecular {
            product(species.len(), species.len() + 1)? / 2
        } else {
            product(nat, nat)?
        };
        let mut pairs = Vec::with_capacity(pair_slots);
        if molecular {
            for (i, &z) in species.iter().enumerate() {
                for &partner in &species[..=i] {
                    let radius = mctc::data::vdw_pair_radius(z, partner)
                        .ok_or_else(|| Error::InvalidInput("missing EEQ pair VdW radius".into()))?;
                    // The device takes the maximum scaled radius over all species pairs.
                    pairs.push(EeqPair {
                        topology: [0; 4],
                        values: [radius as f32, parameters.element(z)?.vdw_radius_scale as f32,
                            parameters.element(partner)?.vdw_radius_scale as f32, 0.0],
                    });
                }
            }
        }
        let mut atoms = Vec::with_capacity(nat);
        for (i, element) in structure.elements.iter().enumerate() {
            let z = usize::from(element.atomic_number());
            if z == 0 || z > table::H0_QVSZP_K0_SCALE.len() || z != model.atomic_numbers()[i] {
                return Err(Error::InvalidInput("inconsistent EEQBC descriptor species".into()));
            }
            let e = parameters.element(z)?;
            // The molecular shader reads positions directly from geometry.
            // Its spare atom fields carry table indices and unscaled constants.
            let (metadata, en) = if molecular {
                let slot = model.element_ids()[i];
                // Match the elemental exceptions in eeqbc_normalized_pauling.
                let raw = match z {
                    87 => 0.80,
                    89 => 1.00,
                    90 | 91 | 92 | 95 => 1.10,
                    93 | 94 | 97 | 103 => 1.20,
                    90.. => 1.30,
                    _ => mctc::data::pauling_en(z),
                };
                ([slot as f32, e.vdw_radius_scale as f32,
                    BASIS_RADII[z - 1], 0.0], raw as f32)
            } else {
                ([0.0; 4], (mctc::data::pauling_en(z) / 3.98) as f32)
            };
            atoms.push([
                metadata,
                [
                    e.hardness as f32,
                    e.hardness_charge as f32,
                    e.radius as f32,
                    e.average_coordination_number as f32,
                ],
                [
                    e.electronegativity as f32,
                    e.electronegativity_cn as f32,
                    e.electronegativity_charge as f32,
                    e.capacitance as f32,
                ],
                [
                    e.covalent_radius as f32,
                    en,
                    0.0,
                    0.0,
                ],
            ]);
            if molecular {
                continue;
            }
            for j in 0..nat {
                let zj = usize::from(structure.elements[j].atomic_number());
                let ej = parameters.element(zj)?;
                let radius = mctc::data::vdw_pair_radius(z, zj)
                    .ok_or_else(|| Error::InvalidInput("missing EEQ pair VdW radius".into()))?
                    * 0.5
                    * (e.vdw_radius_scale + ej.vdw_radius_scale);
                pairs.push(EeqPair {
                    topology: [0;4],
                    values: [radius as f32, 0.0, 0.0, 0.0],
                });
            }
        }
        let atoms = build.storage("EEQ direct response raw atoms", &atoms)?;
        let pairs = build.storage("EEQ pair constants", &pairs)?;
        let positions = build.output::<[f32; 4]>("EEQ canonical positions", nat)?;
        let status = build.status.clone();
        let n = u32n(nat)?;
        let (images, counts, ranges, pair_count) = if molecular {
            // Binding 3 carries the existing high/low geometry instead of cell images.
            (geometry.clone(), [n, 1 + 3 * n, 0, 1], [u32::from(sparse), 1, u32n(species.len())?, 0],
                if sparse { 0 } else { product(nat, nat - 1)? / 2 })
        } else {
            let topology = model.eeqbc2025().resident_periodic_images_f32(structure, parameters)?;
            let mut images = topology.cn_images;
            let cn_count = u32n(images.len())?;
            let direct_count = u32n(topology.direct_images.len())?;
            images.extend_from_slice(&topology.direct_images);
            let ws_start = u32n(images.len())?;
            images.extend_from_slice(&topology.ws_images);
            let lattice = &structure.lattice.as_ref()
                .ok_or_else(|| Error::InvalidInput("missing EEQBC cell".into()))?.vectors;
            let mut shifts = Vec::with_capacity(2 * topology.ws_images.len());
            for image in &topology.ws_images {
                let point = lattice * Vector3::new(f64::from(image[0]), f64::from(image[1]), f64::from(image[2]));
                let high = [point.x as f32, point.y as f32, point.z as f32, 0.0];
                shifts.push(high);
                shifts.push([(point.x-f64::from(high[0])) as f32,(point.y-f64::from(high[1])) as f32,
                    (point.z-f64::from(high[2])) as f32,0.0]);
            }
            let dims = build.uniform("EEQ image mask dimensions", &[n, ws_start, u32n(topology.ws_images.len())?, 0]);
            let shifts = build.storage("EEQ cell translations", &shifts)?;
            build.invocations("gxtb_eeqbc_image_mask_main", &[(0,&dims),(1,geometry),(2,&shifts),
                (3,&atoms),(4,&pairs),(5,&status),(6,&positions)], product(nat,nat)?)?;
            (build.storage("EEQ direct response integer images", &images)?,
                [n, u32n(images.len())?, 0, cn_count], [cn_count, direct_count, 0, 0], product(nat, nat)?)
        };
        let params = build.uniform(
            "EEQ direct response parameters",
            &EeqParams {
                counts,
                ranges,
                global_values: [
                    global.radius_cn_scale as f32,
                    global.bond_capacity_decay as f32,
                    global.coordination_cutoff as f32,
                    global.coordination_steepness as f32,
                ],
                options: [
                    global.coordination_norm_exp as f32,
                    structure.total_charge as f32,
                    0.0,
                    0.0,
                ],
                cell,
            },
        );
        let states = build.output::<[[f32; 4]; 4]>("EEQ direct response state", extent)?;
        let (couplings, matrix) = if sparse {
            // Replay can change the degree. The CN pass writes each row header
            // and its active prefix before assembly reads them.
            let slots = product(nat, nat)?;
            if slots as u64 * 8 > u64::from(build.context.device.limits().max_storage_buffer_binding_size) {
                return Err(Error::InvalidInput("EEQBC sparse rows exceed the device binding limit".into()));
            }
            (build.output::<[f32; 2]>("EEQ sparse rows", slots)?,
             build.output::<[f32; 2]>("EEQ constraint direction", extent)?)
        } else {
            (build.output::<[f32; 2]>("EEQ direct response couplings", pair_count)?,
             build.output::<f32>("EEQ direct constrained system", square)?)
        };
        let records = build.output::<[f32; 32]>("EEQ direct response records", nat)?;
        let bindings = [
            (0, &params),
            (1, &atoms),
            (2, &pairs),
            (3, &images),
            (4, &states),
            (5, &couplings),
            (6, &matrix),
            (7, &records),
            (8, &status),
        ];
        if molecular {
            if sparse {
                // Compute the capacity support before the CN pass visits the pairs.
                build.workgroups("gxtb_eeqbc_couplings_main", &bindings, 1)?;
            }
            let mut finite = bindings.to_vec();
            finite.push((9, &positions));
            build.invocations("gxtb_eeqbc_finite_descriptors_main", &finite, nat)?;
        } else {
            build.invocations("gxtb_eeqbc_descriptors_main", &bindings, nat)?;
        }
        for (entry, count) in [
            ("gxtb_eeqbc_couplings_main", pair_count),
            ("gxtb_eeqbc_system_main", extent),
        ] {
            build.invocations(entry, &bindings, count)?;
        }
        let lu = if sparse {
            sparse_solve(build, n, false, &couplings, &matrix, &records, &states)?;
            None
        } else {
            let factors = build.output::<f32>("EEQ direct pivoted factors", square)?;
            let pivots = build.output::<u32>("EEQ direct pivot indices", extent)?;
            let params_lu = build.uniform(
                "EEQ direct LU copy parameters",
                &lu_params(extent, 0, false, molecular)?,
            );
            let bindings_lu = [
                (0, &params_lu),
                (1, &matrix),
                (2, &factors),
                (3, &pivots),
                (4, &states),
                (5, &status),
            ];
            build.invocations(
                "gxtb_response_lu_copy_main",
                &bindings_lu,
                product(extent, extent)?,
            )?;
            for k in 0..extent {
                let params =
                    build.uniform("EEQ direct pivot parameters", &lu_params(extent, k, false, molecular)?);
                let bindings = [
                    (0, &params),
                    (1, &matrix),
                    (2, &factors),
                    (3, &pivots),
                    (4, &states),
                    (5, &status),
                ];
                build.workgroups("gxtb_response_lu_pivot_main", &bindings, 1)?;
                let trailing = if molecular { extent - k - 1 } else { extent };
                if trailing == 0 {
                    break;
                }
                let groups = u32n(trailing.div_ceil(8))?;
                build.steps.push(Step::new(
                    build.context,
                    "gxtb_response_lu_update_main",
                    &bindings,
                    [groups, groups, 1],
                )?);
            }
            build.workgroups("gxtb_response_lu_solve_main", &bindings_lu, 1)?;
            Some((factors, pivots))
        };
        let parameters = gxtb_qvszp_effective_charge_parameters();
        let mut constants = Vec::with_capacity(nat);
        for e in &structure.elements {
            let z = usize::from(e.atomic_number());
            let normal = parameters[z - 1];
            let pack = |p: crate::xtb::qvszp::QvszpEffectiveChargeParameters| {
                [p.k0 as f32, p.k1 as f32, p.k2 as f32, p.k3 as f32]
            };
            let h0 = if molecular {
                [table::H0_QVSZP_K0_SCALE[z-1] as f32, 1.0,
                 table::H0_QVSZP_K2_SCALE[z-1] as f32, table::H0_QVSZP_K3_SCALE[z-1] as f32]
            } else {
                pack(gxtb_h0_qvszp_effective_charge_parameters(z, normal)?)
            };
            constants.push([pack(normal), h0]);
        }
        let cn = cn.clone();
        let constants = build.storage("q-vSZP dual descriptor constants", &constants)?;
        let normal = build.output::<[[f32; 4]; 2]>("q-vSZP device normal atoms", nat)?;
        let h0 = build.output::<[[f32; 4]; 2]>("q-vSZP device H0 atoms", nat)?;
        if molecular {
            let params = build.uniform("finite dual basis descriptors", &[[n, 0, 0, 1], [0; 4]]);
            build.invocations("gxtb_finite_qvszp_prepare_main", &[
                (0, &params), (1, &states), (2, &cn), (3, &constants), (5, &normal),
                (7, &status), (8, &h0), (9, geometry),
            ], nat)?;
        } else {
            for (role, target) in [(0, &normal), (1, &h0)] {
                let params = build.uniform("q-vSZP device descriptor parameters", &[[n, role, 0, 0], [0; 4]]);
                build.invocations("gxtb_response_qvszp_prepare_main", &[
                    (0, &params), (1, &states), (2, &cn), (3, &constants),
                    (5, target), (7, &status),
                ], nat)?;
            }
        }
        Ok(Self {
            geometry: geometry.clone(),
            molecular,
            positions,
            basis_atoms: [normal, h0],
            params,
            atoms,
            pairs,
            images,
            states,
            couplings,
            matrix,
            records,
            lu,
            cn,
            constants,
        })
    }

    pub(super) fn reverse(
        &self,
        build: &mut Recorder<'_>,
        structure: &Structure,
        images: &wgpu::Buffer,
        positions: &wgpu::Buffer,
        cell: [[f32; 4]; 3],
        rows: Rows,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let nat = structure.natoms;
        if self.molecular != (structure.periodic == PeriodicBoundary::None)
            || rows.nat != nat || self.states.size() != (nat + 1) as u64 * 64
            || self.molecular && (images.size() != 16 || cell != [[0.0; 4]; 3])
        {
            return Err(Error::InvalidInput("inconsistent EEQBC reverse geometry".into()));
        }
        let status = build.status.clone();
        let params = build.uniform(
            "q-vSZP dual reverse parameters",
            &[
                [u32n(nat)?, 0, 0, u32::from(self.molecular)],
                [u32n(rows.normal_qeff)?, u32n(rows.h0_qeff)?, 0, 0],
            ],
        );
        let response = if self.molecular {
            // The molecular pass keeps both adjoints in State. The existing
            // record buffer satisfies the shared periodic output binding.
            self.records.clone()
        } else {
            build.output::<[f32; 4]>("q-vSZP descriptor response", nat)?
        };
        build.invocations(
            "gxtb_response_qvszp_reverse_main",
            &[
                (0, &params),
                (1, &self.states),
                (2, &self.cn),
                (3, &self.constants),
                (4, output),
                (6, &response),
                (7, &status),
            ],
            nat,
        )?;
        if let Some((factors, pivots)) = &self.lu {
            let params = build.uniform(
                "EEQ transpose solve parameters",
                &lu_params(nat + 1, 0, true, self.molecular)?,
            );
            build.workgroups(
                "gxtb_response_lu_solve_main",
                &[
                    (0, &params),
                    (1, &self.matrix),
                    (2, factors),
                    (3, pivots),
                    (4, &self.states),
                    (5, &status),
                ],
                1,
            )?;
        } else {
            sparse_solve(build, u32n(nat)?, true, &self.couplings, &self.matrix,
                &self.records, &self.states)?;
        }
        let bindings = [
            (0, &self.params),
            (1, &self.atoms),
            (2, &self.pairs),
            (3, &self.images),
            (4, &self.states),
            (5, &self.couplings),
            (6, &self.matrix),
            (7, &self.records),
            (8, &status),
        ];
        for entry in [
            "gxtb_response_eeqbc_reverse_main",
            "gxtb_response_eeqbc_cn_reverse_main",
        ] {
            build.invocations(entry, &bindings, nat)?;
        }
        let mut routes = vec![Vec::new(); rows.len];
        for atom in 0..nat {
            for a in 0..3 {
                routes[rows.post_gradient + 3 * atom + a].push(u32n(32 * atom + a)?);
                for b in 0..3 {
                    routes[rows.post_sigma + 3 * a + b].push(u32n(32 * atom + 12 + 4 * a + b)?);
                }
            }
        }
        build.gather(&routes, product(nat, 32)?, &self.records, output, true)?;
        if self.molecular {
            return Ok(());
        }
        let params = build.uniform(
            "q-vSZP CN adjoint packing parameters",
            &[[u32n(nat)?, 0, 0, 0], [0; 4]],
        );
        let atoms = build.output::<GeometryAtom>("q-vSZP CN device adjoints", nat)?;
        build.invocations(
            "gxtb_response_basis_cn_pack_main",
            &[
                (0, &params),
                (2, positions),
                (3, &atoms),
                (4, &status),
                (5, &response),
            ],
            nat,
        )?;
        let radii = structure
            .elements
            .iter()
            .map(|element| {
                qvszp_coordination_covalent_radius(usize::from(element.atomic_number()))
                    .ok_or_else(|| Error::InvalidInput("missing q-vSZP radius".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        cn_response::Domain::from_images(build,images,&radii)?.append(build,&atoms,cell,
            0,0.0,3.75,rows.post_gradient,rows.post_sigma,output)
    }
}
// The forward CN pass uses the same constant table in Bohr.
const BASIS_RADII: [f32; table::MAX_ELEM] = {
    let mut radii = [0.0; table::MAX_ELEM];
    let mut i = 0;
    while i < radii.len() {
        radii[i] = (basis_cn::COVALENT_RADII_ANGSTROM[i] * basis_cn::AATOAU) as f32;
        i += 1;
    }
    radii
};

// The response records are scratch until the transpose solve finishes.
fn sparse_solve(
    build: &mut Recorder<'_>,
    n: u32,
    transpose: bool,
    rows: &wgpu::Buffer,
    constraint: &wgpu::Buffer,
    records: &wgpu::Buffer,
    states: &wgpu::Buffer,
) -> Result<()> {
    let status = build.status.clone();
    let params = build.uniform("EEQ sparse solve", &[n, 0, u32::from(transpose), 0]);
    build.workgroups("gxtb_eeqbc_sparse_solve_main", &[
        (0, &params), (1, rows), (2, constraint), (3, records), (4, states), (5, &status),
    ], 1)
}

fn lu_params(extent: usize, pivot: usize, transpose: bool, molecular: bool) -> Result<LuParams> {
    Ok(LuParams {
        counts: [u32n(extent)?, u32n(pivot)?, u32::from(transpose), u32::from(molecular) << 1],
        // The EEQ assembly emits [B,1;1^T,0]. Select its validated exact
        // RHS gauge without changing pivot or original-system residual limits.
        values: [1e-12, 4e-5, 1e-7, 1.0],
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl WebGpuContext {
    // Exercise both directions at the sparse boundary without building AO matrices.
    pub(crate) fn assert_sparse_eeqbc_descriptors(&self) {
        use crate::multicharge::eeqbc2025::{Eeqbc2025Cache, Eeqbc2025Model, Eeqbc2025SolveInput};
        use mctc::io::Element;
        use nalgebra::Point3;
        use ndarray::Array2;

        let n = Eeqbc2025Model::EEQBC_PCG_MIN_NATOMS;
        let elements = (0..n).map(|i| if i % 2 == 0 { Element::Hydrogen } else { Element::Fluorine }).collect();
        let points = (0..n).map(|i| Point3::new(64.0 * (i / 2) as f64, 1.75 * (i % 2) as f64, 0.0)).collect();
        let mut structure = Structure::new(elements, points).unwrap();
        structure.total_charge = 1.0;
        let model = Model::from_gxtb_tables(&structure).unwrap();
        let positions = Array2::from_shape_fn((n, 3), |(i, k)| structure.positions[i][k]);
        let mut reference = Eeqbc2025Cache::new(n);
        model.eeqbc2025().solve_charges(Eeqbc2025SolveInput {
            positions: positions.view(), translations: Array2::zeros((1, 3)).view(),
            external_potential: None, total_charge: structure.total_charge,
        }, model.eeqbc2025_parameters(), &mut reference).unwrap();

        let packed = super::super::super::gxtb_periodic::periodic_atom_data(&structure).unwrap();
        let geometry = self.create_storage("dimer coordinates", &packed).unwrap();
        let cn = self.create_storage("basis CN seed", &vec![[1.0f32, 0.0]; n]).unwrap();
        let images = self.create_storage("central image", &[[0i32; 4]]).unwrap();
        let descriptors = PeriodicDescriptors::new(self, &model, &structure, &cn, &geometry).unwrap();
        assert!(descriptors.primal.lu.is_none());
        let rows = Rows::new(n).unwrap();
        let mut seeds = vec![[0.0f32; 2]; rows.len];
        for i in (0..n).step_by(2) {
            seeds[rows.normal_qeff + i][0] = 1.0;
        }
        let output = self.create_mutable_readback_storage("basis adjoints", &seeds).unwrap();
        let mut build = Recorder::with_status(self, descriptors.status.clone());
        descriptors.primal.reverse(&mut build, &structure, &images, descriptors.positions(),
            [[0.0; 4]; 3], rows, &output).unwrap();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        descriptors.encode(self, &mut encoder);
        for step in &build.steps { step.encode(self, &mut encoder); }
        self.submit(encoder.finish());
        assert_eq!(self.readback::<u32>(&descriptors.status, 1, "sparse EEQBC status").unwrap(), [0]);
        let state = self.readback::<[f32; 16]>(descriptors.eeqbc_states(), n + 1, "dimer solutions").unwrap();
        let block = self.readback::<[f32; 2]>(&descriptors.primal.couplings, n + 2, "first dimer").unwrap();
        assert_eq!([block[0][0], block[n][0], block[1][0], block[n + 1][0]], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(block[1][1], block[n + 1][1]);
        assert_ne!(state[0][9], 0.0);
        // All dimers have the same 2x2 block. The zero-sum adjoint has z_H = -z_F.
        let scale = f64::from(block[0][1]) + f64::from(block[n][1]) - 2.0 * f64::from(block[1][1]);
        for i in 0..n {
            let q = f64::from(state[i][10]);
            let z = f64::from(state[i][11]);
            let expected = reference.charges[i];
            let adjoint = (f64::from(state[i][9]) - f64::from(state[i ^ 1][9])) / scale;
            assert!((q - expected).abs() < 2e-5, "atom {i} q={q} expected={expected}");
            assert!((z - adjoint).abs() < 2e-6, "atom {i} z={z} expected={adjoint}");
        }

        // Corrupt v but retain its sum. The unconstrained solve still converges.
        // Only validation of the published constrained solution can catch this.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&descriptors.primal.matrix, 0, Some(8 * n as u64));
        for step in &build.steps { step.encode(self, &mut encoder); }
        self.submit(encoder.finish());
        let failure = self.readback::<u32>(&descriptors.status, 1, "sparse transpose rejection").unwrap();
        assert_eq!(failure[0] & 32, 32, "invalid constraint direction, status={failure:?}");
    }
}
