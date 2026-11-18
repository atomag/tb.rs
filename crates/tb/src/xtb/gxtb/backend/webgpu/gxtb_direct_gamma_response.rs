//! Fixed-radius SI149 exchange response; electronic and radial derivatives stay on device.
use super::*;
use crate::basis::BasisSet;
use crate::xtb::gxtb::exchange::{mulliken, periodic};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaRadial {
    polynomial: [[f32;2];3],
    beta: [f32; 2],
    hardness: [f32; 2],
}
fn split(value: f64) -> Result<[f32; 2]> {
    let high = value as f32;
    let low = (value - f64::from(high)) as f32;
    if !high.is_finite() || !low.is_finite() {
        return Err(Error::InvalidInput(
            "Gamma response input exceeds finite device range".into(),
        ));
    }
    Ok([high, low])
}

#[derive(Debug)]
pub(crate) struct PeriodicGamma {
    pub(crate) matrix:wgpu::Buffer,
    steps:[Step;2],
    shape:wgpu::Buffer,
    metadata:wgpu::Buffer,
    shells:wgpu::Buffer,
    vectors:wgpu::Buffer,
    slopes:wgpu::Buffer,
    owners:Vec<[usize;2]>,
}
impl PeriodicGamma {
    pub(crate) fn new(context:&WebGpuContext,structure:&Structure,basis:&BasisSet,radii:gxtb::GammaExchangeTruncation,
        positions:&wgpu::Buffer,status:&wgpu::Buffer)->Result<Self> {
        radii.validate_cell(structure)?;
        let k=mulliken::Kernel::gxtb_2025_defaults();
        let refs=mulliken::gxtb_mfx_reference_distances_from_tables(structure)?;
        let mut tasks=Vec::new();
        let mut owners=Vec::new();
        let nsh=basis.nsh;
        let nat=structure.natoms;
        let square=product(nsh,nsh)?;
        let mut laws=Vec::new();
        let mut kinds=std::collections::BTreeMap::new();
        let shells=(0..nsh).map(|s| Ok([u32n(basis.sh2at[s])?,u32n(basis.iao_sh[s])?,u32n(basis.iao_sh[s]+basis.nao_sh[s])?,0])).collect::<Result<Vec<_>>>()?;
        let shells=context.create_storage("Gamma shell ranges",&shells)?;
        for ish in 0..nsh {
            for jsh in 0..=ish {
                let i=basis.sh2at[ish];let j=basis.sh2at[jsh];
                if i<j {return Err(Error::InvalidInput("periodic exchange requires atom-ordered shells".into()));}
                let key=(structure.elements[i].atomic_number(),ish-basis.ish_at[i],
                    structure.elements[j].atomic_number(),jsh-basis.ish_at[j],ish==jsh);
                let kind=match kinds.entry(key) {
                    std::collections::btree_map::Entry::Occupied(entry)=>*entry.get(),
                    std::collections::btree_map::Entry::Vacant(entry)=>{
                        let hardness=periodic::pair_hardness(structure,basis,ish,jsh,i==j)?;
                        let reference=refs[[i,j]];
                        let poly=periodic::truncated::boundary_polynomial(radii,reference,hardness)?;
                        let slot=u32n(laws.len())?;
                        laws.push(GammaRadial{hardness:split(hardness)?,beta:split(k.screening_intercept+k.screening_reference_distance_slope*reference)?,
                            polynomial:[split(poly[0])?,split(poly[1])?,split(poly[2])?]});
                        *entry.insert(slot)
                    }
                };
                tasks.push([u32n(ish)?,u32n(jsh)?,kind,u32n(nsh)?]);
                owners.push([i,j]);
            }
        }
        let (rd,rc)=radii.radii();
        let lattice=&structure.lattice.as_ref().unwrap().vectors;
        let inverse=lattice.try_inverse().ok_or_else(||Error::InvalidInput("singular exchange cell".into()))?;
        let mut constants=vec![rd,rc,k.fock_exchange_fraction,k.range_separation,2.0/std::f64::consts::PI.sqrt()];
        constants.extend(lattice.iter().copied());
        for row in 0..3 {constants.extend(inverse.row(row).iter().copied());}
        for image in crate::periodic_pair::lattice_images_for_structure_cutoff(structure,rc)? {
            let shift=lattice*Vector3::from(image.map(f64::from));
            constants.extend(shift.iter().copied());
        }
        let constants=context.create_storage("Gamma fixed cell and radial constants",&constants.into_iter().map(split).collect::<Result<Vec<_>>>()?)?;
        let shape=context.create_uniform("Gamma exchange extents",&[u32n(tasks.len())?,u32n(basis.nao)?,u32n(nat)?,0]);
        let laws=context.create_storage("Gamma species radial laws",&laws)?;
        let metadata=context.create_storage("Gamma shell pair metadata",&tasks)?;
        let vectors=context.create_output::<[f32;2]>("Gamma supported displacement",product(4,product(nat,nat)?)?)?;
        let slopes=context.create_output::<[f32;2]>("Gamma radial derivative",tasks.len())?;
        let matrix=context.create_output::<[f32;2]>("Gamma coefficient base and SP",square)?;
        let groups=|count:usize|->Result<_>{Ok(linear_workgroups_2d(u32n(count.div_ceil(64))?))};
        let image=Step::new(context,"gxtb_gamma_image_main",&[(0,&shape),(1,&constants),(5,status),(6,positions),(7,&vectors)],groups(nat*nat)?)?;
        let pair=Step::new(context,"gxtb_gamma_pair_main",&[(0,&shape),(1,&constants),(2,&metadata),(5,status),(7,&vectors),(8,&matrix),(9,&slopes),(10,&laws),(11,&shells)],groups(tasks.len())?)?;
        Ok(Self{matrix,shape,metadata,shells,vectors,slopes,owners,steps:[image,pair]})
    }
    pub(crate) fn encode(&self,context:&WebGpuContext,encoder:&mut wgpu::CommandEncoder) {
        for step in &self.steps {step.encode(context,encoder);}
    }
    pub(super) fn append(&self,build:&mut Recorder<'_>,adjoint:&wgpu::Buffer,rows:Rows,output:&wgpu::Buffer)->Result<()> {
    let count=self.owners.len();
    let records=build.output::<[f32;2]>("Gamma shell pair response",product(count,15)?)?;
    let status=build.status.clone();
    build.invocations("gxtb_gamma_radial_main",&[(0,&self.shape),(2,&self.metadata),(3,adjoint),(4,&records),
        (5,&status),(7,&self.vectors),(9,&self.slopes),(11,&self.shells)],count)?;
    let mut routes = vec![Vec::new(); rows.len];
    for (index, owner) in self.owners.iter().enumerate() {
        if owner[0]==owner[1] {continue;}
        let mut add = |target: usize, component: usize| -> Result<()> {
            let source = 2 * (15 * index + component);
            routes[target].extend([u32n(source)?, u32n(source + 1)?]);
            Ok(())
        };
        for a in 0..3 {
            add(rows.post_gradient + 3 * owner[0] + a, a)?;
            add(rows.post_gradient + 3 * owner[1] + a, 3 + a)?;
            for b in 0..3 {
                add(rows.post_sigma + 3 * a + b, 6 + 3 * a + b)?;
            }
        }
    }
    build.gather(&routes, product(count, 30)?, &records, output, true)
}

}
#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::Point3;
    use ndarray::Array2;

    #[test]
    fn webgpu_gamma_radial_response() {
        let context = WebGpuContext::request_blocking().expect("hardware WebGPU required");
        let base = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::origin(), Point3::new(1.7, 0.4, 0.2)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(8.0, 1.3, 0.2, 0.0, 9.0, 0.7, 0.0, 0.0, 10.0)),
            PeriodicBoundary::Bulk,
        );
        let radii = gxtb::GammaExchangeTruncation::new(2.0, 3.0).unwrap();
        let mut model = Model::from_gxtb_tables(&base).unwrap();
        model.set_gamma_exchange_truncation(Some(radii));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&base, 0.0)
            .unwrap();
        let basis = &prepared.acp_basis;
        let rows = Rows::new(base.natoms).unwrap();
        let a = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
            0.03 * ((3 * i + 7 * j + 1) as f64).sin()
        });
        let data = a
            .iter()
            .map(|&v| split(v))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let input = context
            .create_storage("Gamma derivative test adjoint", &data)
            .unwrap();
        let initial=super::super::super::super::gxtb_periodic::periodic_atom_data(&base).unwrap();
        let positions=context.create_output::<[f32;4]>("test Gamma coordinates",initial.len()).unwrap();
        let status=context.create_output::<u32>("test Gamma status",1).unwrap();
        let gamma=PeriodicGamma::new(&context,&base,basis,radii,&positions,&status).unwrap();
        let mut maximum = 0.0_f64;
        let mut nonzero = false;
        for r in [1.4, 2.0, 2.000001, 2.5, 2.999999, 3.0, 3.2] {
            for wrapped in [false, true] {
                let mut s = base.clone();
                s.positions[1] = Point3::new(0.8 * r, 0.6 * r, 0.0);
                if wrapped {
                    s.positions[1] += s.lattice.as_ref().unwrap().vectors.column(1);
                }
                let (reference, gradient, sigma) =
                    periodic::truncated::mfx(&s, basis, radii, Some(a.view())).unwrap();
                nonzero |= gradient.iter().any(|v| v.abs() > 1e-4);
                let output = context
                    .create_output::<[f32; 2]>("Gamma derivative test output", rows.len)
                    .unwrap();
                let mut build = Recorder::new(&context).unwrap();
                let packed=super::super::super::super::gxtb_periodic::periodic_atom_data(&s).unwrap();
                context.write_buffer(&positions,0,bytemuck::cast_slice(&packed));
                gamma.append(&mut build,&input,rows,&output).unwrap();
                let graph = build.finish();
                let mut encoder = context.device.create_command_encoder(&Default::default());
                gamma.encode(&context,&mut encoder);
                let encoder = graph.encode(&context, encoder);
                let actual = context
                    .begin_readback_many(
                        encoder,
                        &[(&output, rows.len * 8), (&graph.status, 4),(&status,4),(&gamma.matrix,basis.nsh*basis.nsh*8)],
                        "Gamma radial test readback",
                    )
                    .unwrap()
                    .wait_decode(|data| {
                        assert_eq!(
                            pod_slice_from_bytes::<u32>(data[1], 1, "Gamma status")?[0],
                            0
                        );
                        assert_eq!(pod_slice_from_bytes::<u32>(data[2],1,"Gamma forward status")?[0],0);
                        for (pair,&expected) in pod_slice_from_bytes::<[f32;2]>(data[3],basis.nsh*basis.nsh,"Gamma coefficients")?.iter().zip(&reference) {
                            assert!((f64::from(pair[0])-expected).abs()<1e-7 && pair[0]==pair[1],"{pair:?} != {expected}");
                        }
                        Ok(
                            pod_slice_from_bytes::<[f32; 2]>(data[0], rows.len, "Gamma response")?
                                .iter()
                                .map(|v| f64::from(v[0]) + f64::from(v[1]))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .unwrap();
                for axis in 0..3 {
                    for atom in 0..2 {
                        maximum = maximum.max(
                            (actual[rows.post_gradient + 3 * atom + axis] - gradient[[atom, axis]])
                                .abs(),
                        );
                    }
                }
                for i in 0..9 {
                    maximum =
                        maximum.max((actual[rows.post_sigma + i] - sigma[[i / 3, i % 3]]).abs());
                }
                assert!(maximum < 2e-10, "r={r} wrapped={wrapped} error={maximum:e}");
            }
        }
        assert!(
            nonzero,
            "radial-force comparison must exercise a nonzero derivative"
        );
        eprintln!("GAMMA_RADIAL cpu_gpu_error={maximum:e}");
    }
}
