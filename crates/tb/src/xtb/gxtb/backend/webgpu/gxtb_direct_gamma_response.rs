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
