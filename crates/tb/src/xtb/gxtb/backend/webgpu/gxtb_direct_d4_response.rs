use super::*;
use crate::disp::d4::{D4Dispersion,D4DispersionModel,DispersionModel};
use crate::periodic_pair::lattice_images_for_structure_cutoff;

#[repr(C)]
#[derive(Clone,Copy,Pod,Zeroable)]
struct Species {references:[u32;4],charge:[f32;4]}

pub(crate) struct PeriodicD4 {
    pub(crate) matrix:wgpu::Buffer,
    pub(crate) atm:wgpu::Buffer,
    pub(crate) charge_parameters:Vec<[f32;4]>,
    pub(super) static_atoms:wgpu::Buffer,
    pub(super) domain:cn_response::Domain,
    pub(super) cn_cutoff:f32,
    params:wgpu::Buffer,
    tasks:wgpu::Buffer,
    images:wgpu::Buffer,
    factors:wgpu::Buffer,
    steps:Vec<Step>,
}
impl PeriodicD4 {
    pub(crate) fn new(context:&WebGpuContext, model:&Model,prepared:&PreparedSystem,structure:&Structure,
        dispersion:&D4Dispersion)->Result<Self> {
        let geometry=prepared.device_one_electron.as_ref().and_then(|owner|owner.periodic_geometry.as_ref())
            .ok_or_else(||Error::InvalidInput("periodic dispersion requires a resident geometry".into()))?;
        let nat=structure.natoms;
        let D4DispersionModel::D4SRev(revised)=dispersion.model() else {
            return Err(Error::InvalidInput("periodic g-xTB requires D4S-rev".into()));
        };
        if nat==0||nat>1024||revised.ncoup!=nat||model.atomic_numbers().len()!=nat {
            return Err(Error::InvalidInput("invalid periodic D4 atom layout".into()));
        }
        let lattice=&structure.lattice.as_ref().ok_or_else(||Error::InvalidInput("missing D4 cell".into()))?.vectors;
        let mut cell=std::array::from_fn(|a|[lattice[(0,a)] as f32,lattice[(1,a)] as f32,lattice[(2,a)] as f32,0.0]);
        let packed=dispersion.model().pack_reference_data().map_err(|message|Error::InvalidInput(message.into()))?;
        let species=dispersion.model().element_indices(structure);
        let rep=&model.repulsion().element;
        let mut atoms=Vec::with_capacity(nat);
        let mut charge_parameters=Vec::with_capacity(nat);
        for (atom,&kind) in species.iter().enumerate() {
            let z=model.atomic_numbers()[atom]-1;
            let charge=packed.charge[kind];
            charge_parameters.push(charge);
            atoms.push(StaticAtom {position_internal:[0.0;4],rep0:[rep.rep_alpha[z] as f32,rep.rep_cn[z] as f32,
                rep.rep_zeff[z] as f32,rep.rep_q[z] as f32], rep1:[0.0,0.0,dispersion.model().r4r2()[kind] as f32,
                crate::xtb::gxtb_xtb_param_data::AES_DIPOLE_SCALE[z] as f32],d4_charge:charge});
        }
        let mut build=Recorder::new(context)?;
        build.status=geometry.descriptors.status.clone();
        let status=build.status.clone();
        let static_atoms=build.storage("periodic static atom parameters",&atoms)?;
        let cutoff=dispersion.cutoff();
        let cn_cutoff=cutoff.cn as f32;
        let domain=cn_response::Domain::rev_d4(&mut build,structure,cutoff.cn)?;
        domain.pack_geometry(&mut build,cell,&geometry.data,cn_cutoff,&static_atoms)?;
        let neutral=build.output::<GeometryAtom>("neutral D4 geometry atoms",nat)?;
        let np=build.uniform("neutral D4 atom extent",&[[u32n(nat)?,0,0,0],[0;4]]);
        build.invocations("gxtb_d4_geometry_neutral_main",&[(0,&np),(2,&static_atoms),(5,&neutral)],nat)?;
        let ns=packed.species.len();
        let nr=packed.references.len();
        let species_table=packed.species.iter().zip(&packed.charge).map(|(&references,&charge)|Species{references,charge}).collect::<Vec<_>>();
        let owners=build.storage("D4 species indices",&species.iter().map(|&s|u32n(s)).collect::<Result<Vec<_>>>()?)?;
        let species_buffer=build.storage("D4 species parameters",&species_table)?;
        let mut table=packed.references.into_iter().flatten().collect::<Vec<_>>();
        let wf=table.len();table.extend(packed.wf);let c6=table.len();table.extend(packed.c6);
        let table=build.storage("D4 reference tables",&table)?;
        let rp=build.uniform("D4 reference extents",&[[u32n(nat)?,u32n(ns)?,packed.max_reference_count,u32n(nr)?],
            [0,u32n(wf)?,u32n(c6)?,0]]);
        let rows=product(nat,ns)?;
        let weights=build.output::<[f32;2]>("D4 geometry weights",product(rows,packed.max_reference_count as usize)?)?;
        let square=product(nat,nat)?;
        let factors=build.output::<[f32;4]>("D4 geometric C6 and derivatives",square)?;
        let bindings=[(0,&rp),(1,&neutral),(2,&owners),(3,&species_buffer),(4,&table),(5,&weights),(6,&factors),(7,&status)];
        build.invocations("gxtb_response_d4_weights_main",&bindings,rows)?;
        build.invocations("gxtb_response_d4_c6_main",&bindings,square)?;
        let ([pair,three],width,screen)=dispersion.lattice_kernel_parameters();
        let radius=cutoff.disp2.max(cutoff.disp3);
        let stencil=lattice_images_for_structure_cutoff(structure,radius)?.into_iter().map(|v|[v[0],v[1],v[2],0]).collect::<Vec<_>>();
        product(nat,stencil.len())?;
        let words=product(square,stencil.len().div_ceil(32))?;
        if words as u64*4>u64::from(context.device.limits().max_storage_buffer_binding_size) {
            return Err(Error::InvalidInput("D4 lattice neighbor mask exceeds device capacity".into()));
        }
        let images=build.storage("D4 fixed cell stencil",&stencil)?;
        let mask=build.output::<u32>("D4 moving ATM neighbors",words)?;
        let matrix=build.output::<f32>("D4 geometry pair matrix",square)?;
        let atm=build.output::<[f32;32]>("D4 neutral periodic ATM records",2*nat)?;
        let tasks=[cutoff.disp2,cutoff.disp3].into_iter().enumerate().map(|(i,r)|GeometryTask{
            atoms:[0,0,0,i as u32+2],image_j:[0;4],image_k:[0;4],
            p:[pair,three,[screen,width[i].min(r as f32),0.0,0.0],[r as f32,0.0,1.0,0.0]],
        }).collect::<Vec<_>>();
        let tasks=build.storage("D4 pair and triple damping",&tasks)?;
        cell[0][3]=1.0;
        let params=build.uniform("D4 fixed cell and atom extent",&GeometryParams{counts:[u32n(nat)?,u32n(nat)?,0,0],cell});
        build.workgroups("gxtb_d4_lattice_matrix_main",&[(0,&params),(1,&neutral),(2,&tasks),(4,&status),
            (5,&factors),(6,&images),(7,&mask),(8,&matrix)],square)?;
        build.workgroups("gxtb_d4_lattice_atm_main",&[(0,&params),(1,&neutral),(2,&tasks),(3,&atm),
            (4,&status),(5,&factors),(6,&images),(7,&mask)],nat)?;
        Ok(Self{matrix,atm,charge_parameters,static_atoms,domain,cn_cutoff,params,tasks,images,factors,steps:build.steps})
    }
    pub(crate) fn encode(&self,context:&WebGpuContext,encoder:&mut wgpu::CommandEncoder) {
        for step in &self.steps {step.encode(context,encoder);}
    }
    pub(super) fn append(&self,build:&mut Recorder<'_>,charged:&wgpu::Buffer,rows:Rows,out:&wgpu::Buffer)->Result<()> {
        let nat=rows.nat;
        let pair=build.output::<[f32;32]>("D4 charged periodic pair response",2*nat)?;
        let status=build.status.clone();
        build.workgroups("gxtb_d4_lattice_pair_main",&[(0,&self.params),(1,charged),(2,&self.tasks),(3,&pair),
            (4,&status),(5,&self.factors),(6,&self.images)],nat)?;
        let mut routes=vec![Vec::new();rows.len];
        for atom in 0..nat {
            for plane in [atom,nat+atom] {
                let base=32*plane;
                routes[rows.d4_cn+atom].push(u32n(base+24)?);
                for axis in 0..3 {
                    routes[rows.pre_gradient+3*atom+axis].push(u32n(base+axis)?);
                    for col in 0..3 {routes[rows.post_sigma+3*axis+col].push(u32n(base+12+4*axis+col)?);}
                }
            }
        }
        for records in [&pair,&self.atm] {build.gather(&routes,64*nat,records,out,true)?;}
        Ok(())
    }
}
