use dftd3::{webgpu::{GpuD3, GpuD3Context, GpuD3Result, GpuPeriodicD3}, D3Cutoff, D3DampingParameters, D3DampingScheme, D3Dispersion, D3ZParameters};
use mctc::io::{read_xyz, CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::Matrix3;
use serde_json::json;
use std::{error::Error, fs::File, sync::{Arc}, time::{Duration,Instant}};
type Result<T> = std::result::Result<T,Box<dyn Error>>;
fn elapsed(t:Instant)->f64 {t.elapsed().as_secs_f64()*1000.0}
fn wait(ctx:&GpuD3Context,sub:wgpu::SubmissionIndex)->Result<()> {ctx.device().poll(wgpu::PollType::Wait{submission_index:Some(sub),timeout:Some(Duration::from_secs(8))})?;Ok(())}
fn parse(path:&str)->Result<(Structure,D3Cutoff)> {
 if path.ends_with(".xyz") {return Ok((read_xyz(File::open(path)?,CoordinateUnit::Angstrom)?,D3Cutoff::new(40.0,60.0,40.0)));}
 let v:Vec<f64>=std::fs::read_to_string(path)?.split_whitespace().map(str::parse).collect::<std::result::Result<_,_>>()?;
 if v.len()<22 || v.iter().any(|x|!x.is_finite()) {return Err("invalid input".into());}
 let n=v[0] as usize;if n==0 || n>4096 || v[0]!=n as f64 || v.len()!=22+4*n || v[1..4]!=[1.0;3] {return Err("invalid bulk geometry".into());}
 let mut elems=Vec::with_capacity(n);let mut pos=Vec::with_capacity(n);
 for i in 0..n {let a=22+4*i;elems.push(match v[a]{22.0=>Element::Titanium,8.0=>Element::Oxygen,_=>return Err("unexpected element".into())});pos.push([v[a+1],v[a+2],v[a+3]].into());}
 Ok((Structure::new(elems,pos)?.with_lattice(Lattice::new(Matrix3::from_column_slice(&v[13..22])),PeriodicBoundary::Bulk),D3Cutoff::new(v[4],v[5],v[6])))
}
enum Model {M(GpuD3),P(GpuPeriodicD3)}
impl Model {
 fn new(ctx:Arc<GpuD3Context>,s:&Structure,d:D3DampingParameters,c:D3Cutoff)->Result<Self>{Ok(if s.periodic==PeriodicBoundary::None {Self::M(GpuD3::new_with_damping(ctx,s,d,c)?)}else{Self::P(pollster::block_on(GpuPeriodicD3::new_with_damping(ctx,s,d,c))?)})}
 fn encode(&self,e:&mut wgpu::CommandEncoder){match self{Self::M(x)=>x.encode(e),Self::P(x)=>x.encode(e)}}
 fn submit(&self)->wgpu::SubmissionIndex{match self{Self::M(x)=>x.submit(),Self::P(x)=>x.submit()}}
 fn readback(&self)->Result<GpuD3Result>{Ok(match self{Self::M(x)=>x.readback()?,Self::P(x)=>x.readback()?})}
 fn update(&self,s:&Structure)->Result<()>{match self{Self::M(x)=>x.update_geometry(s)?,Self::P(x)=>x.update_geometry(s)?};Ok(())}
 fn bytes(&self)->u64 {match self{Self::M(x)=>x.allocated_bytes(),Self::P(x)=>x.allocated_bytes()}}
}
fn metric(a:&[f32],b:&[f64])->Result<[f64;3]>{
 if a.len()!=b.len(){return Err("component count mismatch".into())}
 let(mut sq,mut norm,mut max,mut scale)=(0.0_f64,0.0_f64,0.0_f64,0.0_f64);
 for(&a,&b)in a.iter().zip(b){if !a.is_finite()||!b.is_finite(){return Err("nonfinite result".into())}let e=(f64::from(a)-b).abs();sq+=e*e;norm+=b*b;max=max.max(e);scale=scale.max(b.abs());}
 let m=[sq.sqrt()/norm.sqrt().max(1e-30),max/scale.max(1e-30),max];
 if (m[0]>1e-3 || m[1]>1e-3)&&max>1e-11{return Err(format!("accuracy gate {m:?}").into())}Ok(m)
}
fn validate(a:&GpuD3Result,s:&Structure,d:D3DampingParameters,c:D3Cutoff)->Result<serde_json::Value>{
 let cpu=D3Dispersion::new_with_damping(d,s)?.with_cutoff(c)?.with_num_threads(8)?;
 let(e,ae,g,sg)=cpu.energy_atomwise_gradient_sigma(s)?;
 Ok(json!({"energy":metric(&[a.energy],&[e])?,"atom_energies":metric(&a.atom_energies,&ae.iter().copied().collect::<Vec<_>>())?,"gradient":metric(a.gradient.as_flattened(),g.as_slice().ok_or("gradient layout")?)?,"virial":metric(a.sigma.as_flattened(),sg.as_slice().ok_or("virial layout")?)?,"cn":metric(&a.coordination_numbers,&cpu.coordination_numbers(s)?.iter().copied().collect::<Vec<_>>())?}))
}
fn main()->Result<()> {
 let args:Vec<_>=std::env::args().collect();if args.len()!=5{return Err("usage: input cso|z|bj iterations samples".into())}
 let(s,cut)=parse(&args[1])?;let d=match args[2].as_str(){"cso"=>D3DampingParameters::from_method("PBE",D3DampingScheme::Cso)?,"z"=>D3DampingParameters::Z(D3ZParameters::new(1.0,1.0,1.0,200770.0)),"bj"=>D3DampingParameters::from_method("PBE",D3DampingScheme::Bj)?,_=>return Err("scheme".into())};
 let iterations:usize=args[3].parse()?;let samples:usize=args[4].parse()?;if !(1..=128).contains(&iterations)||!(1..=20).contains(&samples){return Err("counts".into())}
 let t=Instant::now();let instance=wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
 let adapter=pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions{power_preference:wgpu::PowerPreference::HighPerformance,force_fallback_adapter:false,..Default::default()}))?;let adapter_ms=elapsed(t);
 if adapter.get_info().backend!=wgpu::Backend::Metal{return Err("Metal required".into())}
 let t=Instant::now();let(device,queue)=pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor{label:Some("D3 compilation A/B"),..Default::default()}))?;let device_ms=elapsed(t);
 let t=Instant::now();let ctx=pollster::block_on(GpuD3Context::from_device(device,queue))?;let context_ms=elapsed(t);
 let t=Instant::now();let model=Model::new(Arc::clone(&ctx),&s,d,cut)?;let enc=ctx.device().create_command_encoder(&Default::default());wait(&ctx,ctx.queue().submit([enc.finish()]))?;let model_ms=elapsed(t);
 let t=Instant::now();wait(&ctx,model.submit())?;let first_ms=elapsed(t);let first=model.readback()?;let checks=validate(&first,&s,d,cut)?;
 for _ in 0..10{wait(&ctx,model.submit())?;}
 let mut wall=Vec::new();let mut gpu_ms=Vec::new();let mut native_cb_counts=Vec::new();
 for _ in 0..samples {
  let t=Instant::now();let mut enc=ctx.device().create_command_encoder(&Default::default());for _ in 0..iterations{model.encode(&mut enc)}wait(&ctx,ctx.queue().submit([enc.finish()]))?;
  let(span,_active,count)=wgpu::hal::metal::d3_batch_gpu_metrics();
  wall.push(elapsed(t)/iterations as f64);
  if count==0||!span.is_finite()||span<=0.0{return Err(format!("native GPU span invalid count={count} span={span}").into())}
  gpu_ms.push(span/iterations as f64);native_cb_counts.push(count);
 }
 let final_result=model.readback()?;if first.energy!=final_result.energy||first.gradient!=final_result.gradient||first.sigma!=final_result.sigma{return Err("result drift".into())}
 let mut moved=s.clone();moved.positions[0][0]+=0.025;model.update(&moved)?;wait(&ctx,model.submit())?;let moved_checks=validate(&model.readback()?,&moved,d,cut)?;
 model.update(&s)?;wait(&ctx,model.submit())?;if model.readback()?.energy!=first.energy{return Err("restore drift".into())}
 println!("{}",json!({"scheme":args[2],"atoms":s.natoms,"input":args[1],"adapter":format!("{:?}",adapter.get_info()),"offline":std::env::var("D3_OFFLINE_METAL").ok(),"adapter_ms":adapter_ms,"device_ms":device_ms,"context_ms":context_ms,"model_ms":model_ms,"first_ms":first_ms,"wall_ms":wall,"gpu_ms":gpu_ms,"native_cb_counts":native_cb_counts,"checks":checks,"moved_checks":moved_checks,"buffer_bytes":model.bytes(),"result":{"energy":first.energy,"atom_energies":first.atom_energies,"gradient":first.gradient,"virial":first.sigma,"cn":first.coordination_numbers},"iterations":iterations,"samples":samples}));Ok(())
}
