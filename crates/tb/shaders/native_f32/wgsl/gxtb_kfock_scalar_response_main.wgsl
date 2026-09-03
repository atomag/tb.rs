// Canonical direct WGSL source: gxtb_kfock_scalar_response_main.wgsl
struct KfockParams { n: u32, shell_count: u32, atom_count: u32, nspin: u32, spin_scale: f32, r0: f32, r1: f32, r2: f32 };
struct PairStatic { shells: vec2<u32>, atoms: vec2<u32>, gamma_bo: vec2<f32>, pad: vec2<f32>, lambda_data: vec4<f32> };
struct ShellMeta { owner_local: vec2<u32>, ao_range: vec2<u32>, angular_pad: vec2<u32>, reserved: vec2<u32> };
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> density_overlap: array<f32>;
@group(0) @binding(3) var<storage, read> overlap_density_overlap: array<f32>;
@group(0) @binding(4) var<storage, read> pair_static: array<PairStatic>;
@group(0) @binding(5) var<storage, read> shell_meta: array<ShellMeta>;
@group(0) @binding(6) var<storage, read_write> response: array<f32>;
fn d_lambda(pair:PairStatic,r:u32)->f32 {
 var sum=0.0; if r==pair.shells.x {sum=sum+pair.lambda_data.y;} if r==pair.shells.y {sum=sum+pair.lambda_data.z;}
 return -0.5*pair.lambda_data.x*sum;
}
@compute @workgroup_size(64,1,1)
fn gxtb_kfock_scalar_response_main(@builtin(global_invocation_id) gid: vec3<u32>) {
 let differentiated=gid.x; if differentiated>=params.shell_count{return;}
 let atom=shell_meta[differentiated].owner_local.x; var total=0.0;
 for(var target_shell=0u; target_shell<params.shell_count; target_shell=target_shell+1u){
  let tm=shell_meta[target_shell]; if tm.owner_local.x!=atom {continue;}
  let t0=tm.ao_range.x; let t1=t0+tm.ao_range.y;
  for(var source=0u; source<params.shell_count; source=source+1u){
   let sm=shell_meta[source]; if sm.owner_local.x!=atom {continue;}
   let s0=sm.ao_range.x; let s1=s0+sm.ao_range.y;
   var sp2=0.0; var density_half_sps=0.0;
   for(var mu=t0;mu<t1;mu=mu+1u){ for(var nu=s0;nu<s1;nu=nu+1u){
    let sp=density_overlap[nu*params.n+mu]; sp2=fma(sp,sp,sp2);
    density_half_sps=fma(density[mu*params.n+nu],0.5*overlap_density_overlap[mu*params.n+nu],density_half_sps);
   }}
   var tr_pt=0.0; var tr_ps=0.0; var tr_spt=0.0; var tr_sps=0.0; var tr_bt=0.0; var tr_bs=0.0;
   for(var mu=t0;mu<t1;mu=mu+1u){tr_pt=tr_pt+density[mu*params.n+mu];tr_spt=tr_spt+density_overlap[mu*params.n+mu];tr_bt=tr_bt+overlap_density_overlap[mu*params.n+mu];}
   for(var nu=s0;nu<s1;nu=nu+1u){tr_ps=tr_ps+density[nu*params.n+nu];tr_sps=tr_sps+density_overlap[nu*params.n+nu];tr_bs=tr_bs+overlap_density_overlap[nu*params.n+nu];}
   let coefficient=-params.spin_scale*0.125*sp2-params.spin_scale*0.0625*(tr_pt*tr_bs+tr_bt*tr_ps)-params.spin_scale*0.125*tr_spt*tr_sps-params.spin_scale*0.25*density_half_sps;
   total=total+coefficient*d_lambda(pair_static[t0*params.n+s0],differentiated);
  }
  if differentiated==target_shell {
   var sp_pair=0.0; var density_half=0.0;
   for(var mu=t0;mu<t1;mu=mu+1u){for(var nu=t0;nu<t1;nu=nu+1u){
    let a=density_overlap[nu*params.n+mu]; let b=density_overlap[mu*params.n+nu]; sp_pair=fma(a,b,sp_pair);
    density_half=fma(density[mu*params.n+nu],0.5*overlap_density_overlap[mu*params.n+nu],density_half);
   }}
   let pair=pair_static[t0*params.n+t0]; let rotational=params.spin_scale*0.5*sp_pair+params.spin_scale*density_half;
   total=total+rotational*(-pair.lambda_data.w*pair.lambda_data.y);
  }
 }
 response[differentiated]=total;
}
