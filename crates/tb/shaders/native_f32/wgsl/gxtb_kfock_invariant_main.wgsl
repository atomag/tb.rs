// Canonical direct WGSL source: gxtb_kfock_invariant_main.wgsl
struct KfockParams { n: u32, shell_count: u32, atom_count: u32, nspin: u32, spin_scale: f32, r0: f32, r1: f32, r2: f32 };
struct PairStatic { shells: vec2<u32>, atoms: vec2<u32>, gamma_bo: vec2<f32>, pad: vec2<f32>, lambda_data: vec4<f32> };
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> overlap_density_overlap: array<f32>;
@group(0) @binding(3) var<storage, read> shell_state: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> pair_static: array<PairStatic>;
@group(0) @binding(5) var<storage, read_write> product_source: array<f32>;
@group(0) @binding(6) var<storage, read_write> sandwiched_density_terms: array<f32>;
fn live_lambda(pair: PairStatic)->f32 { let qr=shell_state[pair.shells.x].x; let qc=shell_state[pair.shells.y].x; return pair.lambda_data.x*(1.0-0.5*(pair.lambda_data.y*qr+pair.lambda_data.z*qc)); }
fn live_g(pair: PairStatic)->f32 { return pair.lambda_data.w*(1.0-pair.lambda_data.y*shell_state[pair.shells.x].x); }
@compute @workgroup_size(64,1,1)
fn gxtb_kfock_invariant_main(@builtin(global_invocation_id) gid: vec3<u32>) {
 let index=gid.x; let square=params.n*params.n; if index>=square{return;}
 let pair=pair_static[index]; var scale=pair.gamma_bo.x;
 if pair.atoms.x==pair.atoms.y { scale=scale+0.5*live_lambda(pair); }
 if pair.shells.x==pair.shells.y { scale=scale-2.0*live_g(pair); }
 product_source[index]=scale*density[index];
 sandwiched_density_terms[index]=0.5*scale*overlap_density_overlap[index];
}
