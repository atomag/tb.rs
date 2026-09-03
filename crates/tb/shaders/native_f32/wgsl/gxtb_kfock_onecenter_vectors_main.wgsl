// Canonical direct WGSL source: gxtb_kfock_onecenter_vectors_main.wgsl
struct KfockParams { n: u32, shell_count: u32, atom_count: u32, nspin: u32, spin_scale: f32, r0: f32, r1: f32, r2: f32 };
struct PairStatic { shells: vec2<u32>, atoms: vec2<u32>, gamma_bo: vec2<f32>, pad: vec2<f32>, lambda_data: vec4<f32> };
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> shell_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pair_static: array<PairStatic>;
@group(0) @binding(3) var<storage, read> source_vectors: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> onsite_vectors: array<vec4<f32>>;
fn live_lambda(pair: PairStatic)->f32 {
  let qr=shell_state[pair.shells.x].x; let qc=shell_state[pair.shells.y].x;
  return pair.lambda_data.x*(1.0-0.5*(pair.lambda_data.y*qr+pair.lambda_data.z*qc));
}
@compute @workgroup_size(64,1,1)
fn gxtb_kfock_onecenter_vectors_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let target_ao=gid.x; if target_ao>=params.n { return; }
  var value=vec3<f32>(0.0);
  for(var source=0u; source<params.n; source=source+1u){
    let pair=pair_static[target_ao*params.n+source];
    if pair.atoms.x==pair.atoms.y { value=value+live_lambda(pair)*source_vectors[source].xyz; }
  }
  onsite_vectors[target_ao]=vec4<f32>(value,0.0);
}
