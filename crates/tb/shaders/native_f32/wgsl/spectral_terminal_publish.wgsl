// Stable, occupation-preserving permutation after a certified orbital update.
// P is invariant to these permutations; neither P nor its physical Fock changes.
struct Params {n:u32,m:u32,occupied:u32,cols:u32,floor:f32,z:f32,r1:f32,r2:f32};
struct Control {flags:vec4<u32>,latch:vec4<u32>,energy:vec4<f32>,diagnostics:vec4<f32>};
struct Certificate {flags:vec4<u32>,residuals:vec4<f32>};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read_write> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read_write> energies:array<f32>;
@group(0) @binding(3) var<storage,read_write> sorted:array<f32>;
@group(0) @binding(4) var<storage,read_write> energy_scratch:array<f32>;
@group(0) @binding(5) var<storage,read> control:Control;
@group(0) @binding(6) var<storage,read> certificate:Certificate;
@group(0) @binding(7) var<storage,read_write> basis:array<f32>;
var<workgroup> destination:u32;
@compute @workgroup_size(64)
fn spectral_terminal_sort_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    if control.flags.z==0u || control.flags.w!=0u || certificate.flags.x==0u || certificate.flags.y==0u {return;}
    let col=group.x;
    if lane==0u {
        let begin=select(0u,params.occupied,col>=params.occupied);
        let end=select(params.occupied,params.n,col>=params.occupied);
        let e=energies[col];var rank=begin;
        for(var j=begin;j<end;j+=1u){
            if energies[j]<e || (energies[j]==e && j<col) {rank+=1u;}
        }
        destination=rank;energy_scratch[rank]=e;
    }
    workgroupBarrier();
    for(var row=lane;row<params.n;row+=64u){sorted[row*params.n+destination]=coefficients[row*params.n+col];}
}
@compute @workgroup_size(64)
fn spectral_terminal_publish_main(@builtin(global_invocation_id) gid:vec3<u32>) {
    if control.flags.z==0u || control.flags.w!=0u || certificate.flags.x==0u || certificate.flags.y==0u {return;}
    let i=gid.x;
    if i<params.n*params.n {coefficients[i]=sorted[i];basis[i]=sorted[i];}
    if i<params.n {energies[i]=energy_scratch[i];}
}
