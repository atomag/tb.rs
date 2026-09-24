// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer-incidence gather for direct physical response records. Source indices
// address scalar components of the existing 128/160-byte response ABI. There are
// no fitted weights, CPU derivatives or symbolic Term coefficients in this ABI.
// One workgroup per destination; repeated images/endpoints simply occur twice.
// Accumulation mode adds a subsequent physical owner without mapping its output.
// counts.w is a private host-validated zero rounding mask, matching the existing
// double-single response kernels. Branching on it here would allow fast-math
// backends to erase the rounding boundaries needed by error-free two_sum.
struct Params {counts:vec4<u32>,}; // rows,source scalar count,accumulate,opaque zero
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> offsets:array<u32>;
@group(0) @binding(2) var<storage,read> indices:array<u32>;
@group(0) @binding(3) var<storage,read> values:array<f32>;
@group(0) @binding(4) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
var<workgroup> partial:array<vec2<f32>,64>;
var<workgroup> invalid:array<u32,64>;
fn finite2(v:vec2<f32>)->bool {return all((bitcast<vec2<u32>>(v)&vec2<u32>(0x7f800000u))!=vec2<u32>(0x7f800000u));}
fn rounded(v:f32)->f32 {return bitcast<f32>(bitcast<u32>(v)^params.counts.w);}
fn two_sum(a:f32,b:f32)->vec2<f32> {
    let s=rounded(a+b);let t=rounded(s-a);
    return vec2<f32>(s,rounded(rounded(a-rounded(s-t))+rounded(b-t)));
}
fn add_ds(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {let s=two_sum(a.x,b.x);return two_sum(s.x,rounded(rounded(s.y+a.y)+b.y));}
@compute @workgroup_size(64,1,1)
fn gxtb_response_incidence_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let row=group.x+group.y*grid.x;if row>=params.counts.x {return;}
    if row>=arrayLength(&output) {atomicOr(&status,1u);return;}
    if arrayLength(&offsets)<2u||row>=arrayLength(&offsets)-1u||params.counts.y>arrayLength(&values)||params.counts.z>1u {
        if lane==0u {output[row]=vec2<f32>(0.0);atomicOr(&status,1u);}return;
    }
    let first=offsets[row];let end=offsets[row+1u];
    if first>end||end>arrayLength(&indices) {if lane==0u {output[row]=vec2<f32>(0.0);atomicOr(&status,1u);}return;}
    var sum=vec2<f32>(0.0);var bad=0u;let length=end-first;
    // Difference-bounded indexing avoids first+lane and final-stride overflow.
    for(var local=lane;local<length;) {
        let source=indices[first+local];
        if source>=params.counts.y {bad|=1u;} else {
            let v=vec2<f32>(values[source],0.0);if !finite2(v) {bad|=4u;}else {sum=add_ds(sum,v);}
        }
        if length-local<=64u {break;}local+=64u;
    }
    partial[lane]=sum;invalid[lane]=bad;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {partial[lane]=add_ds(partial[lane],partial[lane+stride]);invalid[lane]|=invalid[lane+stride];}
        workgroupBarrier();
    }
    if lane==0u {
        var value=partial[0];if params.counts.z==1u {value=add_ds(output[row],value);}
        var flags=invalid[0];if !finite2(value) {flags|=8u;}
        if flags!=0u {atomicOr(&status,flags);value=vec2<f32>(0.0);}output[row]=value;
    }
}
