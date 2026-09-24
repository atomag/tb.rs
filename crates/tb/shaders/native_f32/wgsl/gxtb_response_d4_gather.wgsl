// SPDX-License-Identifier: LGPL-3.0-or-later
// Gather endpoint intervals from a bounded D4 record window. All routing is integer.
struct Params { counts:vec4<u32>,more:vec4<u32>, }; // nat,records,gradient base,CN base; opaque zero
struct Record { components:array<vec4<f32>,8>, };
struct Ds { hi:vec4<f32>,lo:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> offsets:array<u32>;
@group(0) @binding(2) var<storage,read> intervals:array<vec4<u32>>; // first,count,endpoint,0
@group(0) @binding(3) var<storage,read> records:array<Record>;
@group(0) @binding(4) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
var<workgroup> partial:array<Ds,64>;
var<workgroup> invalid:array<u32,64>;
fn rounded(v:vec4<f32>)->vec4<f32> {return bitcast<vec4<f32>>(bitcast<vec4<u32>>(v)^vec4<u32>(params.more.x));}
fn finite4(v:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(v)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn two_sum(a:vec4<f32>,b:vec4<f32>)->Ds {let s=rounded(a+b);let t=rounded(s-a);return Ds(s,rounded(rounded(a-rounded(s-t))+rounded(b-t)));}
fn add_ds(a:Ds,b:Ds)->Ds {let s=two_sum(a.hi,b.hi);return two_sum(s.hi,rounded(rounded(s.lo+a.lo)+b.lo));}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_gather_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let atom=group.x+group.y*grid.x;let n=params.counts.x;if atom>=n {return;}
    let length=arrayLength(&output);
    if params.counts.z>length||params.counts.w>length||n>(length-params.counts.z)/3u||n>length-params.counts.w
        ||arrayLength(&offsets)<=n||params.counts.y>arrayLength(&records) {atomicOr(&status,1u);return;}
    let first=offsets[atom];let end=offsets[atom+1u];
    if first>end||end>arrayLength(&intervals) {atomicOr(&status,1u);return;}
    var sum:Ds;var bad=0u;
    for(var slot=first;slot<end;slot+=1u) {
        let r=intervals[slot];
        if r.x>params.counts.y||r.y>params.counts.y-r.x||r.z>2u {bad|=1u;continue;}
        for(var local=lane;local<r.y;) {
            let record=records[r.x+local];let v=vec4<f32>(record.components[r.z].xyz,record.components[6u][r.z]);
            if !finite4(v){bad|=4u;}else{sum=add_ds(sum,Ds(v,vec4<f32>(0.0)));}
            if r.y-local<=64u {break;}local+=64u;
        }
    }
    partial[lane]=sum;invalid[lane]=bad;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {partial[lane]=add_ds(partial[lane],partial[lane+stride]);invalid[lane]|=invalid[lane+stride];}workgroupBarrier();
    }
    if lane==0u {
        var previous:Ds;
        for(var c=0u;c<4u;c+=1u) {let row=select(params.counts.z+3u*atom+c,params.counts.w+atom,c==3u);let v=output[row];previous.hi[c]=v.x;previous.lo[c]=v.y;}
        var value=add_ds(previous,partial[0]);var flags=invalid[0];
        if !finite4(value.hi)||!finite4(value.lo){flags|=8u;}
        if flags!=0u {atomicOr(&status,flags);value=Ds(vec4<f32>(0.0),vec4<f32>(0.0));}
        for(var c=0u;c<4u;c+=1u) {let row=select(params.counts.z+3u*atom+c,params.counts.w+atom,c==3u);output[row]=vec2<f32>(value.hi[c],value.lo[c]);}
    }
}
