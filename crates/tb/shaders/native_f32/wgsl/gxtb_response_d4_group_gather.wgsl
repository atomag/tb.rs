// SPDX-License-Identifier: LGPL-3.0-or-later
// Gather a bounded D4 record window through one static atom->group incidence
// map. Per-window endpoint interval buffers are unnecessary.
struct Params { counts:vec4<u32>, more:vec4<u32>, }; // nat,records,gradient base,CN base; first,groups,arity,opaque0
struct Group { owners_start:vec4<u32>, }; // final element is the ordinal sentinel
struct Record { components:array<vec4<f32>,8>, };
struct Ds { hi:vec4<f32>,lo:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> offsets:array<u32>;
@group(0) @binding(2) var<storage,read> refs:array<u32>; // group*4 + endpoint
@group(0) @binding(3) var<storage,read> groups:array<Group>;
@group(0) @binding(4) var<storage,read> records:array<Record>;
@group(0) @binding(5) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read_write> status:atomic<u32>;
var<workgroup> partial:array<Ds,64>;
var<workgroup> invalid:array<u32,64>;
fn rounded(v:vec4<f32>)->vec4<f32> {return bitcast<vec4<f32>>(bitcast<vec4<u32>>(v)^vec4<u32>(params.more.w));}
fn finite4(v:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(v)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn two_sum(a:vec4<f32>,b:vec4<f32>)->Ds {let s=rounded(a+b);let t=rounded(s-a);return Ds(s,rounded(rounded(a-rounded(s-t))+rounded(b-t)));}
fn add_ds(a:Ds,b:Ds)->Ds {let s=two_sum(a.hi,b.hi);return two_sum(s.hi,rounded(rounded(s.lo+a.lo)+b.lo));}
fn group_of(slot:u32)->u32 {return refs[slot]>>2u;}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_group_gather_main(
    @builtin(workgroup_id) group_id:vec3<u32>,
    @builtin(num_workgroups) grid:vec3<u32>,
    @builtin(local_invocation_index) lane:u32
) {
    let atom=group_id.x+group_id.y*grid.x;let n=params.counts.x;
    let record_count=params.counts.y;let first_ordinal=params.more.x;let group_count=params.more.y;
    if atom>=n{return;}
    let length=arrayLength(&output);
    if params.counts.z>length||params.counts.w>length||n>(length-params.counts.z)/3u||n>length-params.counts.w
        ||arrayLength(&offsets)<=n||record_count>arrayLength(&records)||group_count>=arrayLength(&groups)
        ||params.more.z<2u||params.more.z>3u {
        if lane==0u {atomicOr(&status,1u);}return;
    }
    let first=offsets[atom];let end=offsets[atom+1u];
    if first>end||end>arrayLength(&refs) {if lane==0u {atomicOr(&status,1u);}return;}
    let window_end=first_ordinal+record_count;
    if window_end<first_ordinal {if lane==0u {atomicOr(&status,1u);}return;}
    // Refs are appended in monotonically increasing group order. Binary-search
    // the first group whose ordinal range can intersect this record window.
    var left=first;var right=end;
    while left<right {
        let middle=left+(right-left)/2u;let gi=group_of(middle);
        if gi>=group_count {if lane==0u {atomicOr(&status,1u);}return;}
        if groups[gi+1u].owners_start.w<=first_ordinal {left=middle+1u;}else{right=middle;}
    }
    let begin=left;
    var sum:Ds;var bad=0u;
    var slot=begin;
    loop {
        if slot>=end {break;}
        let packed=refs[slot];let gi=packed>>2u;let endpoint=packed&3u;
        if gi>=group_count||endpoint>=params.more.z {bad|=1u;break;}
        let g=groups[gi];
        if g.owners_start.w>=window_end {break;}
        let lo=max(g.owners_start.w,first_ordinal)-first_ordinal;
        let hi=min(groups[gi+1u].owners_start.w,window_end)-first_ordinal;
        if lo>hi||hi>record_count {bad|=1u;} else {
            var local=lo+lane;
            loop {
                if local>=hi {break;}
                let record=records[local];
                let v=vec4<f32>(record.components[endpoint].xyz,record.components[6u][endpoint]);
                if !finite4(v){bad|=4u;}else{sum=add_ds(sum,Ds(v,vec4<f32>(0.0)));}
                if hi-local<=64u {break;}local+=64u;
            }
        }
        slot+=1u;
    }
    partial[lane]=sum;invalid[lane]=bad;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {partial[lane]=add_ds(partial[lane],partial[lane+stride]);invalid[lane]|=invalid[lane+stride];}
        workgroupBarrier();
    }
    if lane==0u {
        var previous:Ds;
        for(var c=0u;c<4u;c+=1u) {
            let row=select(params.counts.z+3u*atom+c,params.counts.w+atom,c==3u);
            let v=output[row];previous.hi[c]=v.x;previous.lo[c]=v.y;
        }
        var value=add_ds(previous,partial[0]);var flags=invalid[0];
        if !finite4(value.hi)||!finite4(value.lo){flags|=8u;}
        if flags!=0u {atomicOr(&status,flags);return;}
        for(var c=0u;c<4u;c+=1u) {
            let row=select(params.counts.z+3u*atom+c,params.counts.w+atom,c==3u);
            output[row]=vec2<f32>(value.hi[c],value.lo[c]);
        }
    }
}
