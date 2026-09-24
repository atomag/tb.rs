// SPDX-License-Identifier: LGPL-3.0-or-later
// Bounded all-record reduction for the post-CN affine-strain contribution.
struct Params { counts:vec4<u32>, }; // records,sigma base,0,0
struct Record { components:array<vec4<f32>,8>, };
struct Ds { hi:vec4<f32>, lo:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> records:array<Record>;
@group(0) @binding(2) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read_write> status:atomic<u32>;
var<workgroup> partial:array<Ds,64>;
var<workgroup> invalid:array<u32,64>;

fn finite4(v:vec4<f32>)->bool {
    return all((bitcast<vec4<u32>>(v)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));
}
fn two_sum(a:vec4<f32>,b:vec4<f32>)->Ds {
    let s=a+b;let t=s-a;
    return Ds(s,(a-(s-t))+(b-t));
}
fn add_ds(a:Ds,b:Ds)->Ds {
    let s=two_sum(a.hi,b.hi);
    return two_sum(s.hi,(s.lo+a.lo)+b.lo);
}

@compute @workgroup_size(64,1,1)
fn gxtb_response_cn_sigma_main(
    @builtin(workgroup_id) group:vec3<u32>,
    @builtin(num_workgroups) grid:vec3<u32>,
    @builtin(local_invocation_index) lane:u32
) {
    let row=group.x+group.y*grid.x;
    if row>=3u{return;}
    let count=params.counts.x;let base=params.counts.y;
    if count>arrayLength(&records)||base>arrayLength(&output)||9u>arrayLength(&output)-base {
        if lane==0u {atomicOr(&status,1u);}return;
    }
    var sum:Ds;var bad=0u;
    var index=lane;
    loop {
        if index>=count {break;}
        let value=records[index].components[3u+row];
        if !finite4(value){bad|=4u;}else{sum=add_ds(sum,Ds(value,vec4<f32>(0.0)));}
        if count-index<=64u {break;}
        index+=64u;
    }
    partial[lane]=sum;invalid[lane]=bad;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {
            partial[lane]=add_ds(partial[lane],partial[lane+stride]);
            invalid[lane]|=invalid[lane+stride];
        }
        workgroupBarrier();
    }
    if lane==0u {
        var previous:Ds;
        for(var col=0u;col<3u;col+=1u) {
            let value=output[base+3u*row+col];
            previous.hi[col]=value.x;previous.lo[col]=value.y;
        }
        var value=add_ds(previous,partial[0]);var flags=invalid[0];
        if !finite4(value.hi)||!finite4(value.lo){flags|=8u;}
        if flags!=0u {atomicOr(&status,flags);return;}
        for(var col=0u;col<3u;col+=1u) {
            output[base+3u*row+col]=vec2<f32>(value.hi[col],value.lo[col]);
        }
    }
}
