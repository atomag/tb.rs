// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct H0 endpoint gather from the pair table itself. No retained scalar
// incidence-index expansion is required.
struct Params { counts:vec4<u32>, bases0:vec4<u32>, bases1:vec4<u32>, }; // pairs,shells,atoms,opaque0; grad,sigma,cn,qnormal; qh0,anis,0,0
struct Shell { indices:vec4<u32>, parameters:vec4<f32>, polynomial:vec4<f32>, };
struct Pair { info:vec4<u32>, image_scale:vec4<i32>, };
struct Record { gi:vec4<f32>,gj:vec4<f32>,gk:vec4<f32>,sigma0:vec4<f32>,sigma1:vec4<f32>,sigma2:vec4<f32>,cn:vec4<f32>,q:vec4<f32>,anis_i:vec4<f32>,anis_j:vec4<f32>, };
struct Ds { hi:vec4<f32>, lo:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> shells:array<Shell>;
@group(0) @binding(2) var<storage,read> pairs:array<Pair>;
@group(0) @binding(3) var<storage,read> records:array<Record>;
@group(0) @binding(4) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
var<workgroup> p0:array<Ds,64>;
var<workgroup> p1:array<Ds,64>;
var<workgroup> p2:array<Ds,64>;
var<workgroup> invalid:array<u32,64>;

fn rounded(v:vec4<f32>)->vec4<f32> { return bitcast<vec4<f32>>(bitcast<vec4<u32>>(v)^vec4<u32>(params.counts.w)); }
fn finite4(v:vec4<f32>)->bool { return all((bitcast<vec4<u32>>(v)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u)); }
fn two_sum(a:vec4<f32>,b:vec4<f32>)->Ds { let s=rounded(a+b);let t=rounded(s-a);return Ds(s,rounded(rounded(a-rounded(s-t))+rounded(b-t))); }
fn add_ds(a:Ds,b:Ds)->Ds { let s=two_sum(a.hi,b.hi);return two_sum(s.hi,rounded(rounded(s.lo+a.lo)+b.lo)); }
fn add_value(sum:ptr<function,Ds>,v:vec4<f32>) { *sum=add_ds(*sum,Ds(v,vec4<f32>(0.0))); }

@compute @workgroup_size(64,1,1)
fn gxtb_response_h0_gather_main(
    @builtin(workgroup_id) group:vec3<u32>,
    @builtin(num_workgroups) grid:vec3<u32>,
    @builtin(local_invocation_index) lane:u32
) {
    let destination=group.x+group.y*grid.x;
    let nat=params.counts.z;
    if destination>=nat+3u{return;}
    let count=params.counts.x;
    if count>arrayLength(&pairs)||count>arrayLength(&records)||params.counts.y>arrayLength(&shells) {
        if lane==0u { atomicOr(&status,1u); } return;
    }
    var a:Ds;var b:Ds;var c:Ds;var bad=0u;
    for(var index=lane;index<count;) {
        let pair=pairs[index];
        if pair.info.x>=params.counts.y||pair.info.y>=params.counts.y { bad|=1u; }
        else {
            let r=records[index];
            if destination<nat {
                let i=shells[pair.info.y].indices.x;
                let j=shells[pair.info.x].indices.x;
                if i>=nat||j>=nat { bad|=1u; }
                if i==destination {
                    let v0=vec4<f32>(r.gi.xyz,r.cn.x);
                    let v1=vec4<f32>(r.anis_i.xyz,r.q.x);
                    let v2=vec4<f32>(r.q.z,0.0,0.0,0.0);
                    if !finite4(v0)||!finite4(v1)||!finite4(v2){bad|=4u;}else{add_value(&a,v0);add_value(&b,v1);add_value(&c,v2);}
                }
                if j==destination {
                    let v0=vec4<f32>(r.gj.xyz,r.cn.y);
                    let v1=vec4<f32>(r.anis_j.xyz,r.q.y);
                    let v2=vec4<f32>(r.q.w,0.0,0.0,0.0);
                    if !finite4(v0)||!finite4(v1)||!finite4(v2){bad|=4u;}else{add_value(&a,v0);add_value(&b,v1);add_value(&c,v2);}
                }
            } else {
                let row=destination-nat;
                let v=select(select(r.sigma0,r.sigma1,row==1u),r.sigma2,row==2u);
                if !finite4(v){bad|=4u;}else{add_value(&a,v);}
            }
        }
        if count-index<=64u {break;} index+=64u;
    }
    p0[lane]=a;p1[lane]=b;p2[lane]=c;invalid[lane]=bad;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u){
        if lane<stride {
            p0[lane]=add_ds(p0[lane],p0[lane+stride]);
            p1[lane]=add_ds(p1[lane],p1[lane+stride]);
            p2[lane]=add_ds(p2[lane],p2[lane+stride]);
            invalid[lane]|=invalid[lane+stride];
        }
        workgroupBarrier();
    }
    if lane==0u {
        var flags=invalid[0];
        if destination<nat {
            let g=params.bases0.x+3u*destination;
            let s=params.bases0.y;
            let cn=params.bases0.z+destination;
            let qn=params.bases0.w+destination;
            let qh=params.bases1.x+destination;
            let anis=params.bases1.y+3u*destination;
            let n=arrayLength(&output);
            if g>n||3u>n-g||cn>=n||qn>=n||qh>=n||anis>n||3u>n-anis||s>n {atomicOr(&status,1u);return;}
            let og0=output[g];let og1=output[g+1u];let og2=output[g+2u];let ocn=output[cn];
            let oa0=output[anis];let oa1=output[anis+1u];let oa2=output[anis+2u];let oqn=output[qn];let oqh=output[qh];
            var v0=add_ds(Ds(vec4<f32>(og0.x,og1.x,og2.x,ocn.x),vec4<f32>(og0.y,og1.y,og2.y,ocn.y)),p0[0]);
            var v1=add_ds(Ds(vec4<f32>(oa0.x,oa1.x,oa2.x,oqn.x),vec4<f32>(oa0.y,oa1.y,oa2.y,oqn.y)),p1[0]);
            var v2=add_ds(Ds(vec4<f32>(oqh.x,0.0,0.0,0.0),vec4<f32>(oqh.y,0.0,0.0,0.0)),p2[0]);
            if !finite4(v0.hi)||!finite4(v0.lo)||!finite4(v1.hi)||!finite4(v1.lo)||!finite4(v2.hi)||!finite4(v2.lo){flags|=8u;}
            if flags!=0u {atomicOr(&status,flags);return;}
            output[g]=vec2<f32>(v0.hi.x,v0.lo.x);output[g+1u]=vec2<f32>(v0.hi.y,v0.lo.y);output[g+2u]=vec2<f32>(v0.hi.z,v0.lo.z);output[cn]=vec2<f32>(v0.hi.w,v0.lo.w);
            output[anis]=vec2<f32>(v1.hi.x,v1.lo.x);output[anis+1u]=vec2<f32>(v1.hi.y,v1.lo.y);output[anis+2u]=vec2<f32>(v1.hi.z,v1.lo.z);output[qn]=vec2<f32>(v1.hi.w,v1.lo.w);
            output[qh]=vec2<f32>(v2.hi.x,v2.lo.x);
        } else {
            let row=destination-nat;let base=params.bases0.y+3u*row;let n=arrayLength(&output);
            if base>n||3u>n-base {atomicOr(&status,1u);return;}
            let o0=output[base];let o1=output[base+1u];let o2=output[base+2u];
            var v=add_ds(Ds(vec4<f32>(o0.x,o1.x,o2.x,0.0),vec4<f32>(o0.y,o1.y,o2.y,0.0)),p0[0]);
            if !finite4(v.hi)||!finite4(v.lo){flags|=8u;}
            if flags!=0u {atomicOr(&status,flags);return;}
            output[base]=vec2<f32>(v.hi.x,v.lo.x);output[base+1u]=vec2<f32>(v.hi.y,v.lo.y);output[base+2u]=vec2<f32>(v.hi.z,v.lo.z);
        }
    }
}
