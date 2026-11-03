// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: gxtb_response_gamma_radial.wgsl
// Formula owners: exchange/periodic/truncated.rs::Radial and ::mfx.
// SI149 kernel and fixed-radius C2 Hermite continuation; all derivatives on GPU.
// @include ../revgxtb/precision.wgslinc
struct Task { atoms:vec4<u32>, ranges:vec4<u32>, image:vec4<i32>, beta:vec2<f32>, hardness:vec2<f32>, }
@group(0) @binding(0) var<uniform> p:vec4<u32>;
@group(0) @binding(1) var<storage,read> geometry:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> tasks:array<Task>;
@group(0) @binding(3) var<storage,read> adjoint:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> records:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
fn rounding_mask()->u32 {return p.w;}
fn scalar(index:u32)->FloatFloat {return ff(geometry[3u*p.z+9u+index]);}
struct Jet {value:FloatFloat, first:FloatFloat, second:FloatFloat,}
fn radial(r:FloatFloat,beta:FloatFloat,hardness:FloatFloat)->Jet {
    let alpha=scalar(2u);let omega=scalar(3u);let omr=multiply_ff(omega,r);
    let tail=sub_ff(number(1.0),alpha);
    let a=add_ff(alpha,multiply_ff(tail,erf_ff_positive(omr)));
    let da=multiply_ff(multiply_ff(multiply_ff(tail,scalar(4u)),omega),exp_ff(negate_ff(square_ff(omr))));
    let dda=scale_ff(multiply_ff(multiply_ff(square_ff(omega),r),da),-2.0);
    let q=divide_ff(exp_ff(negate_ff(multiply_ff(beta,r))),hardness);
    let d=add_ff(r,q);let dd=sub_ff(number(1.0),multiply_ff(beta,q));
    let value=divide_ff(a,d);
    let first=divide_ff(sub_ff(da,multiply_ff(value,dd)),d);
    let second=divide_ff(sub_ff(sub_ff(dda,scale_ff(multiply_ff(dd,first),2.0)),
        multiply_ff(multiply_ff(square_ff(beta),q),value)),d);
    return Jet(value,first,second);
}
fn derivative(r:FloatFloat,beta:FloatFloat,hardness:FloatFloat)->FloatFloat {
    let rd=scalar(0u);let rc=scalar(1u);
    if greater_equal_ff(r,rc) {return number(0.0);}
    if greater_equal_ff(rd,r) {return radial(r,beta,hardness).first;}
    let w=sub_ff(rc,rd);let at=radial(rd,beta,hardness);
    let slope=multiply_ff(w,at.first);let curvature=multiply_ff(square_ff(w),at.second);
    let a=add_ff(add_ff(scale_ff(at.value,10.0),scale_ff(slope,4.0)),scale_ff(curvature,0.5));
    let b=sub_ff(sub_ff(scale_ff(at.value,-15.0),scale_ff(slope,7.0)),curvature);
    let c=add_ff(add_ff(scale_ff(at.value,6.0),scale_ff(slope,3.0)),scale_ff(curvature,0.5));
    let y=divide_ff(sub_ff(rc,r),w);
    let polynomial=add_ff(scale_ff(a,3.0),multiply_ff(y,add_ff(scale_ff(b,4.0),scale_ff(multiply_ff(y,c),5.0))));
    return negate_ff(divide_ff(multiply_ff(square_ff(y),polynomial),w));
}
@compute @workgroup_size(64,1,1)
fn gxtb_gamma_radial_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let k=gid.x+gid.y*groups.x*64u;if k>=p.x {return;}
    let task=tasks[k];var v:array<FloatFloat,3>;var r2=number(0.0);
    for(var a=0u;a<3u;a+=1u) {
        var x=sub_ff(ff(geometry[3u*task.atoms.x+a]),ff(geometry[3u*task.atoms.y+a]));
        for(var b=0u;b<3u;b+=1u) {x=sub_ff(x,scale_ff(ff(geometry[3u*p.z+3u*b+a]),f32(task.image[b])));}
        v[a]=x;r2=add_ff(r2,square_ff(x));
    }
    let r=sqrt_ff(r2);
    if !finite_ff(r) || !greater_ff(r,number(1e-12)) {atomicOr(&status,16u);return;}
    var weight=number(0.0);
    for(var mu=task.ranges.x;mu<task.ranges.y;mu+=1u) {
        for(var nu=task.ranges.z;nu<task.ranges.w;nu+=1u) {
            weight=add_ff(weight,add_ff(ff(adjoint[mu*p.y+nu]),ff(adjoint[nu*p.y+mu])));
        }
    }
    let factor=divide_ff(multiply_ff(weight,derivative(r,ff(task.beta),ff(task.hardness))),r);
    if !finite_ff(factor) {atomicOr(&status,16u);}
    for(var a=0u;a<3u;a+=1u) {
        let g=multiply_ff(factor,v[a]);
        records[15u*k+a]=words(g);records[15u*k+3u+a]=words(negate_ff(g));
        for(var b=0u;b<3u;b+=1u) {records[15u*k+6u+3u*a+b]=words(multiply_ff(g,v[b]));}
    }
}
