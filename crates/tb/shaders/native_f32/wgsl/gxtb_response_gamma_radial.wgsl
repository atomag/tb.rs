// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: gxtb_response_gamma_radial.wgsl
// Formula owners: exchange/periodic/truncated.rs::Radial and ::mfx.
// SI149 kernel and fixed-radius C2 Hermite continuation; all derivatives on GPU.
// @include ../../../../algebra/shaders/float_float_rounded.wgslinc
struct Law { poly0:vec2<f32>,poly1:vec2<f32>,poly2:vec2<f32>,beta:vec2<f32>,hardness:vec2<f32>, }
@group(0) @binding(0) var<uniform> p:vec4<u32>;
@group(0) @binding(1) var<storage,read> geometry:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> tasks:array<vec4<u32>>;
@group(0) @binding(3) var<storage,read> adjoint:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> records:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(6) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> displacement:array<vec2<f32>>;
@group(0) @binding(8) var<storage,read_write> pair_base:array<vec2<f32>>;
@group(0) @binding(9) var<storage,read_write> slope_over_r:array<vec2<f32>>;
@group(0) @binding(10) var<storage,read> laws:array<Law>;
@group(0) @binding(11) var<storage,read> shells:array<vec4<u32>>;
fn rounding_mask()->u32 {return p.w;}
fn scalar(index:u32)->FloatFloat {return ff(geometry[index]);}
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
@compute @workgroup_size(64)
fn gxtb_gamma_image_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let pair=gid.x+gid.y*groups.x*64u;
    let n=p.z;if pair>=n*n {return;}
    let i=pair/n;let j=pair%n;if j>i {return;}
    let row=1u+n+2u*i;let col=1u+n+2u*j;
    var delta:array<FloatFloat,3>;
    var fractional:array<FloatFloat,3>;
    for(var a=0u;a<3u;a++) {
        delta[a]=sub_ff(FloatFloat(positions[row][a],positions[row+1u][a]),FloatFloat(positions[col][a],positions[col+1u][a]));
    }
    for(var a=0u;a<3u;a++) {
        var f=number(0.0);
        for(var b=0u;b<3u;b++) {f=add_ff(f,multiply_ff(scalar(14u+3u*a+b),delta[b]));}
        if !finite_ff(f)||abs(f.hi)>=1099511627776.0 {atomicOr(&status,16u);return;}
        let rest=add_scalar_ff(f,-round(f.hi));fractional[a]=add_scalar_ff(rest,-round(round_ff(rest)));
    }
    for(var a=0u;a<3u;a++) {
        var v=number(0.0);
        for(var b=0u;b<3u;b++) {v=add_ff(v,multiply_ff(scalar(5u+3u*b+a),fractional[b]));}
        delta[a]=v;
    }
    var found=false;
    let offset=4u*pair;
    displacement[offset+3u]=vec2<f32>(-1.0,0.0);
    for(var pos=23u;pos<arrayLength(&geometry);pos+=3u) {
        var length2=number(0.0);var v:array<FloatFloat,3>;
        for(var a=0u;a<3u;a++) {
            v[a]=sub_ff(delta[a],scalar(pos+a));length2=add_ff(length2,square_ff(v[a]));
        }
        if !greater_ff(square_ff(scalar(1u)),length2) {continue;}
        let r=sqrt_ff(length2);
        if found || (i!=j && greater_ff(number(1e-12),r)) {atomicOr(&status,16u);return;}
        found=true;
        for(var a=0u;a<3u;a++) {displacement[offset+a]=words(v[a]);}
        displacement[offset+3u]=words(r);
    }
}
@compute @workgroup_size(64)
fn gxtb_gamma_pair_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let k=gid.x+gid.y*groups.x*64u;if k>=p.x {return;}
    let task=tasks[k];
    let law=laws[task.z];
    let r=ff(displacement[4u*(shells[task.x].x*p.z+shells[task.y].x)+3u]);
    var value=number(0.0);var slope=number(0.0);
    if r.hi>=0.0 {
        if greater_equal_ff(scalar(0u),r) {
            let jet=radial(r,ff(law.beta),ff(law.hardness));value=jet.value;slope=jet.first;
        } else {
            let width=sub_ff(scalar(1u),scalar(0u));let y=divide_ff(sub_ff(scalar(1u),r),width);
            let a=ff(law.poly0);let b=ff(law.poly1);let c=ff(law.poly2);
            value=multiply_ff(multiply_ff(y,square_ff(y)),add_ff(a,multiply_ff(y,add_ff(b,multiply_ff(y,c)))));
            let derivative=add_ff(scale_ff(a,3.0),multiply_ff(y,add_ff(scale_ff(b,4.0),scale_ff(multiply_ff(y,c),5.0))));
            slope=negate_ff(divide_ff(multiply_ff(square_ff(y),derivative),width));
        }
    }
    if !finite_ff(value)||!finite_ff(slope) {atomicOr(&status,16u);return;}
    let packed=vec2<f32>(round_ff(value));
    pair_base[task.w*task.x+task.y]=packed;pair_base[task.w*task.y+task.x]=packed;
    var factor=number(0.0);if r.hi>0.0 {factor=divide_ff(slope,r);}
    slope_over_r[k]=words(factor);
}
@compute @workgroup_size(64)
fn gxtb_gamma_radial_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let k=gid.x+gid.y*groups.x*64u;if k>=p.x {return;}
    let task=tasks[k];let left=shells[task.x];let right=shells[task.y];let offset=4u*(left.x*p.z+right.x);
    var v:array<FloatFloat,3>;
    for(var a=0u;a<3u;a++) {v[a]=ff(displacement[offset+a]);}
    var weight=number(0.0);
    for(var mu=left.y;mu<left.z;mu+=1u) {
        for(var nu=right.y;nu<right.z;nu+=1u) {
            weight=add_ff(weight,add_ff(ff(adjoint[mu*p.y+nu]),ff(adjoint[nu*p.y+mu])));
        }
    }
    let factor=multiply_ff(weight,ff(slope_over_r[k]));
    if !finite_ff(factor) {atomicOr(&status,16u);}
    for(var a=0u;a<3u;a+=1u) {
        let g=multiply_ff(factor,v[a]);
        records[15u*k+a]=words(g);records[15u*k+3u+a]=words(negate_ff(g));
        for(var b=0u;b<3u;b+=1u) {records[15u*k+6u+3u*a+b]=words(multiply_ff(g,v[b]));}
    }
}
