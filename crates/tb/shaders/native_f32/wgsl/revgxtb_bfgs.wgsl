// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: revgxtb_bfgs.wgsl
// Algorithm owner: external_matching.rs::minimize_orbital_chart.
// @include ../revgxtb/precision.wgslinc
struct Shape { dim:u32, offset:u32, full:u32, rounding:u32, }
@group(0) @binding(0) var<uniform> p:Shape;
@group(0) @binding(1) var<storage,read_write> accepted_x:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> trial_x:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read_write> accepted_g:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read> trial_g:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read> diagonal:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read_write> inverse_h:array<vec2<f32>>;
// direction, s, y, H*y.
@group(0) @binding(7) var<storage,read_write> vectors:array<vec2<f32>>;
// accepted energy, slope, alpha, s.y, BFGS coefficient, rho, gradient norm.
@group(0) @binding(8) var<storage,read_write> scalars:array<vec2<f32>>;
// state (0=trial needed, 1=accepted, 2=converged, 4=line failure, 5=nonfinite),
// accepted iterations, line trials, reset/curvature flag.
@group(0) @binding(9) var<storage,read_write> control:array<u32>;
@group(0) @binding(10) var<storage,read> mask:array<u32>;
// gradient tolerance, max step, descent/curvature threshold, Armijo factor, energy slack.
@group(0) @binding(11) var<uniform> settings:array<vec4<f32>,3>;
@group(0) @binding(12) var<storage,read> trial_energy:array<vec2<f32>>;
@group(0) @binding(13) var<storage,read> chart_status:array<u32>;
fn rounding_mask()->u32{return p.rounding;}
fn setting(i:u32)->FloatFloat {let v=settings[i/2u];if i%2u==0u{return ff(v.xy);}return ff(v.zw);}
fn old_g(i:u32)->FloatFloat{if mask[i]!=0u{return number(0.0);}return ff(accepted_g[p.offset+i]);}
fn new_g(i:u32)->FloatFloat{if mask[i]!=0u{return number(0.0);}return ff(trial_g[p.offset+i]);}
fn initial_h(i:u32)->FloatFloat{return divide_ff(number(1.0),max_ff(ff(diagonal[p.offset+i]),number(0.25)));}
@compute @workgroup_size(64)
fn revgxtb_bfgs_initialize_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;
    if k<p.full{accepted_x[k]=trial_x[k];accepted_g[k]=trial_g[k];}
    if k<p.dim*p.dim{var value=number(0.0);if k/p.dim==k%p.dim{value=initial_h(k/p.dim);}inverse_h[k]=words(value);}
}
@compute @workgroup_size(1)
fn revgxtb_bfgs_init_main(){
    control[0]=1u;control[1]=0u;control[2]=0u;control[3]=0u;
    var norm2=number(0.0);var valid=finite_ff(ff(trial_energy[0])) && chart_status[0]==0u;
    for(var i=0u;i<p.full;i+=1u){valid=valid && finite_ff(ff(trial_g[i]));}
    for(var i=0u;i<p.dim;i+=1u){norm2=add_ff(norm2,square_ff(new_g(i)));}
    scalars[0]=trial_energy[0];scalars[6]=words(sqrt_ff(norm2));
    if !valid{control[0]=5u;}else if greater_ff(setting(0u),ff(scalars[6])){control[0]=2u;}
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_direction_main(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if i>=p.dim{return;}var sum=number(0.0);
    for(var j=0u;j<p.dim;j+=1u){sum=sub_ff(sum,multiply_ff(ff(inverse_h[i*p.dim+j]),old_g(j)));}
    vectors[i]=words(sum);
}
@compute @workgroup_size(1)
fn revgxtb_bfgs_dir_main(){
    var slope=number(0.0);var step2=number(0.0);var g2=number(0.0);
    for(var i=0u;i<p.dim;i+=1u){let v=ff(vectors[i]);let g=old_g(i);
        slope=add_ff(slope,multiply_ff(v,g));step2=add_ff(step2,square_ff(v));g2=add_ff(g2,square_ff(g));}
    let limit=negate_ff(multiply_ff(setting(2u),multiply_ff(sqrt_ff(step2),sqrt_ff(g2))));
    control[3]=0u;
    if !finite_ff(slope) || greater_equal_ff(slope,limit){
        control[3]=1u;slope=number(0.0);step2=number(0.0);
        for(var i=0u;i<p.dim;i+=1u){let g=old_g(i);let v=negate_ff(multiply_ff(initial_h(i),g));vectors[i]=words(v);
            slope=add_ff(slope,multiply_ff(v,g));step2=add_ff(step2,square_ff(v));}
    }
    let length=sqrt_ff(step2);
    if greater_ff(length,setting(1u)){let scale=divide_ff(setting(1u),length);
        for(var i=0u;i<p.dim;i+=1u){vectors[i]=words(multiply_ff(ff(vectors[i]),scale));}slope=multiply_ff(slope,scale);}
    scalars[1]=words(slope);scalars[2]=vec2<f32>(1.0,0.0);control[2]=0u;control[0]=0u;
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_reset_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;if k>=p.dim*p.dim || control[3]==0u{return;}
    var value=number(0.0);if k/p.dim==k%p.dim{value=initial_h(k/p.dim);}inverse_h[k]=words(value);
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_trial_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;if k>=p.full{return;}var value=ff(accepted_x[k]);
    if k>=p.offset && k<p.offset+p.dim{value=add_ff(value,multiply_ff(ff(scalars[2]),ff(vectors[k-p.offset])));}
    trial_x[k]=words(value);
}
@compute @workgroup_size(1)
fn revgxtb_bfgs_decide_main(){
    var valid=finite_ff(ff(trial_energy[0])) && chart_status[0]==0u;
    for(var i=0u;i<p.full;i+=1u){valid=valid && finite_ff(ff(trial_g[i]));}
    let bound=add_ff(add_ff(ff(scalars[0]),multiply_ff(multiply_ff(setting(3u),ff(scalars[2])),ff(scalars[1]))),setting(4u));
    control[2]+=1u;
    if !valid || greater_ff(ff(trial_energy[0]),bound){
        scalars[2]=words(scale_ff(ff(scalars[2]),0.5));control[0]=select(0u,4u,control[2]>=18u);return;
    }
    control[0]=1u;
}
@compute @workgroup_size(1)
fn revgxtb_bfgs_secant_main(){
    if control[0]!=1u{return;}
    var sy=number(0.0);var s2=sy;var y2=sy;var g2=sy;
    for(var i=0u;i<p.dim;i+=1u){
        let s=sub_ff(ff(trial_x[p.offset+i]),ff(accepted_x[p.offset+i]));let g=new_g(i);let y=sub_ff(g,old_g(i));
        vectors[p.dim+i]=words(s);vectors[2u*p.dim+i]=words(y);
        sy=add_ff(sy,multiply_ff(s,y));s2=add_ff(s2,square_ff(s));y2=add_ff(y2,square_ff(y));g2=add_ff(g2,square_ff(g));
    }
    let norm=sqrt_ff(g2);control[0]=select(1u,2u,greater_ff(setting(0u),norm));control[1]+=1u;
    control[3]=0u;scalars[3]=words(sy);scalars[6]=words(norm);
    if finite_ff(sy) && greater_ff(sy,multiply_ff(setting(2u),multiply_ff(sqrt_ff(s2),sqrt_ff(y2)))){
        control[3]=1u;scalars[5]=words(divide_ff(number(1.0),sy));
    }
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_hy_main(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if i>=p.dim || control[0]!=1u || control[3]==0u{return;}var sum=number(0.0);
    for(var j=0u;j<p.dim;j+=1u){sum=add_ff(sum,multiply_ff(ff(inverse_h[i*p.dim+j]),ff(vectors[2u*p.dim+j])));}
    vectors[3u*p.dim+i]=words(sum);
}
@compute @workgroup_size(1)
fn revgxtb_bfgs_ctrl_main(){
    if control[0]!=1u || control[3]==0u{return;}var sum=number(0.0);
    for(var i=0u;i<p.dim;i+=1u){sum=add_ff(sum,multiply_ff(ff(vectors[2u*p.dim+i]),ff(vectors[3u*p.dim+i])));}
    let rho=ff(scalars[5]);scalars[4]=words(multiply_ff(add_ff(number(1.0),multiply_ff(rho,sum)),rho));
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_update_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;if k>=p.dim*p.dim || control[0]!=1u || control[3]==0u{return;}
    let i=k/p.dim;let j=k%p.dim;if j>i{return;}
    let si=ff(vectors[p.dim+i]);let sj=ff(vectors[p.dim+j]);let hi=ff(vectors[3u*p.dim+i]);let hj=ff(vectors[3u*p.dim+j]);
    let first=multiply_ff(ff(scalars[5]),add_ff(multiply_ff(si,hj),multiply_ff(hi,sj)));
    let second=multiply_ff(multiply_ff(ff(scalars[4]),si),sj);
    let value=words(add_ff(sub_ff(ff(inverse_h[k]),first),second));inverse_h[k]=value;inverse_h[j*p.dim+i]=value;
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_commit_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;if control[0]!=1u && control[0]!=2u{return;}
    if k<p.full{accepted_x[k]=trial_x[k];accepted_g[k]=trial_g[k];}
    if k==0u{scalars[0]=trial_energy[0];}
}
