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
var<workgroup> wg_a:array<vec2<f32>,64>;
var<workgroup> wg_b:array<vec2<f32>,64>;
var<workgroup> wg_c:array<vec2<f32>,64>;
var<workgroup> wg_d:array<vec2<f32>,64>;
var<workgroup> wg_valid:array<u32,64>;
var<workgroup> wg_flag:u32;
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
@compute @workgroup_size(64)
fn revgxtb_bfgs_init_main(@builtin(local_invocation_id) lid:vec3<u32>){
    let t=lid.x;
    var norm2=number(0.0);var valid=true;
    for(var i=t;i<p.full;i+=64u){valid=valid && finite_ff(ff(trial_g[i]));}
    for(var i=t;i<p.dim;i+=64u){norm2=add_ff(norm2,square_ff(new_g(i)));}
    wg_valid[t]=select(0u,1u,valid);wg_a[t]=words(norm2);
    workgroupBarrier();
    for(var s=32u;s>0u;s>>=1u){
        if t<s{
            wg_valid[t]=wg_valid[t]&wg_valid[t+s];
            wg_a[t]=words(add_ff(ff(wg_a[t]),ff(wg_a[t+s])));
        }
        workgroupBarrier();
    }
    if t==0u{
        control[0]=1u;control[1]=0u;control[2]=0u;control[3]=0u;
        let ok=(wg_valid[0]!=0u) && finite_ff(ff(trial_energy[0])) && chart_status[0]==0u;
        scalars[0]=trial_energy[0];scalars[6]=words(sqrt_ff(ff(wg_a[0])));
        if !ok{control[0]=5u;}else if greater_ff(setting(0u),ff(scalars[6])){control[0]=2u;}
    }
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_direction_main(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if i>=p.dim{return;}var sum=number(0.0);
    for(var j=0u;j<p.dim;j+=1u){sum=sub_ff(sum,multiply_ff(ff(inverse_h[i*p.dim+j]),old_g(j)));}
    vectors[i]=words(sum);
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_dir_main(@builtin(local_invocation_id) lid:vec3<u32>){
    let t=lid.x;
    var slope=number(0.0);var step2=number(0.0);var g2=number(0.0);
    for(var i=t;i<p.dim;i+=64u){let v=ff(vectors[i]);let g=old_g(i);
        slope=add_ff(slope,multiply_ff(v,g));step2=add_ff(step2,square_ff(v));g2=add_ff(g2,square_ff(g));}
    wg_a[t]=words(slope);wg_b[t]=words(step2);wg_c[t]=words(g2);
    workgroupBarrier();
    for(var s=32u;s>0u;s>>=1u){
        if t<s{
            wg_a[t]=words(add_ff(ff(wg_a[t]),ff(wg_a[t+s])));
            wg_b[t]=words(add_ff(ff(wg_b[t]),ff(wg_b[t+s])));
            wg_c[t]=words(add_ff(ff(wg_c[t]),ff(wg_c[t+s])));
        }
        workgroupBarrier();
    }
    if t==0u{
        let tot_slope=ff(wg_a[0]);
        let limit=negate_ff(multiply_ff(setting(2u),multiply_ff(sqrt_ff(ff(wg_b[0])),sqrt_ff(ff(wg_c[0])))));
        let reset=!finite_ff(tot_slope) || greater_equal_ff(tot_slope,limit);
        control[3]=select(0u,1u,reset);
        wg_flag=select(0u,1u,reset);
    }
    let do_reset=workgroupUniformLoad(&wg_flag);
    if do_reset!=0u{
        var r_slope=number(0.0);var r_step2=number(0.0);
        for(var i=t;i<p.dim;i+=64u){let g=old_g(i);let v=negate_ff(multiply_ff(initial_h(i),g));vectors[i]=words(v);
            r_slope=add_ff(r_slope,multiply_ff(v,g));r_step2=add_ff(r_step2,square_ff(v));}
        wg_a[t]=words(r_slope);wg_b[t]=words(r_step2);
        workgroupBarrier();
        for(var s=32u;s>0u;s>>=1u){
            if t<s{
                wg_a[t]=words(add_ff(ff(wg_a[t]),ff(wg_a[t+s])));
                wg_b[t]=words(add_ff(ff(wg_b[t]),ff(wg_b[t+s])));
            }
            workgroupBarrier();
        }
    }
    if t==0u{
        var fin_slope=ff(wg_a[0]);
        let length=sqrt_ff(ff(wg_b[0]));
        if greater_ff(length,setting(1u)){
            let scale=divide_ff(setting(1u),length);
            wg_c[0]=words(scale);
            fin_slope=multiply_ff(fin_slope,scale);
            wg_flag=1u;
        }else{
            wg_flag=0u;
        }
        scalars[1]=words(fin_slope);scalars[2]=vec2<f32>(1.0,0.0);control[2]=0u;control[0]=0u;
    }
    let do_scale=workgroupUniformLoad(&wg_flag);
    if do_scale!=0u{
        let scale=ff(wg_c[0]);
        for(var i=t;i<p.dim;i+=64u){vectors[i]=words(multiply_ff(ff(vectors[i]),scale));}
    }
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
@compute @workgroup_size(64)
fn revgxtb_bfgs_decide_main(@builtin(local_invocation_id) lid:vec3<u32>){
    let t=lid.x;
    var valid=true;
    for(var i=t;i<p.full;i+=64u){valid=valid && finite_ff(ff(trial_g[i]));}
    wg_valid[t]=select(0u,1u,valid);
    workgroupBarrier();
    for(var s=32u;s>0u;s>>=1u){
        if t<s{wg_valid[t]=wg_valid[t]&wg_valid[t+s];}
        workgroupBarrier();
    }
    if t==0u{
        let ok=(wg_valid[0]!=0u) && finite_ff(ff(trial_energy[0])) && chart_status[0]==0u;
        let bound=add_ff(add_ff(ff(scalars[0]),multiply_ff(multiply_ff(setting(3u),ff(scalars[2])),ff(scalars[1]))),setting(4u));
        control[2]+=1u;
        if !ok || greater_ff(ff(trial_energy[0]),bound){
            scalars[2]=words(scale_ff(ff(scalars[2]),0.5));control[0]=select(0u,4u,control[2]>=18u);return;
        }
        control[0]=1u;
    }
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_secant_main(@builtin(local_invocation_id) lid:vec3<u32>){
    let t=lid.x;
    let enabled=control[0]==1u;
    var sy=number(0.0);var s2=sy;var y2=sy;var g2=sy;
    if enabled{
        for(var i=t;i<p.dim;i+=64u){
            let s=sub_ff(ff(trial_x[p.offset+i]),ff(accepted_x[p.offset+i]));let g=new_g(i);let y=sub_ff(g,old_g(i));
            vectors[p.dim+i]=words(s);vectors[2u*p.dim+i]=words(y);
            sy=add_ff(sy,multiply_ff(s,y));s2=add_ff(s2,square_ff(s));y2=add_ff(y2,square_ff(y));g2=add_ff(g2,square_ff(g));
        }
    }
    wg_a[t]=words(sy);wg_b[t]=words(s2);wg_c[t]=words(y2);wg_d[t]=words(g2);
    workgroupBarrier();
    for(var s=32u;s>0u;s>>=1u){
        if t<s{
            wg_a[t]=words(add_ff(ff(wg_a[t]),ff(wg_a[t+s])));
            wg_b[t]=words(add_ff(ff(wg_b[t]),ff(wg_b[t+s])));
            wg_c[t]=words(add_ff(ff(wg_c[t]),ff(wg_c[t+s])));
            wg_d[t]=words(add_ff(ff(wg_d[t]),ff(wg_d[t+s])));
        }
        workgroupBarrier();
    }
    if t==0u && enabled{
        let tot_sy=ff(wg_a[0]);
        let norm=sqrt_ff(ff(wg_d[0]));control[0]=select(1u,2u,greater_ff(setting(0u),norm));control[1]+=1u;
        control[3]=0u;scalars[3]=words(tot_sy);scalars[6]=words(norm);
        if finite_ff(tot_sy) && greater_ff(tot_sy,multiply_ff(setting(2u),multiply_ff(sqrt_ff(ff(wg_b[0])),sqrt_ff(ff(wg_c[0]))))){
            control[3]=1u;scalars[5]=words(divide_ff(number(1.0),tot_sy));
        }
    }
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_hy_main(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if i>=p.dim || control[0]!=1u || control[3]==0u{return;}var sum=number(0.0);
    for(var j=0u;j<p.dim;j+=1u){sum=add_ff(sum,multiply_ff(ff(inverse_h[i*p.dim+j]),ff(vectors[2u*p.dim+j])));}
    vectors[3u*p.dim+i]=words(sum);
}
@compute @workgroup_size(64)
fn revgxtb_bfgs_ctrl_main(@builtin(local_invocation_id) lid:vec3<u32>){
    let t=lid.x;
    let enabled=control[0]==1u && control[3]!=0u;
    var sum=number(0.0);
    if enabled{
        for(var i=t;i<p.dim;i+=64u){sum=add_ff(sum,multiply_ff(ff(vectors[2u*p.dim+i]),ff(vectors[3u*p.dim+i])));}
    }
    wg_a[t]=words(sum);
    workgroupBarrier();
    for(var s=32u;s>0u;s>>=1u){
        if t<s{wg_a[t]=words(add_ff(ff(wg_a[t]),ff(wg_a[t+s])));}
        workgroupBarrier();
    }
    if t==0u && enabled{
        let rho=ff(scalars[5]);scalars[4]=words(multiply_ff(add_ff(number(1.0),multiply_ff(rho,ff(wg_a[0]))),rho));
    }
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
