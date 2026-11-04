// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: revgxtb_vv10_resident.wgsl
// Formula owner: src/xtb/revgxtb/vv10.rs (PySCF _vv10nlc conventions).
// @include ../revgxtb/precision.wgslinc
// p = point count, tile count, full grid count, rounding mask.
@group(0) @binding(0) var<uniform> p: vec4<u32>;
@group(0) @binding(1) var<storage, read> moments: array<vec2<f32>>;
// Geometry: sorted x/y/z/weight rows, followed by tile lo/hi xyz rows.
@group(0) @binding(2) var<storage, read> geometry: array<vec2<f32>>;
// Topology: tile [first,last] pairs followed by sorted full-grid indices.
@group(0) @binding(3) var<storage, read> topology: array<u32>;
// Prepared rows: omega, kappa, weighted rho, dr, ds, rho (inactive rows are zero).
@group(0) @binding(4) var<storage, read_write> points: array<vec2<f32>>;
// Twelve words per tile, then the total active-point count.
@group(0) @binding(5) var<storage, read_write> tiles: array<vec2<f32>>;
// Unweighted exc, vrho, vsigma at full-grid indices; untouched indices stay zero.
@group(0) @binding(6) var<storage, read_write> output: array<vec2<f32>>;
// threshold, c, kfactor, beta, 4pi/3, 2pi/3, tolerance, safety.
@group(0) @binding(7) var<storage, read> settings: array<vec2<f32>>;
fn rounding_mask() -> u32 { return p.w; }
fn setting(i: u32) -> FloatFloat { return ff(settings[i]); }
fn point(i: u32, d: u32) -> FloatFloat { return ff(points[6u*i+d]); }
fn tile_value(i: u32, d: u32) -> FloatFloat { return ff(tiles[12u*i+d]); }
fn grid_index(i: u32) -> u32 { return topology[2u*p.y+i]; }
@compute @workgroup_size(64)
fn revgxtb_vv10_prepare_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i=id.x; if i>=p.x { return; }
    let g=grid_index(i); let rho=ff(moments[6u*g]);
    for (var d=0u; d<6u; d+=1u) { points[6u*i+d]=vec2<f32>(0.0); }
    if !greater_ff(rho,number(0.0)) || !greater_equal_ff(rho,setting(0u)) { return; }
    // Scaled sigma is shared with the semilocal kernel; physical sigma is needed here.
    let sigma=scale_ff(ff(moments[6u*g+4u]),5.42101086242752217e-20);
    let ratio=divide_ff(sigma,square_ff(rho));
    let gap=multiply_ff(setting(1u),square_ff(ratio));
    let omega=sqrt_ff(add_ff(gap,multiply_ff(setting(4u),rho)));
    let kappa=multiply_ff(setting(2u),sqrt_ff(cbrt_ff(rho)));
    let dr=divide_ff(sub_ff(multiply_ff(setting(5u),rho),scale_ff(gap,2.0)),omega);
    let ds=divide_ff(multiply_ff(setting(1u),sigma),multiply_ff(multiply_ff(square_ff(rho),rho),omega));
    points[6u*i]=words(omega); points[6u*i+1u]=words(kappa);
    points[6u*i+2u]=words(multiply_ff(ff(geometry[4u*i+3u]),rho));
    points[6u*i+3u]=words(dr); points[6u*i+4u]=words(ds); points[6u*i+5u]=words(rho);
}
@compute @workgroup_size(64)
fn revgxtb_vv10_tiles_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t=id.x; if t>=p.y { return; }
    var omin=number(3.402823466e38); var kmin=omin;
    var kmax=number(0.0); var weight=kmax; var dr=kmax; var ds=kmax; var count=0u;
    for (var i=topology[2u*t]; i<topology[2u*t+1u]; i+=1u) {
        if !greater_ff(point(i,0u),number(0.0)) { continue; }
        count+=1u;
        if greater_ff(omin,point(i,0u)) { omin=point(i,0u); }
        if greater_ff(kmin,point(i,1u)) { kmin=point(i,1u); }
        kmax=max_ff(kmax,point(i,1u)); weight=add_ff(weight,abs_ff(point(i,2u)));
        dr=max_ff(dr,abs_ff(point(i,3u))); ds=max_ff(ds,abs_ff(point(i,4u)));
    }
    tiles[12u*t]=words(omin); tiles[12u*t+1u]=words(kmin); tiles[12u*t+2u]=words(kmax);
    tiles[12u*t+3u]=words(weight); tiles[12u*t+4u]=words(dr); tiles[12u*t+5u]=words(ds);
    tiles[12u*t+6u]=words(number(f32(count)));
}
var<workgroup> wg_count: array<vec2<f32>, 64>;
@compute @workgroup_size(64)
fn revgxtb_vv10_count_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane=local.x; var count=number(0.0);
    for (var t=lane;t<p.y;t+=64u) { count=add_ff(count,tile_value(t,6u)); }
    wg_count[lane]=words(count);
    workgroupBarrier();
    for (var s=32u;s>0u;s>>=1u) {
        if lane<s { wg_count[lane]=words(add_ff(ff(wg_count[lane]),ff(wg_count[lane+s]))); }
        workgroupBarrier();
    }
    if lane==0u { tiles[12u*p.y]=wg_count[0]; }
}
struct Bound { exc: FloatFloat, rho: FloatFloat, sigma: FloatFloat, }
fn distance_squared(a: u32,b: u32) -> FloatFloat {
    var r2=number(0.0);
    for (var d=0u;d<3u;d+=1u) {
        let alo=ff(geometry[4u*p.x+6u*a+d]); let ahi=ff(geometry[4u*p.x+6u*a+3u+d]);
        let blo=ff(geometry[4u*p.x+6u*b+d]); let bhi=ff(geometry[4u*p.x+6u*b+3u+d]);
        let delta=max_ff(number(0.0),max_ff(sub_ff(alo,bhi),sub_ff(blo,ahi)));
        r2=add_ff(r2,square_ff(delta));
    }
    return r2;
}
fn bound(a: u32,b: u32,r2: FloatFloat) -> Bound {
    let g=add_ff(multiply_ff(tile_value(a,0u),r2),tile_value(a,1u));
    let gp=add_ff(multiply_ff(tile_value(b,0u),r2),tile_value(b,1u));
    let gt=add_ff(g,gp);
    let invg=divide_ff(number(1.0),g); let invt=divide_ff(number(1.0),gt);
    let f=multiply_ff(multiply_ff(multiply_ff(tile_value(b,3u),invg),divide_ff(number(1.0),gp)),invt);
    let u=multiply_ff(f,add_ff(invg,invt));
    let w=multiply_ff(f,add_ff(divide_ff(number(1.0),tile_value(a,0u)),divide_ff(number(1.0),add_ff(tile_value(a,0u),tile_value(b,0u)))));
    return Bound(multiply_ff(setting(7u),scale_ff(f,0.75)),
        multiply_ff(setting(7u),scale_ff(add_ff(add_ff(f,divide_ff(multiply_ff(u,tile_value(a,2u)),number(6.0))),multiply_ff(w,tile_value(a,4u))),1.5)),
        multiply_ff(setting(7u),scale_ff(multiply_ff(w,tile_value(a,5u)),1.5)));
}
fn within(b: Bound,budget: FloatFloat) -> bool {
    return greater_equal_ff(budget,b.exc) && greater_equal_ff(budget,b.rho) && greater_equal_ff(budget,b.sigma);
}
var<workgroup> source_points: array<vec2<f32>,192>;
var<workgroup> retained_pair: u32;
@compute @workgroup_size(32)
fn revgxtb_vv10_res_main(@builtin(workgroup_id) group: vec3<u32>,@builtin(local_invocation_id) local: vec3<u32>) {
    let a=group.x; let lane=local.x;
    let first=topology[2u*a]; let last=topology[2u*a+1u]; let i=first+lane;
    var has_point=false; var omega=number(0.0); var kappa=omega; var pos: array<FloatFloat,3>;
    if i<last {
        omega=point(i,0u); kappa=point(i,1u); has_point=greater_ff(omega,number(0.0));
        for (var d=0u;d<3u;d+=1u) { pos[d]=ff(geometry[4u*i+d]); }
    }
    var f=number(0.0); var u=f; var w=f; var error=Bound(f,f,f); var omitted=f;
    let total=ff(tiles[12u*p.y]);
    for (var b=0u;b<p.y;b+=1u) {
        if lane==0u {
            retained_pair=0u;
            if greater_ff(tile_value(a,6u),number(0.0)) && greater_ff(tile_value(b,6u),number(0.0)) {
                retained_pair=1u;
                if greater_ff(setting(6u),number(0.0)) {
                    let r2=distance_squared(a,b); let ab=bound(a,b,r2); let ba=bound(b,a,r2);
                    let budget_ab=divide_ff(multiply_ff(setting(6u),tile_value(b,6u)),total);
                    let budget_ba=divide_ff(multiply_ff(setting(6u),tile_value(a,6u)),total);
                    if within(ab,budget_ab) && within(ba,budget_ba) {
                        retained_pair=0u;
                        error.exc=add_ff(error.exc,ab.exc); error.rho=add_ff(error.rho,ab.rho); error.sigma=add_ff(error.sigma,ab.sigma);
                        omitted=add_ff(omitted,multiply_ff(tile_value(a,6u),tile_value(b,6u)));
                    }
                }
            }
        }
        let keep=workgroupUniformLoad(&retained_pair);
        if keep!=0u {
            let bfirst=topology[2u*b]; let blast=topology[2u*b+1u];
            if bfirst+lane<blast {
                let j=bfirst+lane;
                for (var d=0u;d<3u;d+=1u) { source_points[6u*lane+d]=geometry[4u*j+d]; }
                source_points[6u*lane+3u]=points[6u*j]; source_points[6u*lane+4u]=points[6u*j+1u]; source_points[6u*lane+5u]=points[6u*j+2u];
            }
            workgroupBarrier();
            if has_point {
                for (var j=0u;j<blast-bfirst;j+=1u) {
                    let other_omega=ff(source_points[6u*j+3u]);
                    if !greater_ff(other_omega,number(0.0)) { continue; }
                    var r2=number(0.0);
                    for (var d=0u;d<3u;d+=1u) { r2=add_ff(r2,square_ff(sub_ff(ff(source_points[6u*j+d]),pos[d]))); }
                    let g=add_ff(multiply_ff(omega,r2),kappa);
                    let gp=add_ff(multiply_ff(other_omega,r2),ff(source_points[6u*j+4u]));
                    // r=1/(g*gp*(g+gp)); derivative=term*r*gp*(2*g+gp).
                    // Normalize by an exact binary scale before forming the cubic
                    // denominator, preserving the range of the original reciprocals.
                    let exponent=i32((bitcast<u32>(max(g.hi,gp.hi))>>23u)&255u)-127;
                    let scale=power_two(-exponent);
                    let gs=scale_ff(g,scale); let ps=scale_ff(gp,scale); let hs=add_ff(gs,ps);
                    let inv=divide_ff(number(1.0),multiply_ff(multiply_ff(gs,ps),hs));
                    let scaled=multiply_ff(ff(source_points[6u*j+5u]),inv);
                    let term=scale_ff(scale_ff(scale_ff(scaled,scale),scale),scale);
                    let derivative=scale_ff(multiply_ff(multiply_ff(multiply_ff(term,inv),ps),add_ff(gs,hs)),scale);
                    f=add_ff(f,term); u=add_ff(u,derivative); w=add_ff(w,multiply_ff(derivative,r2));
                }
            }
            workgroupBarrier();
        }
    }
    if i<last {
        let g=grid_index(i); var exc=number(0.0); var vrho=exc; var vsigma=exc;
        if has_point {
            exc=sub_ff(setting(3u),scale_ff(f,0.75));
            vrho=add_ff(sub_ff(setting(3u),scale_ff(f,1.5)),scale_ff(add_ff(divide_ff(multiply_ff(u,kappa),number(6.0)),multiply_ff(w,point(i,3u))),1.5));
            vsigma=scale_ff(multiply_ff(w,point(i,4u)),1.5);
        }
        output[3u*g]=words(exc); output[3u*g+1u]=words(vrho); output[3u*g+2u]=words(vsigma);
    }
    if lane==0u {
        tiles[12u*a+8u]=words(error.exc); tiles[12u*a+9u]=words(error.rho);
        tiles[12u*a+10u]=words(error.sigma); tiles[12u*a+11u]=words(omitted);
    }
}
