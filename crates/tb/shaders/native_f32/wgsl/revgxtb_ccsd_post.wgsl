// SPDX-License-Identifier: MPL-2.0
// Canonical direct WGSL source: revgxtb_ccsd_post.wgsl
// Formula owners: crates/tb-revgxtb/src/ccsd.rs::ccsd_t, rccsd_gamma1_unrelaxed,
// build_rccsd_rdm1 and wb97mv.rs::evaluate_subspace_ccsd_t.
// @include ../revgxtb/ccsd_params.wgslinc
// @include ../revgxtb/precision.wgslinc
@group(0) @binding(1) var<storage,read> eris:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> amps:array<vec2<f32>>;
// W_sym, U_sym, final spin-projected energy contribution.
@group(0) @binding(3) var<storage,read_write> triples:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read> triple_indices:array<vec4<u32>>;
@group(0) @binding(5) var<storage,read_write> state:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read_write> rdm_work:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read_write> rdm:array<vec2<f32>>;
// Higher-order native, external, triples, stretch, stretch amplitude threshold.
@group(0) @binding(8) var<storage,read> coefficients:array<vec2<f32>>;
fn t1(i:u32,a:u32)->FloatFloat{return ff(amps[i*p.v+a]);}
fn t2(i:u32,j:u32,a:u32,b:u32)->FloatFloat{return ff(amps[p.n1+((i*p.o+j)*p.v+a)*p.v+b]);}
fn fov(i:u32,a:u32)->FloatFloat{return ff(eris[p.fock+i*(p.o+p.v)+p.o+a]);}
fn ovov(i:u32,a:u32,j:u32,b:u32)->FloatFloat{return ff(eris[p.ovov+((i*p.v+a)*p.o+j)*p.v+b]);}
fn ovoo(i:u32,a:u32,j:u32,k:u32)->FloatFloat{return ff(eris[p.ovoo+((i*p.v+a)*p.o+j)*p.o+k]);}
fn ovvv(i:u32,a:u32,b:u32,c:u32)->FloatFloat{return ff(eris[p.ovvv+((i*p.v+a)*p.v+b)*p.v+c]);}
fn ep(i:u32)->FloatFloat{return ff(eris[p.eps+i]);}
fn total_triples()->u32{return p.v*(p.v+1u)*(p.v+2u)/6u*p.o*p.o*p.o;}
fn w(i:u32,j:u32,k:u32,a:u32,b:u32,c:u32)->FloatFloat{
    var sum=number(0.0);
    for(var e=0u;e<p.v;e+=1u){sum=add_ff(sum,multiply_ff(ovvv(i,a,e,b),t2(k,j,c,e)));}
    var occupied=number(0.0);
    for(var m=0u;m<p.o;m+=1u){occupied=add_ff(occupied,multiply_ff(ovoo(i,a,j,m),t2(m,k,b,c)));}
    return sub_ff(sum,occupied);
}
@compute @workgroup_size(64)
fn revgxtb_triples_build_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=linear_id(id);let len=total_triples();if q>=len{return;}
    if p.o<=1u || state[9].x!=0.0{triples[q]=vec2<f32>(0.0);triples[len+q]=vec2<f32>(0.0);return;}
    let o3=p.o*p.o*p.o;let t=q/o3;let ijk=q%o3;let k=ijk%p.o;let j=(ijk/p.o)%p.o;let i=ijk/(p.o*p.o);
    let abc=triple_indices[t];let a=abc.x;let b=abc.y;let c=abc.z;
    var ws=w(i,j,k,a,b,c);ws=add_ff(ws,w(i,k,j,a,c,b));ws=add_ff(ws,w(j,i,k,b,a,c));
    ws=add_ff(ws,w(j,k,i,b,c,a));ws=add_ff(ws,w(k,i,j,c,a,b));ws=add_ff(ws,w(k,j,i,c,b,a));
    var vs=add_ff(multiply_ff(ovov(i,a,j,b),t1(k,c)),multiply_ff(t2(i,j,a,b),fov(k,c)));
    vs=add_ff(vs,add_ff(multiply_ff(ovov(i,a,k,c),t1(j,b)),multiply_ff(t2(i,k,a,c),fov(j,b))));
    vs=add_ff(vs,add_ff(multiply_ff(ovov(j,b,k,c),t1(i,a)),multiply_ff(t2(j,k,b,c),fov(i,a))));
    triples[q]=words(ws);triples[len+q]=words(add_ff(ws,vs));
}
fn u(base:u32,i:u32,j:u32,k:u32)->FloatFloat{return ff(triples[base+(i*p.o+j)*p.o+k]);}
@compute @workgroup_size(64)
fn revgxtb_triples_contract_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=linear_id(id);let len=total_triples();if q>=len{return;}
    if p.o<=1u || state[9].x!=0.0{triples[2u*len+q]=vec2<f32>(0.0);return;}
    let o3=p.o*p.o*p.o;let t=q/o3;let ijk=q%o3;let k=ijk%p.o;let j=(ijk/p.o)%p.o;let i=ijk/(p.o*p.o);
    let abc=triple_indices[t];let base=len+t*o3;
    let even=add_ff(add_ff(scale_ff(u(base,i,j,k),4.0),u(base,j,k,i)),u(base,k,i,j));
    let odd=scale_ff(add_ff(add_ff(u(base,k,j,i),u(base,i,k,j)),u(base,j,i,k)),2.0);
    let eabc=add_ff(add_ff(ep(p.o+abc.x),ep(p.o+abc.y)),ep(p.o+abc.z));
    let denom=scale_ff(sub_ff(add_ff(add_ff(ep(i),ep(j)),ep(k)),eabc),f32(abc.w));
    triples[2u*len+q]=words(scale_ff(multiply_ff(ff(triples[q]),divide_ff(sub_ff(even,odd),denom)),2.0));
}
var<workgroup> parts:array<vec2<f32>,256>;
var<workgroup> mp2_parts:array<vec2<f32>,256>;
var<workgroup> stretch_parts:array<vec2<f32>,256>;
@compute @workgroup_size(256)
fn revgxtb_triples_reduce_main(@builtin(local_invocation_id) local:vec3<u32>){
    let lane=local.x;let len=total_triples();var sum=number(0.0);
    for(var q=lane;q<len;q+=256u){sum=add_ff(sum,ff(triples[2u*len+q]));}
    parts[lane]=words(sum);workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){if lane<stride{parts[lane]=words(add_ff(ff(parts[lane]),ff(parts[lane+stride])));}workgroupBarrier();}
    if lane==0u{state[6]=parts[0];if !finite_ff(ff(parts[0])){state[9]=vec2<f32>(2.0,0.0);}}
}
@compute @workgroup_size(256)
fn revgxtb_ccsd_correction_main(@builtin(local_invocation_id) local:vec3<u32>){
    let lane=local.x;var epp=number(0.0);var mp2=epp;var stretch=epp;
    for(var q=lane;q<p.n2;q+=256u){
        let b=q%p.v;let a=(q/p.v)%p.v;let j=(q/(p.v*p.v))%p.o;let i=q/(p.o*p.v*p.v);
        if a>=p.native_virtual || b>=p.native_virtual{continue;}
        let tau=add_ff(t2(i,j,a,b),multiply_ff(t1(i,a),t1(j,b)));
        let g=sub_ff(scale_ff(ovov(i,a,j,b),2.0),ovov(i,b,j,a));let pair=multiply_ff(tau,g);
        epp=add_ff(epp,pair);let denom=sub_ff(sub_ff(add_ff(ep(i),ep(j)),ep(p.o+a)),ep(p.o+b));
        mp2=add_ff(mp2,multiply_ff(divide_ff(ovov(i,a,j,b),denom),g));
        if i==j && a==b{let magnitude=abs_ff(t2(i,i,a,a));let threshold=ff(coefficients[4]);
            if greater_ff(magnitude,threshold){stretch=add_ff(stretch,multiply_ff(sub_ff(magnitude,threshold),pair));}}
    }
    parts[lane]=words(epp);mp2_parts[lane]=words(mp2);stretch_parts[lane]=words(stretch);workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){if lane<stride{
        parts[lane]=words(add_ff(ff(parts[lane]),ff(parts[lane+stride])));
        mp2_parts[lane]=words(add_ff(ff(mp2_parts[lane]),ff(mp2_parts[lane+stride])));
        stretch_parts[lane]=words(add_ff(ff(stretch_parts[lane]),ff(stretch_parts[lane+stride])));
    }workgroupBarrier();}
    if lane==0u{
        let native=sub_ff(ff(parts[0]),ff(mp2_parts[0]));let external_increment=sub_ff(sub_ff(ff(state[1]),ff(state[0])),native);
        let value=add_ff(add_ff(add_ff(multiply_ff(ff(coefficients[0]),native),multiply_ff(ff(coefficients[1]),external_increment)),
            multiply_ff(ff(coefficients[2]),ff(state[6]))),multiply_ff(ff(coefficients[3]),ff(stretch_parts[0])));
        state[7]=words(value);state[8]=words(external_increment);state[10]=parts[0];state[11]=mp2_parts[0];state[12]=stretch_parts[0];
        if !finite_ff(value){state[9]=vec2<f32>(3.0,0.0);}
    }
}
// Revgxtb's density correction uses modified amplitudes only for the unrelaxed RDM.
fn rt1(i:u32,a:u32)->FloatFloat{if a<p.native_virtual{return number(0.0);}return t1(i,a);}
fn rt2(i:u32,j:u32,a:u32,b:u32)->FloatFloat{
    let value=t2(i,j,a,b);if a<p.native_virtual && b<p.native_virtual{return divide_ff(value,number(f32(max(p.native_virtual,1u))));}return value;
}
fn theta(i:u32,j:u32,a:u32,b:u32)->FloatFloat{return sub_ff(scale_ff(rt2(i,j,a,b),2.0),rt2(i,j,b,a));}
@compute @workgroup_size(64)
fn revgxtb_rdm_inter_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=linear_id(id);
    if q<p.o*p.o{
        let i=q/p.o;let j=q%p.o;var xtv=number(0.0);var xt1=xtv;
        for(var e=0u;e<p.v;e+=1u){xtv=add_ff(xtv,multiply_ff(rt1(i,e),rt1(j,e)));}
        for(var n=0u;n<p.o;n+=1u){for(var e=0u;e<p.v;e+=1u){for(var f=0u;f<p.v;f+=1u){
            xt1=add_ff(xt1,multiply_ff(rt2(i,n,e,f),theta(j,n,e,f)));}}}
        rdm_work[p.foo+q]=words(xtv);rdm_work[p.loo+q]=words(xt1);
    }
    if q<p.v*p.v{
        let e=q/p.v;let a=q%p.v;var xt2=number(0.0);
        for(var m=0u;m<p.o;m+=1u){for(var n=0u;n<p.o;n+=1u){for(var f=0u;f<p.v;f+=1u){
            xt2=add_ff(xt2,multiply_ff(theta(m,n,e,f),rt2(m,n,a,f)));}}}
        rdm_work[p.fvv+q]=words(xt2);
    }
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_rdm_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=linear_id(id);let m=p.o+p.v;if q>=m*m{return;}let r=q/m;let c=q%m;var value=number(0.0);
    if r<p.o && c<p.o{
        value=negate_ff(add_ff(add_ff(ff(rdm_work[p.foo+c*p.o+r]),ff(rdm_work[p.loo+r*p.o+c])),
            add_ff(ff(rdm_work[p.foo+r*p.o+c]),ff(rdm_work[p.loo+c*p.o+r]))));
    }else if r>=p.o && c>=p.o{
        let a=r-p.o;let b=c-p.o;
        value=add_ff(ff(rdm_work[p.fvv+a*p.v+b]),ff(rdm_work[p.fvv+b*p.v+a]));
        for(var i=0u;i<p.o;i+=1u){value=add_ff(value,scale_ff(multiply_ff(rt1(i,a),rt1(i,b)),2.0));}
    }else{
        let i=min(r,c);let a=max(r,c)-p.o;value=scale_ff(rt1(i,a),2.0);
        for(var k=0u;k<p.o;k+=1u){
            value=sub_ff(value,multiply_ff(add_ff(ff(rdm_work[p.foo+i*p.o+k]),ff(rdm_work[p.loo+k*p.o+i])),rt1(k,a)));
            for(var e=0u;e<p.v;e+=1u){value=add_ff(value,multiply_ff(theta(i,k,a,e),rt1(k,e)));}
        }
        for(var e=0u;e<p.v;e+=1u){value=sub_ff(value,multiply_ff(rt1(i,e),ff(rdm_work[p.fvv+a*p.v+e])));}
    }
    rdm[q]=words(value);
}
