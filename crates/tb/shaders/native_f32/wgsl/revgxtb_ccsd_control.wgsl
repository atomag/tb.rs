// SPDX-License-Identifier: MPL-2.0
// Canonical direct WGSL source: revgxtb_ccsd_control.wgsl
// Formula owners: crates/tb-revgxtb/src/ccsd.rs::CcDiis, kernel_with_guess, amplitudes_to_vector.
// @include ../revgxtb/ccsd_params.wgslinc
// @include ../revgxtb/precision.wgslinc
@group(0) @binding(1) var<storage,read> eris:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> amps:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read> next:array<vec2<f32>>;
// Damped vector, squared raw residual, previous DIIS output.
@group(0) @binding(4) var<storage,read_write> vectors:array<vec2<f32>>;
// capacity vectors followed by capacity error vectors.
@group(0) @binding(5) var<storage,read_write> history:array<vec2<f32>>;
// [valid, coefficients ...], then row-major Gram with stride 9 at offset 16.
@group(0) @binding(6) var<storage,read_write> diis:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read_write> state:array<vec2<f32>>;
@group(0) @binding(8) var<storage,read> mapping:array<vec2<u32>>;
fn stopped()->bool{return state[4].x!=0.0 || state[9].x!=0.0;}
fn t1(i:u32,a:u32)->FloatFloat{return ff(amps[i*p.v+a]);}
fn t2(i:u32,j:u32,a:u32,b:u32)->FloatFloat{return ff(amps[p.n1+((i*p.o+j)*p.v+a)*p.v+b]);}
fn ovov(i:u32,a:u32,j:u32,b:u32)->FloatFloat{return ff(eris[p.ovov+((i*p.v+a)*p.o+j)*p.v+b]);}
@compute @workgroup_size(64)
fn revgxtb_ccsd_damp_main(@builtin(global_invocation_id) id:vec3<u32>){
    if stopped(){return;}let q=linear_id(id);if q>=p.nvec{return;}
    let ix=mapping[q].x;let old=ff(amps[ix]);let raw=ff(next[ix]);let delta=sub_ff(raw,old);
    var value=raw;
    if greater_ff(number(1.0),ff(p.alpha)){
        value=add_ff(multiply_ff(sub_ff(number(1.0),ff(p.alpha)),old),multiply_ff(ff(p.alpha),raw));
    }
    vectors[q]=words(value);vectors[p.nvec+q]=words(square_ff(delta));
    if (p.mode&1u)!=0u && p.history>0u {
        history[p.slot*p.nvec+q]=words(value);
        history[(p.capacity+p.slot)*p.nvec+q]=words(sub_ff(value,ff(vectors[2u*p.nvec+q])));
    }
}
@compute @workgroup_size(64)
fn revgxtb_diis_gram_main(@builtin(global_invocation_id) id:vec3<u32>){
    if stopped(){return;}let q=linear_id(id);let dim=p.history+1u;if q>=dim*dim{return;}
    let r=q/dim;let c=q%dim;var value=number(0.0);
    if r==0u || c==0u {if r!=c {value=number(1.0);}}
    else {
        for(var i=0u;i<p.nvec;i+=1u){
            value=add_ff(value,multiply_ff(ff(history[(p.capacity+r-1u)*p.nvec+i]),ff(history[(p.capacity+c-1u)*p.nvec+i])));
        }
    }
    diis[16u+9u*r+c]=words(value);
}
var<workgroup> diis_h:array<vec2<f32>,81>;
var<workgroup> diis_v:array<vec2<f32>,81>;
@compute @workgroup_size(1)
fn revgxtb_diis_solve_main(){
    if stopped(){return;}diis[0]=vec2<f32>(0.0);let dim=p.history+1u;
    if p.history==0u{return;}
    var max_diag=number(0.0);
    for(var r=1u;r<dim;r+=1u){max_diag=max_ff(max_diag,abs_ff(ff(diis[16u+9u*r+r])));}
    if max_diag.hi==0.0{return;}
    for(var idx=0u;idx<81u;idx+=1u){diis_h[idx]=vec2<f32>(0.0);diis_v[idx]=vec2<f32>(0.0);}
    // Orthogonal Helmert transform isolates the unit constraint from the small
    // error Gram. This avoids subtracting order-one entries to recover tiny modes.
    // v starts as that exact basis and ends as eigenvectors in the original basis.
    diis_v[0]=words(number(1.0));let root_n=sqrt_ff(number(f32(p.history)));
    for(var r=1u;r<dim;r+=1u){diis_v[9u*r+1u]=words(divide_ff(number(1.0),root_n));}
    for(var k=1u;k<p.history;k+=1u){
        let inv=divide_ff(number(1.0),sqrt_ff(number(f32(k*(k+1u)))));
        for(var r=1u;r<=k;r+=1u){diis_v[9u*r+k+1u]=words(inv);}
        diis_v[9u*(k+1u)+k+1u]=words(scale_ff(inv,-f32(k)));
    }
    diis_h[1]=words(root_n);diis_h[9]=words(root_n);
    for(var a=1u;a<dim;a+=1u){for(var b=a;b<dim;b+=1u){
        var value=number(0.0);
        for(var r=1u;r<dim;r+=1u){for(var c=1u;c<dim;c+=1u){
            value=add_ff(value,multiply_ff(multiply_ff(ff(diis_v[9u*r+a]),ff(diis[16u+9u*r+c])),ff(diis_v[9u*c+b])));
        }}
        diis_h[9u*a+b]=words(value);diis_h[9u*b+a]=words(value);
    }}
    // Cyclic Jacobi diagonalization of the small symmetric augmented DIIS Gram.
    // Match CcDiis's absolute 1e-14 eigenvalue truncation without a denominator floor.
    for(var sweep=0u;sweep<64u;sweep+=1u){
        var largest=0.0;
        for(var a=0u;a<dim;a+=1u){for(var b=a+1u;b<dim;b+=1u){
            let off=ff(diis_h[9u*a+b]);largest=max(largest,abs(off.hi));
            if abs(off.hi)<1e-28{continue;}
            let haa=ff(diis_h[9u*a+a]);let hbb=ff(diis_h[9u*b+b]);
            let difference=sub_ff(hbb,haa);
            let root=sqrt_ff(add_ff(square_ff(difference),scale_ff(square_ff(off),4.0)));
            var t=number(1.0);
            if difference.hi!=0.0 || difference.lo!=0.0 {
                var signed_root=root;if difference.hi<0.0 || (difference.hi==0.0 && difference.lo<0.0){signed_root=negate_ff(root);}
                t=divide_ff(scale_ff(off,2.0),add_ff(difference,signed_root));
            }
            let cosine=divide_ff(number(1.0),sqrt_ff(add_ff(number(1.0),square_ff(t))));
            let sine=multiply_ff(t,cosine);
            diis_h[9u*a+a]=words(sub_ff(haa,multiply_ff(t,off)));
            diis_h[9u*b+b]=words(add_ff(hbb,multiply_ff(t,off)));
            diis_h[9u*a+b]=vec2<f32>(0.0);diis_h[9u*b+a]=vec2<f32>(0.0);
            for(var k=0u;k<dim;k+=1u){
                if k!=a && k!=b {
                    let ka=ff(diis_h[9u*k+a]);let kb=ff(diis_h[9u*k+b]);
                    let x=sub_ff(multiply_ff(cosine,ka),multiply_ff(sine,kb));
                    let y=add_ff(multiply_ff(sine,ka),multiply_ff(cosine,kb));
                    diis_h[9u*k+a]=words(x);diis_h[9u*a+k]=words(x);diis_h[9u*k+b]=words(y);diis_h[9u*b+k]=words(y);
                }
                let va=ff(diis_v[9u*k+a]);let vb=ff(diis_v[9u*k+b]);
                diis_v[9u*k+a]=words(sub_ff(multiply_ff(cosine,va),multiply_ff(sine,vb)));
                diis_v[9u*k+b]=words(add_ff(multiply_ff(sine,va),multiply_ff(cosine,vb)));
            }
        }}
        if largest<1e-27{break;}
    }
    var kept=0u;
    for(var k=1u;k<dim;k+=1u){
        var coefficient=number(0.0);
        for(var m=0u;m<dim;m+=1u){
            let eigenvalue=ff(diis_h[9u*m+m]);
            if greater_equal_ff(abs_ff(eigenvalue),FloatFloat(9.9999998245167004e-15,1.7548329954638095e-22)){
                kept+=1u;coefficient=add_ff(coefficient,multiply_ff(ff(diis_v[9u*k+m]),divide_ff(ff(diis_v[m]),eigenvalue)));
            }
        }
        if !finite_ff(coefficient){return;}diis[k]=words(coefficient);
    }
    if kept>0u{diis[0]=vec2<f32>(1.0,0.0);}
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_extrapolate_main(@builtin(global_invocation_id) id:vec3<u32>){
    if stopped(){return;}let q=linear_id(id);if q>=p.nvec{return;}
    var value=ff(vectors[q]);
    if (p.mode&1u)!=0u && p.history>0u && diis[0].x!=0.0 {
        value=number(0.0);
        for(var j=0u;j<p.history;j+=1u){value=add_ff(value,multiply_ff(ff(diis[j+1u]),ff(history[j*p.nvec+q])));}
    }
    vectors[2u*p.nvec+q]=words(value);
    amps[mapping[q].x]=words(value);if mapping[q].y!=mapping[q].x{amps[mapping[q].y]=words(value);}
}
var<workgroup> energy_parts:array<vec2<f32>,256>;
var<workgroup> mp2_parts:array<vec2<f32>,256>;
var<workgroup> norm_parts:array<vec2<f32>,256>;
@compute @workgroup_size(256)
fn revgxtb_ccsd_energy_main(@builtin(local_invocation_id) local:vec3<u32>){
    let lane=local.x;var energy=number(0.0);var mp2=energy;var norm2=energy;
    for(var q=lane;q<p.n1;q+=256u){let i=q/p.v;let a=q%p.v;
        energy=add_ff(energy,scale_ff(multiply_ff(ff(eris[p.fock+i*(p.o+p.v)+p.o+a]),t1(i,a)),2.0));}
    for(var q=lane;q<p.n2;q+=256u){let b=q%p.v;let a=(q/p.v)%p.v;let j=(q/(p.v*p.v))%p.o;let i=q/(p.o*p.v*p.v);
        let spin=sub_ff(scale_ff(ovov(i,a,j,b),2.0),ovov(i,b,j,a));
        let t=t2(i,j,a,b);energy=add_ff(energy,multiply_ff(add_ff(t,multiply_ff(t1(i,a),t1(j,b))),spin));
        mp2=add_ff(mp2,multiply_ff(t,spin));}
    if p.cycle>0u{for(var q=lane;q<p.nvec;q+=256u){norm2=add_ff(norm2,ff(vectors[p.nvec+q]));}}
    energy_parts[lane]=words(energy);mp2_parts[lane]=words(mp2);norm_parts[lane]=words(norm2);workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){if lane<stride{
        energy_parts[lane]=words(add_ff(ff(energy_parts[lane]),ff(energy_parts[lane+stride])));
        mp2_parts[lane]=words(add_ff(ff(mp2_parts[lane]),ff(mp2_parts[lane+stride])));
        norm_parts[lane]=words(add_ff(ff(norm_parts[lane]),ff(norm_parts[lane+stride])));
    }workgroupBarrier();}
    if lane==0u && !stopped(){
        let e=ff(energy_parts[0]);let norm=sqrt_ff(ff(norm_parts[0]));
        if !finite_ff(e) || !finite_ff(norm){state[9]=vec2<f32>(1.0,0.0);return;}
        if p.cycle==0u{
            state[0]=mp2_parts[0];state[1]=words(e);state[2]=vec2<f32>(0.0);state[3]=vec2<f32>(0.0);
        }else{
            let delta=abs_ff(sub_ff(e,ff(state[1])));state[1]=words(e);state[2]=words(norm);state[3]=words(delta);state[5]=words(number(f32(p.cycle)));
            if greater_ff(ff(p.energy_tol),delta) && greater_ff(ff(p.norm_tol),norm){state[4]=vec2<f32>(1.0,0.0);}
        }
    }
}
