// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: wgxtb_matched.wgsl
// Formula owners: wb97mv.rs::prepare_retained, evaluate_with_retained,
// apply_ccsd_t_correction. All electronic products are evaluated on device.
// @include ../wgxtb/precision.wgslinc
struct Shape { n:u32, native:u32, o:u32, q:u32, fragments:u32, fragment:u32, periodic:u32, rounding:u32, }
@group(0) @binding(0) var<uniform> p:Shape;
@group(0) @binding(1) var<storage,read> a:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> b:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read> d:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read> e:array<vec2<f32>>;
// Native energy; unrelaxed density scale.
@group(0) @binding(5) var<storage,read> constants:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read_write> out:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read_write> spectra:array<vec2<f32>>;
@group(0) @binding(8) var<storage,read_write> aux:array<vec2<f32>>;
@group(0) @binding(9) var<storage,read_write> diagonal:array<vec2<f32>>;
fn rounding_mask()->u32{return p.rounding;}
// a = column-major native C0, b = column-major native Cocc, d = native F.
@compute @workgroup_size(64)
fn wgxtb_matched_native_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;
    if k<p.native*p.o {
        let mo=k/p.o;let i=k%p.o;var sum=number(0.0);
        for(var mu=0u;mu<p.native;mu+=1u){var fc=number(0.0);
            for(var nu=0u;nu<p.native;nu+=1u){fc=add_ff(fc,multiply_ff(ff(d[mu*p.native+nu]),ff(b[i*p.native+nu])));}
            sum=add_ff(sum,multiply_ff(ff(a[mo*p.native+mu]),fc));
        }out[k]=words(sum);
    }
    if k<p.native {
        var sum=number(0.0);
        for(var mu=0u;mu<p.native;mu+=1u){var fc=number(0.0);
            for(var nu=0u;nu<p.native;nu+=1u){fc=add_ff(fc,multiply_ff(ff(d[mu*p.native+nu]),ff(a[k*p.native+nu])));}
            sum=add_ff(sum,multiply_ff(ff(a[k*p.native+mu]),fc));
        }spectra[k]=words(sum);
    }
    if k<p.native*p.native {
        let mu=k/p.native;let nu=k%p.native;var sum=number(0.0);
        for(var i=0u;i<p.o;i+=1u){sum=add_ff(sum,multiply_ff(ff(b[i*p.native+mu]),ff(b[i*p.native+nu])));}
        aux[k]=words(scale_ff(sum,2.0));
    }
}
// a = complete frame, b = reference occupied, d = reference FC, e = reference 1e/2e F.
@compute @workgroup_size(64)
fn wgxtb_matched_reference_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;
    if k<p.native*p.o {
        let mo=k/p.o;let i=k%p.o;var sum=number(0.0);
        for(var mu=0u;mu<p.n;mu+=1u){sum=add_ff(sum,multiply_ff(ff(a[mo*p.n+mu]),ff(d[i*p.n+mu])));}
        out[k]=words(sub_ff(ff(out[k]),sum));
    }
    if k<p.o {
        var sum=number(0.0);for(var mu=0u;mu<p.n;mu+=1u){sum=add_ff(sum,multiply_ff(ff(b[k*p.n+mu]),ff(d[k*p.n+mu])));}
        spectra[p.native+k]=words(sum);
    }
    if k<p.q {
        var sum=number(0.0);let base=(p.native+k)*p.n;
        for(var mu=0u;mu<p.n;mu+=1u){var fc=number(0.0);
            for(var nu=0u;nu<p.n;nu+=1u){fc=add_ff(fc,multiply_ff(ff(e[mu*p.n+nu]),ff(a[base+nu])));}
            sum=add_ff(sum,multiply_ff(ff(a[base+mu]),fc));
        }spectra[p.native+p.o+k]=words(sum);
    }
    if k<(p.o+p.q)*p.n {
        if k<p.o*p.n{aux[k]=b[k];}else{aux[k]=a[(p.native-p.o)*p.n+k];}
    }
}
@compute @workgroup_size(64)
fn wgxtb_matched_diagonal_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;let vp=p.native-p.o;let retained=p.o*vp;
    if k<retained {let i=k/vp;let v=p.o+k%vp;
        diagonal[k]=words(max_ff(scale_ff(sub_ff(ff(spectra[v]),ff(spectra[i])),4.0),number(0.5)));
    }else if k<retained+p.o*p.q {let q=k-retained;let i=q/p.q;let v=q%p.q;
        diagonal[k]=words(max_ff(scale_ff(sub_ff(ff(spectra[p.native+p.o+v]),ff(spectra[p.native+i])),4.0),number(select(0.5,4.5,p.periodic!=0u))));
    }
}
// a = frame0^T FC, b = q chart, d = native-minus-reference projection.
@compute @workgroup_size(64)
fn wgxtb_matched_retained_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;if k>=p.native*p.o{return;}let row=k/p.o;let i=k%p.o;var sum=number(0.0);
    for(var j=0u;j<p.o;j+=1u){sum=add_ff(sum,multiply_ff(ff(a[row*p.o+j]),ff(b[i*p.o+j])));}
    out[k]=words(add_ff(sum,ff(d[k])));
}
var<workgroup> wg_zero:array<u32,64>;
// a = full physical energies, b = reference energies, d = external coordinates.
@compute @workgroup_size(64)
fn wgxtb_matched_energy_main(@builtin(local_invocation_id) lid:vec3<u32>){
    let t=lid.x;
    var zero=true;for(var i=t;i<p.o*p.q;i+=64u){zero=zero && all(d[i]==vec2<f32>(0.0));}
    wg_zero[t]=select(0u,1u,zero);
    workgroupBarrier();
    for(var s=32u;s>0u;s>>=1u){
        if t<s{wg_zero[t]=wg_zero[t]&wg_zero[t+s];}
        workgroupBarrier();
    }
    if t==0u{
        var increment=sub_ff(ff(a[0]),ff(b[0]));if wg_zero[0]!=0u{increment=number(0.0);}
        out[0]=words(add_ff(add_ff(ff(constants[0]),increment),ff(a[1])));
        out[1]=constants[0];out[2]=words(increment);out[3]=a[1];
    }
}
// a = fragment AO correction. out starts as the uncorrected full density.
@compute @workgroup_size(64)
fn wgxtb_cc_density_main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x;if k>=p.n*p.n{return;}
    out[k]=words(add_ff(ff(out[k]),multiply_ff(ff(constants[1]),ff(a[k]))));
}
// a = fragment CC state. Keep the six-word terminal record layout.
// The three unused dipole slots are zero; correlation increments add by fragment.
@compute @workgroup_size(1)
fn wgxtb_cc_fragment_main(){
    let base=6u*p.fragment;
    out[base]=a[7];out[base+1u]=words(abs_ff(ff(a[8])));out[base+5u]=a[9];
    out[base+2u]=vec2<f32>(0.0);out[base+3u]=vec2<f32>(0.0);out[base+4u]=vec2<f32>(0.0);
}
// a = fragment results; out = [total, native, external increment, probe].
// Connected fragment correlation is additive. The matched parent handles
// interfragment interactions; no distance-independent pair term is added.
@compute @workgroup_size(1)
fn wgxtb_cc_finalize_main(){
    var correction=number(0.0);
    for(var i=0u;i<p.fragments;i+=1u){correction=add_ff(correction,ff(a[6u*i]));}
    out[0]=words(add_ff(ff(out[0]),correction));out[2]=words(add_ff(ff(out[2]),correction));
}
