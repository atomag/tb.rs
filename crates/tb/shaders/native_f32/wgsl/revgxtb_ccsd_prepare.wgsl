// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: revgxtb_ccsd_prepare.wgsl
// Formula owner: wb97mv.rs::evaluate_subspace_ccsd_t and transform_packed_ao_eri_blocks.
// @include ../revgxtb/ccsd_params.wgslinc
// @include ../revgxtb/precision.wgslinc
// nocc-full, native-AO/MO count, external count, fragment occupied count;
// candidate count, active external count, periodic normalization, unused.
@group(0) @binding(13) var<uniform> shape:array<vec4<u32>,2>;
@group(0) @binding(1) var<storage,read> frame:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> reference_occ:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read> full_occ:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read> rotation:array<vec2<f32>>;
// Native orbital energies, physical occupied energies, physical external energies.
@group(0) @binding(5) var<storage,read> spectra:array<vec2<f32>>;
// Full fragment occupied indices, selected native-virtual indices, candidate external indices.
@group(0) @binding(6) var<storage,read> topology:array<u32>;
@group(0) @binding(7) var<storage,read_write> selected:array<u32>;
@group(0) @binding(8) var<storage,read_write> mo:array<vec2<f32>>;
@group(0) @binding(9) var<storage,read_write> products:array<vec2<f32>>;
@group(0) @binding(10) var<storage,read> mo_eri:array<vec2<f32>>;
@group(0) @binding(11) var<storage,read_write> eris:array<vec2<f32>>;
fn npair(n:u32)->u32{return n*(n+1u)/2u;}
fn pair(i:u32,j:u32)->u32{let a=max(i,j);return a*(a+1u)/2u+min(i,j);}
fn unpair(q:u32)->vec2<u32>{
    var i=u32(floor((sqrt(f32(8u*q+1u))-1.0)*0.5));
    if i*(i+1u)/2u>q{i-=1u;}if (i+1u)*(i+2u)/2u<=q{i+=1u;}
    return vec2<u32>(i,q-i*(i+1u)/2u);
}
fn integral(i:u32,j:u32,k:u32,l:u32)->FloatFloat{return ff(mo_eri[pair(i,j)*npair(p.o+p.v)+pair(k,l)]);}
@compute @workgroup_size(1)
fn revgxtb_ccsd_select_main(){
    let count=shape[1].x;let kept=shape[1].y;let nfrag=shape[0].w;
    if count<=kept{for(var j=0u;j<kept;j+=1u){selected[j]=topology[nfrag+p.native_virtual+j];}return;}
    var indices:array<u32,10>;var scores:array<FloatFloat,10>;var used=0u;
    let homo=topology[nfrag-1u];let eh=ff(spectra[shape[0].y+homo]);
    for(var q=0u;q<count;q+=1u){
        let a=topology[nfrag+p.native_virtual+q];var value=number(0.0);
        for(var j=0u;j<nfrag;j+=1u){let i=topology[j];value=add_ff(value,square_ff(ff(rotation[i*shape[0].z+a])));}
        let gap=max_ff(sub_ff(ff(spectra[shape[0].y+shape[0].x+a]),eh),number(0.5));
        value=add_ff(value,divide_ff(FloatFloat(9.9999999747524271e-7,2.5247572468697606e-15),gap));
        var slot=used;
        for(var j=0u;j<used;j+=1u){if greater_ff(value,scores[j]){slot=j;break;}}
        if slot<kept{
            var end=min(used,kept-1u);loop{if end<=slot{break;}indices[end]=indices[end-1u];scores[end]=scores[end-1u];end-=1u;}
            indices[slot]=a;scores[slot]=value;used=min(used+1u,kept);
        }
    }
    for(var i=1u;i<kept;i+=1u){let value=indices[i];var j=i;loop{if j==0u || indices[j-1u]<=value{break;}indices[j]=indices[j-1u];j-=1u;}indices[j]=value;}
    for(var j=0u;j<kept;j+=1u){selected[j]=indices[j];}
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_orbitals_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=linear_id(id);let m=p.o+p.v;if q>=p.nao*m{return;}let row=q/m;let col=q%m;var value=number(0.0);
    if col<p.o{let src=topology[shape[0].w-p.o+col];value=ff(full_occ[src*p.nao+row]);}
    else if col<p.o+p.native_virtual{let src=shape[0].x+topology[shape[0].w+col-p.o];value=ff(frame[src*p.nao+row]);}
    else{
        let a=selected[col-p.o-p.native_virtual];value=ff(frame[(shape[0].y+a)*p.nao+row]);
        // Exact identity for the full virtual Cayley columns:
        // Cq = frame_q - 0.5*(C_full_occ+C_ref_occ)*B^T.
        var correction=number(0.0);
        for(var i=0u;i<shape[0].x;i+=1u){correction=add_ff(correction,multiply_ff(add_ff(ff(full_occ[i*p.nao+row]),ff(reference_occ[i*p.nao+row])),ff(rotation[i*shape[0].z+a])));}
        value=sub_ff(value,scale_ff(correction,0.5));
    }
    mo[q]=words(value);
}
var<workgroup> norm_parts:array<vec2<f32>,64>;
@compute @workgroup_size(64)
fn revgxtb_ccsd_normalize_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>){
    let col=group.x;let lane=local.x;let m=p.o+p.v;var sum=number(0.0);
    for(var row=lane;row<p.nao;row+=64u){sum=add_ff(sum,square_ff(ff(mo[row*m+col])));}
    norm_parts[lane]=words(sum);workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u){if lane<stride{norm_parts[lane]=words(add_ff(ff(norm_parts[lane]),ff(norm_parts[lane+stride])));}workgroupBarrier();}
    let norm=ff(norm_parts[0]);
    if greater_ff(norm,FloatFloat(9.999999960041972e-13,3.995802779636629e-21)){
        let inv=divide_ff(number(1.0),sqrt_ff(norm));
        for(var row=lane;row<p.nao;row+=64u){mo[row*m+col]=words(multiply_ff(ff(mo[row*m+col]),inv));}
    }
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_pairs_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=linear_id(id);let m=p.o+p.v;let nm=npair(m);if q>=npair(p.nao)*nm{return;}
    let ij=unpair(q/nm);let ab=unpair(q%nm);
    var value=multiply_ff(ff(mo[ij.x*m+ab.x]),ff(mo[ij.y*m+ab.y]));
    if ij.x!=ij.y{value=add_ff(value,multiply_ff(ff(mo[ij.y*m+ab.x]),ff(mo[ij.x*m+ab.y])));}
    products[q]=words(value);
}
@compute @workgroup_size(64)
fn revgxtb_ccsd_blocks_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=linear_id(id);let o=p.o;let v=p.v;let m=o+v;
    if q<o*o*o*o{let l=q%o;let k=(q/o)%o;let j=(q/(o*o))%o;let i=q/(o*o*o);eris[p.oooo+q]=words(integral(i,j,k,l));}
    if q<o*v*o*o{let k=q%o;let j=(q/o)%o;let a=(q/(o*o))%v;let i=q/(v*o*o);eris[p.ovoo+q]=words(integral(i,o+a,j,k));}
    if q<p.n2{
        let b=q%v;let j=(q/v)%o;let a=(q/(o*v))%v;let i=q/(v*o*v);eris[p.ovov+q]=words(integral(i,o+a,j,o+b));
        let bb=q%v;let aa=(q/v)%v;let jj=(q/(v*v))%o;let ii=q/(o*v*v);eris[p.oovv+q]=words(integral(ii,jj,o+aa,o+bb));
        let jv=q%o;let bv=(q/o)%v;let av=(q/(o*v))%v;let iv=q/(v*v*o);eris[p.ovvo+q]=words(integral(iv,o+av,o+bv,jv));
    }
    if q<o*v*v*v{let c=q%v;let b=(q/v)%v;let a=(q/(v*v))%v;let i=q/(v*v*v);eris[p.ovvv+q]=words(integral(i,o+a,o+b,o+c));}
    if q<v*v*v*v{let d=q%v;let c=(q/v)%v;let b=(q/(v*v))%v;let a=q/(v*v*v);eris[p.vvvv+q]=words(integral(o+a,o+b,o+c,o+d));}
    if q<m*m{let i=q/m;let j=q%m;var value=number(0.0);
        if i==j{
            let self_energy=scale_ff(integral(i,i,i,i),0.5);
            if i<o{let src=topology[shape[0].w-o+i];value=sub_ff(ff(spectra[src]),self_energy);}
            else if i<o+p.native_virtual{let src=shape[0].x+topology[shape[0].w+i-o];value=add_ff(ff(spectra[src]),self_energy);}
            else{let a=selected[i-o-p.native_virtual];let homo=topology[shape[0].w-1u];
                let gap=max_ff(sub_ff(ff(spectra[shape[0].y+shape[0].x+a]),ff(spectra[shape[0].y+homo])),number(0.5));
                value=add_ff(add_ff(ff(spectra[homo]),gap),self_energy);}
            eris[p.eps+i]=words(value);
        }
        eris[p.fock+q]=words(value);
    }
}
