// SPDX-License-Identifier: LGPL-3.0-or-later
// Appended to d3.wgsl. Pinned source: simple-dftd3 v1.2.1 damping/atm.f90.
// dims.z = per-lane neighbor capacity; dims.w = periodic axis bitmask.
// damping.z = 1 for pinned v1.2.1 Cartesian multiplicities, 0 for energy derivatives.
// images: 3 lattice columns, bounds/status, 3 inverse rows, image count;
// then N*64 lane counts, then N*(64*capacity) two-vec4 image records.
@group(0) @binding(8) var<storage, read_write> images: array<vec4<f32>>;
fn lattice_mul(f: vec3<f32>) -> vec3<f32> {
    return images[0].xyz*f.x + images[1].xyz*f.y + images[2].xyz*f.z;
}
fn active_axis(a: u32) -> bool { return (cfg.dims.w & (1u<<a)) != 0u; }
fn nslot(i:u32, level:u32, lane:u32) -> u32 {
    return 8u+64u*cfg.dims.x+2u*(i*cfg.dims.z*64u+level*64u+lane);
}
fn atom_partial(i:u32) -> u32 { return 5u*64u*cfg.dims.x+5u*i; }
fn image_vector(i:u32,j:u32,t:u32) -> vec3<f32> {
    let v=pos[j].xyz-pos[i].xyz;
    var f=vec3<f32>(dot(images[4].xyz,v),dot(images[5].xyz,v),dot(images[6].xyz,v));
    for(var a=0u;a<3u;a++) { if(active_axis(a)) { f[a]-=floor(f[a]+0.5); } }
    let b=vec3<i32>(images[3].xyz);
    let sizes=vec3<u32>(2*b+vec3<i32>(1));
    let ijk=vec3<i32>(i32(t/(sizes.y*sizes.z)),i32((t/sizes.z)%sizes.y),i32(t%sizes.z))-b;
    return lattice_mul(f+vec3<f32>(ijk));
}
fn reduce_five(lane:u32) {
    workgroupBarrier();
    for(var step=32u;step>0u;step/=2u) {
        if(lane<step) {
            red0[lane]+=red0[lane+step]; red1[lane]+=red1[lane+step];
            red2[lane]+=red2[lane+step]; red3[lane]+=red3[lane+step]; red4[lane]+=red4[lane+step];
        }
        workgroupBarrier();
    }
}
@compute @workgroup_size(1)
fn periodic_cell() {
    let a=images[0].xyz; let b=images[1].xyz; let c=images[2].xyz;
    images[3]=vec4<f32>(0.0,0.0,0.0,1.0); images[7]=vec4<f32>(0.0);
    if(!valid_position(a)||!valid_position(b)||!valid_position(c)) {return;}
    let det=dot(a,cross(b,c));
    if(abs(det)<1e-3) {return;}
    let u=cross(b,c)/det; let v=cross(c,a)/det; let w=cross(a,b)/det;
    let rmax=sqrt(max(cfg.cutoffs.x,max(cfg.cutoffs.y,cfg.cutoffs.z)));
    var bounds=vec3<f32>(0.0);
    let lengths=vec3<f32>(length(u),length(v),length(w));
    for(var k=0u;k<3u;k++) {if(active_axis(k)) {bounds[k]=ceil(rmax*lengths[k])+1.0;}}
    if(any(bounds>vec3<f32>(32.0))) {return;}
    let size=vec3<u32>(2.0*bounds+vec3<f32>(1.0));
    let count=size.x*size.y*size.z;
    if(count>4194304u/cfg.dims.x) {return;}
    images[4]=vec4<f32>(u,0.0); images[5]=vec4<f32>(v,0.0); images[6]=vec4<f32>(w,0.0);
    images[3]=vec4<f32>(bounds,0.0); images[7]=vec4<f32>(f32(count),0.0,0.0,0.0);
}
@compute @workgroup_size(64)
fn periodic_neighbors_weights(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x; let n=cfg.dims.x;
    var cn=0.0; var bad=images[3].w; var count=0u;
    if(!valid_position(pos[i].xyz)) {bad=1.0;}
    if(bad==0.0) {
        for(var q=lane;q<n*u32(images[7].x);q+=64u) {
            let j=q%n;
            if(!valid_position(pos[j].xyz)) {bad=1.0;continue;}
            let v=image_vector(i,j,q/n); let rr=dot(v,v);
            if(rr<1e-4) {
                // Only the identical central site is excluded. A too-close
                // nonzero self-image is a numerical-domain error.
                if(i!=j || q/n!=u32(images[7].x)/2u) {bad=1.0;}
                continue;
            }
            if(rr<=cfg.cutoffs.x) {cn+=sigmoid(16.0*((atoms[i].radial.x+atoms[j].radial.x)/sqrt(rr)-1.0)).x;}
            if(cfg.scales.z!=0.0 && rr<=cfg.cutoffs.z) {
                if(count<cfg.dims.z) {
                    let idx=nslot(i,count,lane); let invr=1.0/sqrt(rr);
                    let block=atoms[i].info.x*cfg.dims.y+atoms[j].info.x;
                    images[idx]=vec4<f32>(v,f32(j));
                    images[idx+1u]=vec4<f32>(rr,invr,(cfg.scales.w/3.0)*log((4.0/3.0)*tables[block]*invr),0.0);
                } else {bad=1.0;}
                count++;
            }
        }
    }
    images[8u+64u*i+lane]=vec4<f32>(f32(min(count,cfg.dims.z)),0.0,0.0,0.0);
    red0[lane]=vec4<f32>(cn,bad,0.0,0.0);
    workgroupBarrier();
    for(var step=32u;step>0u;step/=2u) {if(lane<step) {red0[lane]+=red0[lane+step];} workgroupBarrier();}
    if(lane==0u) {
        for(var r=0u;r<16u;r++) {weights[16u*i+r]=0.0;}
        let cn_total=red0[0].x; weights[16u*i+14u]=cn_total; weights[16u*i+15u]=red0[0].y;
        if(red0[0].y>0.0) {return;}
        var logs:array<f32,7>; var largest=-1e30;
        for(var r=0u;r<atoms[i].info.y;r++) {let d=cn_total-ref_cn(i,r); logs[r]=-4.0*d*d;largest=max(largest,logs[r]);}
        if(largest < -700.0) {weights[16u*i+15u]=1.0;return;}
        var norm=0.0; var mean=0.0;
        for(var r=0u;r<atoms[i].info.y;r++) {logs[r]=exp(logs[r]-largest);norm+=logs[r];mean+=logs[r]*ref_cn(i,r);}
        mean/=norm;
        for(var r=0u;r<atoms[i].info.y;r++) {let w=logs[r]/norm;weights[16u*i+r]=w;weights[16u*i+7u+r]=8.0*w*(ref_cn(i,r)-mean);}
    }
}
@compute @workgroup_size(64)
fn periodic_interactions(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x; let tile=gid.y; let n=cfg.dims.x;
    var bj=0.0;var atm=0.0;var grad=vec3<f32>(0.0);var dc=0.0;
    var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    if(weights[16u*i+15u]==0.0) {
        // Split all BJ image pairs over 64 workgroups, independent output ownership.
        for(var q=tile*64u+lane;q<n*u32(images[7].x);q+=4096u) {
            let j=q%n;let ij=pairs[i*n+j];if(ij.c.x<=0.0) {continue;}
            let v=image_vector(i,j,q/n);let x=dot(v,v);
            if(x<1e-4||x>cfg.cutoffs.y) {continue;}
            let ratio=3.0*atoms[i].radial.y*atoms[j].radial.y;
            let r0=cfg.damping.x*sqrt(ratio)+cfg.damping.y;
            let scale=max(x,r0*r0);let u=x/scale;let d=r0*r0/scale;let inv_scale=1.0/scale;let is3=inv_scale*inv_scale*inv_scale;
            let i6=is3/(u*u*u+d*d*d);let i8=is3*inv_scale/(u*u*u*u+d*d*d*d);
            let ef=cfg.scales.x*i6+cfg.scales.y*ratio*i8;
            let gf=-6.0*cfg.scales.x*(x*i6)*(x*i6)-8.0*cfg.scales.y*ratio*(x*i8)*(x*i8)*x;
            let g=ij.c.x*gf*v;
            bj-=0.5*ij.c.x*ef;grad+=g;dc-=ij.c.y*ef;
            sx-=0.5*g.x*v;sy-=0.5*g.y*v;sz-=0.5*g.z*v;
        }
        let nj=u32(images[8u+64u*i+tile].x);let nk=u32(images[8u+64u*i+lane].x);
        for(var aj=0u;aj<nj;aj++) {
            let sj=nslot(i,aj,tile);let jp=images[sj];let jm=images[sj+1u];let j=u32(jp.w);
            let ij=pairs[i*n+j];if(ij.c.x<=0.0) {continue;}
            for(var ak=0u;ak<nk;ak++) {
                if(ak*64u+lane<=aj*64u+tile) {continue;}
                let sk=nslot(i,ak,lane);let kp=images[sk];let km=images[sk+1u];let k=u32(kp.w);
                let ik=pairs[i*n+k];let jk=pairs[j*n+k];
                if(ik.c.x<=0.0||jk.c.x<=0.0) {continue;}
                let vjk=kp.xyz-jp.xyz;let z=dot(vjk,vjk);if(z<1e-4||z>cfg.cutoffs.z) {continue;}
                let x=jm.x;let y=km.x;let scale=max(x,max(y,z));let a=x/scale;let b=y/scale;let c=z/scale;
                let angular=1.0+0.375*(a+c-b)*(a-c+b)*(-a+c+b)/(a*b*c);
                let invjk=1.0/sqrt(z);let invprod=jm.y*km.y*invjk;
                let pref=-cfg.scales.z*sqrt(ij.c.x*ik.c.x*jk.c.x)*invprod*invprod*invprod;
                let r0jk=(4.0/3.0)*tables[atoms[j].info.x*cfg.dims.y+atoms[k].info.x];
                let damp=sigmoid(-1.791759469228055-jm.z-km.z-(cfg.scales.w/3.0)*log(r0jk*invjk));
                let dd=-(cfg.scales.w/3.0)*damp.y;
                let en=-pref*angular*damp.x;
                let gij=pref*(-dang(a,c,b)*damp.x+angular*dd)/x*jp.xyz;
                let gik=pref*(-dang(b,c,a)*damp.x+angular*dd)/y*kp.xyz;
                let gjk=pref*(-dang(c,b,a)*damp.x+angular*dd)/z*vjk;
                // v1.2.1 applies triple_scale to energy/CN/sigma, and omits it
                // in Cartesian updates. Compatibility is explicit, never fitted.
                var force_scale=1.0;
                if(cfg.damping.z!=0.0) {
                    if(i==j && j==k) {force_scale=6.0;} else if(i==j||i==k||j==k) {force_scale=2.0;}
                }
                atm+=en/3.0;grad-=force_scale*(gij+gik);
                dc+=0.5*en*(ij.c.y/ij.c.x+ik.c.y/ik.c.x);
                sx+=(gij.x*jp.xyz+gik.x*kp.xyz+gjk.x*vjk)/3.0;
                sy+=(gij.y*jp.xyz+gik.y*kp.xyz+gjk.y*vjk)/3.0;
                sz+=(gij.z*jp.xyz+gik.z*kp.xyz+gjk.z*vjk)/3.0;
            }
        }
    }
    red0[lane]=vec4<f32>(bj+atm,bj,atm,0.0);red1[lane]=vec4<f32>(grad,dc);
    red2[lane]=vec4<f32>(sx,0.0);red3[lane]=vec4<f32>(sy,0.0);red4[lane]=vec4<f32>(sz,0.0);
    reduce_five(lane);
    if(lane==0u) {let b=5u*(64u*i+tile);partial[b]=red0[0];partial[b+1u]=red1[0];partial[b+2u]=red2[0];partial[b+3u]=red3[0];partial[b+4u]=red4[0];}
}
@compute @workgroup_size(64)
fn periodic_atom_reduce(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let b=5u*(64u*gid.x+lane);
    red0[lane]=partial[b];red1[lane]=partial[b+1u];red2[lane]=partial[b+2u];red3[lane]=partial[b+3u];red4[lane]=partial[b+4u];
    reduce_five(lane);
    if(lane==0u) {let a=atom_partial(gid.x);partial[a]=red0[0];partial[a+1u]=red1[0];partial[a+2u]=red2[0];partial[a+3u]=red3[0];partial[a+4u]=red4[0];}
}
@compute @workgroup_size(64)
fn periodic_cn_gradient(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let n=cfg.dims.x;let a=atom_partial(i);
    var g=vec3<f32>(0.0);var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    if(weights[16u*i+15u]==0.0) {
        for(var q=lane;q<n*u32(images[7].x);q+=64u) {
            let j=q%n;if(weights[16u*j+15u]!=0.0) {continue;}
            let v=image_vector(i,j,q/n);let rr=dot(v,v);if(rr<1e-4||rr>cfg.cutoffs.x) {continue;}
            let ir=1.0/sqrt(rr);let rc=atoms[i].radial.x+atoms[j].radial.x;
            let radial=-16.0*rc*ir*ir*ir*sigmoid(16.0*(rc*ir-1.0)).y;
            let dv=radial*(partial[a+1u].w+partial[atom_partial(j)+1u].w)*v;
            g-=dv;sx+=0.5*dv.x*v;sy+=0.5*dv.y*v;sz+=0.5*dv.z*v;
        }
    }
    red0[lane]=vec4<f32>(g,0.0);red1[lane]=vec4<f32>(sx,0.0);red2[lane]=vec4<f32>(sy,0.0);red3[lane]=vec4<f32>(sz,0.0);red4[lane]=vec4<f32>(0.0);
    reduce_five(lane);
    if(lane==0u) {
        output[5u+2u*i]=vec4<f32>(partial[a].xyz,weights[16u*i+14u]);
        output[6u+2u*i]=partial[a+1u]+red0[0];
        partial[a+2u]+=red1[0];partial[a+3u]+=red2[0];partial[a+4u]+=red3[0];
    }
}
@compute @workgroup_size(64)
fn periodic_result(@builtin(local_invocation_index) lane:u32) {
    var e=vec4<f32>(0.0);var sx=vec4<f32>(0.0);var sy=vec4<f32>(0.0);var sz=vec4<f32>(0.0);var net=vec4<f32>(0.0);
    for(var i=lane;i<cfg.dims.x;i+=64u) {
        e+=vec4<f32>(output[5u+2u*i].xyz,weights[16u*i+15u]);let a=atom_partial(i);
        sx+=partial[a+2u];sy+=partial[a+3u];sz+=partial[a+4u];net+=vec4<f32>(output[6u+2u*i].xyz,0.0);
    }
    red0[lane]=e;red1[lane]=sx;red2[lane]=sy;red3[lane]=sz;red4[lane]=net;reduce_five(lane);
    if(lane==0u) {output[0]=red0[0];output[1]=red1[0];output[2]=red2[0];output[3]=red3[0];output[4]=red4[0];}
}
