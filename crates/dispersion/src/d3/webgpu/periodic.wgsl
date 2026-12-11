// SPDX-License-Identifier: LGPL-3.0-or-later
// The header holds the cell, reciprocal rows, admission status and row offsets.
@group(0) @binding(8) var<storage, read_write> images: array<vec4<f32>>;
const stripes = 4u;
const edge_stride = 12u;
fn atom_partial(i:u32) -> u32 { return 5u*(8u*cfg.dims.x+i); }
fn edge_slot(edge:u32) -> u32 { return 45u*cfg.dims.x+edge_stride*edge; }
fn row_start(i:u32) -> u32 { return bitcast<u32>(images[8u+i].y); }
fn lattice_mul(t:vec3<i32>) -> vec3<f32> {
    return images[0].xyz*f32(t.x)+images[1].xyz*f32(t.y)+images[2].xyz*f32(t.z);
}
struct Bounds { lo:vec3<i32>, hi:vec3<i32> }
fn image_bounds(v:vec3<f32>,r:f32) -> Bounds {
    var limits:Bounds;
    for(var a=0u;a<3u;a++) {
        if((cfg.dims.w & (1u<<a))!=0u) {
            let axis=images[4u+a]; let center=-dot(axis.xyz,v);
            let radius=r*axis.w+0.0001;
            limits.lo[a]=i32(ceil(center-radius));
            limits.hi[a]=i32(floor(center+radius));
        }
    }
    return limits;
}
fn lower_site(i:u32,j:u32,t:vec3<i32>) -> bool {
    return j<i || (j==i && (t.x<0 || (t.x==0 && (t.y<0 || (t.y==0 && t.z<0)))));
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
fn save_partial(b:u32) {
    partial[b]=red0[0];partial[b+1u]=red1[0];partial[b+2u]=red2[0];
    partial[b+3u]=red3[0];partial[b+4u]=red4[0];
}
@compute @workgroup_size(1)
fn periodic_cell() {
    let a=images[0].xyz; let b=images[1].xyz; let c=images[2].xyz;
    images[3]=vec4<f32>(0.0,0.0,0.0,1.0);
    if(!valid_position(a)||!valid_position(b)||!valid_position(c)) {return;}
    let det=dot(a,cross(b,c));
    if(abs(det)<1e-3) {return;}
    let u=cross(b,c)/det; let v=cross(c,a)/det; let w=cross(a,b)/det;
    let radius=sqrt(max(cfg.cutoffs.x,max(cfg.cutoffs.y,select(0.0,cfg.cutoffs.z,cfg.scales.z!=0.0))));
    let lengths=vec3<f32>(length(u),length(v),length(w));
    for(var k=0u;k<3u;k++) {
        if((cfg.dims.w & (1u<<k))!=0u && ceil(radius*lengths[k])+1.0>32.0) {return;}
    }
    images[4]=vec4<f32>(u,lengths.x);images[5]=vec4<f32>(v,lengths.y);images[6]=vec4<f32>(w,lengths.z);
    images[3]=vec4<f32>(radius,0.0,0.0,0.0);
}
var<workgroup> counts:array<u32,64>;
@compute @workgroup_size(64)
fn periodic_count(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x; let n=cfg.dims.x;
    var cn=0.0; var bad=images[3].w; var count=0u;
    for(var j=lane;j<n;j+=64u) {
        let first=count;
        if(!valid_position(pos[j].xyz)||!valid_position(pos[i].xyz)) {bad=1.0;}
        if(bad==0.0) {
            let d=pos[j].xyz-pos[i].xyz;
            let bounds=image_bounds(d,sqrt(max(cfg.cutoffs.x,select(0.0,cfg.cutoffs.z,cfg.scales.z!=0.0))));
            for(var x=bounds.lo.x;x<=bounds.hi.x;x++) {for(var y=bounds.lo.y;y<=bounds.hi.y;y++) {
                for(var z=bounds.lo.z;z<=bounds.hi.z;z++) {
                    let t=vec3<i32>(x,y,z); let v=d+lattice_mul(t); let rr=dot(v,v);
                    if(rr<1e-4) {if(i!=j || any(t!=vec3<i32>(0))) {bad=1.0;} continue;}
                    if(rr<=cfg.cutoffs.x) {cn+=sigmoid(16.0*((atoms[i].radial.x+atoms[j].radial.x)/sqrt(rr)-1.0)).x;}
                    if(cfg.scales.z!=0.0 && rr<=cfg.cutoffs.z && lower_site(i,j,t)) {count++;}
                }
            }}
        }
        pairs[i*n+j].geo=bitcast<vec4<f32>>(vec4<u32>(first,count-first,0u,0u));
    }
    counts[lane]=count;
    red0[lane]=vec4<f32>(cn,bad,0.0,0.0);
    workgroupBarrier();
    for(var step=32u;step>0u;step/=2u) {if(lane<step) {red0[lane]+=red0[lane+step];} workgroupBarrier();}
    if(lane==0u) {
        var offset=0u;
        for(var l=0u;l<64u;l++) {let c=counts[l];counts[l]=offset;offset+=c;}
        images[8u+i]=bitcast<vec4<f32>>(vec4<u32>(offset,0u,0u,0u));
        for(var r=0u;r<16u;r++) {weights[16u*i+r]=0.0;}
        let total=red0[0].x;weights[16u*i+14u]=total;weights[16u*i+15u]=red0[0].y;
        var logs:array<f32,7>;var largest=-1e30;
        for(var r=0u;r<atoms[i].info.y;r++) {let d=total-ref_cn(i,r);logs[r]=-4.0*d*d;largest=max(largest,logs[r]);}
        var norm=0.0;var mean=0.0;
        for(var r=0u;r<atoms[i].info.y;r++) {logs[r]=exp(logs[r]-largest);norm+=logs[r];mean+=logs[r]*ref_cn(i,r);}
        mean/=norm;
        for(var r=0u;r<atoms[i].info.y;r++) {let w=logs[r]/norm;weights[16u*i+r]=w;weights[16u*i+7u+r]=8.0*w*(ref_cn(i,r)-mean);}
    }
    workgroupBarrier();
    for(var j=lane;j<n;j+=64u) {
        pairs[i*n+j].geo.x=bitcast<f32>(bitcast<u32>(pairs[i*n+j].geo.x)+counts[lane]);
    }
}
// A row scan needs O(N) additions after the O(N²) basis-pair pass.
// Preserve the high word so admission can report requirements above 4 GiB.
@compute @workgroup_size(1)
fn periodic_scan() {
    var low=0u;var high=0u;
    for(var i=0u;i<cfg.dims.x;i++) {
        let size=bitcast<u32>(images[8u+i].x);
        images[8u+i].y=bitcast<f32>(low);
        low+=size;if(low<size) {high++;}
    }
    let room=(arrayLength(&partial)-45u*cfg.dims.x)/edge_stride;
    images[7]=bitcast<vec4<f32>>(vec4<u32>(low,high,u32(high!=0u || low>room),0u));
}
@compute @workgroup_size(64)
fn periodic_fill(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let n=cfg.dims.x;
    var bj=0.0;var grad=vec3<f32>(0.0);var dc=0.0;
    var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    if(bitcast<u32>(images[7].z)==0u && weights[16u*i+15u]==0.0) {
        for(var j=gid.y*64u+lane;j<n;j+=stripes*64u) {
            let p=pairs[i*n+j];if(p.c.x<=0.0) {continue;}
            var edge=row_start(i)+bitcast<u32>(p.geo.x);
            let d=pos[j].xyz-pos[i].xyz;
            let bounds=image_bounds(d,images[3].x);
            let block=atoms[i].info.x*cfg.dims.y+atoms[j].info.x;
            let ratio=3.0*atoms[i].radial.y*atoms[j].radial.y;
            for(var x=bounds.lo.x;x<=bounds.hi.x;x++) {for(var y=bounds.lo.y;y<=bounds.hi.y;y++) {
                for(var z=bounds.lo.z;z<=bounds.hi.z;z++) {
                    let t=vec3<i32>(x,y,z);let v=d+lattice_mul(t);let rr=dot(v,v);if(rr<1e-4) {continue;}
                    if(cfg.scales.z!=0.0 && rr<=cfg.cutoffs.z && lower_site(i,j,t)) {
                        let slot=edge_slot(edge);let ir=inverseSqrt(rr);
                        partial[slot]=vec4<f32>(v,bitcast<f32>(j));
                        partial[slot+1u]=vec4<f32>(rr,ir,(cfg.scales.w/3.0)*log((4.0/3.0)*tables[block]*ir),0.0);
                        for(var s=2u;s<edge_stride;s++) {partial[slot+s]=vec4<f32>(0.0);}
                        edge++;
                    }
                    if(rr<=cfg.cutoffs.y) {
                        let damp=pair_damping(i,j,rr,ratio,tables[block],p.c.x);
                        let g=p.c.x*damp.y*v;
                        bj-=0.5*p.c.x*damp.x;grad+=g;dc+=p.c.y*damp.z;
                        sx-=0.5*g.x*v;sy-=0.5*g.y*v;sz-=0.5*g.z*v;
                    }
                }
            }}
        }
    }
    red0[lane]=vec4<f32>(bj,bj,0.0,0.0);red1[lane]=vec4<f32>(grad,dc);
    red2[lane]=vec4<f32>(sx,0.0);red3[lane]=vec4<f32>(sy,0.0);red4[lane]=vec4<f32>(sz,0.0);
    reduce_five(lane);
    if(lane==0u) {save_partial(5u*(8u*i+gid.y));}
}
struct Triangle {
    center:vec4<f32>, left:vec4<f32>, right:vec4<f32>, energy:f32,
    sx:vec3<f32>, sy:vec3<f32>, sz:vec3<f32>,
}
fn triangle(i:u32,jp:vec4<f32>,jm:vec4<f32>,kp:vec4<f32>,km:vec4<f32>) -> Triangle {
    var out:Triangle;
    let vjk=kp.xyz-jp.xyz;let z=dot(vjk,vjk);
    if(z<1e-4 || z>cfg.cutoffs.z) {return out;}
    let n=cfg.dims.x;let j=bitcast<u32>(jp.w);let k=bitcast<u32>(kp.w);
    let ij=pairs[i*n+j].c;let ik=pairs[i*n+k].c;let jk=pairs[j*n+k].c;
    if(min(ij.x,min(ik.x,jk.x))<=0.0) {return out;}
    let x=jm.x;let y=km.x;let scale=max(x,max(y,z));let a=x/scale;let b=y/scale;let c=z/scale;
    let angular=1.0+0.375*(a+c-b)*(a-c+b)*(-a+c+b)/(a*b*c);
    let invjk=inverseSqrt(z);let invprod=jm.y*km.y*invjk;
    let pref=-cfg.scales.z*sqrt(ij.x*ik.x*jk.x)*invprod*invprod*invprod;
    let r0jk=(4.0/3.0)*tables[atoms[j].info.x*cfg.dims.y+atoms[k].info.x];
    let damp=sigmoid(-1.791759469228055-jm.z-km.z-(cfg.scales.w/3.0)*log(r0jk*invjk));
    let dd=-(cfg.scales.w/3.0)*damp.y;
    let en=-pref*angular*damp.x;
    let gij=pref*(-dang(a,c,b)*damp.x+angular*dd)/x*jp.xyz;
    let gik=pref*(-dang(b,c,a)*damp.x+angular*dd)/y*kp.xyz;
    let gjk=pref*(-dang(c,b,a)*damp.x+angular*dd)/z*vjk;
    // Canonical sites collapse the two half-weight repeated-image visits.
    var gm=1.0;
    if(cfg.flags.y==0u) {
        if(i==j && j==k) {gm=6.0;} else if(i==j || i==k || j==k) {gm=2.0;}
    }
    out.center=vec4<f32>(-gm*(gij+gik),0.5*en*(ij.y/ij.x+ik.y/ik.x));
    out.left=vec4<f32>(gm*(gij-gjk),0.5*en*(ij.z/ij.x+jk.y/jk.x));
    out.right=vec4<f32>(gm*(gik+gjk),0.5*en*(ik.z/ik.x+jk.z/jk.x));
    out.energy=en/3.0;
    out.sx=gij.x*jp.xyz+gik.x*kp.xyz+gjk.x*vjk;
    out.sy=gij.y*jp.xyz+gik.y*kp.xyz+gjk.y*vjk;
    out.sz=gij.z*jp.xyz+gik.z*kp.xyz+gjk.z*vjk;
    return out;
}
var<workgroup> row_size:u32;
@compute @workgroup_size(64)
fn periodic_atm(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let stripe=gid.y;let start=row_start(i);
    if(lane==0u) {
        row_size=select(bitcast<u32>(images[8u+i].x),0u,bitcast<u32>(images[7].z)!=0u || weights[16u*i+15u]!=0.0);
    }
    let size=workgroupUniformLoad(&row_size);
    let left=lane/8u;let right=lane%8u;
    var center=vec4<f32>(0.0);var energy=0.0;
    var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    for(var block=stripe*8u;block<size;block+=stripes*8u) {
        let j=block+left;let js=edge_slot(start+j);
        var jp=vec4<f32>(0.0);var jm=jp;
        if(j<size) {jp=partial[js];jm=partial[js+1u];}
        var jsum=vec4<f32>(0.0);var esum=0.0;
        var csum=vec4<f32>(0.0);var xs=vec3<f32>(0.0);var ys=xs;var zs=xs;
        for(var tile=0u;tile<=block;tile+=8u) {
            let k=tile+right;let ks=edge_slot(start+k);
            var term:Triangle;
            if(k<j && j<size) {term=triangle(i,jp,jm,partial[ks],partial[ks+1u]);}
            jsum+=term.left;esum+=term.energy;csum+=term.center;
            xs+=term.sx;ys+=term.sy;zs+=term.sz;
            red0[lane]=term.right;red1[lane].x=term.energy;
            workgroupBarrier();
            if(left==0u && k<size) {
                var total=vec4<f32>(0.0);var e=0.0;
                for(var a=right;a<64u;a+=8u) {total+=red0[a];e+=red1[a].x;}
                let dest=ks+2u+2u*stripe;
                partial[dest]+=total;partial[dest+1u].x+=e;
            }
            workgroupBarrier();
        }
        red0[lane]=jsum;red1[lane].x=esum;
        workgroupBarrier();
        if(right==0u && j<size) {
            var total=vec4<f32>(0.0);var e=0.0;
            for(var a=lane;a<lane+8u;a++) {total+=red0[a];e+=red1[a].x;}
            partial[js+10u]=total;partial[js+11u].x=e;
        }
        workgroupBarrier();
        center+=csum;energy+=esum;sx+=xs;sy+=ys;sz+=zs;
    }
    red0[lane]=vec4<f32>(energy,0.0,energy,0.0);red1[lane]=center;
    red2[lane]=vec4<f32>(sx,0.0);red3[lane]=vec4<f32>(sy,0.0);red4[lane]=vec4<f32>(sz,0.0);
    reduce_five(lane);
    if(lane==0u) {save_partial(5u*(8u*i+stripes+stripe));}
}
@compute @workgroup_size(64)
fn periodic_gather(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let n=cfg.dims.x;
    var grad=vec4<f32>(0.0);var energy=0.0;
    if(bitcast<u32>(images[7].z)==0u) {
        for(var c=i+lane;c<n;c+=64u) {
            let span=bitcast<vec4<u32>>(pairs[c*n+i].geo);
            let start=row_start(c)+span.x;
            for(var e=start;e<start+span.y;e++) {
                let slot=edge_slot(e);
                for(var r=2u;r<edge_stride;r+=2u) {grad+=partial[slot+r];energy+=partial[slot+r+1u].x;}
            }
        }
    }
    red0[lane]=vec4<f32>(energy,0.0,energy,0.0);red1[lane]=grad;
    red2[lane]=vec4<f32>(0.0);red3[lane]=vec4<f32>(0.0);red4[lane]=vec4<f32>(0.0);
    if(lane<8u) {
        let b=5u*(8u*i+lane);
        red0[lane]+=partial[b];red1[lane]+=partial[b+1u];red2[lane]=partial[b+2u];
        red3[lane]=partial[b+3u];red4[lane]=partial[b+4u];
    }
    reduce_five(lane);
    if(lane==0u) {save_partial(atom_partial(i));}
}
@compute @workgroup_size(64)
fn periodic_cn_gradient(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let n=cfg.dims.x;let a=atom_partial(i);
    var g=vec3<f32>(0.0);var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    if(weights[16u*i+15u]==0.0) {
        for(var j=lane;j<n;j+=64u) {
            if(weights[16u*j+15u]!=0.0) {continue;}
            let d=pos[j].xyz-pos[i].xyz;let bounds=image_bounds(d,sqrt(cfg.cutoffs.x));
            let rc=atoms[i].radial.x+atoms[j].radial.x;
            let deriv=partial[a+1u].w+partial[atom_partial(j)+1u].w;
            for(var x=bounds.lo.x;x<=bounds.hi.x;x++) {for(var y=bounds.lo.y;y<=bounds.hi.y;y++) {
                for(var z=bounds.lo.z;z<=bounds.hi.z;z++) {
                    let v=d+lattice_mul(vec3<i32>(x,y,z));let rr=dot(v,v);
                    if(rr<1e-4 || rr>cfg.cutoffs.x) {continue;}
                    let ir=inverseSqrt(rr);let radial=-16.0*rc*ir*ir*ir*sigmoid(16.0*(rc*ir-1.0)).y;
                    let dv=radial*deriv*v;
                    g-=dv;sx+=0.5*dv.x*v;sy+=0.5*dv.y*v;sz+=0.5*dv.z*v;
                }
            }}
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
    if(lane==0u) {output[0]=red0[0]+vec4<f32>(0.0,0.0,0.0,f32(bitcast<u32>(images[7].z)));output[1]=red1[0];output[2]=red2[0];output[3]=red3[0];output[4]=red4[0];}
}
