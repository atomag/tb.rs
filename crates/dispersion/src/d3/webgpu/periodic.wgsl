// SPDX-License-Identifier: LGPL-3.0-or-later
// The header holds the cell, reciprocal rows, admission status and row (size, start).
// `link` (binding 5) holds N*N basis-pair records [sqrt(C6), dsC6_i, dsC6_j, R0] where
// dsC6_i = (dC6/dCN_i)/sqrt(C6) and R0 = 4/3 R_vdW, written by periodic_c6_pairs.
// Workspace (`partial`) layout in vec4 units:
//   [0, 40N)      8 five-vec4 tile slots per atom (4 two-body stripes, 4 ATM stripes)
//   [40N, 45N)    five-vec4 atom totals
//   [45N, 109N)   per-thread ATM edge offsets within each row (vec4<u32> per lane, one per stripe)
//   [109N, ...)   2 vec4 (32 bytes) per ATM edge: [v_ij.xyz, 1/r_ij], [R0_ij, sC6_ij, dsC6_ij, bitcast(j)]
// Every ATM edge list holds all images within the ATM cutoff, so each owner gathers its own
// energy, CN derivative, gradient and sigma in registers: no per-edge scatter/gather.
@group(0) @binding(8) var<storage, read_write> images: array<vec4<f32>>;
const stripes = 4u;
const header_vec4 = 109u;
fn atom_partial(i:u32) -> u32 { return 5u*(8u*cfg.dims.x+i); }
fn lane_offsets(i:u32) -> u32 { return 45u*cfg.dims.x+64u*i; }
fn edge_slot(edge:u32) -> u32 { return header_vec4*cfg.dims.x+2u*edge; }
fn row_start(i:u32) -> u32 { return bitcast<u32>(images[8u+i].y); }
fn pair_rec(i:u32,j:u32) -> vec4<f32> {
    let b=4u*(i*cfg.dims.x+j);
    return bitcast<vec4<f32>>(vec4<u32>(link[b],link[b+1u],link[b+2u],link[b+3u]));
}
fn store_pair(i:u32,j:u32,v:vec4<f32>) {
    let b=4u*(i*cfg.dims.x+j); let u=bitcast<vec4<u32>>(v);
    link[b]=u.x;link[b+1u]=u.y;link[b+2u]=u.z;link[b+3u]=u.w;
}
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
fn admitted() -> bool { return bitcast<u32>(images[7].z)==0u; }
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
// CN, reference weights and ATM edge counts of row i. Lane l visits j = l + 64 m; that j
// belongs to fill stripe m % 4, so per-(stripe, lane) edge offsets reproduce exactly the
// write positions of periodic_fill, which visits the same images with the same predicate.
var<workgroup> counts:array<vec4<u32>,64>;
@compute @workgroup_size(64)
fn periodic_count(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x; let n=cfg.dims.x;
    let pi=pos[i].xyz; let rci=atoms[i].radial.x;
    let atm=cfg.scales.z!=0.0;
    let reach=sqrt(max(cfg.cutoffs.x,select(0.0,cfg.cutoffs.z,atm)));
    var cn=0.0; var bad=images[3].w; var cnt:array<u32,4>; var m=0u;
    for(var j=lane;j<n;j+=64u) {
        let stripe=m&3u; m++;
        if(!valid_position(pos[j].xyz)||!valid_position(pi)) {bad=1.0;}
        if(bad!=0.0) {continue;}
        let d=pos[j].xyz-pi;
        let rc=rci+atoms[j].radial.x;
        let bounds=image_bounds(d,reach);
        var c=0u;
        for(var x=bounds.lo.x;x<=bounds.hi.x;x++) {for(var y=bounds.lo.y;y<=bounds.hi.y;y++) {
            for(var z=bounds.lo.z;z<=bounds.hi.z;z++) {
                let t=vec3<i32>(x,y,z); let v=d+lattice_mul(t); let rr=dot(v,v);
                if(rr<1e-4) {if(i!=j || any(t!=vec3<i32>(0))) {bad=1.0;} continue;}
                if(rr<=cfg.cutoffs.x) {cn+=sigmoid(16.0*(rc*inverseSqrt(rr)-1.0)).x;}
                if(atm && rr<=cfg.cutoffs.z) {c++;}
            }
        }}
        cnt[stripe]+=c;
    }
    let mine=vec4<u32>(cnt[0],cnt[1],cnt[2],cnt[3]);
    counts[lane]=mine;
    red0[lane]=vec4<f32>(cn,bad,0.0,0.0);
    workgroupBarrier();
    // Inclusive Hillis-Steele scan of per-stripe counts across lanes.
    for(var step=1u;step<64u;step*=2u) {
        var add=vec4<u32>(0u);
        if(lane>=step) {add=counts[lane-step];}
        workgroupBarrier();
        counts[lane]+=add;
        workgroupBarrier();
    }
    for(var step=32u;step>0u;step/=2u) {if(lane<step) {red0[lane]+=red0[lane+step];} workgroupBarrier();}
    let total=counts[63];
    let stripe_base=vec4<u32>(0u,total.x,total.x+total.y,total.x+total.y+total.z);
    partial[lane_offsets(i)+lane]=bitcast<vec4<f32>>(stripe_base+counts[lane]-mine);
    if(lane==0u) {
        images[8u+i]=bitcast<vec4<f32>>(vec4<u32>(stripe_base.w+total.w,0u,0u,0u));
        for(var r=0u;r<16u;r++) {weights[16u*i+r]=0.0;}
        let cn_i=red0[0].x;weights[16u*i+14u]=cn_i;weights[16u*i+15u]=red0[0].y;
        if(red0[0].y==0.0) {
            var logs:array<f32,7>;var largest=-1e30;
            for(var r=0u;r<atoms[i].info.y;r++) {let d=cn_i-ref_cn(i,r);logs[r]=-4.0*d*d;largest=max(largest,logs[r]);}
            if(largest<-700.0) {
                weights[16u*i+15u]=1.0;
            } else {
                var norm=0.0;var mean=0.0;
                for(var r=0u;r<atoms[i].info.y;r++) {logs[r]=exp(logs[r]-largest);norm+=logs[r];mean+=logs[r]*ref_cn(i,r);}
                mean/=norm;
                for(var r=0u;r<atoms[i].info.y;r++) {let w=logs[r]/norm;weights[16u*i+r]=w;weights[16u*i+7u+r]=8.0*w*(ref_cn(i,r)-mean);}
            }
        }
    }
}
// 64-lane row scan with a 64-bit carry so admission can report requirements above 4 GiB.
var<workgroup> scan64:array<vec2<u32>,64>;
fn add64(a:vec2<u32>,b:vec2<u32>) -> vec2<u32> {
    let lo=a.x+b.x; return vec2<u32>(lo,a.y+b.y+select(0u,1u,lo<a.x));
}
@compute @workgroup_size(64)
fn periodic_scan(@builtin(local_invocation_index) lane:u32) {
    let n=cfg.dims.x;
    let chunk=(n+63u)/64u;
    let first=min(lane*chunk,n); let last=min(first+chunk,n);
    var sum=vec2<u32>(0u);
    for(var i=first;i<last;i++) {sum=add64(sum,vec2<u32>(bitcast<u32>(images[8u+i].x),0u));}
    scan64[lane]=sum;
    workgroupBarrier();
    for(var step=1u;step<64u;step*=2u) {
        var add=vec2<u32>(0u);
        if(lane>=step) {add=scan64[lane-step];}
        workgroupBarrier();
        scan64[lane]=add64(scan64[lane],add);
        workgroupBarrier();
    }
    let total=scan64[63];
    var run=select(vec2<u32>(0u),scan64[max(lane,1u)-1u],lane>0u);
    for(var i=first;i<last;i++) {
        images[8u+i].y=bitcast<f32>(run.x);
        run=add64(run,vec2<u32>(bitcast<u32>(images[8u+i].x),0u));
    }
    if(lane==0u) {
        let room=(arrayLength(&partial)-header_vec4*n)/2u;
        images[7]=bitcast<vec4<f32>>(vec4<u32>(total.x,total.y,u32(total.y!=0u || total.x>room),0u));
    }
}
// Basis-pair C6 records, factored as sum_a w_i[a] (sum_b C_ab w_j[b]) with 2 products per term.
@compute @workgroup_size(8, 8)
fn periodic_c6_pairs(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x; let j=gid.y; let n=cfg.dims.x; let ns=cfg.dims.y;
    if(i>=n || j>=n || j<i) {return;}
    let block=atoms[i].info.x*ns+atoms[j].info.x;
    var c6=0.0; var di=0.0; var dj=0.0;
    if(weights[16u*i+15u]==0.0 && weights[16u*j+15u]==0.0) {
        let start=ns*ns+49u*block;
        for(var a=0u;a<atoms[i].info.y;a++) {
            var row=0.0; var drow=0.0;
            for(var b=0u;b<atoms[j].info.y;b++) {
                let value=tables[start+7u*a+b];
                row+=value*weights[16u*j+b]; drow+=value*weights[16u*j+7u+b];
            }
            c6+=weights[16u*i+a]*row; di+=weights[16u*i+7u+a]*row; dj+=weights[16u*i+a]*drow;
        }
    }
    // C6 = 0 implies dC6 = 0 (non-negative references and weights), so the guard is exact.
    let rs=inverseSqrt(max(c6,1e-30));
    let r0=(4.0/3.0)*tables[block];
    store_pair(i,j,vec4<f32>(c6*rs,di*rs,dj*rs,r0));
    if(i!=j) {store_pair(j,i,vec4<f32>(c6*rs,dj*rs,di*rs,r0));}
}
// Two-body image sums plus compact ATM edge records for stripe gid.y of row i.
@compute @workgroup_size(64)
fn periodic_fill(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let n=cfg.dims.x;let stripe=gid.y;
    var bj=0.0;var grad=vec3<f32>(0.0);var dc=0.0;
    var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    if(admitted() && weights[16u*i+15u]==0.0) {
        let offsets=bitcast<vec4<u32>>(partial[lane_offsets(i)+lane]);
        var edge=row_start(i)+offsets[stripe];
        let pi=pos[i].xyz;let si=atoms[i].info.x;let r4i=3.0*atoms[i].radial.y;
        let atm=cfg.scales.z!=0.0;
        for(var j=stripe*64u+lane;j<n;j+=stripes*64u) {
            let rec=pair_rec(i,j);
            let c6=rec.x*rec.x;let dc6=rec.y*rec.x;
            let record=vec4<f32>(rec.w,rec.x,rec.y,bitcast<f32>(j));
            let d=pos[j].xyz-pi;
            let bounds=image_bounds(d,images[3].x);
            let rvdw=tables[si*cfg.dims.y+atoms[j].info.x];
            let ratio=r4i*atoms[j].radial.y;
            for(var x=bounds.lo.x;x<=bounds.hi.x;x++) {for(var y=bounds.lo.y;y<=bounds.hi.y;y++) {
                for(var z=bounds.lo.z;z<=bounds.hi.z;z++) {
                    let t=vec3<i32>(x,y,z);let v=d+lattice_mul(t);let rr=dot(v,v);if(rr<1e-4) {continue;}
                    if(atm && rr<=cfg.cutoffs.z) {
                        let slot=edge_slot(edge);
                        partial[slot]=vec4<f32>(v,inverseSqrt(rr));partial[slot+1u]=record;
                        edge++;
                    }
                    if(c6>0.0 && rr<=cfg.cutoffs.y) {
                        let damp=pair_damping(i,j,rr,ratio,rvdw,c6);
                        let g=c6*damp.y*v;
                        bj-=0.5*c6*damp.x;grad+=g;dc+=dc6*damp.z;
                        sx-=0.5*g.x*v;sy-=0.5*g.y*v;sz-=0.5*g.z*v;
                    }
                }
            }}
        }
    }
    red0[lane]=vec4<f32>(bj,bj,0.0,0.0);red1[lane]=vec4<f32>(grad,dc);
    red2[lane]=vec4<f32>(sx,0.0);red3[lane]=vec4<f32>(sy,0.0);red4[lane]=vec4<f32>(sz,0.0);
    reduce_five(lane);
    if(lane==0u) {save_partial(5u*(8u*i+stripe));}
}
// Owner-side periodic ATM: thread (stripe, lane) hoists edge a and pairs it with every later
// edge b of row i. All sums stay in registers; one reduction and one write per workgroup.
@compute @workgroup_size(64)
fn periodic_atm(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let stripe=gid.y;
    let live=admitted() && weights[16u*i+15u]==0.0 && cfg.scales.z!=0.0;
    let size=select(0u,bitcast<u32>(images[8u+i].x),live);
    let start=row_start(i);
    let s9=cfg.scales.z;
    let reference=cfg.flags.y==0u;
    var energy=0.0;var dedcn=0.0;var grad=vec3<f32>(0.0);
    var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    for(var a=stripe*64u+lane;a<size;a+=stripes*64u) {
        let sa=edge_slot(start+a);
        let ea=partial[sa];let ra=partial[sa+1u];
        let vij=ea.xyz;let irij=ea.w;let x=dot(vij,vij);
        let j=bitcast<u32>(ra.w);
        let s9s=s9*ra.y;let s9d=0.5*s9*ra.z;let r0ij=ra.x;
        var cx=0.0;var cs=0.0;
        for(var b=a+1u;b<size;b++) {
            let sb=edge_slot(start+b);
            let eb=partial[sb];
            let vjk=eb.xyz-vij;let z=dot(vjk,vjk);
            if(z>cfg.cutoffs.z || z<1e-4) {continue;}
            let rb=partial[sb+1u];
            let k=bitcast<u32>(rb.w);
            let jk=pair_rec(j,k);
            let vik=eb.xyz;let irik=eb.w;
            let term=atm_triangle(x,dot(vik,vik),z,irij,irik,inverseSqrt(z),r0ij*rb.x*jk.w,
                s9s,s9d,rb.y,rb.z,jk.x);
            // ReferenceV121 omits repeated-basis multiplicities in Cartesian updates only.
            var gm=1.0;
            if(reference) {if(i==j && j==k) {gm=6.0;} else if(i==j || i==k || j==k) {gm=2.0;}}
            energy+=term.energy;dedcn+=term.dedcn;
            cx+=gm*term.wlx;cs+=term.wlx;
            let uik=vik*irik;
            grad-=(2.0*gm*term.wly*irik)*uik;
            let wu=term.wly*uik;
            sx+=wu.x*uik;sy+=wu.y*uik;sz+=wu.z*uik;
        }
        let uij=vij*irij;
        grad-=(2.0*cx*irij)*uij;
        let wu=cs*uij;
        sx+=wu.x*uij;sy+=wu.y*uij;sz+=wu.z*uij;
    }
    red0[lane]=vec4<f32>(energy/3.0,0.0,energy/3.0,0.0);red1[lane]=vec4<f32>(grad,dedcn);
    red2[lane]=vec4<f32>(sx,0.0);red3[lane]=vec4<f32>(sy,0.0);red4[lane]=vec4<f32>(sz,0.0);
    reduce_five(lane);
    if(lane==0u) {save_partial(5u*(8u*i+stripes+stripe));}
}
// Sum the 4 two-body and 4 ATM workgroup slots of each atom (one thread per atom).
@compute @workgroup_size(64)
fn periodic_gather(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;
    if(i>=cfg.dims.x) {return;}
    var acc:array<vec4<f32>,5>;
    for(var s=0u;s<8u;s++) {
        let b=5u*(8u*i+s);
        for(var r=0u;r<5u;r++) {acc[r]+=partial[b+r];}
    }
    let a=atom_partial(i);
    for(var r=0u;r<5u;r++) {partial[a+r]=acc[r];}
}
@compute @workgroup_size(64)
fn periodic_cn_gradient(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=gid.x;let n=cfg.dims.x;let a=atom_partial(i);
    var g=vec3<f32>(0.0);var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    if(weights[16u*i+15u]==0.0) {
        let di=partial[a+1u].w;
        for(var j=lane;j<n;j+=64u) {
            if(weights[16u*j+15u]!=0.0) {continue;}
            let deriv=di+partial[atom_partial(j)+1u].w;
            if(deriv==0.0) {continue;}
            let d=pos[j].xyz-pos[i].xyz;let bounds=image_bounds(d,sqrt(cfg.cutoffs.x));
            let rc=atoms[i].radial.x+atoms[j].radial.x;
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
