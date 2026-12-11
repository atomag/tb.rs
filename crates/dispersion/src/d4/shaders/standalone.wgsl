// SPDX-License-Identifier: LGPL-3.0-or-later
// CN provenance: dftd4/src/ncoord.rs, erf_count(KCN=7.5), K4/K5/K6.
// The geometry kernel supplies dE/dCN. This pass contracts its complete chain.
// All input charges are held fixed in Cartesian/strain derivatives.
// Config.counts: [n, charge_law, precision (0=F32, 1=Compensated), runtime_zero_mask].
// Config.cutoffs: [cn_cutoff, image_count (0=molecular), skip_sigma (nonzero=skip), 0].
struct Config { counts:vec4<u32>, cutoffs:vec4<f32>, };
struct Atom { position:vec4<f32>, descriptor:vec4<f32>, coefficients:vec4<f32>, adjoint:vec4<f32>, };
struct Response { gi:vec4<f32>, gj:vec4<f32>, gk:vec4<f32>, sigma0:vec4<f32>, sigma1:vec4<f32>, sigma2:vec4<f32>, cn:vec4<f32>, q:vec4<f32>, };
struct Pair1 { hi:f32, lo:f32, };
struct Chain4 { v0:vec4<f32>, v1:vec4<f32>, v2:vec4<f32>, v3:vec4<f32>, };
@group(0) @binding(0) var<uniform> config:Config;
@group(0) @binding(1) var<storage,read_write> atoms:array<Atom>;
@group(0) @binding(2) var<storage,read> metadata:array<vec4<f32>>; // rcov,en,r4r2,0
@group(0) @binding(3) var<storage,read> direct:array<Response>; // hi[N],lo[N]
@group(0) @binding(4) var<storage,read_write> result:array<Response>; // total hi/lo,atom hi[N],atom lo[N]
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(6) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read> charges:array<f32>;

// Shared workgroup reduction buffers: 64 * 64 * 2 = 8192 bytes (<= 10240 B limit).
var<workgroup> wg_hi:array<Chain4, 64>;
var<workgroup> wg_lo:array<Chain4, 64>;

const CN_EN_SCALE: f32 = 4.10451;
const CN_EN_OFFSET: f32 = 19.08857;
const CN_EN_NEG_INV_2SIGMA2: f32 = -1.0 / (2.0 * 11.28174 * 11.28174);
const CN_KCN_OVER_SQRT_PI: f32 = 7.5 / 1.772453850905516;

fn finite(x:f32)->bool {return (bitcast<u32>(x)&0x7f800000u)!=0x7f800000u;}
fn finite4(x:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn erf_value(x:f32)->f32 {
    let a=abs(x);if a==0.0 {return 0.0;}let t=1.0/(1.0+0.3275911*a);
    let p=t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
    return sign(x)*(1.0-p*exp(-a*a));
}
fn d4_round1(value:f32,zero:u32)->f32 {
    return bitcast<f32>(bitcast<u32>(value)^zero);
}
fn add1(a:Pair1,value:f32)->Pair1 {
    if config.counts.z==0u {return Pair1(a.hi+value,0.0);}
    let zero=config.counts.w;
    let b=d4_round1(value,zero);
    let s=d4_round1(a.hi+b,zero);
    let order=abs(a.hi)>=abs(b);
    let large=select(b,a.hi,order);let small=select(a.hi,b,order);
    let residual=d4_round1(d4_round1(large-s,zero)+small,zero);
    return Pair1(s,d4_round1(a.lo+residual,zero));
}
alias Pair4 = D4Sum4;
fn add4(a:Pair4,b:vec4<f32>)->Pair4 {
    if config.counts.z==0u {return Pair4(a.hi+b,vec4<f32>(0.0));}
    return d4_accumulate4(a,b,config.counts.w);
}
fn dimensions()->bool {
    let n=config.counts.x;
    return n>0u&&n<=arrayLength(&atoms)&&n<=arrayLength(&positions)
        &&n<=arrayLength(&metadata)&&n<=arrayLength(&charges)&&n<=arrayLength(&direct)/2u
        &&n+1u<=arrayLength(&result)/2u
        &&u32(config.cutoffs.y)<=(arrayLength(&metadata)-n)/2u;
}
fn image_count()->u32 {return max(1u,u32(config.cutoffs.y));}
fn image(t:u32)->vec3<f32> {
    if config.cutoffs.y==0.0 {return vec3<f32>(0.0);}
    return metadata[config.counts.x+t].xyz;
}
fn cn_en(en_i:f32,en_j:f32)->f32 {
    if config.counts.y==3u {return 1.0;}
    let d=abs(en_i-en_j)+CN_EN_OFFSET;
    return CN_EN_SCALE*exp(d*d*CN_EN_NEG_INV_2SIGMA2);
}
fn cn_value(meta_i:vec2<f32>,meta_j:vec2<f32>,r:f32)->f32 {
    let inv_rc=1.0/(meta_i.x+meta_j.x);
    let arg=7.5-r*(7.5*inv_rc);
    return 0.5*cn_en(meta_i.y,meta_j.y)*(1.0+erf_value(arg));
}
fn cn_deriv(meta_i:vec2<f32>,meta_j:vec2<f32>,r:f32)->f32 {
    let inv_rc=1.0/(meta_i.x+meta_j.x);
    let arg=7.5-r*(7.5*inv_rc);
    return -cn_en(meta_i.y,meta_j.y)*CN_KCN_OVER_SQRT_PI*inv_rc*exp(-arg*arg);
}

// 64-lane per-atom coordination number (dispatch n workgroups).
@compute @workgroup_size(64,1,1)
fn d4_coordination_main(
    @builtin(workgroup_id) group:vec3<u32>,
    @builtin(local_invocation_id) local:vec3<u32>,
    @builtin(num_workgroups) grid:vec3<u32>,
) {
    let lane=local.x;
    if !dimensions() {
        if lane==0u {atomicOr(&status,1u);}
        return;
    }
    let n=config.counts.x;
    let i=group.x+group.y*grid.x;
    if i>=n {return;}

    let pos_i=positions[i];
    let chg_i=charges[i];
    let meta_i=metadata[i];
    let valid_i=finite4(pos_i)&&all(abs(pos_i.xyz)<=vec3<f32>(4096.0))
        &&finite(chg_i)&&abs(chg_i)<=128.0
        &&finite4(meta_i)&&meta_i.x>0.0&&meta_i.z>0.0;
    if !valid_i && lane==0u {
        atomicOr(&status,4u);
    }

    let compensated=config.counts.z!=0u;
    let periodic=config.cutoffs.y!=0.0;
    let cn2=config.cutoffs.x*config.cutoffs.x;
    var cn=Pair1(0.0,0.0);

    if valid_i {
        let sites=n*image_count();
        for(var site=lane;site<sites;site+=64u) {
            var j=site;
            var shift=vec3<f32>(0.0);
            if periodic {
                let t=site/n;
                j=site-t*n;
                shift=image(t);
                if i==j && all(shift==vec3<f32>(0.0)) {continue;}
            } else if i==j {
                continue;
            }
            let v=pos_i.xyz-positions[j].xyz-shift;
            let r2=dot(v,v);
            if !finite(r2)||r2<1.0e-4 {atomicOr(&status,2u);continue;}
            if r2>cn2 {continue;}
            cn=add1(cn,cn_value(meta_i.xy,metadata[j].xy,sqrt(r2)));
        }
    }

    wg_hi[lane].v0=vec4<f32>(cn.hi,cn.lo,0.0,0.0);
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u) {
        if lane<stride {
            if compensated {
                let a=wg_hi[lane].v0.xy;
                let b=wg_hi[lane+stride].v0.xy;
                let acc=add1(add1(Pair1(a.x,a.y),b.x),b.y);
                wg_hi[lane].v0=vec4<f32>(acc.hi,acc.lo,0.0,0.0);
            } else {
                wg_hi[lane].v0.x+=wg_hi[lane+stride].v0.x;
            }
        }
        workgroupBarrier();
    }

    if lane==0u && valid_i {
        let total=wg_hi[0].v0.xy;
        var a:Atom;
        a.position=pos_i;
        a.descriptor=vec4<f32>(total.x+total.y,chg_i,meta_i.z,0.0);
        a.coefficients=vec4<f32>(1.0,0.0,0.0,0.0);
        a.adjoint=vec4<f32>(0.0);
        atoms[i]=a;
    }
}

// 64-lane per-atom CN-chain derivative contraction (dispatch n workgroups).
@compute @workgroup_size(64,1,1)
fn d4_cn_chain_main(
    @builtin(workgroup_id) group:vec3<u32>,
    @builtin(local_invocation_id) local:vec3<u32>,
    @builtin(num_workgroups) grid:vec3<u32>,
) {
    let lane=local.x;
    if !dimensions() {
        if lane==0u {atomicOr(&status,1u);}
        return;
    }
    let n=config.counts.x;
    let i=group.x+group.y*grid.x;
    if i>=n {return;}

    let compensated=config.counts.z!=0u;
    let skip_sigma=config.cutoffs.z!=0.0;
    let periodic=config.cutoffs.y!=0.0;
    let cn2=config.cutoffs.x*config.cutoffs.x;
    let pos_i=positions[i].xyz;
    let meta_i=metadata[i].xy;
    var ci=direct[i].cn.x;
    if compensated {ci+=direct[n+i].cn.x;}

    var g=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s0=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s1=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s2=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));

    let sites=n*image_count();
    for(var site=lane;site<sites;site+=64u) {
        var j=site;
        var shift=vec3<f32>(0.0);
        if periodic {
            let t=site/n;
            j=site-t*n;
            shift=image(t);
            if i==j && all(shift==vec3<f32>(0.0)) {continue;}
        } else if i==j {
            continue;
        }
        let v=pos_i-positions[j].xyz-shift;
        let r2=dot(v,v);
        if r2<1.0e-4||r2>cn2 {continue;}
        let inv_r=inverseSqrt(r2);
        let r=r2*inv_r;
        var cj=direct[j].cn.x;
        if compensated {cj+=direct[n+j].cn.x;}
        let gradient=(ci+cj)*cn_deriv(meta_i,metadata[j].xy,r)*inv_r*v;
        if i!=j {g=add4(g,vec4<f32>(gradient,0.0));}
        if !skip_sigma {
            s0=add4(s0,vec4<f32>(0.5*gradient.x*v,0.0));
            s1=add4(s1,vec4<f32>(0.5*gradient.y*v,0.0));
            s2=add4(s2,vec4<f32>(0.5*gradient.z*v,0.0));
        }
    }

    wg_hi[lane].v0=g.hi;
    if !skip_sigma {
        wg_hi[lane].v1=s0.hi;
        wg_hi[lane].v2=s1.hi;
        wg_hi[lane].v3=s2.hi;
    }
    if compensated {
        wg_lo[lane].v0=g.lo;
        if !skip_sigma {
            wg_lo[lane].v1=s0.lo;
            wg_lo[lane].v2=s1.lo;
            wg_lo[lane].v3=s2.lo;
        }
    }
    workgroupBarrier();

    for(var stride=32u;stride>0u;stride>>=1u) {
        if lane<stride {
            if compensated {
                let p0=add4(add4(Pair4(wg_hi[lane].v0,wg_lo[lane].v0),wg_hi[lane+stride].v0),wg_lo[lane+stride].v0);
                wg_hi[lane].v0=p0.hi;
                wg_lo[lane].v0=p0.lo;
                if !skip_sigma {
                    let p1=add4(add4(Pair4(wg_hi[lane].v1,wg_lo[lane].v1),wg_hi[lane+stride].v1),wg_lo[lane+stride].v1);
                    let p2=add4(add4(Pair4(wg_hi[lane].v2,wg_lo[lane].v2),wg_hi[lane+stride].v2),wg_lo[lane+stride].v2);
                    let p3=add4(add4(Pair4(wg_hi[lane].v3,wg_lo[lane].v3),wg_hi[lane+stride].v3),wg_lo[lane+stride].v3);
                    wg_hi[lane].v1=p1.hi;wg_lo[lane].v1=p1.lo;
                    wg_hi[lane].v2=p2.hi;wg_lo[lane].v2=p2.lo;
                    wg_hi[lane].v3=p3.hi;wg_lo[lane].v3=p3.lo;
                }
            } else {
                wg_hi[lane].v0+=wg_hi[lane+stride].v0;
                if !skip_sigma {
                    wg_hi[lane].v1+=wg_hi[lane+stride].v1;
                    wg_hi[lane].v2+=wg_hi[lane+stride].v2;
                    wg_hi[lane].v3+=wg_hi[lane+stride].v3;
                }
            }
        }
        workgroupBarrier();
    }

    if lane==0u {
        var h=direct[i];
        var l=direct[n+i];
        var mg=add4(Pair4(h.gi,l.gi),wg_hi[0].v0);
        if compensated {mg=add4(mg,wg_lo[0].v0);}
        h.gi=mg.hi;
        l.gi=mg.lo;
        if skip_sigma {
            h.sigma0=vec4<f32>(0.0);l.sigma0=vec4<f32>(0.0);
            h.sigma1=vec4<f32>(0.0);l.sigma1=vec4<f32>(0.0);
            h.sigma2=vec4<f32>(0.0);l.sigma2=vec4<f32>(0.0);
        } else {
            var ms0=add4(Pair4(h.sigma0,l.sigma0),wg_hi[0].v1);
            var ms1=add4(Pair4(h.sigma1,l.sigma1),wg_hi[0].v2);
            var ms2=add4(Pair4(h.sigma2,l.sigma2),wg_hi[0].v3);
            if compensated {
                ms0=add4(ms0,wg_lo[0].v1);
                ms1=add4(ms1,wg_lo[0].v2);
                ms2=add4(ms2,wg_lo[0].v3);
            }
            h.sigma0=ms0.hi;l.sigma0=ms0.lo;
            h.sigma1=ms1.hi;l.sigma1=ms1.lo;
            h.sigma2=ms2.hi;l.sigma2=ms2.lo;
        }
        h.cn.z=atoms[i].descriptor.x;
        l.cn.z=0.0;
        result[2u+i]=h;
        result[2u+n+i]=l;
    }
}

// 64-lane parallel tree reduction over atoms (dispatch [1, 1, 1]).
@compute @workgroup_size(64,1,1)
fn d4_reduce_main(@builtin(local_invocation_id) local:vec3<u32>) {
    let lane=local.x;
    if !dimensions() {
        if lane==0u {atomicOr(&status,1u);}
        return;
    }
    let n=config.counts.x;
    let compensated=config.counts.z!=0u;

    var s0=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s1=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s2=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s3=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s4=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s5=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s6=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));
    var s7=Pair4(vec4<f32>(0.0),vec4<f32>(0.0));

    for(var i=lane;i<n;i+=64u) {
        let h=result[2u+i];
        let l=result[2u+n+i];
        if !(finite4(h.gi)&&finite4(h.gj)&&finite4(h.gk)&&finite4(h.sigma0)
            &&finite4(h.sigma1)&&finite4(h.sigma2)&&finite4(h.cn)&&finite4(h.q)
            &&finite4(l.gi)&&finite4(l.gj)&&finite4(l.gk)&&finite4(l.sigma0)
            &&finite4(l.sigma1)&&finite4(l.sigma2)&&finite4(l.cn)&&finite4(l.q)) {
            atomicOr(&status,8u);
        }
        s0=add4(add4(s0,h.gi),l.gi);
        s1=add4(add4(s1,h.gj),l.gj);
        s2=add4(add4(s2,h.gk),l.gk);
        s3=add4(add4(s3,h.sigma0),l.sigma0);
        s4=add4(add4(s4,h.sigma1),l.sigma1);
        s5=add4(add4(s5,h.sigma2),l.sigma2);
        s6=add4(add4(s6,h.cn),l.cn);
        s7=add4(add4(s7,h.q),l.q);
    }

    // Pass 1: reduce gi, gj, gk, sigma0
    wg_hi[lane]=Chain4(s0.hi,s1.hi,s2.hi,s3.hi);
    if compensated {wg_lo[lane]=Chain4(s0.lo,s1.lo,s2.lo,s3.lo);}
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u) {
        if lane<stride {
            if compensated {
                let p0=add4(add4(Pair4(wg_hi[lane].v0,wg_lo[lane].v0),wg_hi[lane+stride].v0),wg_lo[lane+stride].v0);
                let p1=add4(add4(Pair4(wg_hi[lane].v1,wg_lo[lane].v1),wg_hi[lane+stride].v1),wg_lo[lane+stride].v1);
                let p2=add4(add4(Pair4(wg_hi[lane].v2,wg_lo[lane].v2),wg_hi[lane+stride].v2),wg_lo[lane+stride].v2);
                let p3=add4(add4(Pair4(wg_hi[lane].v3,wg_lo[lane].v3),wg_hi[lane+stride].v3),wg_lo[lane+stride].v3);
                wg_hi[lane]=Chain4(p0.hi,p1.hi,p2.hi,p3.hi);
                wg_lo[lane]=Chain4(p0.lo,p1.lo,p2.lo,p3.lo);
            } else {
                wg_hi[lane].v0+=wg_hi[lane+stride].v0;
                wg_hi[lane].v1+=wg_hi[lane+stride].v1;
                wg_hi[lane].v2+=wg_hi[lane+stride].v2;
                wg_hi[lane].v3+=wg_hi[lane+stride].v3;
            }
        }
        workgroupBarrier();
    }
    var out_hi0:Chain4;
    var out_lo0:Chain4;
    if lane==0u {
        out_hi0=wg_hi[0];
        if compensated {out_lo0=wg_lo[0];}
    }
    workgroupBarrier();

    // Pass 2: reduce sigma1, sigma2, cn, q
    wg_hi[lane]=Chain4(s4.hi,s5.hi,s6.hi,s7.hi);
    if compensated {wg_lo[lane]=Chain4(s4.lo,s5.lo,s6.lo,s7.lo);}
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u) {
        if lane<stride {
            if compensated {
                let p0=add4(add4(Pair4(wg_hi[lane].v0,wg_lo[lane].v0),wg_hi[lane+stride].v0),wg_lo[lane+stride].v0);
                let p1=add4(add4(Pair4(wg_hi[lane].v1,wg_lo[lane].v1),wg_hi[lane+stride].v1),wg_lo[lane+stride].v1);
                let p2=add4(add4(Pair4(wg_hi[lane].v2,wg_lo[lane].v2),wg_hi[lane+stride].v2),wg_lo[lane+stride].v2);
                let p3=add4(add4(Pair4(wg_hi[lane].v3,wg_lo[lane].v3),wg_hi[lane+stride].v3),wg_lo[lane+stride].v3);
                wg_hi[lane]=Chain4(p0.hi,p1.hi,p2.hi,p3.hi);
                wg_lo[lane]=Chain4(p0.lo,p1.lo,p2.lo,p3.lo);
            } else {
                wg_hi[lane].v0+=wg_hi[lane+stride].v0;
                wg_hi[lane].v1+=wg_hi[lane+stride].v1;
                wg_hi[lane].v2+=wg_hi[lane+stride].v2;
                wg_hi[lane].v3+=wg_hi[lane+stride].v3;
            }
        }
        workgroupBarrier();
    }

    if lane==0u {
        let out_hi1=wg_hi[0];
        var out_lo1:Chain4;
        if compensated {out_lo1=wg_lo[0];}
        result[0]=Response(out_hi0.v0,out_hi0.v1,out_hi0.v2,out_hi0.v3,out_hi1.v0,out_hi1.v1,out_hi1.v2,out_hi1.v3);
        result[1]=Response(out_lo0.v0,out_lo0.v1,out_lo0.v2,out_lo0.v3,out_lo1.v0,out_lo1.v1,out_lo1.v2,out_lo1.v3);
    }
}
