// SPDX-License-Identifier: LGPL-3.0-or-later
// Source: integral/multipole_grad.rs and gxtb_multipole_shell_pair_main.wgsl.
// Exact Gaussian raising/lowering derivative; no finite differences or CPU dI.
// Both center-local origins are evaluated. The derivative is with respect to the
// column center i at fixed row j, including motion of the column-local operator.
// Encode Cartesian then spherical passes. Bounded tiles are selected by offsets;
// no tensor dimension proportional to 3*nat is created.
// Jet = value, d/dR_i xyz, d/dqeff_i, d/dqeff_j, padding. Size 32 B.
// Channels: S,Di(x,y,z),Qi(xx,xy,yy,xz,yz,zz),Dj,Qj. Q is traceless in spherical output.
struct Jet {g:vec4<f32>,q:vec4<f32>,};
struct Params {counts:vec4<u32>,values:vec4<f32>,cell0:vec4<f32>,cell1:vec4<f32>,cell2:vec4<f32>,}; // pair,shell,atom,primitive; intcut
struct Shell {indices:vec4<u32>,}; // owner,primitive offset/count,angular
struct Pair {info:vec4<u32>,image_scale:vec4<i32>,}; // row shell,column shell,mode,multiplicity bits; image xyz,hscale bits
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> shells:array<Shell>;
@group(0) @binding(3) var<storage,read> primitives:array<vec4<f32>>; // exponent,coefficient,dc/dqeff,0 (device-prepared)
@group(0) @binding(4) var<storage,read> pairs:array<Pair>;
@group(0) @binding(5) var<storage,read_write> cartesian:array<Jet>;
@group(0) @binding(6) var<storage,read_write> spherical:array<Jet>;
@group(0) @binding(7) var<storage,read_write> status:atomic<u32>;
const D_TRAFO:array<f32,30>=array<f32,30>(
    0.0,0.0,0.0,1.7320508,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.7320508,
    -0.5,-0.5,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.7320508,0.0,
    0.8660254,-0.8660254,0.0,0.0,0.0,0.0);
const F_TRAFO:array<f32,70>=array<f32,70>(
    0.0,-0.7905694,0.0,2.3717082,0.0,0.0,0.0,0.0,0.0,0.0,
    0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.8729835,
    0.0,-0.61237246,0.0,-0.61237246,0.0,0.0,0.0,0.0,2.4494898,0.0,
    0.0,0.0,1.0,0.0,-1.5,0.0,-1.5,0.0,0.0,0.0,
    -0.61237246,0.0,0.0,0.0,0.0,-0.61237246,0.0,2.4494898,0.0,0.0,
    0.0,0.0,0.0,0.0,1.9364917,0.0,-1.9364917,0.0,0.0,0.0,
    0.7905694,0.0,0.0,0.0,0.0,-2.3717082,0.0,0.0,0.0,0.0);
fn finite4(x:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn ncart(l:u32)->u32 {return (l+1u)*(l+2u)/2u;}
fn nsph(l:u32)->u32 {return 2u*l+1u;}
fn powers(l:u32,i:u32)->vec3<u32> {
    if l==0u {return vec3<u32>(0u);}if l==1u {if i==0u {return vec3<u32>(0u,1u,0u);}if i==1u {return vec3<u32>(0u,0u,1u);}return vec3<u32>(1u,0u,0u);}
    if l==2u {switch i {case 0u:{return vec3<u32>(2u,0u,0u);}case 1u:{return vec3<u32>(0u,2u,0u);}case 2u:{return vec3<u32>(0u,0u,2u);}case 3u:{return vec3<u32>(1u,1u,0u);}case 4u:{return vec3<u32>(1u,0u,1u);}default:{return vec3<u32>(0u,1u,1u);}}}
    switch i {case 0u:{return vec3<u32>(3u,0u,0u);}case 1u:{return vec3<u32>(0u,3u,0u);}case 2u:{return vec3<u32>(0u,0u,3u);}case 3u:{return vec3<u32>(2u,1u,0u);}case 4u:{return vec3<u32>(2u,0u,1u);}case 5u:{return vec3<u32>(1u,2u,0u);}case 6u:{return vec3<u32>(0u,2u,1u);}case 7u:{return vec3<u32>(1u,0u,2u);}case 8u:{return vec3<u32>(0u,1u,2u);}default:{return vec3<u32>(1u);}}
}
fn transform(l:u32,s:u32,c:u32)->f32 {
    if l<2u {return select(0.0,1.0,s==c);}if l==2u {return D_TRAFO[s*6u+c];}return F_TRAFO[s*10u+c];
}
// Normalized Gaussian moment I(a,b): raise the column power, then the row.
// s/p/d/f plus a quadratic operator and one derivative require at most 7*6 values.
fn axis_moments(li:u32,lj:u32,r:f32,ai:f32,aj:f32)->array<vec2<f32>,5> {
    let inverse=1.0/(ai+aj);let half=0.5*inverse;
    let pa=-r*aj*inverse;let pb=r*ai*inverse;
    var moments:array<f32,42>;moments[0]=1.0;
    for(var a=1u;a<=li+3u;a+=1u) {
        var v=pa*moments[(a-1u)*6u];
        if a>1u {v+=f32(a-1u)*half*moments[(a-2u)*6u];}
        moments[a*6u]=v;
    }
    for(var b=1u;b<=lj+2u;b+=1u) {
        for(var a=0u;a<=li+3u;a+=1u) {
            var v=pb*moments[a*6u+b-1u];
            if a>0u {v+=f32(a)*half*moments[(a-1u)*6u+b-1u];}
            if b>1u {v+=f32(b-1u)*half*moments[a*6u+b-2u];}
            moments[a*6u+b]=v;
        }
    }
    var values:array<vec2<f32>,5>;
    for(var channel=0u;channel<5u;channel+=1u) {
        var a=li;var b=lj;
        if channel<=2u {a+=channel;}else{b+=channel-2u;}
        var derivative=2.0*ai*moments[(a+1u)*6u+b];
        if a>0u {derivative-=f32(a)*moments[(a-1u)*6u+b];}
        values[channel]=vec2<f32>(moments[a*6u+b],derivative);
    }
    return values;
}
fn moment_power(channel:u32)->vec3<u32> {
    let ch=select(channel,channel-9u,channel>=10u);
    if ch==0u {return vec3<u32>(0u);}if ch<4u {var v=vec3<u32>(0u);v[ch-1u]=1u;return v;}
    switch ch {case 4u:{return vec3<u32>(2u,0u,0u);}case 5u:{return vec3<u32>(1u,1u,0u);}case 6u:{return vec3<u32>(0u,2u,0u);}case 7u:{return vec3<u32>(1u,0u,1u);}case 8u:{return vec3<u32>(0u,1u,1u);}default:{return vec3<u32>(0u,0u,2u);}}
}
fn shell_valid(s:Shell)->bool {return s.indices.w<=3u&&s.indices.x<params.counts.z&&s.indices.z>0u&&s.indices.y<=params.counts.w&&s.indices.z<=params.counts.w-s.indices.y;}
fn pair_valid(pair:Pair,index:u32)->bool {
    if pair.info.x>=params.counts.y||pair.info.y>=params.counts.y {return false;}
    let row=shells[pair.info.x];let col=shells[pair.info.y];if !shell_valid(row)||!shell_valid(col) {return false;}
    let cart_stride=u32(params.values.y);let spherical_stride=u32(params.values.z);
    if cart_stride==0u||spherical_stride==0u||index>0xffffffffu/cart_stride||index>0xffffffffu/spherical_stride {return false;}
    let cart_base=index*cart_stride;let spherical_base=index*spherical_stride;
    return cart_base<=arrayLength(&cartesian)&&spherical_base<=arrayLength(&spherical)
        &&19u*ncart(row.indices.w)*ncart(col.indices.w)<=arrayLength(&cartesian)-cart_base
        &&19u*nsph(row.indices.w)*nsph(col.indices.w)<=arrayLength(&spherical)-spherical_base;
}
fn layout_valid()->bool {return params.counts.x<=arrayLength(&pairs)&&params.counts.y<=arrayLength(&shells)&&params.counts.z<=arrayLength(&positions)&&params.counts.w<=arrayLength(&primitives)&&finite4(params.values)&&params.values.x>0.0&&params.values.y>=1.0&&params.values.z>=1.0;}
@compute @workgroup_size(64,1,1)
fn gxtb_response_integral_cartesian_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let index=group.x+group.y*grid.x;if index>=params.counts.x {return;}
    if !layout_valid() {atomicOr(&status,1u);return;}let pair=pairs[index];if pair.info.z==0xffffffffu {return;}if !pair_valid(pair,index) {atomicOr(&status,1u);return;}
    let sj=shells[pair.info.x];let si=shells[pair.info.y];let nj=ncart(sj.indices.w);let ni=ncart(si.indices.w);
    let cart_base=index*u32(params.values.y);
    for(var element=lane;element<ni*nj;element+=64u) {
        for(var ch=0u;ch<19u;ch+=1u) {var zero:Jet;cartesian[cart_base+19u*element+ch]=zero;}
        let image=vec3<f32>(pair.image_scale.xyz);let r=positions[si.indices.x].xyz-positions[sj.indices.x].xyz-params.cell0.xyz*image.x-params.cell1.xyz*image.y-params.cell2.xyz*image.z;
        if !finite4(vec4<f32>(r,params.values.x))||params.values.x<=0.0 {atomicOr(&status,4u);continue;}
        let li=powers(si.indices.w,element%ni);let lj=powers(sj.indices.w,element/ni);var sums:array<Jet,19>;var errors:array<Jet,19>;
        for(var ip=0u;ip<si.indices.z;ip+=1u) {let pi=primitives[si.indices.y+ip];
            for(var jp=0u;jp<sj.indices.z;jp+=1u) {let pj=primitives[sj.indices.y+jp];
                if !finite4(pi)||!finite4(pj)||pi.x<=0.0||pj.x<=0.0 {atomicOr(&status,4u);continue;}
                let p=pi.x+pj.x;let est=pi.x*pj.x/p*dot(r,r);if est>params.values.x {continue;}
                let pre=5.568327996831708*exp(-est)/(p*sqrt(p));let cc=pre*pi.y*pj.y;let cq=pre*vec4<f32>(pi.z*pj.y,pi.y*pj.z,0.0,0.0);
                let xm=axis_moments(li.x,lj.x,r.x,pi.x,pj.x);
                let ym=axis_moments(li.y,lj.y,r.y,pi.x,pj.x);
                let zm=axis_moments(li.z,lj.z,r.z,pi.x,pj.x);
                for(var ch=0u;ch<19u;ch+=1u) {
                    let power=moment_power(ch);let row_origin=ch>=10u;
                    let x=xm[power.x+select(0u,2u,row_origin&&power.x>0u)];
                    let y=ym[power.y+select(0u,2u,row_origin&&power.y>0u)];
                    let z=zm[power.z+select(0u,2u,row_origin&&power.z>0u)];
                    let value=vec4<f32>(x.x*y.x*z.x,x.y*y.x*z.x,x.x*y.y*z.x,x.x*y.x*z.y);
                    let vg=cc*value-errors[ch].g;let ng=sums[ch].g+vg;errors[ch].g=(ng-sums[ch].g)-vg;sums[ch].g=ng;
                    let vq=cq*value.x-errors[ch].q;let nq=sums[ch].q+vq;errors[ch].q=(nq-sums[ch].q)-vq;sums[ch].q=nq;
                }
            }
        }
        for(var ch=0u;ch<19u;ch+=1u) {
            let v=Jet(sums[ch].g-errors[ch].g,sums[ch].q-errors[ch].q);
            if !finite4(v.g)||!finite4(v.q) {atomicOr(&status,8u);}else {cartesian[cart_base+19u*element+ch]=v;}
        }
    }
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_integral_spherical_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let index=group.x+group.y*grid.x;if index>=params.counts.x {return;}if !layout_valid() {atomicOr(&status,1u);return;}
    let pair=pairs[index];if pair.info.z==0xffffffffu {return;}if !pair_valid(pair,index) {atomicOr(&status,1u);return;}let sj=shells[pair.info.x];let si=shells[pair.info.y];let nr=nsph(sj.indices.w);let nc=nsph(si.indices.w);
    let cart_base=index*u32(params.values.y);let spherical_base=index*u32(params.values.z);
    for(var element=lane;element<nr*nc;element+=64u) {
        var values:array<Jet,19>;
        for(var r=0u;r<ncart(sj.indices.w);r+=1u) {let cr=transform(sj.indices.w,element/nc,r);if cr==0.0 {continue;}
            for(var c=0u;c<ncart(si.indices.w);c+=1u) {let coeff=cr*transform(si.indices.w,element%nc,c);if coeff==0.0 {continue;}
                for(var ch=0u;ch<19u;ch+=1u) {let v=cartesian[cart_base+19u*(r*ncart(si.indices.w)+c)+ch];values[ch].g+=coeff*v.g;values[ch].q+=coeff*v.q;}
            }
        }
        for(var origin=0u;origin<2u;origin+=1u) {
            let base=4u+9u*origin;let tr=Jet(values[base].g+values[base+2u].g+values[base+5u].g,values[base].q+values[base+2u].q+values[base+5u].q);
            for(var ch=0u;ch<6u;ch+=1u) {values[base+ch].g*=1.5;values[base+ch].q*=1.5;
                if ch==0u||ch==2u||ch==5u {values[base+ch].g-=0.5*tr.g;values[base+ch].q-=0.5*tr.q;}
            }
        }
        for(var ch=0u;ch<19u;ch+=1u) {let v=values[ch];if !finite4(v.g)||!finite4(v.q) {atomicOr(&status,8u);}spherical[spherical_base+19u*element+ch]=v;}
    }
}
