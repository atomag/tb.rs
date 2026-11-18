// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct dual-basis H0, Pulay and moment-potential contraction.
// Sources: xtb/h0/resident_response.rs, h0/assembly.rs, final_derivatives.rs.
// Normal and H0-scaled integral Jets are produced on device from independent
// primitive buffers. Sources are the existing ResidentSources [hi,lo] layout;
// W includes the resident exchange overlap adjoint, and Vs its shell handoff.
// Potentials in sources default to internal xx,xy,xz,yy,yz,zz order (more.y=0).
// Set more.y=1 for explicit xx,xy,yy,xz,yz,zz. No implicit packing assumption.
// Output size 160 B: common Response plus image-local dipole adjoints for i,j.
// q = normal qeff i,j and H0 qeff i,j; cn = internal CN i,j.
// Compact pair metadata retains row/column shells, mode flags, multiplicity,
// integer image and hscale. Jet offsets are fixed-stride and derived from the pair index.
// Mode bits: 1=EHT,2=normal terms,4=Cartesian/strain,8=central onsite normal
// (one moment endpoint),16=image-local anisotropy. Anisotropy central tasks are
// the lower shell triangle; ordinary central normal tasks are the full triangle.
// Raw dE/dstrain is output when more.z=0; more.z=1 symmetrizes as the CPU H0 writer.
struct Jet {g:vec4<f32>,q:vec4<f32>,};
struct Params {counts:vec4<u32>,offsets:vec4<u32>,more:vec4<u32>,cell0:vec4<f32>,cell1:vec4<f32>,cell2:vec4<f32>,}; // pairs,shells,atoms,nao; P,W,Vs,VD; VQ,quad order,strain mode,0
struct Atom {position_cn:vec4<f32>,field:vec4<f32>,};
struct Shell {indices:vec4<u32>,parameters:vec4<f32>,polynomial:vec4<f32>,}; // atom,AO first,l,source shell; Hbase,dH/dCN,radius,0; sqrt,linear,quadratic,0
struct Pair {info:vec4<u32>,image_scale:vec4<i32>,}; // row shell,col shell,mode,multiplicity bits; image xyz,hscale bits
struct Output {gi:vec4<f32>,gj:vec4<f32>,gk:vec4<f32>,sigma0:vec4<f32>,sigma1:vec4<f32>,sigma2:vec4<f32>,cn:vec4<f32>,q:vec4<f32>,anis_i:vec4<f32>,anis_j:vec4<f32>,};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> atoms:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> shells:array<Shell>;
@group(0) @binding(3) var<storage,read> pairs:array<Pair>;
@group(0) @binding(4) var<storage,read> sources:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read> normal:array<Jet>;
@group(0) @binding(6) var<storage,read> scaled:array<Jet>;
@group(0) @binding(7) var<storage,read_write> output:array<Output>;
@group(0) @binding(8) var<storage,read_write> status:atomic<u32>;
var<workgroup> gradients:array<vec4<f32>,64>;
var<workgroup> basis_adjoints:array<vec4<f32>,64>;
var<workgroup> cn_adjoints:array<vec4<f32>,64>;
var<workgroup> anis_i:array<vec4<f32>,64>;
var<workgroup> anis_j:array<vec4<f32>,64>;
fn finite4(x:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn value(index:u32)->f32 {let v=sources[index];return v.x+v.y;}
fn source_range(offset:u32,count:u32)->bool {return offset<=arrayLength(&sources)&&count<=arrayLength(&sources)-offset;}
fn atom_state(index:u32)->Atom {
    return Atom(atoms[1u+params.counts.z+2u*index], atoms[1u+index]);
}
fn layout_valid()->bool {
    let n=params.counts.w;
    return n>0u&&n<=arrayLength(&sources)/n&&params.counts.y<=arrayLength(&shells)&&arrayLength(&atoms)>0u&&params.counts.z<=(arrayLength(&atoms)-1u)/3u
        &&source_range(params.offsets.x,n*n)&&source_range(params.offsets.y,n*n)&&source_range(params.offsets.z,params.counts.y)
        &&source_range(params.offsets.w,3u*params.counts.z)&&source_range(params.more.x,6u*params.counts.z)&&params.more.y<=1u&&params.more.z<=1u&&params.more.w>0u;
}
fn shell_valid(s:Shell)->bool {return s.indices.x<params.counts.z&&s.indices.z<=3u&&s.indices.w<params.counts.y&&s.indices.y<=params.counts.w&&2u*s.indices.z+1u<=params.counts.w-s.indices.y&&finite4(s.parameters)&&finite4(s.polynomial);}
fn field(atom:u32,component:u32,quadrupole:bool)->f32 {
    if !quadrupole {return value(params.offsets.w+3u*atom+component)+atom_state(atom).field[component];}
    var c=component;if params.more.y==0u {c=array<u32,6>(0u,1u,3u,2u,4u,5u)[component];}
    return value(params.more.x+6u*atom+c);
}
fn polynomial(s:Shell,r:f32,rad:f32)->vec2<f32> {
    let root=sqrt(r/rad);let p=s.polynomial.xyz;
    return vec2<f32>(1.0+p.x*root+p.y*r/rad+p.z*r*r/rad,p.x*0.5/(rad*root)+p.y/rad+2.0*p.z*r/rad);
}
fn add_jet(sum:ptr<function,Jet>,v:Jet,coefficient:f32) {(*sum).g+=coefficient*v.g;(*sum).q+=coefficient*v.q;}
fn store(index:u32,o:Output) {
    if !finite4(o.gi)||!finite4(o.gj)||!finite4(o.sigma0)||!finite4(o.sigma1)||!finite4(o.sigma2)||!finite4(o.cn)||!finite4(o.q)||!finite4(o.anis_i)||!finite4(o.anis_j) {
        atomicOr(&status,8u);var zero:Output;output[index]=zero;return;
    }
    output[index]=o;
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_h0_contract_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let index=group.x+group.y*grid.x;if index>=params.counts.x {return;}
    if index>=arrayLength(&pairs)||index>=arrayLength(&output)||!layout_valid() {atomicOr(&status,1u);return;}
    let pair=pairs[index];if pair.info.z==0xffffffffu {if lane==0u {var zero:Output;output[index]=zero;}return;}if pair.info.x>=params.counts.y||pair.info.y>=params.counts.y {atomicOr(&status,1u);return;}
    let sj=shells[pair.info.x];let si=shells[pair.info.y];if !shell_valid(si)||!shell_valid(sj) {atomicOr(&status,1u);return;}
    let i=si.indices.x;let j=sj.indices.x;let ni=2u*si.indices.z+1u;let nj=2u*sj.indices.z+1u;let count=ni*nj;
    if index>0xffffffffu/params.more.w||index>0xffffffffu/(19u*params.more.w) {atomicOr(&status,1u);return;}
    let normal_base=index*19u*params.more.w;let scaled_base=index*params.more.w;
    if normal_base>arrayLength(&normal)||19u*count>arrayLength(&normal)-normal_base||scaled_base>arrayLength(&scaled)||count>arrayLength(&scaled)-scaled_base {atomicOr(&status,1u);return;}
    let image=vec3<f32>(pair.image_scale.xyz);let r=atom_state(i).position_cn.xyz-atom_state(j).position_cn.xyz-params.cell0.xyz*image.x-params.cell1.xyz*image.y-params.cell2.xyz*image.z;
    let distance=length(r);let central=distance<1.0e-12;let m=bitcast<f32>(pair.info.w);let hscale0=bitcast<f32>(pair.image_scale.w);let flags=pair.info.z;
    let normal_weight=select(m,2.0,(flags&8u)!=0u);
    var ge=vec4<f32>(0.0);var ba=vec4<f32>(0.0);var ca=vec4<f32>(0.0);var adi=vec4<f32>(0.0);var adj=vec4<f32>(0.0);
    if lane<count {
        let row=sj.indices.y+lane/ni;let col=si.indices.y+lane%ni;let matrix=row*params.counts.w+col;
        let p=value(params.offsets.x+matrix);let w=value(params.offsets.y+matrix);let vs=value(params.offsets.z+si.indices.w)+value(params.offsets.z+sj.indices.w);
        if !finite4(vec4<f32>(p,w,vs,distance))||!finite4(vec4<f32>(m,hscale0,0.0,0.0))||!finite4(atom_state(i).position_cn)||!finite4(atom_state(j).position_cn)||!finite4(atom_state(i).field)||!finite4(atom_state(j).field) {atomicOr(&status,4u);}
        if (flags&1u)!=0u&&!central {
            let rad=max(si.parameters.z+sj.parameters.z,1e-12);let pi=polynomial(si,distance,rad);let pj=polynomial(sj,distance,rad);
            let hi=si.parameters.x+si.parameters.y*atom_state(i).position_cn.w;let hj=sj.parameters.x+sj.parameters.y*atom_state(j).position_cn.w;
            let hscale=hscale0*pi.x*pj.x;let h=0.5*(hi+hj)*hscale;let dh=0.5*(hi+hj)*hscale0*(pi.y*pj.x+pi.x*pj.y);
            let s=scaled[scaled_base+lane];
            ge+=m*p*vec4<f32>(h*s.g.yzw+s.g.x*dh*r/distance,h*s.g.x);
            ba+=vec4<f32>(0.0,0.0,m*p*h*s.q.xy);
            ca+=vec4<f32>(0.5*m*p*s.g.x*hscale*vec2<f32>(si.parameters.y,sj.parameters.y),0.0,0.0);
        }
        if (flags&2u)!=0u {
            let base=normal_base+19u*lane;var contraction:Jet;
            add_jet(&contraction,normal[base],-0.5*p*vs-w);
            for(var c=0u;c<3u;c+=1u) {
                add_jet(&contraction,normal[base+1u+c],-0.5*p*field(i,c,false));
                if (flags&8u)==0u {add_jet(&contraction,normal[base+10u+c],-0.5*p*field(j,c,false));}
            }
            for(var c=0u;c<6u;c+=1u) {
                add_jet(&contraction,normal[base+4u+c],-0.5*p*field(i,c,true));
                if (flags&8u)==0u {add_jet(&contraction,normal[base+13u+c],-0.5*p*field(j,c,true));}
            }
            ge+=m*vec4<f32>(contraction.g.yzw,contraction.g.x);ba+=vec4<f32>(normal_weight*contraction.q.xy,0.0,0.0);
        }
        if (flags&16u)!=0u {
            let base=normal_base+19u*lane;
            if !central {
                // Translated self images write one AO block in the forward H1.
                var weight=p;
                if i!=j {weight+=value(params.offsets.x+col*params.counts.w+row);}
                let factor=-0.5*weight;
                for(var c=0u;c<3u;c+=1u) {adi[c]=factor*normal[base+1u+c].g.x;adj[c]=factor*normal[base+10u+c].g.x;}
            } else {
                let factor=-p*select(1.0,2.0,pair.info.x!=pair.info.y);
                for(var c=0u;c<3u;c+=1u) {adi[c]=factor*normal[base+1u+c].g.x;}
            }
        }
    }
    gradients[lane]=ge;basis_adjoints[lane]=ba;cn_adjoints[lane]=ca;anis_i[lane]=adi;anis_j[lane]=adj;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {gradients[lane]+=gradients[lane+stride];basis_adjoints[lane]+=basis_adjoints[lane+stride];cn_adjoints[lane]+=cn_adjoints[lane+stride];anis_i[lane]+=anis_i[lane+stride];anis_j[lane]+=anis_j[lane+stride];}
        workgroupBarrier();
    }
    if lane==0u {
        var o:Output;let g=gradients[0].xyz;o.gi.w=gradients[0].w;
        if (flags&4u)!=0u {
            if i!=j {o.gi=gradients[0];o.gj=vec4<f32>(-g,0.0);}
            var sigma0=g.x*r;var sigma1=g.y*r;var sigma2=g.z*r;
            if params.more.z==1u {sigma0=0.5*(sigma0+r.x*g);sigma1=0.5*(sigma1+r.y*g);sigma2=0.5*(sigma2+r.z*g);}
            o.sigma0=vec4<f32>(sigma0,0.0);o.sigma1=vec4<f32>(sigma1,0.0);o.sigma2=vec4<f32>(sigma2,0.0);
        }
        o.q=basis_adjoints[0];o.cn=cn_adjoints[0];o.anis_i=anis_i[0];o.anis_j=anis_j[0];store(index,o);
    }
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_h0_onsite_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let shell=gid.x+gid.y*grid.x*64u;if shell>=params.counts.y {return;}
    if !layout_valid()||shell>=arrayLength(&output) {atomicOr(&status,1u);return;}let s=shells[shell];if !shell_valid(s) {atomicOr(&status,1u);return;}
    var sum=0.0;for(var c=0u;c<2u*s.indices.z+1u;c+=1u) {let ao=s.indices.y+c;sum+=value(params.offsets.x+ao*params.counts.w+ao);}
    var o:Output;o.gi.w=sum*(s.parameters.x+s.parameters.y*atom_state(s.indices.x).position_cn.w);o.cn.x=sum*s.parameters.y;store(shell,o);
}
