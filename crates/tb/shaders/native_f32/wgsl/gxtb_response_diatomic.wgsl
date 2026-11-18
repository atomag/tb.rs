// SPDX-License-Identifier: LGPL-3.0-or-later
// Source-backed sigma/pi/delta scaling of physical two-centre Gaussian overlaps.
// Sources: ceh/diat_trafo.rs and gxtb_diatomic_scaled_overlap_main.wgsl.
// An adaptive orthonormal frame replaces singular polar-angle derivatives. The
// roll is arbitrary: equal pi and delta scaling makes the transformed physical
// Gaussian block gauge independent. f functions are unchanged by the model.
// Jet ABI matches gxtb_response_integrals.wgsl. Input channels are strided by 19;
// output has one scaled-overlap Jet per spherical AO pair. No CPU rotation/dO.
struct Jet {g:vec4<f32>,q:vec4<f32>,};
struct Params {counts:vec4<u32>,cell0:vec4<f32>,cell1:vec4<f32>,cell2:vec4<f32>,}; // pairs,shells,atoms,0
struct Shell {indices:vec4<u32>,scales:vec4<f32>,}; // owner,l,0,0; sigma,pi,delta,0
struct Pair {info:vec4<u32>,image_scale:vec4<i32>,}; // row shell,col shell,mode,multiplicity bits; image xyz,hscale bits
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> shells:array<Shell>;
@group(0) @binding(3) var<storage,read> pairs:array<Pair>;
@group(0) @binding(4) var<storage,read> input:array<Jet>;
@group(0) @binding(5) var<storage,read_write> output:array<Jet>;
@group(0) @binding(6) var<storage,read_write> status:atomic<u32>;
var<workgroup> row_rotation:array<vec4<f32>,49>;
var<workgroup> col_rotation:array<vec4<f32>,49>;
var<workgroup> stage0:array<Jet,49>;
var<workgroup> stage1:array<Jet,49>;
var<workgroup> valid:u32;
fn finite4(x:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn constant(x:f32)->vec4<f32> {return vec4<f32>(x,0.0,0.0,0.0);}
fn multiply(a:vec4<f32>,b:vec4<f32>)->vec4<f32> {return vec4<f32>(a.x*b.x,a.yzw*b.x+a.x*b.yzw);}
fn reciprocal(a:vec4<f32>)->vec4<f32> {return vec4<f32>(1.0/a.x,-a.yzw/(a.x*a.x));}
fn square_root(a:vec4<f32>)->vec4<f32> {let root=sqrt(a.x);return vec4<f32>(root,0.5*a.yzw/root);}
fn jmul(a:Jet,b:vec4<f32>)->Jet {return Jet(multiply(a.g,b),a.q*b.x);}
fn jadd(a:Jet,b:Jet)->Jet {return Jet(a.g+b.g,a.q+b.q);}
fn cross_dual(a:array<vec4<f32>,3>,b:array<vec4<f32>,3>)->array<vec4<f32>,3> {
    return array<vec4<f32>,3>(multiply(a[1],b[2])-multiply(a[2],b[1]),multiply(a[2],b[0])-multiply(a[0],b[2]),multiply(a[0],b[1])-multiply(a[1],b[0]));
}
fn normalize_dual(a:array<vec4<f32>,3>)->array<vec4<f32>,3> {
    let inv=reciprocal(square_root(multiply(a[0],a[0])+multiply(a[1],a[1])+multiply(a[2],a[2])));
    return array<vec4<f32>,3>(multiply(a[0],inv),multiply(a[1],inv),multiply(a[2],inv));
}
fn rotation(l:u32,row:u32,col:u32,r:vec3<f32>)->vec4<f32> {
    if l==0u||l==3u||dot(r,r)<=1.0e-24 {return constant(select(0.0,1.0,row==col));}
    let n=normalize_dual(array<vec4<f32>,3>(vec4<f32>(r.x,1.0,0.0,0.0),vec4<f32>(r.y,0.0,1.0,0.0),vec4<f32>(r.z,0.0,0.0,1.0)));
    var axis=array<vec4<f32>,3>(constant(1.0),constant(0.0),constant(0.0));
    if abs(n[0].x)>0.8 {axis=array<vec4<f32>,3>(constant(0.0),constant(1.0),constant(0.0));}
    let x=normalize_dual(cross_dual(axis,n));let y=cross_dual(n,x);
    if l==1u {
        let component=array<u32,3>(1u,2u,0u)[row];
        if col==0u {return y[component];}if col==1u {return n[component];}return x[component];
    }
    // Build one entry of the traceless quadratic harmonic tensor, then project
    // onto the global xy,yz,z2,xz,x2-y2 normalized spherical basis.
    var tensor:array<vec4<f32>,9>;
    for(var a=0u;a<3u;a+=1u) {for(var b=0u;b<3u;b+=1u) {
        var value=constant(0.0);
        switch col {
            case 0u:{value=0.8660254037844386*(multiply(x[a],y[b])+multiply(y[a],x[b]));}
            case 1u:{value=0.8660254037844386*(multiply(y[a],n[b])+multiply(n[a],y[b]));}
            case 2u:{value=1.5*multiply(n[a],n[b])-constant(select(0.0,0.5,a==b));}
            case 3u:{value=0.8660254037844386*(multiply(x[a],n[b])+multiply(n[a],x[b]));}
            default:{value=0.8660254037844386*(multiply(x[a],x[b])-multiply(y[a],y[b]));}
        }
        tensor[a*3u+b]=value;
    }}
    switch row {
        case 0u:{return 1.1547005383792515*tensor[1];}
        case 1u:{return 1.1547005383792515*tensor[5];}
        case 2u:{return tensor[8];}
        case 3u:{return 1.1547005383792515*tensor[2];}
        default:{return 0.5773502691896258*(tensor[0]-tensor[4]);}
    }
}
fn orbital(l:u32,a:u32)->u32 {return l*l+a;}
fn scale(lr:u32,lc:u32,a:u32,b:u32,s:vec3<f32>)->f32 {
    let i=orbital(lr,a);let j=orbital(lc,b);
    let sigma_i=i==0u||i==2u||i==6u;let sigma_j=j==0u||j==2u||j==6u;
    if sigma_i&&sigma_j {return s.x;}
    if ((i==1u||i==5u)&&(j==1u||j==5u))||((i==3u||i==7u)&&(j==3u||j==7u)) {return s.y;}
    if (i==4u&&j==4u)||(i==8u&&j==8u) {return s.z;}
    return 1.0;
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_diatomic_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let index=group.x+group.y*grid.x;if index>=params.counts.x {return;}
    if index>=arrayLength(&pairs)||params.counts.y>arrayLength(&shells)||params.counts.z>arrayLength(&positions) {atomicOr(&status,1u);return;}
    let pair=pairs[index];if pair.info.z==0xffffffffu {return;}
    if pair.info.x>=params.counts.y||pair.info.y>=params.counts.y||params.counts.w==0u {atomicOr(&status,1u);return;}
    let sr=shells[pair.info.x];let sc=shells[pair.info.y];let lr=sr.indices.y;let lc=sc.indices.y;let nr=2u*lr+1u;let nc=2u*lc+1u;
    if index>0xffffffffu/params.counts.w||index>0xffffffffu/(19u*params.counts.w) {atomicOr(&status,1u);return;}
    let input_base=index*19u*params.counts.w;let output_base=index*params.counts.w;
    if lr>3u||lc>3u||sr.indices.x>=params.counts.z||sc.indices.x>=params.counts.z
        ||input_base>arrayLength(&input)||output_base>arrayLength(&output) {atomicOr(&status,1u);return;}
    if 19u*nr*nc>arrayLength(&input)-input_base||nr*nc>arrayLength(&output)-output_base {atomicOr(&status,1u);return;}
    let image=vec3<f32>(pair.image_scale.xyz);let r=positions[sc.indices.x].xyz-positions[sr.indices.x].xyz-params.cell0.xyz*image.x-params.cell1.xyz*image.y-params.cell2.xyz*image.z;
    // Only common sigma/pi/delta channels enter this shell block. H and He
    // have no pi channel: their zero table entries must never form 0/0.
    // Central blocks and f-shell blocks use the unscaled CPU convention.
    var scaling=vec3<f32>(1.0);var scales_valid=true;
    if dot(r,r)>1.0e-24 && lr<=2u && lc<=2u {
        for(var channel=0u;channel<=min(lr,lc);channel+=1u) {
            let denominator=sr.scales[channel]+sc.scales[channel];
            if denominator<=0.0 {scales_valid=false;}
            else {scaling[channel]=2.0*sr.scales[channel]*sc.scales[channel]/denominator;}
        }
    }
    if lane==0u {valid=1u;if !finite4(vec4<f32>(r,0.0))||!finite4(sr.scales)||!finite4(sc.scales)||!scales_valid {valid=0u;atomicOr(&status,4u);}}
    workgroupBarrier();
    if lane<nr*nr {row_rotation[lane]=rotation(lr,lane/nr,lane%nr,r);}
    if lane<nc*nc {col_rotation[lane]=rotation(lc,lane/nc,lane%nc,r);}
    workgroupBarrier();
    if lane<nr*nc {
        let a=lane/nc;let c=lane%nc;var sum:Jet;
        if valid!=0u {for(var row=0u;row<nr;row+=1u) {sum=jadd(sum,jmul(input[input_base+19u*(row*nc+c)],row_rotation[row*nr+a]));}}
        stage0[lane]=sum;
    }
    workgroupBarrier();
    if lane<nr*nc {
        let a=lane/nc;let b=lane%nc;var sum:Jet;
        for(var c=0u;c<nc;c+=1u) {sum=jadd(sum,jmul(stage0[a*nc+c],col_rotation[c*nc+b]));}
        stage1[lane]=jmul(sum,constant(select(scale(lr,lc,a,b,scaling),1.0,dot(r,r)<=1.0e-24)));
    }
    workgroupBarrier();
    if lane<nr*nc {
        let row=lane/nc;let b=lane%nc;var sum:Jet;
        for(var a=0u;a<nr;a+=1u) {sum=jadd(sum,jmul(stage1[a*nc+b],row_rotation[row*nr+a]));}stage0[lane]=sum;
    }
    workgroupBarrier();
    if lane<nr*nc {
        let row=lane/nc;let col=lane%nc;var sum:Jet;
        for(var b=0u;b<nc;b+=1u) {sum=jadd(sum,jmul(stage0[row*nc+b],col_rotation[col*nc+b]));}
        if !finite4(sum.g)||!finite4(sum.q) {atomicOr(&status,8u);var zero:Jet;sum=zero;}output[output_base+lane]=sum;
    }
}
