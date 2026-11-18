struct Channel { counts:vec4<u32>, law:vec4<f32>, cell:array<vec4<f32>,3> }
struct Atom { pos:vec4<f32>, state:vec4<f32>, coefficients:vec4<f32>, adjoint:vec4<f32> }
struct Record { components:array<vec4<f32>,8> }
struct Sums { gradient:vec3<f32>, xx:vec3<f32>, yy:vec3<f32>, zz:vec3<f32> }
@group(0) @binding(0) var<uniform> params:Channel;
@group(0) @binding(1) var<storage,read> atoms:array<Atom>;
@group(0) @binding(2) var<storage,read> radii:array<f32>;
@group(0) @binding(3) var<storage,read> images:array<vec4<i32>>;
@group(0) @binding(4) var<storage,read_write> records:array<Record>;
@group(0) @binding(5) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read_write> status:atomic<u32>;
var<workgroup> partial:array<Sums,64>;
fn pround(value:f32)->f32 {return bitcast<f32>(bitcast<u32>(value)^bitcast<u32>(params.law.w));}
// @include common/periodic_twofold.wgslinc
fn finite(value:vec3<f32>)->bool {
    return all((bitcast<vec3<u32>>(value)&vec3<u32>(0x7f800000u))!=vec3<u32>(0x7f800000u));
}
@compute @workgroup_size(64)
fn gxtb_cn_atom_gradient_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,
    @builtin(local_invocation_index) lane:u32) {
    let owner=group.x+grid.x*group.y;
    if owner>=params.counts.x {return;}
    var total:Sums;
    for(var other=0u;other<params.counts.x;other++) {
        let first=max(owner,other);let second=min(owner,other);
        let same=first==second;
        let displacement=atoms[first].pos.xyz-atoms[second].pos.xyz;
        let reference=radii[first]+radii[second];
        let channel=params.counts.z;
        let adjoint=atoms[first].adjoint[channel]+select(atoms[second].adjoint[channel],0.0,same);
        for(var image=lane;image<params.counts.y;image+=64u) {
            if images[image].w < 0 { continue; }
            let shift=vec3<f32>(images[image].xyz);
            let delta=displacement-params.cell[0].xyz*shift.x-params.cell[1].xyz*shift.y-params.cell[2].xyz*shift.z;
            let squared=dot(delta,delta);
            if squared<1.0e-12 || (params.law.x!=0.0 && squared>params.law.x) {continue;}
            let distance=sqrt(squared);
            let argument=params.law.y*(distance/reference-1.0);
            let force=(-adjoint*params.law.y*exp(-argument*argument)/(reference*1.772453850905516*distance))*delta;
            if !same {total.gradient+=select(-force,force,owner==first);}
            if owner==first {
                total.xx+=force.x*delta;total.yy+=force.y*delta;total.zz+=force.z*delta;
            }
        }
    }
    partial[lane]=total;
    workgroupBarrier();
    for(var stride=32u;stride!=0u;stride/=2u) {
        if lane<stride {
            let right=partial[lane+stride];
            partial[lane].gradient+=right.gradient;
            partial[lane].xx+=right.xx;partial[lane].yy+=right.yy;partial[lane].zz+=right.zz;
        }
        workgroupBarrier();
    }
    if lane==0u {
        let value=partial[0];
        if !finite(value.gradient)||!finite(value.xx)||!finite(value.yy)||!finite(value.zz) {atomicOr(&status,4u);return;}
        records[owner].components[3]=vec4<f32>(value.xx,0.0);
        records[owner].components[4]=vec4<f32>(value.yy,0.0);
        records[owner].components[5]=vec4<f32>(value.zz,0.0);
        for(var axis=0u;axis<3u;axis++) {
            let row=params.counts.w+3u*owner+axis;
            output[row]=padd(output[row],vec2<f32>(value.gradient[axis],0.0));
        }
    }
}
struct StaticAtom { position_internal:vec4<f32>,rep0:vec4<f32>,rep1:vec4<f32>,charge:vec4<f32> }
@group(0) @binding(7) var<storage,read> geometry:array<vec4<f32>>;
@group(0) @binding(8) var<storage,read_write> inputs:array<StaticAtom>;
var<workgroup> coordination:array<vec2<f32>,64>;

@compute @workgroup_size(64)
fn gxtb_response_geometry_atoms_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,
    @builtin(local_invocation_index) lane:u32) {
    let owner=group.x+group.y*grid.x;
    let nat=params.counts.x;
    if owner>=nat {return;}
    var sum=vec2<f32>(0.0);
    for(var other=0u;other<nat;other++) {
        let first=1u+nat+2u*max(other,owner);
        let second=1u+nat+2u*min(other,owner);
        let ref_radius=radii[other]+radii[owner];
        let delta=geometry[first].xyz-geometry[second].xyz;
        let low=geometry[first+1u].xyz-geometry[second+1u].xyz;
        for(var image=lane;image<params.counts.y;image+=64u) {
            let shift=vec3<f32>(images[image].xyz);
            let dr=delta-(params.cell[0].xyz*shift.x+params.cell[1].xyz*shift.y+params.cell[2].xyz*shift.z)+low;
            let r2=dot(dr,dr);
            if r2<1.0e-12 || r2>params.law.x {continue;}
            let argument=-params.law.y*(sqrt(r2)-ref_radius)/ref_radius;
            let t=1.0/(1.0+0.3275911*abs(argument));
            let polynomial=t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
            let tail=0.5*polynomial*exp(-argument*argument);
            let count=select(tail,1.0-tail,argument>=0.0);
            sum=padd(sum,vec2<f32>(count,0.0));
        }
    }
    coordination[lane]=sum;
    workgroupBarrier();
    for(var stride=32u;stride!=0u;stride/=2u) {
        if lane<stride {coordination[lane]=padd(coordination[lane],coordination[lane+stride]);}
        workgroupBarrier();
    }
    if lane==0u {
        let slot=1u+nat+2u*owner;
        let values=geometry[slot]+geometry[slot+1u];
        let count=coordination[0].x+coordination[0].y;
        if !finite(values.xyz)||!finite(vec3<f32>(count,values.w,0.0)) {atomicOr(&status,4u);return;}
        inputs[owner].position_internal=values;
        inputs[owner].rep1.y=count;
    }
}
