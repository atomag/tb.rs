struct Params { dims: vec4<u32>, cutoff: vec2<f32>, pad: vec2<f32> }
struct Species { type_id: u32, alpha: f32, scale: f32, pad: u32 }
struct Pair { first: vec4<f32>, second: vec4<f32>, damping: vec4<f32> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> geometry: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> images: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> species: array<Species>;
@group(0) @binding(4) var<storage, read> pairs: array<Pair>;
@group(0) @binding(5) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(6) var<storage, read_write> status: atomic<u32>;
var<workgroup> partial: array<vec2<f32>,64>;
fn pround(value:f32)->f32 {return bitcast<f32>(bitcast<u32>(value)^params.dims.w);}
// @include common/periodic_twofold.wgslinc
fn atomic_alpha(owner:u32, cn:f32)->f32 {
    return species[owner].alpha*(1.0+species[owner].scale*(sqrt(cn+1.0e-12)-1.0e-6));
}
struct Separation { r:vec3<f32>, square:vec2<f32> }
fn separation(left:u32,right:u32,image:u32)->Separation {
    var result:Separation;
    for(var axis=0u;axis<3u;axis++) {
        let delta=vec2<f32>(geometry[left][axis],geometry[left+1u][axis]);
        let offset=padd(padd(delta,-vec2<f32>(geometry[right][axis],geometry[right+1u][axis])),
            -vec2<f32>(images[2u*image][axis],images[2u*image+1u][axis]));
        result.square=padd(result.square,pmul(offset,offset));
        result.r[axis]=offset.x+offset.y;
    }
    return result;
}
fn radial(distance:f32,alpha:f32,pair:Pair)->vec3<f32> {
    let inv=1.0/distance;
    let scaled=pair.first.z*inv;
    let squared=scaled*scaled;
    let cubic=pair.second.x*scaled*squared;
    let quartic=pair.second.y*squared*squared;
    let kernel=1.0+pair.first.y*inv+pair.first.w*squared+cubic+quartic;
    let shifted=distance+pair.first.x;
    let primary=pow(shifted,pair.second.z);
    let secondary=pair.damping.x*pow(shifted,pair.second.w);
    let p=exp(-alpha*primary);
    let q=pair.damping.y*exp(-alpha*secondary);
    let dkernel=-inv*(pair.first.y*inv+2.0*pair.first.w*squared+3.0*cubic+4.0*quartic);
    let dr=dkernel*(p+q)-kernel*alpha/shifted*(pair.second.z*primary*p+pair.second.w*secondary*q);
    return vec3<f32>(kernel*(p+q),dr,-kernel*(primary*p+secondary*q));
}
@compute @workgroup_size(64)
fn gxtb_periodic_repulsion_main(@builtin(workgroup_id) group:vec3<u32>,
    @builtin(num_workgroups) grid:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let nat=params.dims.x;
    let index=group.x+grid.x*group.y;
    let row=index/nat;
    let col=index%nat;
    if row>=nat || col>row {return;}
    let left=1u+nat+2u*row;
    let right=1u+nat+2u*col;
    let a=atomic_alpha(row,geometry[left].w+geometry[left+1u].w);
    let b=atomic_alpha(col,geometry[right].w+geometry[right+1u].w);
    let alpha=a*b/(a+b);
    let pair=pairs[species[col].type_id*params.dims.z+species[row].type_id];
    var sum=vec2<f32>(0.0);
    for(var image=lane; image<params.dims.y; image+=64u) {
        if images[2u * image].w < 0.0 { continue; }
        let square=separation(left,right,image).square;
        if padd(square,-params.cutoff).x>0.0 || square.x<1.0e-12 {continue;}
        let value=radial(sqrt(square.x),alpha,pair).x;
        sum=padd(sum,vec2<f32>(value,0.0));
    }
    partial[lane]=sum;
    workgroupBarrier();
    for(var stride=32u; stride!=0u; stride/=2u) {
        if lane<stride {partial[lane]=padd(partial[lane],partial[lane+stride]);}
        workgroupBarrier();
    }
    if lane==0u {
        let value=partial[0].x+partial[0].y;
        if (bitcast<u32>(value)&0x7f800000u)==0x7f800000u {atomicOr(&status,8u);return;}
        matrix[index]=value;
        if row!=col {matrix[col*nat+row]=value;}
    }
}
struct Atom { position:vec4<f32>, descriptor:vec4<f32>, coefficients:vec4<f32>, adjoint:vec4<f32> }
struct Response { grad_cn:vec4<f32>, sigma:array<vec4<f32>,3> }
@group(0) @binding(7) var<storage,read> atoms:array<Atom>;
@group(0) @binding(8) var<storage,read_write> records:array<Response>;
var<workgroup> workspace:array<Response,64>;
fn zeff(atom:Atom)->f32 {
    let q=atom.descriptor.y;
    return atom.coefficients.x*(1.0-atom.coefficients.y*q+atom.coefficients.z*q*q);
}
fn valid(value:vec4<f32>)->bool {
    return all((bitcast<vec4<u32>>(value)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));
}
@compute @workgroup_size(64)
fn gxtb_periodic_repulsion_gradient_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,
    @builtin(local_invocation_index) lane:u32) {
    let owner=group.x+group.y*grid.x;
    let nat=params.dims.x;
    if owner>=nat {return;}
    var total:Response;
    let cn=(1u+nat)+2u*owner;
    let root=sqrt(geometry[cn].w+geometry[cn+1u].w+1.0e-12);
    let da=species[owner].alpha*species[owner].scale*0.5/root;
    for(var other=0u;other<nat;other++) {
        let row=max(owner,other);let col=min(owner,other);
        let left=1u+nat+2u*row;let right=1u+nat+2u*col;
        let first=atomic_alpha(row,geometry[left].w+geometry[left+1u].w);
        let second=atomic_alpha(col,geometry[right].w+geometry[right+1u].w);
        let denominator=first+second;
        let alpha=first*second/denominator;
        let ratio=select(first,second,owner==row)/denominator;
        let pair=pairs[species[col].type_id*params.dims.z+species[row].type_id];
        let z=zeff(atoms[row])*zeff(atoms[col]);
        for(var image=lane;image<params.dims.y;image+=64u) {
            if images[2u * image].w < 0.0 { continue; }
            let point=separation(left,right,image);
            if padd(point.square,-params.cutoff).x>0.0 || point.square.x<1.0e-12 {continue;}
            let distance=sqrt(point.square.x);
            let value=radial(distance,alpha,pair);
            let grad=(z*value.y/distance)*point.r;
            total.grad_cn.w+=z*value.z*ratio*ratio*da;
            if row!=col {total.grad_cn+=vec4<f32>(select(-grad,grad,owner==row),0.0);}
            if owner==row {
                let strain=select(1.0,0.5,row==col)*point.r;
                for(var axis=0u;axis<3u;axis++) {total.sigma[axis]+=vec4<f32>(grad[axis]*strain,0.0);}
            }
        }
    }
    workspace[lane]=total;
    workgroupBarrier();
    for(var stride=32u;stride!=0u;stride/=2u) {
        if lane<stride {
            workspace[lane].grad_cn+=workspace[lane+stride].grad_cn;
            for(var axis=0u;axis<3u;axis++) {workspace[lane].sigma[axis]+=workspace[lane+stride].sigma[axis];}
        }
        workgroupBarrier();
    }
    if lane==0u {
        let value=workspace[0];
        if !valid(value.grad_cn)||!valid(value.sigma[0])||!valid(value.sigma[1])||!valid(value.sigma[2]) {
            atomicOr(&status,8u);return;
        }
        records[owner]=value;
    }
}
