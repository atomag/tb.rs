// SI148b/153 restricted exchange. Complex primitive-sized matrices per k.
// Multiplication and separable DFT are shared by all four scalar-adjoint terms.
struct Params {shape:vec4<u32>,mesh:vec4<u32>,values:vec4<f32>,}; // n,nk,mode,axis; nx,ny,nz,inverse; alpha,beta
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> left:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> right:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read_write> output:array<vec2<f32>>;
fn mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{return vec2<f32>(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
@compute @workgroup_size(64)
fn gxtb_bloch_algebra_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let index=id.x+id.y*grid.x*64u;let n=params.shape.x;let square=n*n;if index>=square*params.shape.y{return;}
    var value=vec2<f32>(0.0);
    if params.shape.z==0u {
        let base=index/square*square;let i=index%square/n;let j=index%n;var error=vec2<f32>(0.0);
        for(var a=0u;a<n;a+=1u){let v=mul(left[base+i*n+a],right[base+a*n+j])-error;let t=value+v;error=(t-value)-v;value=t;}value-=error;
    } else if params.shape.z==1u {value=mul(left[index],right[index]);}
    else if params.shape.z==3u {value=vec2<f32>(dot(left[index],right[index]),0.0);}
    else {value=left[index];}
    let scaled=params.values.x*value;
    if params.values.y==0.0 {output[index]=scaled;}else{output[index]=scaled+params.values.y*output[index];}
}
@compute @workgroup_size(64)
fn gxtb_bloch_transform_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let index=id.x+id.y*grid.x*64u;let square=params.shape.x*params.shape.x;if index>=square*params.shape.y{return;}
    let k=index/square;let element=index%square;let dims=params.mesh.xyz;
    var coordinate=vec3<u32>(k/(dims.y*dims.z),(k/dims.z)%dims.y,k%dims.z);
    let axis=params.shape.w;let width=dims[axis];let destination=coordinate[axis];var sum=vec2<f32>(0.0);var error=vec2<f32>(0.0);
    for(var source=0u;source<width;source+=1u){
        coordinate[axis]=source;let slot=(coordinate.x*dims.y+coordinate.y)*dims.z+coordinate.z;
        let residue=(destination*source)%width;let signed=select(i32(residue),i32(residue)-i32(width),2u*residue>width);
        let angle=6.283185307179586*f32(signed)/f32(width);let sign=select(1.0,-1.0,params.mesh.w!=0u);
        var phase=vec2<f32>(cos(angle),sign*sin(angle));if residue==0u {phase=vec2<f32>(1.0,0.0);}else if 2u*residue==width {phase=vec2<f32>(-1.0,0.0);}
        let v=mul(phase,left[slot*square+element])-error;let t=sum+v;error=(t-sum)-v;sum=t;
    }
    output[index]=(sum-error)*select(1.0,1.0/f32(width),params.mesh.w!=0u);
}
