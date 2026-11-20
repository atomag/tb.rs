struct Cell { dims:vec4<u32>, rows:array<vec4<f32>,12> }
@group(0) @binding(0) var<uniform> cell:Cell;
@group(0) @binding(1) var<storage,read> trial:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> failure:atomic<u32>;
@group(0) @binding(3) var<storage,read_write> packed:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(5) var<storage,read_write> generation:u32;
fn pround(value:f32)->f32 {return bitcast<f32>(bitcast<u32>(value)^cell.dims.w);}
// @include common/periodic_twofold.wgslinc
fn central(value:vec2<f32>)->vec2<f32> {
    let relative=padd(value,vec2<f32>(-1.0,0.0));
    if abs(relative.x)<1.0e-14 {return relative;}
    if value.x < -1.0e-14 || relative.x > 1.0e-14 {
        let remainder=padd(psum(value.x,-trunc(value.x)),vec2<f32>(value.y,0.0));
        var reduced=padd(remainder,vec2<f32>(-floor(remainder.x),0.0));
        if reduced.x<0.0 || (reduced.x==0.0 && reduced.y<0.0) {reduced=padd(reduced,vec2<f32>(1.0,0.0));}
        return reduced;
    }
    return value;
}
fn row_product(offset:u32,values:array<vec2<f32>,3>)->vec2<f32> {
    var result=vec2<f32>(0.0);
    for(var axis=0u;axis<3u;axis++) {
        result=padd(result,pmul(vec2<f32>(cell.rows[offset][axis],cell.rows[offset+1u][axis]),values[axis]));
    }
    return result;
}
@compute @workgroup_size(64)
fn gxtb_periodic_trial_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let atom=id.x+id.y*grid.x*64u;
    if atom>=cell.dims.x {return;}
    if atom==0u {generation++;if generation==0u {atomicOr(&status,16u);}}
    if atomicLoad(&failure)!=0u {atomicOr(&status,16u);return;}
    if atomicLoad(&status)!=0u {return;}
    var positions:array<vec2<f32>,3>;
    var fractional:array<vec2<f32>,3>;
    for(var axis=0u;axis<3u;axis++) {positions[axis]=trial[(3u*atom+axis)*cell.dims.y];}
    for(var axis=0u;axis<3u;axis++) {fractional[axis]=central(row_product(2u*axis,positions));}
    var high=vec4<f32>(0.0);
    var low=vec4<f32>(0.0);
    for(var axis=0u;axis<3u;axis++) {
        let point=row_product(6u+2u*axis,fractional);
        if any((bitcast<vec2<u32>>(point)&vec2<u32>(0x7f800000u))==vec2<u32>(0x7f800000u)) {atomicOr(&status,4u);return;}
        high[axis]=point.x;low[axis]=point.y;
    }
    let first=1u+cell.dims.x+2u*atom;
    packed[first]=high;packed[first+1u]=low;
}
@group(0) @binding(6) var<storage,read> result_status:array<u32>;
@group(0) @binding(7) var<storage,read> result_generation:u32;
@compute @workgroup_size(64)
fn gxtb_trial_certificate_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let row=id.x+id.y*grid.x*64u;
    if row>=arrayLength(&trial){return;}
    if row==0u {
        if result_generation!=generation {atomicOr(&failure,16u);}
        if result_status[0]!=1u || (result_status[1]|result_status[2]|result_status[3]|result_status[4])!=0u {atomicOr(&failure,1u);}
        if any(trial[0]!=vec2<f32>(1.0,0.0)){atomicOr(&failure,2u);}
    }
    if any((bitcast<vec2<u32>>(trial[row])&vec2<u32>(0x7f800000u))==vec2<u32>(0x7f800000u)){atomicOr(&failure,4u);}
}
