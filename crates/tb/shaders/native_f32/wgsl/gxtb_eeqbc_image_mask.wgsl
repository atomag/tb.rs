struct Atom { position:vec4<f32>, p0:vec4<f32>, p1:vec4<f32>, p2:vec4<f32> }
struct Pair { topology:vec4<u32>, values:vec4<f32> }
@group(0) @binding(0) var<uniform> dims:vec4<u32>;
@group(0) @binding(1) var<storage,read> geometry:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> translations:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> atoms:array<Atom>;
@group(0) @binding(4) var<storage,read_write> pairs:array<Pair>;
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(6) var<storage,read_write> positions:array<vec4<f32>>;

fn rounded(value:f32)->f32 { return bitcast<f32>(bitcast<u32>(value)^dims.w); }
fn add(left:vec2<f32>,right:vec2<f32>)->vec2<f32> {
    let high=rounded(left.x+right.x);let shift=rounded(high-left.x);
    let low=rounded(rounded(left.x-rounded(high-shift)) + rounded(right.x-shift))+left.y+right.y;
    let result=rounded(high+low);return vec2<f32>(result,low-rounded(result-high));
}
fn squared(value:vec2<f32>)->vec2<f32> {
    let high=rounded(value.x*value.x);
    return add(vec2<f32>(high,0.0),vec2<f32>(fma(value.x,value.x,-high)+2.0*value.x*value.y,0.0));
}
fn less(left:vec2<f32>,right:vec2<f32>)->bool {
    return left.x<right.x || (left.x==right.x && left.y<right.y);
}
@compute @workgroup_size(64)
fn gxtb_eeqbc_image_mask_main(@builtin(global_invocation_id) id:vec3<u32>, @builtin(num_workgroups) grid:vec3<u32>) {
    let index=id.x+id.y*grid.x*64u;
    let nat=dims.x;
    if index>=nat*nat {return;}
    if dims.z!=27u || arrayLength(&translations)!=2u*dims.z || index>=arrayLength(&pairs)
        || nat>arrayLength(&atoms) || nat>arrayLength(&positions) || arrayLength(&geometry)<1u+3u*nat {atomicOr(&status,1u);return;}
    let first=1u+nat+2u*(index/nat);let second=1u+nat+2u*(index%nat);
    if index<nat {
        atoms[index].position=vec4<f32>(geometry[second].xyz,atoms[index].position.w);
        positions[index]=vec4<f32>(geometry[second].xyz,0.0);
    }
    var distances:array<vec2<f32>,27>;var best=vec2<f32>(3.402823e38,0.0);var nearest=27u;
    for(var image=0u;image<27u;image++) {
        var distance=vec2<f32>(0.0);
        for(var axis=0u;axis<3u;axis++) {
            let delta=add(vec2<f32>(geometry[first][axis],geometry[first+1u][axis]),
                -vec2<f32>(geometry[second][axis],geometry[second+1u][axis]));
            let shift=vec2<f32>(translations[2u*image][axis],translations[2u*image+1u][axis]);
            distance=add(distance,squared(add(delta,-shift)));
        }
        distances[image]=distance;
        if !less(distance,vec2<f32>(1.4901161193847656e-8,0.0)) && less(distance,best) {
            best=distance;nearest=image;
        }
    }
    if nearest==27u {atomicOr(&status,2u);return;}
    let upper=add(best,vec2<f32>(0.01,2.2351742e-10));
    var bits=0u;
    for(var image=0u;image<27u;image++) {
        if !less(distances[image],vec2<f32>(1.4901161193847656e-8,0.0)) && !less(upper,distances[image]) {
            bits|=1u<<image;
        }
    }
    pairs[index].topology=vec4<u32>(dims.y,countOneBits(bits),nearest,bits&~(1u<<nearest));
}
