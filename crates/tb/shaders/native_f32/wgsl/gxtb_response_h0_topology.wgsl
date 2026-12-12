// SPDX-License-Identifier: LGPL-3.0-or-later
// @include ../../../../algebra/shaders/float_float_rounded.wgslinc
struct Group { shells_atoms:vec4<u32>,range_mode:vec4<u32>,limits:vec4<f32>,extra:vec4<f32>, }
struct Image { shift:vec4<i32>,high:vec4<f32>,low:vec4<f32>, }
struct Pair { info:vec4<u32>,image_scale:vec4<i32>, }
@group(0) @binding(0) var<uniform> p:vec4<u32>;
@group(0) @binding(1) var<storage,read> groups:array<Group>;
@group(0) @binding(2) var<storage,read> images:array<Image>;
@group(0) @binding(3) var<storage,read_write> pairs:array<Pair>;
@group(0) @binding(4) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(5) var<storage,read> geometry:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> selected:array<u32>;
fn rounding_mask()->u32 {return p.w;}
@compute @workgroup_size(64)
fn gxtb_response_image_screen_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let k=gid.x+gid.y*grid.x*64u;if k>=arrayLength(&groups) {return;}
    let g=groups[k];let begin=g.range_mode.x;let end=g.range_mode.y;
    if g.extra.y==1.0 {selected[begin]=1u;return;}
    let j=1u+p.z+2u*g.shells_atoms.z;let i=1u+p.z+2u*g.shells_atoms.w;
    var delta:array<FloatFloat,3>;
    for(var a=0u;a<3u;a++) {delta[a]=sub_ff(FloatFloat(geometry[i][a],geometry[i+1u][a]),FloatFloat(geometry[j][a],geometry[j+1u][a]));}
    var cursor=begin;
    for(var t=0u;t<arrayLength(&images);t++) {
        let im=images[t];var distance=number(0.0);
        for(var a=0u;a<3u;a++) {distance=add_ff(distance,square_ff(sub_ff(delta[a],FloatFloat(im.high[a],im.low[a]))));}
        if !finite_ff(distance) {atomicOr(&status,4u);break;}
        if greater_ff(distance,ff(g.limits.xy))||greater_ff(ff(g.limits.zw),distance) {continue;}
        if cursor==end {atomicOr(&status,1u);break;}
        selected[cursor]=t+1u;cursor++;
    }
    for(var index=cursor;index<end;index++) {selected[index]=0u;}
}
@compute @workgroup_size(64)
fn gxtb_response_h0_topology_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let k=gid.x+gid.y*grid.x*64u;if k>=p.y {return;}
    let ordinal=p.x+k;var lo=0u;var hi=arrayLength(&groups);
    while lo<hi {
        let m=lo+(hi-lo)/2u;
        if groups[m].range_mode.y<=ordinal {lo=m+1u;} else {hi=m;}
    }
    if lo>=arrayLength(&groups) {atomicOr(&status,1u);return;}
    let g=groups[lo];let slot=selected[ordinal];
    var image=vec4<i32>(0);
    if slot!=0u {image=images[slot-1u].shift;}
    pairs[k]=Pair(vec4<u32>(g.shells_atoms.xy,select(0xffffffffu,g.range_mode.z,slot!=0u),g.range_mode.w),
        vec4<i32>(image.xyz,bitcast<i32>(g.extra.x)));
}
