// SPDX-License-Identifier: LGPL-3.0-or-later
// Expand a bounded window from compact triples and shared pair-image ranges.
struct Params { counts:vec4<u32>,extent:vec4<u32>,p0:vec4<f32>,p1:vec4<f32>,p2:vec4<f32>,p3:vec4<f32>, }; // first,count,groups,arity; nat
struct Group { owners_start:vec4<u32>, }; // i,j,k,first; last element is sentinel
struct Task { atoms:vec4<u32>,image_j:vec4<i32>,image_k:vec4<i32>,p0:vec4<f32>,p1:vec4<f32>,p2:vec4<f32>,p3:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> groups:array<Group>;
@group(0) @binding(2) var<storage,read> images:array<vec4<i32>>;
@group(0) @binding(3) var<storage,read_write> tasks:array<Task>;
@group(0) @binding(4) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(5) var<storage,read> pair_ranges:array<vec2<u32>>;
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_topology_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let index=gid.x+gid.y*grid.x*64u;if index>=params.counts.y {return;}
    if index>=arrayLength(&tasks) {atomicOr(&status,1u);return;}
    var t:Task;tasks[index]=t;let nat=params.extent.x;
    if nat==0u||nat>arrayLength(&pair_ranges)/nat||params.counts.z>=arrayLength(&groups)
        ||params.counts.x>0xffffffffu-index||params.counts.w<2u||params.counts.w>3u {atomicOr(&status,1u);return;}
    let ordinal=params.counts.x+index;
    var lo=0u;var hi=params.counts.z;
    while lo<hi {let middle=lo+(hi-lo)/2u;if groups[middle+1u].owners_start.w<=ordinal {lo=middle+1u;} else {hi=middle;}}
    if lo>=params.counts.z {atomicOr(&status,1u);return;}
    let g=groups[lo].owners_start;
    if ordinal<g.w||any(g.xyz>=vec3<u32>(nat)) {atomicOr(&status,1u);return;}
    let jrange=pair_ranges[g.x*nat+g.y];var krange=vec2<u32>(0u,1u);
    if params.counts.w==3u {krange=pair_ranges[g.x*nat+g.z];}
    if jrange.y==0u||krange.y==0u||jrange.x>arrayLength(&images)||jrange.y>arrayLength(&images)-jrange.x {atomicOr(&status,1u);return;}
    if params.counts.w==3u&&(krange.x>arrayLength(&images)||krange.y>arrayLength(&images)-krange.x) {atomicOr(&status,1u);return;}
    let local=ordinal-g.w;let j=local/krange.y;let k=local%krange.y;
    if j>=jrange.y {atomicOr(&status,1u);return;}
    t.atoms=vec4<u32>(g.xyz,params.counts.w);
    t.image_j=images[jrange.x+j];
    if params.counts.w==3u {t.image_k=images[krange.x+k];}
    t.p0=params.p0;t.p1=params.p1;t.p2=params.p2;t.p3=params.p3;tasks[index]=t;
}
