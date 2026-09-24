// SPDX-License-Identifier: LGPL-3.0-or-later
// Expand one bounded window of the compact CN pair/image domain on device.
struct Params { counts:vec4<u32>, values:vec4<f32>, }; // first,count,groups,0; cutoff
struct Group { owners_start:vec4<u32>, end_offsets:vec4<u32>, parameters:vec4<f32>, };
struct Task { atoms:vec4<u32>, image_j:vec4<i32>, image_k:vec4<i32>, p0:vec4<f32>, p1:vec4<f32>, p2:vec4<f32>, p3:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> groups:array<Group>;
@group(0) @binding(2) var<storage,read> images:array<vec4<i32>>;
@group(0) @binding(3) var<storage,read_write> tasks:array<Task>;
@group(0) @binding(4) var<storage,read_write> status:atomic<u32>;

@compute @workgroup_size(64,1,1)
fn gxtb_response_cn_topology_main(
    @builtin(global_invocation_id) gid:vec3<u32>,
    @builtin(num_workgroups) grid:vec3<u32>
) {
    let index=gid.x+gid.y*grid.x*64u;
    if index>=params.counts.y{return;}
    if index>=arrayLength(&tasks)||params.counts.z>arrayLength(&groups)
        ||params.counts.x>0xffffffffu-index||params.values.x<=0.0 {
        atomicOr(&status,1u);return;
    }
    var task:Task;tasks[index]=task;
    let ordinal=params.counts.x+index;
    var lo=0u;var hi=params.counts.z;
    while lo<hi {
        let middle=lo+(hi-lo)/2u;
        if groups[middle].end_offsets.x<=ordinal {lo=middle+1u;} else {hi=middle;}
    }
    if lo>=params.counts.z {atomicOr(&status,1u);return;}
    let group=groups[lo];
    if ordinal<group.owners_start.w||group.end_offsets.z==0u
        ||group.end_offsets.y>arrayLength(&images)
        ||group.end_offsets.z>arrayLength(&images)-group.end_offsets.y {
        atomicOr(&status,1u);return;
    }
    let local=ordinal-group.owners_start.w;
    if local>=group.end_offsets.z {atomicOr(&status,1u);return;}
    task.atoms=vec4<u32>(group.owners_start.xy,0u,2u);
    task.image_j=images[group.end_offsets.y+local];
    task.p0=group.parameters;
    task.p3=vec4<f32>(params.values.x,0.0,0.0,0.0);
    tasks[index]=task;
}
