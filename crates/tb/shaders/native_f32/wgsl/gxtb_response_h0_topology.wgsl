// SPDX-License-Identifier: LGPL-3.0-or-later
// Expand the original ordered, screened shell-product mask for one bounded window.
// Geometry derivatives remain in the integral kernels. This pass only restores
// integer shell/image ownership and immutable multiplicities/model scales.
struct Params { counts: vec4<u32>, }; // first ordinal, count, groups, shells
struct Group { ranges: vec4<u32>, image: vec4<i32>, data: vec4<u32>, };
struct Pair { info: vec4<u32>, image_scale: vec4<i32>, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> groups: array<Group>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> pairs: array<Pair>;
@group(0) @binding(4) var<storage, read_write> status: atomic<u32>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_response_h0_topology_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>
) {
    let index = gid.x + gid.y * grid.x * 64u;
    if index >= params.counts.y { return; }
    if index >= arrayLength(&pairs) { atomicOr(&status, 1u); return; }
    var empty: Pair;
    pairs[index] = empty;
    let nsh = params.counts.w;
    if nsh == 0u || nsh > arrayLength(&scales) / nsh
        || params.counts.z > arrayLength(&groups)
        || params.counts.x > 0xffffffffu - index {
        atomicOr(&status, 1u); return;
    }
    let ordinal = params.counts.x + index;
    var lo = 0u;
    var hi = params.counts.z;
    while lo < hi {
        let middle = lo + (hi - lo) / 2u;
        if groups[middle].ranges.w <= ordinal { lo = middle + 1u; }
        else { hi = middle; }
    }
    if lo >= params.counts.z { atomicOr(&status, 1u); return; }
    let group = groups[lo];
    if group.ranges.z > ordinal || group.ranges.w < group.ranges.z
        || group.ranges.w - group.ranges.z != countOneBits(group.data.x)
        || group.data.x > 0xffffu || group.data.y == 0u || group.data.y > 4u {
        atomicOr(&status, 1u); return;
    }
    var mask = group.data.x;
    for (var skip = 0u; skip < ordinal - group.ranges.z; skip += 1u) {
        mask &= mask - 1u;
    }
    if mask == 0u { atomicOr(&status, 1u); return; }
    let slot = firstTrailingBit(mask);
    let row_offset = slot % group.data.y;
    let col_offset = slot / group.data.y;
    if group.ranges.x >= nsh || group.ranges.y >= nsh
        || row_offset >= nsh - group.ranges.x || col_offset >= nsh - group.ranges.y {
        atomicOr(&status, 1u); return;
    }
    let row = group.ranges.x + row_offset;
    let col = group.ranges.y + col_offset;
    var scale = 0.0;
    if (group.data.z & 1u) != 0u { scale = scales[row * nsh + col]; }
    if (bitcast<u32>(scale) & 0x7f800000u) == 0x7f800000u
        || (group.data.w & 0x7f800000u) == 0x7f800000u {
        atomicOr(&status, 4u); return;
    }
    pairs[index] = Pair(vec4<u32>(row, col, group.data.z, group.data.w),
        vec4<i32>(group.image.xyz, bitcast<i32>(scale)));
}
