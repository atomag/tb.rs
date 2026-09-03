// Canonical direct WGSL source: gxtb_h0_packed_scatter_main.wgsl
// Finite resident global-AO placement for completed offsite H0 atom blocks.
// Each canonical atom pair owns two disjoint transposed AO rectangles.

struct H0ScatterParams {
    nao: u32,
    block_count: u32,
    packed_value_count: u32,
    reserved0: u32,
};

struct H0ScatterBlock {
    // packed offset, global row AO start, global column AO start, row dimension
    source_destination: vec4<u32>,
    // column dimension, reserved, reserved, reserved
    dimensions: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: H0ScatterParams;
@group(0) @binding(1) var<storage, read> blocks: array<H0ScatterBlock>;
@group(0) @binding(2) var<storage, read> packed_h0: array<f32>;
@group(0) @binding(3) var<storage, read_write> dense_h_eht: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_h0_packed_scatter_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let block_index = workgroup_id.x + workgroup_id.y * 65535u;
    if block_index >= params.block_count {
        return;
    }
    let block = blocks[block_index];
    let packed_offset = block.source_destination.x;
    let row_start = block.source_destination.y;
    let col_start = block.source_destination.z;
    let row_dimension = block.source_destination.w;
    let col_dimension = block.dimensions.x;
    let element_count = row_dimension * col_dimension;

    var element = local_index;
    while element < element_count {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        let packed_index = packed_offset + element;
        if packed_index < params.packed_value_count {
            let global_row = row_start + row;
            let global_col = col_start + col;
            if global_row < params.nao && global_col < params.nao {
                let value = packed_h0[packed_index];
                dense_h_eht[global_row * params.nao + global_col] = value;
                dense_h_eht[global_col * params.nao + global_row] = value;
            }
        }
        element += 64u;
    }
}
