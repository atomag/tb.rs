// Finite resident global-AO placement for completed offsite H0 atom blocks.
// Each canonical atom pair owns two disjoint transposed AO rectangles.

struct H0ScatterParams
{
    uint nao;
    uint block_count;
    uint packed_value_count;
    uint reserved0;
};

struct H0ScatterBlock
{
    // packed offset, global row AO start, global column AO start, row dimension
    uint4 source_destination;
    // column dimension, reserved, reserved, reserved
    uint4 dimensions;
};

[[vk::binding(0, 0)]] ConstantBuffer<H0ScatterParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<H0ScatterBlock> blocks;
[[vk::binding(2, 0)]] StructuredBuffer<float> packed_h0;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dense_h_eht;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_h0_packed_scatter_main(uint3 workgroup_id : SV_GroupID, uint local_index : SV_GroupIndex)
{
    let block_index = workgroup_id.x + workgroup_id.y * 65535u;
    if (block_index >= params.block_count)
    {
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
    while (element < element_count)
    {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        let packed_index = packed_offset + element;
        if (packed_index < params.packed_value_count)
        {
            let global_row = row_start + row;
            let global_col = col_start + col;
            if (global_row < params.nao && global_col < params.nao)
            {
                let value = packed_h0[packed_index];
                dense_h_eht[global_row * params.nao + global_col] = value;
                dense_h_eht[global_col * params.nao + global_row] = value;
            }
        }
        element += 64u;
    }
}
