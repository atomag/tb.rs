// Resident variant of SI Sec. 1.7.1 Eq. 64. The shell factors are consumed
// directly from gxtb_eht_shell_pair_main output without host readback.

struct EhtAoParams
{
    uint block_count;
    uint value_count;
    uint factor_count;
    uint reserved0;
};

struct EhtAoBlock
{
    // value offset, factor offset, row AO dimension, column AO dimension
    uint4 offsets_dimensions;
    // row shell count, column shell count, reserved, reserved
    uint4 shell_counts;
};

struct EhtPairOutput
{
    // Hamiltonian factor, radial derivative, CN derivative A, CN derivative B
    float4 values;
    // polynomial product, radial derivative, polynomial A, polynomial B
    float4 polynomial_data;
};

[[vk::binding(0, 0)]] ConstantBuffer<EhtAoParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<EhtAoBlock> blocks;
[[vk::binding(2, 0)]] StructuredBuffer<float> scaled_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<EhtPairOutput> shell_pair_output;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> hamiltonian_values;

uint cumulative_ao_shell_index(uint ao)
{
    if (ao >= 9u)
    {
        return 3u;
    }
    if (ao >= 4u)
    {
        return 2u;
    }
    if (ao >= 1u)
    {
        return 1u;
    }
    return 0u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_eht_ao_from_pair_output_main(uint3 workgroup_id : SV_GroupID, uint local_index : SV_GroupIndex)
{
    let block_index = workgroup_id.x + workgroup_id.y * 65535u;
    if (block_index >= params.block_count)
    {
        return;
    }
    let block = blocks[block_index];
    let value_offset = block.offsets_dimensions.x;
    let factor_offset = block.offsets_dimensions.y;
    let row_dimension = block.offsets_dimensions.z;
    let col_dimension = block.offsets_dimensions.w;
    let element_count = row_dimension * col_dimension;

    var element = local_index;
    while (element < element_count)
    {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        let row_shell = cumulative_ao_shell_index(row);
        let col_shell = cumulative_ao_shell_index(col);
        let factor_index = factor_offset + row_shell * block.shell_counts.y + col_shell;
        hamiltonian_values[value_offset + element] =
            scaled_overlap[value_offset + element] * shell_pair_output[factor_index].values.x;
        element += 64u;
    }
}
