// Canonical direct WGSL source: gxtb_eht_ao_from_pair_output_main.wgsl
// Resident variant of SI Sec. 1.7.1 Eq. 64. The shell factors are consumed
// directly from gxtb_eht_shell_pair_main output without host readback.

struct EhtAoParams {
    block_count: u32,
    value_count: u32,
    factor_count: u32,
    reserved0: u32,
};

struct EhtAoBlock {
    // value offset, factor offset, row AO dimension, column AO dimension
    offsets_dimensions: vec4<u32>,
    // row shell count, column shell count, reserved, reserved
    shell_counts: vec4<u32>,
};

struct EhtPairOutput {
    // Hamiltonian factor, radial derivative, CN derivative A, CN derivative B
    values: vec4<f32>,
    // polynomial product, radial derivative, polynomial A, polynomial B
    polynomial_data: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: EhtAoParams;
@group(0) @binding(1) var<storage, read> blocks: array<EhtAoBlock>;
@group(0) @binding(2) var<storage, read> scaled_overlap: array<f32>;
@group(0) @binding(3) var<storage, read> shell_pair_output: array<EhtPairOutput>;
@group(0) @binding(4) var<storage, read_write> hamiltonian_values: array<f32>;

fn cumulative_ao_shell_index(ao: u32) -> u32 {
    if ao >= 9u {
        return 3u;
    }
    if ao >= 4u {
        return 2u;
    }
    if ao >= 1u {
        return 1u;
    }
    return 0u;
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_eht_ao_from_pair_output_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let block_index = workgroup_id.x + workgroup_id.y * 65535u;
    if block_index >= params.block_count {
        return;
    }
    let block = blocks[block_index];
    let value_offset = block.offsets_dimensions.x;
    let factor_offset = block.offsets_dimensions.y;
    let row_dimension = block.offsets_dimensions.z;
    let col_dimension = block.offsets_dimensions.w;
    let element_count = row_dimension * col_dimension;

    var element = local_index;
    while element < element_count {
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
