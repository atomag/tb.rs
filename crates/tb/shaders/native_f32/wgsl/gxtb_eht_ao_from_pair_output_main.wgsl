// Generated from Slang source `gxtb_eht_ao_from_pair_output_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct EhtAoParams_std140_0
{
    @align(16) block_count_0 : u32,
    @align(4) value_count_0 : u32,
    @align(8) factor_count_0 : u32,
    @align(4) reserved0_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : EhtAoParams_std140_0;
struct EhtAoBlock_std430_0
{
    @align(16) offsets_dimensions_0 : vec4<u32>,
    @align(16) shell_counts_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> blocks_0 : array<EhtAoBlock_std430_0>;

@binding(4) @group(0) var<storage, read_write> hamiltonian_values_0 : array<f32>;

@binding(2) @group(0) var<storage, read> scaled_overlap_0 : array<f32>;

struct EhtPairOutput_std430_0
{
    @align(16) values_0 : vec4<f32>,
    @align(16) polynomial_data_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> shell_pair_output_0 : array<EhtPairOutput_std430_0>;

fn cumulative_ao_shell_index_0( ao_0 : u32) -> u32
{
    if(ao_0 >= u32(9))
    {
        return u32(3);
    }
    if(ao_0 >= u32(4))
    {
        return u32(2);
    }
    if(ao_0 >= u32(1))
    {
        return u32(1);
    }
    return u32(0);
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eht_ao_from_pair_output_main(@builtin(workgroup_id) workgroup_id_0 : vec3<u32>, @builtin(local_invocation_index) local_index_0 : u32)
{
    var _S1 : u32 = workgroup_id_0.x + workgroup_id_0.y * u32(65535);
    if(_S1 >= (params_0.block_count_0))
    {
        return;
    }
    var _S2 : EhtAoBlock_std430_0 = blocks_0[_S1];
    var _S3 : u32 = _S2.offsets_dimensions_0.x;
    var _S4 : u32 = _S2.offsets_dimensions_0.y;
    var _S5 : u32 = _S2.offsets_dimensions_0.w;
    var _S6 : u32 = _S2.offsets_dimensions_0.z * _S5;
    var element_0 : u32 = local_index_0;
    for(;;)
    {
        if(element_0 < _S6)
        {
        }
        else
        {
            break;
        }
        var _S7 : u32 = element_0 / _S5;
        var _S8 : u32 = _S3 + element_0;
        hamiltonian_values_0[_S8] = scaled_overlap_0[_S8] * shell_pair_output_0[_S4 + cumulative_ao_shell_index_0(_S7) * _S2.shell_counts_0.y + cumulative_ao_shell_index_0(element_0 - _S7 * _S5)].values_0.x;
        element_0 = element_0 + u32(64);
    }
    return;
}
