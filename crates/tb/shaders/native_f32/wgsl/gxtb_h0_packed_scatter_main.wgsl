// Generated from Slang source `gxtb_h0_packed_scatter_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct H0ScatterParams_std140_0
{
    @align(16) nao_0 : u32,
    @align(4) block_count_0 : u32,
    @align(8) packed_value_count_0 : u32,
    @align(4) reserved0_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : H0ScatterParams_std140_0;
struct H0ScatterBlock_std430_0
{
    @align(16) source_destination_0 : vec4<u32>,
    @align(16) dimensions_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> blocks_0 : array<H0ScatterBlock_std430_0>;

@binding(2) @group(0) var<storage, read> packed_h0_0 : array<f32>;

@binding(3) @group(0) var<storage, read_write> dense_h_eht_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_h0_packed_scatter_main(@builtin(workgroup_id) workgroup_id_0 : vec3<u32>, @builtin(local_invocation_index) local_index_0 : u32)
{
    var _S1 : u32 = workgroup_id_0.x + workgroup_id_0.y * u32(65535);
    if(_S1 >= (params_0.block_count_0))
    {
        return;
    }
    var _S2 : H0ScatterBlock_std430_0 = blocks_0[_S1];
    var _S3 : u32 = _S2.source_destination_0.x;
    var _S4 : u32 = _S2.source_destination_0.y;
    var _S5 : u32 = _S2.source_destination_0.z;
    var _S6 : u32 = _S2.dimensions_0.x;
    var _S7 : u32 = _S2.source_destination_0.w * _S6;
    var element_0 : u32 = local_index_0;
    for(;;)
    {
        if(element_0 < _S7)
        {
        }
        else
        {
            break;
        }
        var _S8 : u32 = element_0 / _S6;
        var _S9 : u32 = element_0 - _S8 * _S6;
        var _S10 : u32 = _S3 + element_0;
        if(_S10 < (params_0.packed_value_count_0))
        {
            var _S11 : u32 = _S4 + _S8;
            var _S12 : u32 = _S5 + _S9;
            var _S13 : bool;
            if(_S11 < (params_0.nao_0))
            {
                _S13 = _S12 < (params_0.nao_0);
            }
            else
            {
                _S13 = false;
            }
            if(_S13)
            {
                var _S14 : f32 = packed_h0_0[_S10];
                dense_h_eht_0[_S11 * params_0.nao_0 + _S12] = _S14;
                dense_h_eht_0[_S12 * params_0.nao_0 + _S11] = _S14;
            }
        }
        element_0 = element_0 + u32(64);
    }
    return;
}
