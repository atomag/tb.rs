// Generated from Slang source `gxtb_repulsion_matrix_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) atom_count_0 : u32,
    @align(4) pair_count_0 : u32,
    @align(8) cutoff_squared_0 : f32,
    @align(4) minimum_squared_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(2) @group(0) var<storage, read> pairs_0 : array<vec2<u32>>;

@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

struct PairOutput_std430_0
{
    @align(16) energy_charge_0 : vec4<f32>,
    @align(16) kernel_data_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> pair_output_0 : array<PairOutput_std430_0>;

@binding(4) @group(0) var<storage, read_write> matrix_value_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_repulsion_matrix_main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S1 : u32 = id_0.x;
    if(_S1 >= (params_0.pair_count_0))
    {
        return;
    }
    var _S2 : vec2<u32> = pairs_0[_S1];
    var _S3 : u32 = _S2.x;
    var _S4 : u32 = _S2.y;
    var _S5 : vec3<f32> = positions_0[_S3].xyz - positions_0[_S4].xyz;
    var _S6 : f32 = dot(_S5, _S5);
    var _S7 : bool;
    if(_S6 >= (params_0.minimum_squared_0))
    {
        _S7 = _S6 <= (params_0.cutoff_squared_0);
    }
    else
    {
        _S7 = false;
    }
    var value_0 : f32;
    if(_S7)
    {
        value_0 = pair_output_0[_S1].kernel_data_0.x;
    }
    else
    {
        value_0 = 0.0f;
    }
    matrix_value_0[_S3 * params_0.atom_count_0 + _S4] = value_0;
    matrix_value_0[_S4 * params_0.atom_count_0 + _S3] = value_0;
    return;
}
