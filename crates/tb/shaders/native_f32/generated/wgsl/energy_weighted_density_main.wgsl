// Generated from Slang source `linear_algebra.slang`, entry `energy_weighted_density_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct MatrixParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) m_0 : u32,
    @align(8) inner_0 : u32,
    @align(4) cols_0 : u32,
    @align(16) diagonalFloor_0 : f32,
    @align(4) reserved0_0 : f32,
    @align(8) reserved1_0 : f32,
    @align(4) reserved2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : MatrixParams_std140_0;
@binding(1) @group(0) var<storage, read> input0_0 : array<f32>;

@binding(4) @group(0) var<storage, read> vector0_0 : array<f32>;

@binding(2) @group(0) var<storage, read> input1_0 : array<f32>;

@binding(10) @group(0) var<storage, read_write> output4_0 : array<f32>;

@compute
@workgroup_size(8, 8, 1)
fn energy_weighted_density_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var row_0 : u32 = dispatchThreadID_0.y;
    var col_0 : u32 = dispatchThreadID_0.x;
    var _S1 : bool;
    if(row_0 >= (params_0.n_0))
    {
        _S1 = true;
    }
    else
    {
        _S1 = col_0 >= (params_0.n_0);
    }
    if(_S1)
    {
        return;
    }
    var _S2 : vec4<f32> = vec4<f32>(0.0f);
    var partial0_0 : vec4<f32> = _S2;
    var partial1_0 : vec4<f32> = _S2;
    var orbital_0 : u32 = u32(0);
    for(;;)
    {
        var _S3 : u32 = orbital_0 + u32(7);
        if(_S3 < (params_0.m_0))
        {
        }
        else
        {
            break;
        }
        var _S4 : u32 = orbital_0 + u32(1);
        var _S5 : u32 = orbital_0 + u32(2);
        var _S6 : u32 = orbital_0 + u32(3);
        var _S7 : u32 = orbital_0 + u32(4);
        var _S8 : u32 = orbital_0 + u32(5);
        var _S9 : u32 = orbital_0 + u32(6);
        var _S10 : vec4<f32> = fma(vec4<f32>(input0_0[row_0 * params_0.m_0 + orbital_0], input0_0[row_0 * params_0.m_0 + orbital_0 + u32(1)], input0_0[row_0 * params_0.m_0 + orbital_0 + u32(2)], input0_0[row_0 * params_0.m_0 + orbital_0 + u32(3)]) * vec4<f32>(vector0_0[orbital_0] * input1_0[orbital_0], vector0_0[_S4] * input1_0[_S4], vector0_0[_S5] * input1_0[_S5], vector0_0[_S6] * input1_0[_S6]), vec4<f32>(input0_0[col_0 * params_0.m_0 + orbital_0], input0_0[col_0 * params_0.m_0 + orbital_0 + u32(1)], input0_0[col_0 * params_0.m_0 + orbital_0 + u32(2)], input0_0[col_0 * params_0.m_0 + orbital_0 + u32(3)]), partial0_0);
        var _S11 : vec4<f32> = fma(vec4<f32>(input0_0[row_0 * params_0.m_0 + orbital_0 + u32(4)], input0_0[row_0 * params_0.m_0 + orbital_0 + u32(5)], input0_0[row_0 * params_0.m_0 + orbital_0 + u32(6)], input0_0[row_0 * params_0.m_0 + orbital_0 + u32(7)]) * vec4<f32>(vector0_0[_S7] * input1_0[_S7], vector0_0[_S8] * input1_0[_S8], vector0_0[_S9] * input1_0[_S9], vector0_0[_S3] * input1_0[_S3]), vec4<f32>(input0_0[col_0 * params_0.m_0 + orbital_0 + u32(4)], input0_0[col_0 * params_0.m_0 + orbital_0 + u32(5)], input0_0[col_0 * params_0.m_0 + orbital_0 + u32(6)], input0_0[col_0 * params_0.m_0 + orbital_0 + u32(7)]), partial1_0);
        var orbital_1 : u32 = orbital_0 + u32(8);
        partial0_0 = _S10;
        partial1_0 = _S11;
        orbital_0 = orbital_1;
    }
    var value_0 : f32 = partial0_0.x + partial0_0.y + (partial0_0.z + partial0_0.w) + (partial1_0.x + partial1_0.y + (partial1_0.z + partial1_0.w));
    for(;;)
    {
        if(orbital_0 < (params_0.m_0))
        {
        }
        else
        {
            break;
        }
        var _S12 : f32 = fma(input0_0[row_0 * params_0.m_0 + orbital_0] * (vector0_0[orbital_0] * input1_0[orbital_0]), input0_0[col_0 * params_0.m_0 + orbital_0], value_0);
        var orbital_2 : u32 = orbital_0 + u32(1);
        value_0 = _S12;
        orbital_0 = orbital_2;
    }
    output4_0[row_0 * params_0.n_0 + col_0] = value_0;
    return;
}
