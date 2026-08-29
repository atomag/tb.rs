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
@binding(4) @group(0) var<storage, read> vector0_0 : array<f32>;

@binding(2) @group(0) var<storage, read> input1_0 : array<f32>;

@binding(1) @group(0) var<storage, read> input0_0 : array<f32>;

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
    var value_0 : f32 = 0.0f;
    var orbital_0 : u32 = u32(0);
    for(;;)
    {
        if(orbital_0 < (params_0.m_0))
        {
        }
        else
        {
            break;
        }
        var _S2 : f32 = fma(input0_0[row_0 * params_0.m_0 + orbital_0] * (vector0_0[orbital_0] * input1_0[orbital_0]), input0_0[col_0 * params_0.m_0 + orbital_0], value_0);
        var orbital_1 : u32 = orbital_0 + u32(1);
        value_0 = _S2;
        orbital_0 = orbital_1;
    }
    output4_0[row_0 * params_0.n_0 + col_0] = value_0;
    return;
}
