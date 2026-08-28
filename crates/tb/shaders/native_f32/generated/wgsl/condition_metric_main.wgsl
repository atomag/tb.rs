// Generated from Slang source `linear_algebra.slang`, entry `condition_metric_main`.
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

@binding(7) @group(0) var<storage, read_write> output1_0 : array<f32>;

@binding(5) @group(0) var<storage, read> scale0_0 : array<f32>;

@compute
@workgroup_size(8, 8, 1)
fn condition_metric_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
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
    output1_0[row_0 * params_0.n_0 + col_0] = 0.5f * (input0_0[row_0 * params_0.n_0 + col_0] + input0_0[col_0 * params_0.n_0 + row_0]) * scale0_0[row_0] * scale0_0[col_0];
    return;
}
