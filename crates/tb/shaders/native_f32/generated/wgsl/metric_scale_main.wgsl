// Generated from Slang source `linear_algebra.slang`, entry `metric_scale_main`.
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

@binding(6) @group(0) var<storage, read_write> output0_0 : array<f32>;

fn rsqrt_0( x_0 : f32) -> f32
{
    return 1.0f / sqrt(x_0);
}

@compute
@workgroup_size(64, 1, 1)
fn metric_scale_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var row_0 : u32 = dispatchThreadID_0.x;
    if(row_0 >= (params_0.n_0))
    {
        return;
    }
    output0_0[row_0] = rsqrt_0(max(input0_0[row_0 * params_0.n_0 + row_0], params_0.diagonalFloor_0));
    return;
}
