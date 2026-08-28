// Generated from Slang source `optimizer.slang`, entry `trust_region_trial_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct OptimizerParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) m_0 : u32,
    @align(8) blockCount_0 : u32,
    @align(4) elementCount_0 : u32,
    @align(16) levelShift_0 : f32,
    @align(4) pivotFloor_0 : f32,
    @align(8) appliedStep_0 : f32,
    @align(4) diagonalFloor_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : OptimizerParams_std140_0;
@binding(15) @group(0) var<storage, read_write> qTrialOutput_0 : array<f32>;

@binding(7) @group(0) var<storage, read> directionInput_0 : array<f32>;

@binding(6) @group(0) var<storage, read> qInput_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn trust_region_trial_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var index_0 : u32 = dispatchThreadID_0.x;
    if(index_0 >= (params_0.n_0 * params_0.m_0))
    {
        return;
    }
    qTrialOutput_0[index_0] = fma(params_0.appliedStep_0, directionInput_0[index_0], qInput_0[index_0]);
    return;
}
