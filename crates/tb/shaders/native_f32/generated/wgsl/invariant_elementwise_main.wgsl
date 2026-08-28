// Generated from Slang source `optimizer.slang`, entry `invariant_elementwise_main`.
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
@binding(11) @group(0) var<storage, read> invariantCandidate_0 : array<f32>;

@binding(10) @group(0) var<storage, read> invariantReference_0 : array<f32>;

@binding(12) @group(0) var<storage, read> invariantAux0_0 : array<f32>;

@binding(13) @group(0) var<storage, read> invariantAux1_0 : array<f32>;

@binding(19) @group(0) var<storage, read_write> invariantPartials_0 : array<vec4<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn invariant_elementwise_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var index_0 : u32 = dispatchThreadID_0.x;
    if(index_0 >= (params_0.elementCount_0))
    {
        return;
    }
    var difference_0 : f32 = invariantCandidate_0[index_0] - invariantReference_0[index_0];
    var referenceValue_0 : f32 = invariantReference_0[index_0];
    var aux0_0 : f32 = invariantAux0_0[index_0];
    var aux1_0 : f32 = invariantAux1_0[index_0];
    invariantPartials_0[index_0] = vec4<f32>(difference_0 * difference_0, referenceValue_0 * referenceValue_0, aux0_0 * aux0_0, aux1_0 * aux1_0);
    return;
}
