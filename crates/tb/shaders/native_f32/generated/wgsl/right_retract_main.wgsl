// Generated from Slang source `optimizer.slang`, entry `right_retract_main`.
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
@binding(6) @group(0) var<storage, read> qInput_0 : array<f32>;

@binding(9) @group(0) var<storage, read> lowerInput_0 : array<f32>;

@binding(18) @group(0) var<storage, read_write> qRetractedOutput_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn right_retract_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var ao_0 : u32 = dispatchThreadID_0.x;
    if(ao_0 >= (params_0.n_0))
    {
        return;
    }
    var row_0 : u32 = u32(0);
    for(;;)
    {
        if(row_0 < (params_0.m_0))
        {
        }
        else
        {
            break;
        }
        var _S1 : f32 = qInput_0[ao_0 * params_0.m_0 + row_0];
        var col_0 : u32 = u32(0);
        var value_0 : f32 = _S1;
        for(;;)
        {
            if(col_0 < row_0)
            {
            }
            else
            {
                break;
            }
            var value_1 : f32 = value_0 - lowerInput_0[row_0 * params_0.m_0 + col_0] * qRetractedOutput_0[ao_0 * params_0.m_0 + col_0];
            col_0 = col_0 + u32(1);
            value_0 = value_1;
        }
        qRetractedOutput_0[ao_0 * params_0.m_0 + row_0] = value_0 / lowerInput_0[row_0 * params_0.m_0 + row_0];
        row_0 = row_0 + u32(1);
    }
    return;
}
