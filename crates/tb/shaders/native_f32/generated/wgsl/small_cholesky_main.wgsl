// Generated from Slang source `optimizer.slang`, entry `small_cholesky_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(17) @group(0) var<storage, read_write> statusOutput_0 : array<u32>;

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
@binding(16) @group(0) var<storage, read_write> lowerOutput_0 : array<f32>;

@binding(8) @group(0) var<storage, read> gramInput_0 : array<f32>;

@compute
@workgroup_size(1, 1, 1)
fn small_cholesky_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    if((dispatchThreadID_0.x) != u32(0))
    {
        return;
    }
    statusOutput_0[i32(0)] = u32(0);
    var index_0 : u32 = u32(0);
    for(;;)
    {
        if(index_0 < (params_0.m_0 * params_0.m_0))
        {
        }
        else
        {
            break;
        }
        lowerOutput_0[index_0] = 0.0f;
        index_0 = index_0 + u32(1);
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
        var col_0 : u32 = u32(0);
        for(;;)
        {
            if(col_0 <= row_0)
            {
            }
            else
            {
                break;
            }
            var _S1 : f32 = 0.5f * (gramInput_0[row_0 * params_0.m_0 + col_0] + gramInput_0[col_0 * params_0.m_0 + row_0]);
            var depth_0 : u32 = u32(0);
            var value_0 : f32 = _S1;
            for(;;)
            {
                if(depth_0 < col_0)
                {
                }
                else
                {
                    break;
                }
                var value_1 : f32 = value_0 - lowerOutput_0[row_0 * params_0.m_0 + depth_0] * lowerOutput_0[col_0 * params_0.m_0 + depth_0];
                depth_0 = depth_0 + u32(1);
                value_0 = value_1;
            }
            if(row_0 == col_0)
            {
                if(value_0 <= (params_0.diagonalFloor_0))
                {
                    statusOutput_0[i32(0)] = row_0 + u32(1);
                    return;
                }
                lowerOutput_0[row_0 * params_0.m_0 + col_0] = sqrt(value_0);
            }
            else
            {
                lowerOutput_0[row_0 * params_0.m_0 + col_0] = value_0 / lowerOutput_0[col_0 * params_0.m_0 + col_0];
            }
            col_0 = col_0 + u32(1);
        }
        row_0 = row_0 + u32(1);
    }
    return;
}
