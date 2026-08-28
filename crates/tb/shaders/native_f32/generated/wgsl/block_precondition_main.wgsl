// Generated from Slang source `optimizer.slang`, entry `block_precondition_main`.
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
@binding(5) @group(0) var<storage, read> blocks_0 : array<vec2<u32>>;

@binding(17) @group(0) var<storage, read_write> statusOutput_0 : array<u32>;

@binding(4) @group(0) var<storage, read> projectedEigenvalues_0 : array<f32>;

@binding(3) @group(0) var<storage, read> residual_0 : array<f32>;

@binding(1) @group(0) var<storage, read> fock_0 : array<f32>;

@binding(2) @group(0) var<storage, read> metric_0 : array<f32>;

@binding(14) @group(0) var<storage, read_write> directionOutput_0 : array<f32>;

@compute
@workgroup_size(1, 1, 1)
fn block_precondition_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var col_0 : u32;
    var value_0 : f32;
    var block_0 : u32 = dispatchThreadID_0.x;
    var orbital_0 : u32 = dispatchThreadID_0.y;
    var _S1 : bool;
    if(block_0 >= (params_0.blockCount_0))
    {
        _S1 = true;
    }
    else
    {
        _S1 = orbital_0 >= (params_0.m_0);
    }
    if(_S1)
    {
        return;
    }
    var descriptor_0 : vec2<u32> = blocks_0[block_0];
    var start_0 : u32 = descriptor_0.x;
    var count_0 : u32 = descriptor_0.y;
    var task_0 : u32 = orbital_0 * params_0.blockCount_0 + block_0;
    if(count_0 == u32(0))
    {
        _S1 = true;
    }
    else
    {
        _S1 = count_0 > u32(16);
    }
    if(_S1)
    {
        _S1 = true;
    }
    else
    {
        _S1 = (start_0 + count_0) > (params_0.n_0);
    }
    if(_S1)
    {
        statusOutput_0[task_0] = u32(1);
        return;
    }
    var localMatrix_0 : array<f32, i32(256)>;
    var localRhs_0 : array<f32, i32(16)>;
    var _S2 : f32 = projectedEigenvalues_0[orbital_0];
    var row_0 : u32 = u32(0);
    for(;;)
    {
        if(row_0 < count_0)
        {
        }
        else
        {
            break;
        }
        var aoRow_0 : u32 = start_0 + row_0;
        localRhs_0[row_0] = - residual_0[aoRow_0 * params_0.m_0 + orbital_0];
        col_0 = u32(0);
        for(;;)
        {
            if(col_0 < count_0)
            {
            }
            else
            {
                break;
            }
            var aoCol_0 : u32 = start_0 + col_0;
            var value_1 : f32 = fock_0[aoRow_0 * params_0.n_0 + aoCol_0] - _S2 * metric_0[aoRow_0 * params_0.n_0 + aoCol_0];
            if(row_0 == col_0)
            {
                value_0 = value_1 + params_0.levelShift_0;
            }
            else
            {
                value_0 = value_1;
            }
            localMatrix_0[row_0 * u32(16) + col_0] = value_0;
            col_0 = col_0 + u32(1);
        }
        row_0 = row_0 + u32(1);
    }
    var column_0 : u32 = u32(0);
    for(;;)
    {
        if(column_0 < count_0)
        {
        }
        else
        {
            break;
        }
        var _S3 : u32 = column_0 * u32(16);
        var _S4 : u32 = column_0 + u32(1);
        value_0 = abs(localMatrix_0[_S3 + column_0]);
        col_0 = column_0;
        row_0 = _S4;
        for(;;)
        {
            if(row_0 < count_0)
            {
            }
            else
            {
                break;
            }
            var candidate_0 : f32 = abs(localMatrix_0[row_0 * u32(16) + column_0]);
            if(candidate_0 > value_0)
            {
                value_0 = candidate_0;
                col_0 = row_0;
            }
            row_0 = row_0 + u32(1);
        }
        if(value_0 < (params_0.pivotFloor_0))
        {
            statusOutput_0[task_0] = u32(2);
            return;
        }
        var row_1 : u32;
        if(col_0 != column_0)
        {
            row_1 = u32(0);
            for(;;)
            {
                if(row_1 < count_0)
                {
                }
                else
                {
                    break;
                }
                var temporary_0 : f32 = localMatrix_0[_S3 + row_1];
                localMatrix_0[_S3 + row_1] = localMatrix_0[col_0 * u32(16) + row_1];
                localMatrix_0[col_0 * u32(16) + row_1] = temporary_0;
                row_1 = row_1 + u32(1);
            }
            var rhsTemporary_0 : f32 = localRhs_0[column_0];
            localRhs_0[column_0] = localRhs_0[col_0];
            localRhs_0[col_0] = rhsTemporary_0;
        }
        var _S5 : f32 = localMatrix_0[_S3 + column_0];
        row_1 = _S4;
        for(;;)
        {
            if(row_1 < count_0)
            {
            }
            else
            {
                break;
            }
            var _S6 : u32 = row_1 * u32(16);
            var factor_0 : f32 = localMatrix_0[_S6 + column_0] / _S5;
            localMatrix_0[_S6 + column_0] = factor_0;
            var entry_0 : u32 = _S4;
            for(;;)
            {
                if(entry_0 < count_0)
                {
                }
                else
                {
                    break;
                }
                localMatrix_0[_S6 + entry_0] = localMatrix_0[_S6 + entry_0] - factor_0 * localMatrix_0[_S3 + entry_0];
                entry_0 = entry_0 + u32(1);
            }
            localRhs_0[row_1] = localRhs_0[row_1] - factor_0 * localRhs_0[column_0];
            row_1 = row_1 + u32(1);
        }
        column_0 = _S4;
    }
    var row_2 : i32 = i32(count_0) - i32(1);
    for(;;)
    {
        if(row_2 >= i32(0))
        {
        }
        else
        {
            break;
        }
        var rowU_0 : u32 = u32(row_2);
        col_0 = rowU_0 + u32(1);
        value_0 = localRhs_0[rowU_0];
        for(;;)
        {
            if(col_0 < count_0)
            {
            }
            else
            {
                break;
            }
            var value_2 : f32 = value_0 - localMatrix_0[rowU_0 * u32(16) + col_0] * localRhs_0[col_0];
            col_0 = col_0 + u32(1);
            value_0 = value_2;
        }
        localRhs_0[rowU_0] = value_0 / localMatrix_0[rowU_0 * u32(16) + rowU_0];
        row_2 = row_2 - i32(1);
    }
    col_0 = u32(0);
    for(;;)
    {
        if(col_0 < count_0)
        {
        }
        else
        {
            break;
        }
        directionOutput_0[(start_0 + col_0) * params_0.m_0 + orbital_0] = localRhs_0[col_0];
        col_0 = col_0 + u32(1);
    }
    statusOutput_0[task_0] = u32(0);
    return;
}
