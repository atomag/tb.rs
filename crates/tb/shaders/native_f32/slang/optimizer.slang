// Canonical native-f32 projector optimization kernels.

static const uint NATIVE_F32_MAX_BLOCK = 16;
static const uint NATIVE_F32_MAX_BLOCK_SQUARED = 256;

struct OptimizerParams
{
    uint n;
    uint m;
    uint blockCount;
    uint elementCount;
    float levelShift;
    float pivotFloor;
    float appliedStep;
    float diagonalFloor;
};

[[vk::binding(0, 0)]] ConstantBuffer<OptimizerParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> fock;
[[vk::binding(2, 0)]] StructuredBuffer<float> metric;
[[vk::binding(3, 0)]] StructuredBuffer<float> residual;
[[vk::binding(4, 0)]] StructuredBuffer<float> projectedEigenvalues;
[[vk::binding(5, 0)]] StructuredBuffer<uint2> blocks;
[[vk::binding(6, 0)]] StructuredBuffer<float> qInput;
[[vk::binding(7, 0)]] StructuredBuffer<float> directionInput;
[[vk::binding(8, 0)]] StructuredBuffer<float> gramInput;
[[vk::binding(9, 0)]] StructuredBuffer<float> lowerInput;
[[vk::binding(10, 0)]] StructuredBuffer<float> invariantReference;
[[vk::binding(11, 0)]] StructuredBuffer<float> invariantCandidate;
[[vk::binding(12, 0)]] StructuredBuffer<float> invariantAux0;
[[vk::binding(13, 0)]] StructuredBuffer<float> invariantAux1;
[[vk::binding(14, 0)]] RWStructuredBuffer<float> directionOutput;
[[vk::binding(15, 0)]] RWStructuredBuffer<float> qTrialOutput;
[[vk::binding(16, 0)]] RWStructuredBuffer<float> lowerOutput;
[[vk::binding(17, 0)]] RWStructuredBuffer<uint> statusOutput;
[[vk::binding(18, 0)]] RWStructuredBuffer<float> qRetractedOutput;
[[vk::binding(19, 0)]] RWStructuredBuffer<float4> invariantPartials;

[shader("compute")]
[numthreads(1, 1, 1)]
void block_precondition_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint block = dispatchThreadID.x;
    uint orbital = dispatchThreadID.y;
    if (block >= params.blockCount || orbital >= params.m)
        return;

    uint2 descriptor = blocks[block];
    uint start = descriptor.x;
    uint count = descriptor.y;
    uint task = orbital * params.blockCount + block;
    if (count == 0 || count > NATIVE_F32_MAX_BLOCK || start + count > params.n)
    {
        statusOutput[task] = 1;
        return;
    }

    float localMatrix[NATIVE_F32_MAX_BLOCK_SQUARED];
    float localRhs[NATIVE_F32_MAX_BLOCK];
    float lambda = projectedEigenvalues[orbital];
    for (uint row = 0; row < count; ++row)
    {
        uint aoRow = start + row;
        localRhs[row] = -residual[aoRow * params.m + orbital];
        for (uint col = 0; col < count; ++col)
        {
            uint aoCol = start + col;
            float value = fock[aoRow * params.n + aoCol]
                - lambda * metric[aoRow * params.n + aoCol];
            if (row == col)
                value += params.levelShift;
            localMatrix[row * NATIVE_F32_MAX_BLOCK + col] = value;
        }
    }

    for (uint column = 0; column < count; ++column)
    {
        uint pivot = column;
        float pivotAbs = abs(localMatrix[column * NATIVE_F32_MAX_BLOCK + column]);
        for (uint row = column + 1; row < count; ++row)
        {
            float candidate = abs(localMatrix[row * NATIVE_F32_MAX_BLOCK + column]);
            if (candidate > pivotAbs)
            {
                pivot = row;
                pivotAbs = candidate;
            }
        }
        if (pivotAbs < params.pivotFloor)
        {
            statusOutput[task] = 2;
            return;
        }
        if (pivot != column)
        {
            for (uint entry = 0; entry < count; ++entry)
            {
                uint columnIndex = column * NATIVE_F32_MAX_BLOCK + entry;
                uint pivotIndex = pivot * NATIVE_F32_MAX_BLOCK + entry;
                float temporary = localMatrix[columnIndex];
                localMatrix[columnIndex] = localMatrix[pivotIndex];
                localMatrix[pivotIndex] = temporary;
            }
            float rhsTemporary = localRhs[column];
            localRhs[column] = localRhs[pivot];
            localRhs[pivot] = rhsTemporary;
        }

        float diagonal = localMatrix[column * NATIVE_F32_MAX_BLOCK + column];
        for (uint row = column + 1; row < count; ++row)
        {
            uint rowColumn = row * NATIVE_F32_MAX_BLOCK + column;
            float factor = localMatrix[rowColumn] / diagonal;
            localMatrix[rowColumn] = factor;
            for (uint entry = column + 1; entry < count; ++entry)
                localMatrix[row * NATIVE_F32_MAX_BLOCK + entry] -=
                    factor * localMatrix[column * NATIVE_F32_MAX_BLOCK + entry];
            localRhs[row] -= factor * localRhs[column];
        }
    }

    for (int row = int(count) - 1; row >= 0; --row)
    {
        uint rowU = uint(row);
        float value = localRhs[rowU];
        for (uint col = rowU + 1; col < count; ++col)
            value -= localMatrix[rowU * NATIVE_F32_MAX_BLOCK + col] * localRhs[col];
        localRhs[rowU] = value / localMatrix[rowU * NATIVE_F32_MAX_BLOCK + rowU];
    }
    for (uint localRow = 0; localRow < count; ++localRow)
        directionOutput[(start + localRow) * params.m + orbital] = localRhs[localRow];
    statusOutput[task] = 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void trust_region_trial_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint index = dispatchThreadID.x;
    if (index >= params.n * params.m)
        return;
    qTrialOutput[index] = mad(params.appliedStep, directionInput[index], qInput[index]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void small_cholesky_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    if (dispatchThreadID.x != 0)
        return;
    statusOutput[0] = 0;
    for (uint index = 0; index < params.m * params.m; ++index)
        lowerOutput[index] = 0.0f;

    for (uint row = 0; row < params.m; ++row)
    {
        for (uint col = 0; col <= row; ++col)
        {
            float value = 0.5f * (gramInput[row * params.m + col] + gramInput[col * params.m + row]);
            for (uint depth = 0; depth < col; ++depth)
                value -= lowerOutput[row * params.m + depth] * lowerOutput[col * params.m + depth];
            if (row == col)
            {
                if (value <= params.diagonalFloor)
                {
                    statusOutput[0] = row + 1;
                    return;
                }
                lowerOutput[row * params.m + col] = sqrt(value);
            }
            else
            {
                lowerOutput[row * params.m + col] = value / lowerOutput[col * params.m + col];
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void right_retract_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint ao = dispatchThreadID.x;
    if (ao >= params.n)
        return;
    for (uint row = 0; row < params.m; ++row)
    {
        float value = qInput[ao * params.m + row];
        for (uint col = 0; col < row; ++col)
            value -= lowerInput[row * params.m + col] * qRetractedOutput[ao * params.m + col];
        qRetractedOutput[ao * params.m + row] = value / lowerInput[row * params.m + row];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void invariant_elementwise_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint index = dispatchThreadID.x;
    if (index >= params.elementCount)
        return;
    float difference = invariantCandidate[index] - invariantReference[index];
    float referenceValue = invariantReference[index];
    float aux0 = invariantAux0[index];
    float aux1 = invariantAux1[index];
    invariantPartials[index] = float4(
        difference * difference,
        referenceValue * referenceValue,
        aux0 * aux0,
        aux1 * aux1);
}
