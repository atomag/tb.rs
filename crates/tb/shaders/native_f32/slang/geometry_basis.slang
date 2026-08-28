// Canonical native-f32 geometry and q-vSZP basis adaptation kernels.

struct GeometryBasisParams
{
    uint pairCount;
    uint atomCount;
    uint primitiveCount;
    uint reserved0;
    float distanceFloor;
    float reserved1;
    float reserved2;
    float reserved3;
};

[[vk::binding(0, 0)]] ConstantBuffer<GeometryBasisParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(2, 0)]] StructuredBuffer<uint2> pairs;
[[vk::binding(3, 0)]] StructuredBuffer<float> charges;
[[vk::binding(4, 0)]] StructuredBuffer<float> coordinationNumbers;
[[vk::binding(5, 0)]] StructuredBuffer<float4> qvszpParameters;
[[vk::binding(6, 0)]] StructuredBuffer<float> contractionBase;
[[vk::binding(7, 0)]] StructuredBuffer<float> contractionResponse;
[[vk::binding(8, 0)]] StructuredBuffer<uint> primitiveAtoms;
[[vk::binding(9, 0)]] StructuredBuffer<float> atomEffectiveCharge;
[[vk::binding(10, 0)]] StructuredBuffer<float> eeqbcCharges;
[[vk::binding(11, 0)]] RWStructuredBuffer<float4> pairDeltaDistance;
[[vk::binding(12, 0)]] RWStructuredBuffer<float4> pairDirectionInverse;
[[vk::binding(13, 0)]] RWStructuredBuffer<float> effectiveChargeOutput;
[[vk::binding(14, 0)]] RWStructuredBuffer<float> contractionOutput;

[shader("compute")]
[numthreads(64, 1, 1)]
void pair_geometry_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint pairIndex = dispatchThreadID.x;
    if (pairIndex >= params.pairCount)
        return;

    uint2 pair = pairs[pairIndex];
    float3 displacement = positions[pair.y].xyz - positions[pair.x].xyz;
    float floorSquared = params.distanceFloor * params.distanceFloor;
    float distance = sqrt(max(dot(displacement, displacement), floorSquared));
    float inverseDistance = rcp(distance);
    pairDeltaDistance[pairIndex] = float4(displacement, distance);
    pairDirectionInverse[pairIndex] = float4(displacement * inverseDistance, inverseDistance);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void qvszp_effective_charge_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint atom = dispatchThreadID.x;
    if (atom >= params.atomCount)
        return;

    float q = charges[atom];
    float qEeqbc = eeqbcCharges[atom];
    float cn = max(coordinationNumbers[atom], 0.0f);
    float4 k = qvszpParameters[atom];
    effectiveChargeOutput[atom] =
        k.x * (q + k.y * q * q) + k.z * sqrt(cn) + k.w * cn * qEeqbc;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void qvszp_contraction_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint primitive = dispatchThreadID.x;
    if (primitive >= params.primitiveCount)
        return;

    uint atom = primitiveAtoms[primitive];
    contractionOutput[primitive] =
        mad(contractionResponse[primitive], atomEffectiveCharge[atom], contractionBase[primitive]);
}
