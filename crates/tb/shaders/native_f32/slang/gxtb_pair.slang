// Canonical native-f32 g-xTB geometric and pair-interaction theory kernels.

struct GxtbCnParams
{
    uint atomCount;
    uint reserved0;
    uint reserved1;
    uint reserved2;
    float steepness;
    float distanceFloor;
    float cutoff;
    float reserved4;
};

struct GxtbRepulsionParams
{
    uint atomCount;
    uint pairCount;
    uint reserved0;
    uint reserved1;
    float distanceFloor;
    float reserved2;
    float reserved3;
    float reserved4;
};

struct GxtbAesParams
{
    uint pairCount;
    uint reserved0;
    uint reserved1;
    uint reserved2;
    float4 amplitudes;
    float4 slopes;
    float4 weights0;
    float4 weights1;
};

struct RepulsionAtom
{
    float4 chargeLaw; // zeff0, kq, kq2, charge
    float4 alphaLaw;  // alpha0, kCN, CN, reserved
};

struct RepulsionPairParameters
{
    float4 inverse0; // first, scale, second, third
    float4 inverse1; // fourth, rOffset, primaryExponent, secondaryExponent
    float4 damping;  // secondaryAlphaScale, secondaryWeight, reserved, reserved
};

struct RepulsionPairOutput
{
    float4 energyCharge; // energy, dE/dqA, dE/dqB, fixed-CN dE/dR
    float4 kernelData;   // kernel, dKernel/dAlpha, reducedAlpha, distance
};

struct AesAtom
{
    float4 chargeDipole; // charge, muX, muY, muZ
    float4 quadrupole0;  // xx, xy, yy, xz
    float4 quadrupole1;  // yz, zz, dipoleResponse, reserved
};

struct AesPairOutput
{
    float4 terms0; // q-mu, mu-mu, q-Theta, mu-Theta
    float4 terms1; // Theta-Theta, weighted total, distance, reserved
};

[[vk::binding(0, 0)]] ConstantBuffer<GxtbCnParams> cnParams;
[[vk::binding(1, 0)]] ConstantBuffer<GxtbRepulsionParams> repulsionParams;
[[vk::binding(2, 0)]] ConstantBuffer<GxtbAesParams> aesParams;
[[vk::binding(3, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(4, 0)]] StructuredBuffer<float> covalentRadii;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> coordinationOutput;
[[vk::binding(6, 0)]] StructuredBuffer<uint2> pairs;
[[vk::binding(7, 0)]] StructuredBuffer<RepulsionAtom> repulsionAtoms;
[[vk::binding(8, 0)]] StructuredBuffer<RepulsionPairParameters> repulsionPairs;
[[vk::binding(9, 0)]] RWStructuredBuffer<RepulsionPairOutput> repulsionPairOutput;
[[vk::binding(10, 0)]] RWStructuredBuffer<float2> repulsionAtomOutput;
[[vk::binding(11, 0)]] StructuredBuffer<AesAtom> aesAtoms;
[[vk::binding(12, 0)]] StructuredBuffer<float> aesReferenceDistance;
[[vk::binding(13, 0)]] RWStructuredBuffer<AesPairOutput> aesPairOutput;

static const float ERF_P = 0.3275911f;
static const float ERF_A1 = 0.254829592f;
static const float ERF_A2 = -0.284496736f;
static const float ERF_A3 = 1.421413741f;
static const float ERF_A4 = -1.453152027f;
static const float ERF_A5 = 1.061405429f;

float portableErf(float value)
{
    float magnitude = abs(value);
    if (magnitude == 0.0f)
        return 0.0f;
    float t = 1.0f / (1.0f + ERF_P * magnitude);
    float polynomial = t * (
        ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    float result = 1.0f - polynomial * exp(-magnitude * magnitude);
    return value < 0.0f ? -result : result;
}

float safeDistance(float3 displacement, float floorValue)
{
    return sqrt(max(dot(displacement, displacement), floorValue * floorValue));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_coordination_number_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint atom = dispatchThreadID.x;
    if (atom >= cnParams.atomCount)
        return;
    float value = 0.0f;
    for (uint other = 0; other < cnParams.atomCount; ++other)
    {
        if (other == atom)
            continue;
        float3 displacement = positions[other].xyz - positions[atom].xyz;
        float distance = safeDistance(displacement, cnParams.distanceFloor);
        if (distance > cnParams.cutoff)
            continue;
        float reference = covalentRadii[atom] + covalentRadii[other];
        float argument = -cnParams.steepness * (distance - reference) / reference;
        value += 0.5f * (1.0f + portableErf(argument));
    }
    coordinationOutput[atom] = value;
}

float coordinationAlpha(float4 alphaLaw)
{
    return alphaLaw.x * (
        1.0f + alphaLaw.y * (sqrt(max(alphaLaw.z + 1.0e-12f, 0.0f)) - 1.0e-6f));
}

float scaledEffectiveCharge(float4 chargeLaw)
{
    return chargeLaw.x * (
        1.0f - chargeLaw.y * chargeLaw.w + chargeLaw.z * chargeLaw.w * chargeLaw.w);
}

float scaledEffectiveChargeDerivative(float4 chargeLaw)
{
    return chargeLaw.x * (-chargeLaw.y + 2.0f * chargeLaw.z * chargeLaw.w);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_repulsion_pair_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint pairIndex = dispatchThreadID.x;
    if (pairIndex >= repulsionParams.pairCount)
        return;
    uint2 pair = pairs[pairIndex];
    RepulsionAtom atomA = repulsionAtoms[pair.x];
    RepulsionAtom atomB = repulsionAtoms[pair.y];
    RepulsionPairParameters pairParameter = repulsionPairs[pairIndex];
    float3 displacement = positions[pair.y].xyz - positions[pair.x].xyz;
    float distance = safeDistance(displacement, repulsionParams.distanceFloor);
    float inverseDistance = 1.0f / distance;
    float inverseDistance2 = inverseDistance * inverseDistance;
    float scale = pairParameter.inverse0.y;
    float scaledInverse = scale * inverseDistance;
    float scaledInverse2 = scaledInverse * scaledInverse;
    float scaledInverse3 = scaledInverse * scaledInverse2;
    float scaledInverse4 = scaledInverse2 * scaledInverse2;
    float shifted = distance + pairParameter.inverse1.y;

    float inverseKernel = 1.0f
        + pairParameter.inverse0.x * inverseDistance
        + pairParameter.inverse0.z * scaledInverse2
        + pairParameter.inverse0.w * scaledInverse3
        + pairParameter.inverse1.x * scaledInverse4;
    float dInverseDr = -pairParameter.inverse0.x * inverseDistance2
        - 2.0f * pairParameter.inverse0.z * scale * scale * inverseDistance2 * inverseDistance
        - 3.0f * pairParameter.inverse0.w * scale * scale * scale * inverseDistance2 * inverseDistance2
        - 4.0f * pairParameter.inverse1.x * scale * scale * scale * scale
            * inverseDistance2 * inverseDistance2 * inverseDistance;

    float alphaA = coordinationAlpha(atomA.alphaLaw);
    float alphaB = coordinationAlpha(atomB.alphaLaw);
    float reducedAlpha = alphaA * alphaB / (alphaA + alphaB);
    float primaryPower = pow(shifted, pairParameter.inverse1.z);
    float secondaryPower = pow(shifted, pairParameter.inverse1.w);
    float primary = exp(-reducedAlpha * primaryPower);
    float secondary = exp(-reducedAlpha * pairParameter.damping.x * secondaryPower);
    float damping = primary + pairParameter.damping.y * secondary;
    float dDampingDr = -reducedAlpha * pairParameter.inverse1.z
            * pow(shifted, pairParameter.inverse1.z - 1.0f) * primary
        - pairParameter.damping.y * reducedAlpha * pairParameter.damping.x
            * pairParameter.inverse1.w * pow(shifted, pairParameter.inverse1.w - 1.0f)
            * secondary;
    float dDampingDAlpha = -primaryPower * primary
        - pairParameter.damping.y * pairParameter.damping.x * secondaryPower * secondary;
    float kernel = inverseKernel * damping;
    float dKernelDr = dInverseDr * damping + inverseKernel * dDampingDr;
    float dKernelDAlpha = inverseKernel * dDampingDAlpha;

    float zeffA = scaledEffectiveCharge(atomA.chargeLaw);
    float zeffB = scaledEffectiveCharge(atomB.chargeLaw);
    float energy = zeffA * zeffB * kernel;
    repulsionPairOutput[pairIndex].energyCharge = float4(
        energy,
        scaledEffectiveChargeDerivative(atomA.chargeLaw) * zeffB * kernel,
        scaledEffectiveChargeDerivative(atomB.chargeLaw) * zeffA * kernel,
        zeffA * zeffB * dKernelDr);
    repulsionPairOutput[pairIndex].kernelData = float4(
        kernel,
        dKernelDAlpha,
        reducedAlpha,
        distance);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_repulsion_atom_reduce_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint atom = dispatchThreadID.x;
    if (atom >= repulsionParams.atomCount)
        return;
    float energy = 0.0f;
    float chargePotential = 0.0f;
    for (uint pairIndex = 0; pairIndex < repulsionParams.pairCount; ++pairIndex)
    {
        uint2 pair = pairs[pairIndex];
        float4 pairValue = repulsionPairOutput[pairIndex].energyCharge;
        if (pair.x == atom)
        {
            energy += 0.5f * pairValue.x;
            chargePotential += pairValue.y;
        }
        else if (pair.y == atom)
        {
            energy += 0.5f * pairValue.x;
            chargePotential += pairValue.z;
        }
    }
    repulsionAtomOutput[atom] = float2(energy, chargePotential);
}

float3 quadrupoleVector(float4 q0, float4 q1, float3 vector)
{
    return float3(
        q0.x * vector.x + q0.y * vector.y + q0.w * vector.z,
        q0.y * vector.x + q0.z * vector.y + q1.x * vector.z,
        q0.w * vector.x + q1.x * vector.y + q1.y * vector.z);
}

float quadrupoleTraceProduct(float4 lhs0, float4 lhs1, float4 rhs0, float4 rhs1)
{
    return lhs0.x * rhs0.x + lhs0.z * rhs0.z + lhs1.y * rhs1.y
        + 2.0f * (lhs0.y * rhs0.y + lhs0.w * rhs0.w + lhs1.x * rhs1.x);
}

float aesDamping(float amplitude, float slope, float distance, float reference)
{
    return 0.5f * amplitude * (1.0f - portableErf(-slope * (distance - reference)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_aes_pair_energy_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint pairIndex = dispatchThreadID.x;
    if (pairIndex >= aesParams.pairCount)
        return;
    uint2 pair = pairs[pairIndex];
    AesAtom atomA = aesAtoms[pair.x];
    AesAtom atomB = aesAtoms[pair.y];
    float3 displacement = positions[pair.y].xyz - positions[pair.x].xyz;
    float r2 = dot(displacement, displacement);
    float distance = sqrt(r2);
    float r3 = distance * r2;
    float r5 = r3 * r2;
    float r7 = r5 * r2;
    float r9 = r7 * r2;
    float reference = aesReferenceDistance[pairIndex];
    float f3 = aesDamping(aesParams.amplitudes.x, aesParams.slopes.x, distance, reference);
    float f5 = aesDamping(aesParams.amplitudes.y, aesParams.slopes.y, distance, reference);
    float f7 = aesDamping(aesParams.amplitudes.z, aesParams.slopes.z, distance, reference);
    float f9 = aesDamping(aesParams.amplitudes.w, aesParams.slopes.w, distance, reference);

    float qA = atomA.chargeDipole.x;
    float qB = atomB.chargeDipole.x;
    float3 muA = atomA.chargeDipole.yzw;
    float3 muB = atomB.chargeDipole.yzw;
    float responseA = atomA.quadrupole1.z;
    float responseB = atomB.quadrupole1.z;
    float rMuA = dot(displacement, muA);
    float rMuB = dot(displacement, muB);
    float3 thetaAr = quadrupoleVector(atomA.quadrupole0, atomA.quadrupole1, displacement);
    float3 thetaBr = quadrupoleVector(atomB.quadrupole0, atomB.quadrupole1, displacement);
    float thetaArr = dot(displacement, thetaAr);
    float thetaBrr = dot(displacement, thetaBr);
    float thetaAmuB = dot(thetaAr, muB);
    float thetaBmuA = dot(thetaBr, muA);
    float thetaAthetaBrr = dot(thetaAr, thetaBr);
    float thetaTrace = quadrupoleTraceProduct(
        atomA.quadrupole0,
        atomA.quadrupole1,
        atomB.quadrupole0,
        atomB.quadrupole1);
    float r4 = r2 * r2;

    float chargeDipole = f3 * (responseA * qB * rMuA - responseB * qA * rMuB) / r3;
    float dipoleDipole = f5 * responseA * responseB
        * (r2 * dot(muA, muB) - 3.0f * rMuA * rMuB) / r5;
    float chargeQuadrupole = f5 * (qB * thetaArr + qA * thetaBrr) / r5;
    float dqA = 5.0f * thetaArr * rMuB - 2.0f * thetaAmuB * r2;
    float dqB = 5.0f * rMuA * thetaBrr - 2.0f * thetaBmuA * r2;
    float dipoleQuadrupole = -f7 * (responseB * dqA - responseA * dqB) / r7;
    float quadrupoleQuadrupole = f9
        * (35.0f * thetaArr * thetaBrr - 20.0f * thetaAthetaBrr * r2
            + 3.0f * thetaTrace * r4)
        / (3.0f * r9);
    float total = aesParams.weights0.x * chargeDipole
        + aesParams.weights0.y * dipoleDipole
        + aesParams.weights0.z * chargeQuadrupole
        + aesParams.weights0.w * dipoleQuadrupole
        + aesParams.weights1.x * quadrupoleQuadrupole;
    aesPairOutput[pairIndex].terms0 = float4(
        chargeDipole,
        dipoleDipole,
        chargeQuadrupole,
        dipoleQuadrupole);
    aesPairOutput[pairIndex].terms1 = float4(
        quadrupoleQuadrupole,
        total,
        distance,
        0.0f);
}
