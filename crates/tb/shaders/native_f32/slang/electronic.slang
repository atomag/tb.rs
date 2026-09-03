// Canonical native-f32 electronic kernels. Multipole channels are packed as
// dipole=(x,y,z,0), quadrupole0=(xx,yy,zz,xy), quadrupole1=(xz,yz,0,0).

struct ElectronicParams
{
    uint n;
    uint atomCount;
    uint potentialCount;
    uint elementCount;
};

struct AoIntegral
{
    float4 overlapAndPad;
    float4 dipole;
    float4 quadrupole0;
    float4 quadrupole1;
};

struct AoMultipole
{
    float4 populationAndPad;
    float4 dipole;
    float4 quadrupole0;
    float4 quadrupole1;
};

struct AtomicMultipole
{
    float4 chargeAndPad;
    float4 dipole;
    float4 quadrupole0;
    float4 quadrupole1;
};

struct AtomPotential
{
    float4 scalarAndPad;
    float4 dipole;
    float4 quadrupole0;
    float4 quadrupole1;
};

[[vk::binding(0, 0)]] ConstantBuffer<ElectronicParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> density;
[[vk::binding(2, 0)]] StructuredBuffer<AoIntegral> aoIntegrals;
[[vk::binding(3, 0)]] StructuredBuffer<uint> aoToAtom;
[[vk::binding(4, 0)]] StructuredBuffer<float> referenceCharge;
[[vk::binding(5, 0)]] StructuredBuffer<float> responseKernel;
[[vk::binding(6, 0)]] StructuredBuffer<float> chargeInput;
[[vk::binding(7, 0)]] StructuredBuffer<float4> localPotentialCoefficients;
[[vk::binding(8, 0)]] StructuredBuffer<float> h0;
[[vk::binding(9, 0)]] StructuredBuffer<AtomPotential> atomPotentials;
[[vk::binding(10, 0)]] StructuredBuffer<float> hadamardLeft;
[[vk::binding(11, 0)]] StructuredBuffer<float> hadamardRight;
[[vk::binding(12, 0)]] StructuredBuffer<float4> mfxTerms;
[[vk::binding(13, 0)]] RWStructuredBuffer<AoMultipole> aoMultipoles;
[[vk::binding(14, 0)]] RWStructuredBuffer<AtomicMultipole> atomicMultipoles;
[[vk::binding(15, 0)]] RWStructuredBuffer<float> potentialOutput;
[[vk::binding(16, 0)]] RWStructuredBuffer<float> fockOutput;
[[vk::binding(17, 0)]] RWStructuredBuffer<float> hadamardOutput;
[[vk::binding(18, 0)]] RWStructuredBuffer<float> mfxOutput;

[shader("compute")]
[numthreads(64, 1, 1)]
void mulliken_ao_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint kappa = dispatchThreadID.x;
    if (kappa >= params.n)
        return;

    // Four independent lanes shorten all AO-to-multipole reductions while
    // keeping products in native f32. The final horizontal sums are balanced.
    float4 populationLanes = float4(0.0f);
    float4 dipoleX = float4(0.0f);
    float4 dipoleY = float4(0.0f);
    float4 dipoleZ = float4(0.0f);
    float4 thetaXX = float4(0.0f);
    float4 thetaYY = float4(0.0f);
    float4 thetaZZ = float4(0.0f);
    float4 thetaXY = float4(0.0f);
    float4 thetaXZ = float4(0.0f);
    float4 thetaYZ = float4(0.0f);
    uint lambda = 0;
    for (; lambda + 3 < params.n; lambda += 4)
    {
        float4 p = float4(
            density[kappa * params.n + lambda],
            density[kappa * params.n + lambda + 1],
            density[kappa * params.n + lambda + 2],
            density[kappa * params.n + lambda + 3]);
        AoIntegral integral0 = aoIntegrals[(lambda + 0) * params.n + kappa];
        AoIntegral integral1 = aoIntegrals[(lambda + 1) * params.n + kappa];
        AoIntegral integral2 = aoIntegrals[(lambda + 2) * params.n + kappa];
        AoIntegral integral3 = aoIntegrals[(lambda + 3) * params.n + kappa];
        populationLanes = mad(p, float4(
            integral0.overlapAndPad.x, integral1.overlapAndPad.x,
            integral2.overlapAndPad.x, integral3.overlapAndPad.x), populationLanes);
        dipoleX = mad(-p, float4(integral0.dipole.x, integral1.dipole.x, integral2.dipole.x, integral3.dipole.x), dipoleX);
        dipoleY = mad(-p, float4(integral0.dipole.y, integral1.dipole.y, integral2.dipole.y, integral3.dipole.y), dipoleY);
        dipoleZ = mad(-p, float4(integral0.dipole.z, integral1.dipole.z, integral2.dipole.z, integral3.dipole.z), dipoleZ);
        thetaXX = mad(-p, float4(integral0.quadrupole0.x, integral1.quadrupole0.x, integral2.quadrupole0.x, integral3.quadrupole0.x), thetaXX);
        thetaYY = mad(-p, float4(integral0.quadrupole0.y, integral1.quadrupole0.y, integral2.quadrupole0.y, integral3.quadrupole0.y), thetaYY);
        thetaZZ = mad(-p, float4(integral0.quadrupole0.z, integral1.quadrupole0.z, integral2.quadrupole0.z, integral3.quadrupole0.z), thetaZZ);
        thetaXY = mad(-p, float4(integral0.quadrupole0.w, integral1.quadrupole0.w, integral2.quadrupole0.w, integral3.quadrupole0.w), thetaXY);
        thetaXZ = mad(-p, float4(integral0.quadrupole1.x, integral1.quadrupole1.x, integral2.quadrupole1.x, integral3.quadrupole1.x), thetaXZ);
        thetaYZ = mad(-p, float4(integral0.quadrupole1.y, integral1.quadrupole1.y, integral2.quadrupole1.y, integral3.quadrupole1.y), thetaYZ);
    }
    float population = (populationLanes.x + populationLanes.y) + (populationLanes.z + populationLanes.w);
    float3 dipole = float3(
        (dipoleX.x + dipoleX.y) + (dipoleX.z + dipoleX.w),
        (dipoleY.x + dipoleY.y) + (dipoleY.z + dipoleY.w),
        (dipoleZ.x + dipoleZ.y) + (dipoleZ.z + dipoleZ.w));
    float4 theta0 = float4(
        (thetaXX.x + thetaXX.y) + (thetaXX.z + thetaXX.w),
        (thetaYY.x + thetaYY.y) + (thetaYY.z + thetaYY.w),
        (thetaZZ.x + thetaZZ.y) + (thetaZZ.z + thetaZZ.w),
        (thetaXY.x + thetaXY.y) + (thetaXY.z + thetaXY.w));
    float2 theta1 = float2(
        (thetaXZ.x + thetaXZ.y) + (thetaXZ.z + thetaXZ.w),
        (thetaYZ.x + thetaYZ.y) + (thetaYZ.z + thetaYZ.w));
    for (; lambda < params.n; ++lambda)
    {
        float p = density[kappa * params.n + lambda];
        AoIntegral integral = aoIntegrals[lambda * params.n + kappa];
        population = mad(p, integral.overlapAndPad.x, population);
        dipole -= p * integral.dipole.xyz;
        theta0 -= p * integral.quadrupole0;
        theta1 -= p * integral.quadrupole1.xy;
    }

    float traceTheta = theta0.x + theta0.y + theta0.z;
    AoMultipole result;
    result.populationAndPad = float4(population, 0.0f, 0.0f, 0.0f);
    result.dipole = float4(dipole, 0.0f);
    result.quadrupole0 = float4(
        1.5f * theta0.x - 0.5f * traceTheta,
        1.5f * theta0.y - 0.5f * traceTheta,
        1.5f * theta0.z - 0.5f * traceTheta,
        1.5f * theta0.w);
    result.quadrupole1 = float4(1.5f * theta1.x, 1.5f * theta1.y, 0.0f, 0.0f);
    aoMultipoles[kappa] = result;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reduce_atomic_multipoles_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint atom = dispatchThreadID.x;
    if (atom >= params.atomCount)
        return;

    float population = 0.0f;
    float4 dipole = float4(0.0f);
    float4 quadrupole0 = float4(0.0f);
    float4 quadrupole1 = float4(0.0f);
    for (uint ao = 0; ao < params.n; ++ao)
    {
        if (aoToAtom[ao] == atom)
        {
            AoMultipole multipole = aoMultipoles[ao];
            population += multipole.populationAndPad.x;
            dipole += multipole.dipole;
            quadrupole0 += multipole.quadrupole0;
            quadrupole1 += multipole.quadrupole1;
        }
    }

    AtomicMultipole result;
    result.chargeAndPad = float4(referenceCharge[atom] - population, 0.0f, 0.0f, 0.0f);
    result.dipole = dipole;
    result.quadrupole0 = quadrupole0;
    result.quadrupole1 = quadrupole1;
    atomicMultipoles[atom] = result;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scc_potential_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.x;
    if (row >= params.potentialCount)
        return;

    float q = chargeInput[row];
    float4 coefficients = localPotentialCoefficients[row];
    float value = coefficients.x + coefficients.y * q * q + coefficients.z * q * q * q;
    for (uint col = 0; col < params.potentialCount; ++col)
        value = mad(responseKernel[row * params.potentialCount + col], chargeInput[col], value);
    potentialOutput[row] = value;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void multipole_fock_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint col = dispatchThreadID.x;
    if (row >= params.n || col >= params.n)
        return;

    uint index = row * params.n + col;
    uint atomRow = aoToAtom[row];
    uint atomCol = aoToAtom[col];
    AoIntegral integral = aoIntegrals[index];
    AtomPotential potentialRow = atomPotentials[atomRow];
    AtomPotential potentialCol = atomPotentials[atomCol];
    float value = integral.overlapAndPad.x *
        (potentialRow.scalarAndPad.x + potentialCol.scalarAndPad.x);
    value += dot(integral.dipole.xyz, potentialRow.dipole.xyz + potentialCol.dipole.xyz);
    value += dot(integral.quadrupole0, potentialRow.quadrupole0 + potentialCol.quadrupole0);
    value += dot(integral.quadrupole1.xy, potentialRow.quadrupole1.xy + potentialCol.quadrupole1.xy);
    fockOutput[index] = h0[index] + 0.5f * value;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void hadamard_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint index = dispatchThreadID.x;
    if (index >= params.elementCount)
        return;
    hadamardOutput[index] = hadamardLeft[index] * hadamardRight[index];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mfx_combine_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint index = dispatchThreadID.x;
    if (index >= params.elementCount)
        return;
    float4 terms = mfxTerms[index];
    mfxOutput[index] = -0.125f * (terms.x + terms.y + terms.z + terms.w);
}
