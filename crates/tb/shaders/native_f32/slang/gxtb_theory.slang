// Canonical native-f32 g-xTB theory kernels.
//
// The spin entry implements the onsite shell magnetization energy and potential
// from g-xTB SI Eqs. 120 and 124. The fourth-order entry implements the
// atom-resolved confining charge term from SI Eqs. 140b and 143.

struct GxtbTheoryParams
{
    uint shellCount;
    uint atomCount;
    uint reserved0;
    uint reserved1;
};

[[vk::binding(0, 0)]] ConstantBuffer<GxtbTheoryParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> shellMagnetization;
[[vk::binding(2, 0)]] StructuredBuffer<uint> shellToAtom;
[[vk::binding(3, 0)]] StructuredBuffer<float> shellSpinMatrix;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> spinEnergyPotential;
[[vk::binding(5, 0)]] StructuredBuffer<float> atomicCharge;
[[vk::binding(6, 0)]] StructuredBuffer<float> fourthOrderDerivative;
[[vk::binding(7, 0)]] RWStructuredBuffer<float2> fourthOrderEnergyPotential;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_spin_energy_potential_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint shell = dispatchThreadID.x;
    if (shell >= params.shellCount)
        return;

    uint atom = shellToAtom[shell];
    float potential = 0.0f;
    for (uint sourceShell = 0; sourceShell < params.shellCount; ++sourceShell)
    {
        if (shellToAtom[sourceShell] == atom)
            potential = mad(
                shellMagnetization[sourceShell],
                shellSpinMatrix[sourceShell * params.shellCount + shell],
                potential);
    }
    spinEnergyPotential[shell] = float2(
        0.5f * shellMagnetization[shell] * potential,
        potential);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_fourth_order_energy_potential_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint atom = dispatchThreadID.x;
    if (atom >= params.atomCount)
        return;

    float charge = atomicCharge[atom];
    float derivative = fourthOrderDerivative[atom];
    float charge2 = charge * charge;
    float charge3 = charge2 * charge;
    fourthOrderEnergyPotential[atom] = float2(
        charge2 * charge2 * derivative / 24.0f,
        charge3 * derivative / 6.0f);
}
