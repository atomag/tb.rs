// Canonical native-f32 g-xTB shell-charge theory kernels.
//
// TB1 follows the released half-weighted form of SI Eqs. 83/89 while allowing
// the discontinuity constants to be supplied explicitly. TB2 evaluates the
// quadratic shell functional. TB3 follows the maintained released-finite
// shell-only form, and TB4 exposes the shell-resolved quartic confinement.

struct GxtbChargeParams
{
    uint shellCount;
    uint atomCount;
    uint reserved0;
    uint reserved1;
    float erfScale;
    float chargeOffset;
    float dampingStrength;
    float discontinuityWeight;
};

[[vk::binding(0, 0)]] ConstantBuffer<GxtbChargeParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> shellCharge;
[[vk::binding(2, 0)]] StructuredBuffer<float> atomicCharge;
[[vk::binding(3, 0)]] StructuredBuffer<uint> shellToAtom;
[[vk::binding(4, 0)]] StructuredBuffer<float> onsiteChemicalPotential;
[[vk::binding(5, 0)]] StructuredBuffer<float> fixedOffsitePotential;
[[vk::binding(6, 0)]] RWStructuredBuffer<float2> firstOrderShellOutput;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> firstOrderAtomPotential;
[[vk::binding(8, 0)]] StructuredBuffer<float> secondOrderKernel;
[[vk::binding(9, 0)]] RWStructuredBuffer<float2> secondOrderOutput;
[[vk::binding(10, 0)]] StructuredBuffer<float> thirdOrderGamma;
[[vk::binding(11, 0)]] StructuredBuffer<float> thirdOrderTau;
[[vk::binding(12, 0)]] RWStructuredBuffer<float2> thirdOrderOutput;
[[vk::binding(13, 0)]] StructuredBuffer<float> fourthOrderDerivative;
[[vk::binding(14, 0)]] RWStructuredBuffer<float2> fourthOrderShellOutput;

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

float portableErfDerivative(float value)
{
    float magnitude = abs(value);
    float t = 1.0f / (1.0f + ERF_P * magnitude);
    float t2 = t * t;
    float polynomial = t * (
        ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    float derivativePolynomial = ERF_A1
        + t * (2.0f * ERF_A2
        + t * (3.0f * ERF_A3
        + t * (4.0f * ERF_A4 + t * 5.0f * ERF_A5)));
    return exp(-magnitude * magnitude)
        * (2.0f * magnitude * polynomial + ERF_P * t2 * derivativePolynomial);
}

float firstOrderSwitch(float charge)
{
    float minus = (charge - params.chargeOffset) * params.erfScale;
    float plus = (charge + params.chargeOffset) * params.erfScale;
    return 1.0f + params.discontinuityWeight * params.dampingStrength
        * (portableErf(minus) + portableErf(plus));
}

float firstOrderSwitchDerivative(float charge)
{
    float minus = (charge - params.chargeOffset) * params.erfScale;
    float plus = (charge + params.chargeOffset) * params.erfScale;
    return params.discontinuityWeight * params.dampingStrength * params.erfScale
        * (portableErfDerivative(minus) + portableErfDerivative(plus));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_first_order_energy_potential_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint index = dispatchThreadID.x;
    if (index < params.shellCount)
    {
        uint atom = shellToAtom[index];
        float localPotential = onsiteChemicalPotential[index] * firstOrderSwitch(atomicCharge[atom])
            + fixedOffsitePotential[index];
        firstOrderShellOutput[index] = float2(shellCharge[index] * localPotential, localPotential);
    }
    if (index < params.atomCount)
    {
        float derivative = firstOrderSwitchDerivative(atomicCharge[index]);
        float atomPotential = 0.0f;
        for (uint shell = 0; shell < params.shellCount; ++shell)
        {
            if (shellToAtom[shell] == index)
                atomPotential = mad(
                    onsiteChemicalPotential[shell] * shellCharge[shell],
                    derivative,
                    atomPotential);
        }
        firstOrderAtomPotential[index] = atomPotential;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_second_order_energy_potential_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint shell = dispatchThreadID.x;
    if (shell >= params.shellCount)
        return;
    float potential = 0.0f;
    for (uint source = 0; source < params.shellCount; ++source)
        potential = mad(
            secondOrderKernel[source * params.shellCount + shell],
            shellCharge[source],
            potential);
    secondOrderOutput[shell] = float2(0.5f * shellCharge[shell] * potential, potential);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_third_order_energy_potential_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint shell = dispatchThreadID.x;
    if (shell >= params.shellCount)
        return;
    float rowContraction = 0.0f;
    float transposeContraction = 0.0f;
    for (uint source = 0; source < params.shellCount; ++source)
    {
        float qSource = shellCharge[source];
        rowContraction = mad(
            thirdOrderTau[shell * params.shellCount + source],
            qSource,
            rowContraction);
        transposeContraction = mad(
            thirdOrderTau[source * params.shellCount + shell],
            thirdOrderGamma[source] * qSource * qSource,
            transposeContraction);
    }
    float q = shellCharge[shell];
    float gamma = thirdOrderGamma[shell];
    float energy = gamma * q * q * rowContraction / 3.0f;
    float potential = (2.0f * q * gamma * rowContraction + transposeContraction) / 3.0f;
    thirdOrderOutput[shell] = float2(energy, potential);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_fourth_order_shell_energy_potential_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint shell = dispatchThreadID.x;
    if (shell >= params.shellCount)
        return;
    float charge = shellCharge[shell];
    float derivative = fourthOrderDerivative[shell];
    float charge2 = charge * charge;
    float charge3 = charge2 * charge;
    fourthOrderShellOutput[shell] = float2(
        charge2 * charge2 * derivative / 24.0f,
        charge3 * derivative / 6.0f);
}
