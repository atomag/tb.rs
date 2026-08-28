// Generated from Slang source `gxtb_pair.slang`, entry `gxtb_repulsion_pair_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct GxtbRepulsionParams_std140_0
{
    @align(16) atomCount_0 : u32,
    @align(4) pairCount_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
    @align(16) distanceFloor_0 : f32,
    @align(4) reserved2_0 : f32,
    @align(8) reserved3_0 : f32,
    @align(4) reserved4_0 : f32,
};

@binding(1) @group(0) var<uniform> repulsionParams_0 : GxtbRepulsionParams_std140_0;
@binding(6) @group(0) var<storage, read> pairs_0 : array<vec2<u32>>;

struct RepulsionAtom_std430_0
{
    @align(16) chargeLaw_0 : vec4<f32>,
    @align(16) alphaLaw_0 : vec4<f32>,
};

@binding(7) @group(0) var<storage, read> repulsionAtoms_0 : array<RepulsionAtom_std430_0>;

struct RepulsionPairParameters_std430_0
{
    @align(16) inverse0_0 : vec4<f32>,
    @align(16) inverse1_0 : vec4<f32>,
    @align(16) damping_0 : vec4<f32>,
};

@binding(8) @group(0) var<storage, read> repulsionPairs_0 : array<RepulsionPairParameters_std430_0>;

@binding(3) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

struct RepulsionPairOutput_std430_0
{
    @align(16) energyCharge_0 : vec4<f32>,
    @align(16) kernelData_0 : vec4<f32>,
};

@binding(9) @group(0) var<storage, read_write> repulsionPairOutput_0 : array<RepulsionPairOutput_std430_0>;

fn safeDistance_0( displacement_0 : vec3<f32>,  floorValue_0 : f32) -> f32
{
    return sqrt(max(dot(displacement_0, displacement_0), floorValue_0 * floorValue_0));
}

fn coordinationAlpha_0( alphaLaw_1 : vec4<f32>) -> f32
{
    return alphaLaw_1.x * (1.0f + alphaLaw_1.y * (sqrt(max(alphaLaw_1.z + 9.999999960041972e-13f, 0.0f)) - 9.99999997475242708e-07f));
}

fn scaledEffectiveCharge_0( chargeLaw_1 : vec4<f32>) -> f32
{
    var _S1 : f32 = chargeLaw_1.w;
    return chargeLaw_1.x * (1.0f - chargeLaw_1.y * _S1 + chargeLaw_1.z * _S1 * _S1);
}

fn scaledEffectiveChargeDerivative_0( chargeLaw_2 : vec4<f32>) -> f32
{
    return chargeLaw_2.x * (- chargeLaw_2.y + 2.0f * chargeLaw_2.z * chargeLaw_2.w);
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_repulsion_pair_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var pairIndex_0 : u32 = dispatchThreadID_0.x;
    if(pairIndex_0 >= (repulsionParams_0.pairCount_0))
    {
        return;
    }
    var pair_0 : vec2<u32> = pairs_0[pairIndex_0];
    var _S2 : u32 = pair_0.x;
    var atomA_0 : RepulsionAtom_std430_0 = repulsionAtoms_0[_S2];
    var _S3 : u32 = pair_0.y;
    var atomB_0 : RepulsionAtom_std430_0 = repulsionAtoms_0[_S3];
    var pairParameter_0 : RepulsionPairParameters_std430_0 = repulsionPairs_0[pairIndex_0];
    var distance_0 : f32 = safeDistance_0(positions_0[_S3].xyz - positions_0[_S2].xyz, repulsionParams_0.distanceFloor_0);
    var inverseDistance_0 : f32 = 1.0f / distance_0;
    var inverseDistance2_0 : f32 = inverseDistance_0 * inverseDistance_0;
    var scale_0 : f32 = pairParameter_0.inverse0_0.y;
    var scaledInverse_0 : f32 = scale_0 * inverseDistance_0;
    var scaledInverse2_0 : f32 = scaledInverse_0 * scaledInverse_0;
    var shifted_0 : f32 = distance_0 + pairParameter_0.inverse1_0.y;
    var _S4 : f32 = pairParameter_0.inverse0_0.x;
    var _S5 : f32 = pairParameter_0.inverse0_0.z;
    var _S6 : f32 = pairParameter_0.inverse0_0.w;
    var _S7 : f32 = pairParameter_0.inverse1_0.x;
    var inverseKernel_0 : f32 = 1.0f + _S4 * inverseDistance_0 + _S5 * scaledInverse2_0 + _S6 * (scaledInverse_0 * scaledInverse2_0) + _S7 * (scaledInverse2_0 * scaledInverse2_0);
    var alphaA_0 : f32 = coordinationAlpha_0(atomA_0.alphaLaw_0);
    var alphaB_0 : f32 = coordinationAlpha_0(atomB_0.alphaLaw_0);
    var reducedAlpha_0 : f32 = alphaA_0 * alphaB_0 / (alphaA_0 + alphaB_0);
    var _S8 : f32 = pairParameter_0.inverse1_0.z;
    var primaryPower_0 : f32 = pow(shifted_0, _S8);
    var _S9 : f32 = pairParameter_0.inverse1_0.w;
    var secondaryPower_0 : f32 = pow(shifted_0, _S9);
    var _S10 : f32 = - reducedAlpha_0;
    var primary_0 : f32 = exp(_S10 * primaryPower_0);
    var _S11 : f32 = pairParameter_0.damping_0.x;
    var secondary_0 : f32 = exp(_S10 * _S11 * secondaryPower_0);
    var _S12 : f32 = pairParameter_0.damping_0.y;
    var damping_1 : f32 = primary_0 + _S12 * secondary_0;
    var kernel_0 : f32 = inverseKernel_0 * damping_1;
    var dKernelDAlpha_0 : f32 = inverseKernel_0 * (- primaryPower_0 * primary_0 - _S12 * _S11 * secondaryPower_0 * secondary_0);
    var zeffA_0 : f32 = scaledEffectiveCharge_0(atomA_0.chargeLaw_0);
    var zeffB_0 : f32 = scaledEffectiveCharge_0(atomB_0.chargeLaw_0);
    var _S13 : f32 = zeffA_0 * zeffB_0;
    repulsionPairOutput_0[pairIndex_0].energyCharge_0 = vec4<f32>(_S13 * kernel_0, scaledEffectiveChargeDerivative_0(atomA_0.chargeLaw_0) * zeffB_0 * kernel_0, scaledEffectiveChargeDerivative_0(atomB_0.chargeLaw_0) * zeffA_0 * kernel_0, _S13 * ((- _S4 * inverseDistance2_0 - 2.0f * _S5 * scale_0 * scale_0 * inverseDistance2_0 * inverseDistance_0 - 3.0f * _S6 * scale_0 * scale_0 * scale_0 * inverseDistance2_0 * inverseDistance2_0 - 4.0f * _S7 * scale_0 * scale_0 * scale_0 * scale_0 * inverseDistance2_0 * inverseDistance2_0 * inverseDistance_0) * damping_1 + inverseKernel_0 * (_S10 * _S8 * pow(shifted_0, _S8 - 1.0f) * primary_0 - _S12 * reducedAlpha_0 * _S11 * _S9 * pow(shifted_0, _S9 - 1.0f) * secondary_0)));
    repulsionPairOutput_0[pairIndex_0].kernelData_0 = vec4<f32>(kernel_0, dKernelDAlpha_0, reducedAlpha_0, distance_0);
    return;
}
