// Generated from Slang source `gxtb_pair.slang`, entry `gxtb_aes_pair_energy_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct GxtbAesParams_std140_0
{
    @align(16) pairCount_0 : u32,
    @align(4) reserved0_0 : u32,
    @align(8) reserved1_0 : u32,
    @align(4) reserved2_0 : u32,
    @align(16) amplitudes_0 : vec4<f32>,
    @align(16) slopes_0 : vec4<f32>,
    @align(16) weights0_0 : vec4<f32>,
    @align(16) weights1_0 : vec4<f32>,
};

@binding(2) @group(0) var<uniform> aesParams_0 : GxtbAesParams_std140_0;
@binding(6) @group(0) var<storage, read> pairs_0 : array<vec2<u32>>;

struct AesAtom_std430_0
{
    @align(16) chargeDipole_0 : vec4<f32>,
    @align(16) quadrupole0_0 : vec4<f32>,
    @align(16) quadrupole1_0 : vec4<f32>,
};

@binding(11) @group(0) var<storage, read> aesAtoms_0 : array<AesAtom_std430_0>;

@binding(3) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(12) @group(0) var<storage, read> aesReferenceDistance_0 : array<f32>;

struct AesPairOutput_std430_0
{
    @align(16) terms0_0 : vec4<f32>,
    @align(16) terms1_0 : vec4<f32>,
};

@binding(13) @group(0) var<storage, read_write> aesPairOutput_0 : array<AesPairOutput_std430_0>;

fn portableErf_0( value_0 : f32) -> f32
{
    var magnitude_0 : f32 = abs(value_0);
    if(magnitude_0 == 0.0f)
    {
        return 0.0f;
    }
    var t_0 : f32 = 1.0f / (1.0f + 0.32759109139442444f * magnitude_0);
    var result_0 : f32 = 1.0f - t_0 * (0.25482958555221558f + t_0 * (-0.2844967246055603f + t_0 * (1.42141377925872803f + t_0 * (-1.45315206050872803f + t_0 * 1.06140542030334473f)))) * exp(- magnitude_0 * magnitude_0);
    var _S1 : f32;
    if(value_0 < 0.0f)
    {
        _S1 = - result_0;
    }
    else
    {
        _S1 = result_0;
    }
    return _S1;
}

fn aesDamping_0( amplitude_0 : f32,  slope_0 : f32,  distance_0 : f32,  reference_0 : f32) -> f32
{
    return 0.5f * amplitude_0 * (1.0f - portableErf_0(- slope_0 * (distance_0 - reference_0)));
}

fn quadrupoleVector_0( q0_0 : vec4<f32>,  q1_0 : vec4<f32>,  vector_0 : vec3<f32>) -> vec3<f32>
{
    var _S2 : f32 = vector_0.x;
    var _S3 : f32 = q0_0.y;
    var _S4 : f32 = vector_0.y;
    var _S5 : f32 = q0_0.w;
    var _S6 : f32 = vector_0.z;
    var _S7 : f32 = q1_0.x;
    return vec3<f32>(q0_0.x * _S2 + _S3 * _S4 + _S5 * _S6, _S3 * _S2 + q0_0.z * _S4 + _S7 * _S6, _S5 * _S2 + _S7 * _S4 + q1_0.y * _S6);
}

fn quadrupoleTraceProduct_0( lhs0_0 : vec4<f32>,  lhs1_0 : vec4<f32>,  rhs0_0 : vec4<f32>,  rhs1_0 : vec4<f32>) -> f32
{
    return lhs0_0.x * rhs0_0.x + lhs0_0.z * rhs0_0.z + lhs1_0.y * rhs1_0.y + 2.0f * (lhs0_0.y * rhs0_0.y + lhs0_0.w * rhs0_0.w + lhs1_0.x * rhs1_0.x);
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_aes_pair_energy_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var pairIndex_0 : u32 = dispatchThreadID_0.x;
    if(pairIndex_0 >= (aesParams_0.pairCount_0))
    {
        return;
    }
    var pair_0 : vec2<u32> = pairs_0[pairIndex_0];
    var _S8 : u32 = pair_0.x;
    var atomA_0 : AesAtom_std430_0 = aesAtoms_0[_S8];
    var _S9 : u32 = pair_0.y;
    var atomB_0 : AesAtom_std430_0 = aesAtoms_0[_S9];
    var displacement_0 : vec3<f32> = positions_0[_S9].xyz - positions_0[_S8].xyz;
    var r2_0 : f32 = dot(displacement_0, displacement_0);
    var distance_1 : f32 = sqrt(r2_0);
    var r3_0 : f32 = distance_1 * r2_0;
    var r5_0 : f32 = r3_0 * r2_0;
    var r7_0 : f32 = r5_0 * r2_0;
    var reference_1 : f32 = aesReferenceDistance_0[pairIndex_0];
    var f5_0 : f32 = aesDamping_0(aesParams_0.amplitudes_0.y, aesParams_0.slopes_0.y, distance_1, reference_1);
    var qA_0 : f32 = atomA_0.chargeDipole_0.x;
    var qB_0 : f32 = atomB_0.chargeDipole_0.x;
    var muA_0 : vec3<f32> = atomA_0.chargeDipole_0.yzw;
    var muB_0 : vec3<f32> = atomB_0.chargeDipole_0.yzw;
    var responseA_0 : f32 = atomA_0.quadrupole1_0.z;
    var responseB_0 : f32 = atomB_0.quadrupole1_0.z;
    var rMuA_0 : f32 = dot(displacement_0, muA_0);
    var rMuB_0 : f32 = dot(displacement_0, muB_0);
    var thetaAr_0 : vec3<f32> = quadrupoleVector_0(atomA_0.quadrupole0_0, atomA_0.quadrupole1_0, displacement_0);
    var thetaBr_0 : vec3<f32> = quadrupoleVector_0(atomB_0.quadrupole0_0, atomB_0.quadrupole1_0, displacement_0);
    var thetaArr_0 : f32 = dot(displacement_0, thetaAr_0);
    var thetaBrr_0 : f32 = dot(displacement_0, thetaBr_0);
    var chargeDipole_1 : f32 = aesDamping_0(aesParams_0.amplitudes_0.x, aesParams_0.slopes_0.x, distance_1, reference_1) * (responseA_0 * qB_0 * rMuA_0 - responseB_0 * qA_0 * rMuB_0) / r3_0;
    var dipoleDipole_0 : f32 = f5_0 * responseA_0 * responseB_0 * (r2_0 * dot(muA_0, muB_0) - 3.0f * rMuA_0 * rMuB_0) / r5_0;
    var chargeQuadrupole_0 : f32 = f5_0 * (qB_0 * thetaArr_0 + qA_0 * thetaBrr_0) / r5_0;
    var dipoleQuadrupole_0 : f32 = - aesDamping_0(aesParams_0.amplitudes_0.z, aesParams_0.slopes_0.z, distance_1, reference_1) * (responseB_0 * (5.0f * thetaArr_0 * rMuB_0 - 2.0f * dot(thetaAr_0, muB_0) * r2_0) - responseA_0 * (5.0f * rMuA_0 * thetaBrr_0 - 2.0f * dot(thetaBr_0, muA_0) * r2_0)) / r7_0;
    var quadrupoleQuadrupole_0 : f32 = aesDamping_0(aesParams_0.amplitudes_0.w, aesParams_0.slopes_0.w, distance_1, reference_1) * (35.0f * thetaArr_0 * thetaBrr_0 - 20.0f * dot(thetaAr_0, thetaBr_0) * r2_0 + 3.0f * quadrupoleTraceProduct_0(atomA_0.quadrupole0_0, atomA_0.quadrupole1_0, atomB_0.quadrupole0_0, atomB_0.quadrupole1_0) * (r2_0 * r2_0)) / (3.0f * (r7_0 * r2_0));
    var total_0 : f32 = aesParams_0.weights0_0.x * chargeDipole_1 + aesParams_0.weights0_0.y * dipoleDipole_0 + aesParams_0.weights0_0.z * chargeQuadrupole_0 + aesParams_0.weights0_0.w * dipoleQuadrupole_0 + aesParams_0.weights1_0.x * quadrupoleQuadrupole_0;
    aesPairOutput_0[pairIndex_0].terms0_0 = vec4<f32>(chargeDipole_1, dipoleDipole_0, chargeQuadrupole_0, dipoleQuadrupole_0);
    aesPairOutput_0[pairIndex_0].terms1_0 = vec4<f32>(quadrupoleQuadrupole_0, total_0, distance_1, 0.0f);
    return;
}
