// Generated from Slang source `electronic.slang`, entry `mulliken_ao_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ElectronicParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) potentialCount_0 : u32,
    @align(4) elementCount_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : ElectronicParams_std140_0;
@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

struct AoIntegral_std430_0
{
    @align(16) overlapAndPad_0 : vec4<f32>,
    @align(16) dipole_0 : vec4<f32>,
    @align(16) quadrupole0_0 : vec4<f32>,
    @align(16) quadrupole1_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> aoIntegrals_0 : array<AoIntegral_std430_0>;

struct AoMultipole_std430_0
{
    @align(16) populationAndPad_0 : vec4<f32>,
    @align(16) dipole_1 : vec4<f32>,
    @align(16) quadrupole0_1 : vec4<f32>,
    @align(16) quadrupole1_1 : vec4<f32>,
};

@binding(13) @group(0) var<storage, read_write> aoMultipoles_0 : array<AoMultipole_std430_0>;

struct AoMultipole_0
{
     populationAndPad_0 : vec4<f32>,
     dipole_1 : vec4<f32>,
     quadrupole0_1 : vec4<f32>,
     quadrupole1_1 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn mulliken_ao_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var kappa_0 : u32 = dispatchThreadID_0.x;
    if(kappa_0 >= (params_0.n_0))
    {
        return;
    }
    var _S1 : vec4<f32> = vec4<f32>(0.0f);
    var populationLanes_0 : vec4<f32> = _S1;
    var dipoleX_0 : vec4<f32> = _S1;
    var dipoleY_0 : vec4<f32> = _S1;
    var dipoleZ_0 : vec4<f32> = _S1;
    var thetaXX_0 : vec4<f32> = _S1;
    var thetaYY_0 : vec4<f32> = _S1;
    var thetaZZ_0 : vec4<f32> = _S1;
    var thetaXY_0 : vec4<f32> = _S1;
    var thetaXZ_0 : vec4<f32> = _S1;
    var thetaYZ_0 : vec4<f32> = _S1;
    var lambda_0 : u32 = u32(0);
    for(;;)
    {
        var _S2 : u32 = lambda_0 + u32(3);
        if(_S2 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        var p_0 : vec4<f32> = vec4<f32>(density_0[kappa_0 * params_0.n_0 + lambda_0], density_0[kappa_0 * params_0.n_0 + lambda_0 + u32(1)], density_0[kappa_0 * params_0.n_0 + lambda_0 + u32(2)], density_0[kappa_0 * params_0.n_0 + lambda_0 + u32(3)]);
        var integral0_0 : AoIntegral_std430_0 = aoIntegrals_0[lambda_0 * params_0.n_0 + kappa_0];
        var integral1_0 : AoIntegral_std430_0 = aoIntegrals_0[(lambda_0 + u32(1)) * params_0.n_0 + kappa_0];
        var integral2_0 : AoIntegral_std430_0 = aoIntegrals_0[(lambda_0 + u32(2)) * params_0.n_0 + kappa_0];
        var integral3_0 : AoIntegral_std430_0 = aoIntegrals_0[_S2 * params_0.n_0 + kappa_0];
        var _S3 : vec4<f32> = fma(p_0, vec4<f32>(integral0_0.overlapAndPad_0.x, integral1_0.overlapAndPad_0.x, integral2_0.overlapAndPad_0.x, integral3_0.overlapAndPad_0.x), populationLanes_0);
        var _S4 : vec4<f32> = (vec4<f32>(0) - p_0);
        var _S5 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.dipole_0.x, integral1_0.dipole_0.x, integral2_0.dipole_0.x, integral3_0.dipole_0.x), dipoleX_0);
        var _S6 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.dipole_0.y, integral1_0.dipole_0.y, integral2_0.dipole_0.y, integral3_0.dipole_0.y), dipoleY_0);
        var _S7 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.dipole_0.z, integral1_0.dipole_0.z, integral2_0.dipole_0.z, integral3_0.dipole_0.z), dipoleZ_0);
        var _S8 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.quadrupole0_0.x, integral1_0.quadrupole0_0.x, integral2_0.quadrupole0_0.x, integral3_0.quadrupole0_0.x), thetaXX_0);
        var _S9 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.quadrupole0_0.y, integral1_0.quadrupole0_0.y, integral2_0.quadrupole0_0.y, integral3_0.quadrupole0_0.y), thetaYY_0);
        var _S10 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.quadrupole0_0.z, integral1_0.quadrupole0_0.z, integral2_0.quadrupole0_0.z, integral3_0.quadrupole0_0.z), thetaZZ_0);
        var _S11 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.quadrupole0_0.w, integral1_0.quadrupole0_0.w, integral2_0.quadrupole0_0.w, integral3_0.quadrupole0_0.w), thetaXY_0);
        var _S12 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.quadrupole1_0.x, integral1_0.quadrupole1_0.x, integral2_0.quadrupole1_0.x, integral3_0.quadrupole1_0.x), thetaXZ_0);
        var _S13 : vec4<f32> = fma(_S4, vec4<f32>(integral0_0.quadrupole1_0.y, integral1_0.quadrupole1_0.y, integral2_0.quadrupole1_0.y, integral3_0.quadrupole1_0.y), thetaYZ_0);
        var lambda_1 : u32 = lambda_0 + u32(4);
        populationLanes_0 = _S3;
        dipoleX_0 = _S5;
        dipoleY_0 = _S6;
        dipoleZ_0 = _S7;
        thetaXX_0 = _S8;
        thetaYY_0 = _S9;
        thetaZZ_0 = _S10;
        thetaXY_0 = _S11;
        thetaXZ_0 = _S12;
        thetaYZ_0 = _S13;
        lambda_0 = lambda_1;
    }
    var _S14 : vec3<f32> = vec3<f32>(dipoleX_0.x + dipoleX_0.y + (dipoleX_0.z + dipoleX_0.w), dipoleY_0.x + dipoleY_0.y + (dipoleY_0.z + dipoleY_0.w), dipoleZ_0.x + dipoleZ_0.y + (dipoleZ_0.z + dipoleZ_0.w));
    var _S15 : vec4<f32> = vec4<f32>(thetaXX_0.x + thetaXX_0.y + (thetaXX_0.z + thetaXX_0.w), thetaYY_0.x + thetaYY_0.y + (thetaYY_0.z + thetaYY_0.w), thetaZZ_0.x + thetaZZ_0.y + (thetaZZ_0.z + thetaZZ_0.w), thetaXY_0.x + thetaXY_0.y + (thetaXY_0.z + thetaXY_0.w));
    var _S16 : vec2<f32> = vec2<f32>(thetaXZ_0.x + thetaXZ_0.y + (thetaXZ_0.z + thetaXZ_0.w), thetaYZ_0.x + thetaYZ_0.y + (thetaYZ_0.z + thetaYZ_0.w));
    var population_0 : f32 = populationLanes_0.x + populationLanes_0.y + (populationLanes_0.z + populationLanes_0.w);
    var dipole_2 : vec3<f32> = _S14;
    var theta0_0 : vec4<f32> = _S15;
    var theta1_0 : vec2<f32> = _S16;
    for(;;)
    {
        if(lambda_0 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        var p_1 : f32 = density_0[kappa_0 * params_0.n_0 + lambda_0];
        var integral_0 : AoIntegral_std430_0 = aoIntegrals_0[lambda_0 * params_0.n_0 + kappa_0];
        var _S17 : f32 = fma(p_1, integral_0.overlapAndPad_0.x, population_0);
        var dipole_3 : vec3<f32> = dipole_2 - vec3<f32>(p_1) * integral_0.dipole_0.xyz;
        var theta0_1 : vec4<f32> = theta0_0 - vec4<f32>(p_1) * integral_0.quadrupole0_0;
        var theta1_1 : vec2<f32> = theta1_0 - vec2<f32>(p_1) * integral_0.quadrupole1_0.xy;
        var lambda_2 : u32 = lambda_0 + u32(1);
        population_0 = _S17;
        lambda_0 = lambda_2;
        dipole_2 = dipole_3;
        theta0_0 = theta0_1;
        theta1_0 = theta1_1;
    }
    var _S18 : f32 = theta0_0.x;
    var _S19 : f32 = theta0_0.y;
    var _S20 : f32 = theta0_0.z;
    var traceTheta_0 : f32 = _S18 + _S19 + _S20;
    var result_0 : AoMultipole_0;
    result_0.populationAndPad_0 = vec4<f32>(population_0, 0.0f, 0.0f, 0.0f);
    result_0.dipole_1 = vec4<f32>(dipole_2, 0.0f);
    var _S21 : f32 = 0.5f * traceTheta_0;
    result_0.quadrupole0_1 = vec4<f32>(1.5f * _S18 - _S21, 1.5f * _S19 - _S21, 1.5f * _S20 - _S21, 1.5f * theta0_0.w);
    result_0.quadrupole1_1 = vec4<f32>(1.5f * theta1_0.x, 1.5f * theta1_0.y, 0.0f, 0.0f);
    aoMultipoles_0[kappa_0].populationAndPad_0 = result_0.populationAndPad_0;
    aoMultipoles_0[kappa_0].dipole_1 = result_0.dipole_1;
    aoMultipoles_0[kappa_0].quadrupole0_1 = result_0.quadrupole0_1;
    aoMultipoles_0[kappa_0].quadrupole1_1 = result_0.quadrupole1_1;
    return;
}
