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
    var _S1 : vec3<f32> = vec3<f32>(0.0f);
    var _S2 : vec4<f32> = vec4<f32>(0.0f);
    var _S3 : vec2<f32> = vec2<f32>(0.0f);
    var population_0 : f32 = 0.0f;
    var lambda_0 : u32 = u32(0);
    var dipole_2 : vec3<f32> = _S1;
    var theta0_0 : vec4<f32> = _S2;
    var theta1_0 : vec2<f32> = _S3;
    for(;;)
    {
        if(lambda_0 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        var p_0 : f32 = density_0[kappa_0 * params_0.n_0 + lambda_0];
        var integral_0 : AoIntegral_std430_0 = aoIntegrals_0[lambda_0 * params_0.n_0 + kappa_0];
        var _S4 : f32 = fma(p_0, integral_0.overlapAndPad_0.x, population_0);
        var dipole_3 : vec3<f32> = dipole_2 - vec3<f32>(p_0) * integral_0.dipole_0.xyz;
        var theta0_1 : vec4<f32> = theta0_0 - vec4<f32>(p_0) * integral_0.quadrupole0_0;
        var theta1_1 : vec2<f32> = theta1_0 - vec2<f32>(p_0) * integral_0.quadrupole1_0.xy;
        var lambda_1 : u32 = lambda_0 + u32(1);
        population_0 = _S4;
        lambda_0 = lambda_1;
        dipole_2 = dipole_3;
        theta0_0 = theta0_1;
        theta1_0 = theta1_1;
    }
    var _S5 : f32 = theta0_0.x;
    var _S6 : f32 = theta0_0.y;
    var _S7 : f32 = theta0_0.z;
    var traceTheta_0 : f32 = _S5 + _S6 + _S7;
    var result_0 : AoMultipole_0;
    result_0.populationAndPad_0 = vec4<f32>(population_0, 0.0f, 0.0f, 0.0f);
    result_0.dipole_1 = vec4<f32>(dipole_2, 0.0f);
    var _S8 : f32 = 0.5f * traceTheta_0;
    result_0.quadrupole0_1 = vec4<f32>(1.5f * _S5 - _S8, 1.5f * _S6 - _S8, 1.5f * _S7 - _S8, 1.5f * theta0_0.w);
    result_0.quadrupole1_1 = vec4<f32>(1.5f * theta1_0.x, 1.5f * theta1_0.y, 0.0f, 0.0f);
    aoMultipoles_0[kappa_0].populationAndPad_0 = result_0.populationAndPad_0;
    aoMultipoles_0[kappa_0].dipole_1 = result_0.dipole_1;
    aoMultipoles_0[kappa_0].quadrupole0_1 = result_0.quadrupole0_1;
    aoMultipoles_0[kappa_0].quadrupole1_1 = result_0.quadrupole1_1;
    return;
}
