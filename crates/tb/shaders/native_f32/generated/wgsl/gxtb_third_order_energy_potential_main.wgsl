// Generated from Slang source `gxtb_charge.slang`, entry `gxtb_third_order_energy_potential_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct GxtbChargeParams_std140_0
{
    @align(16) shellCount_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
    @align(16) erfScale_0 : f32,
    @align(4) chargeOffset_0 : f32,
    @align(8) dampingStrength_0 : f32,
    @align(4) discontinuityWeight_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : GxtbChargeParams_std140_0;
@binding(1) @group(0) var<storage, read> shellCharge_0 : array<f32>;

@binding(11) @group(0) var<storage, read> thirdOrderTau_0 : array<f32>;

@binding(10) @group(0) var<storage, read> thirdOrderGamma_0 : array<f32>;

@binding(12) @group(0) var<storage, read_write> thirdOrderOutput_0 : array<vec2<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_third_order_energy_potential_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var shell_0 : u32 = dispatchThreadID_0.x;
    if(shell_0 >= (params_0.shellCount_0))
    {
        return;
    }
    var rowContraction_0 : f32 = 0.0f;
    var transposeContraction_0 : f32 = 0.0f;
    var source_0 : u32 = u32(0);
    for(;;)
    {
        if(source_0 < (params_0.shellCount_0))
        {
        }
        else
        {
            break;
        }
        var qSource_0 : f32 = shellCharge_0[source_0];
        var _S1 : f32 = fma(thirdOrderTau_0[shell_0 * params_0.shellCount_0 + source_0], qSource_0, rowContraction_0);
        var _S2 : f32 = fma(thirdOrderTau_0[source_0 * params_0.shellCount_0 + shell_0], thirdOrderGamma_0[source_0] * qSource_0 * qSource_0, transposeContraction_0);
        var source_1 : u32 = source_0 + u32(1);
        rowContraction_0 = _S1;
        transposeContraction_0 = _S2;
        source_0 = source_1;
    }
    var q_0 : f32 = shellCharge_0[shell_0];
    var gamma_0 : f32 = thirdOrderGamma_0[shell_0];
    thirdOrderOutput_0[shell_0] = vec2<f32>(gamma_0 * q_0 * q_0 * rowContraction_0 / 3.0f, (2.0f * q_0 * gamma_0 * rowContraction_0 + transposeContraction_0) / 3.0f);
    return;
}
