// Generated from Slang source `gxtb_charge.slang`, entry `gxtb_fourth_order_shell_energy_potential_main`.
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

@binding(13) @group(0) var<storage, read> fourthOrderDerivative_0 : array<f32>;

@binding(14) @group(0) var<storage, read_write> fourthOrderShellOutput_0 : array<vec2<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_fourth_order_shell_energy_potential_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var shell_0 : u32 = dispatchThreadID_0.x;
    if(shell_0 >= (params_0.shellCount_0))
    {
        return;
    }
    var charge_0 : f32 = shellCharge_0[shell_0];
    var derivative_0 : f32 = fourthOrderDerivative_0[shell_0];
    var charge2_0 : f32 = charge_0 * charge_0;
    fourthOrderShellOutput_0[shell_0] = vec2<f32>(charge2_0 * charge2_0 * derivative_0 / 24.0f, charge2_0 * charge_0 * derivative_0 / 6.0f);
    return;
}
