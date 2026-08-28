// Generated from Slang source `gxtb_theory.slang`, entry `gxtb_fourth_order_energy_potential_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct GxtbTheoryParams_std140_0
{
    @align(16) shellCount_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : GxtbTheoryParams_std140_0;
@binding(5) @group(0) var<storage, read> atomicCharge_0 : array<f32>;

@binding(6) @group(0) var<storage, read> fourthOrderDerivative_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> fourthOrderEnergyPotential_0 : array<vec2<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_fourth_order_energy_potential_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var atom_0 : u32 = dispatchThreadID_0.x;
    if(atom_0 >= (params_0.atomCount_0))
    {
        return;
    }
    var charge_0 : f32 = atomicCharge_0[atom_0];
    var derivative_0 : f32 = fourthOrderDerivative_0[atom_0];
    var charge2_0 : f32 = charge_0 * charge_0;
    fourthOrderEnergyPotential_0[atom_0] = vec2<f32>(charge2_0 * charge2_0 * derivative_0 / 24.0f, charge2_0 * charge_0 * derivative_0 / 6.0f);
    return;
}
