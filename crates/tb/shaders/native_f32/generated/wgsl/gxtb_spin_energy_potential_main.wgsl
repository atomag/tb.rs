// Generated from Slang source `gxtb_theory.slang`, entry `gxtb_spin_energy_potential_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct GxtbTheoryParams_std140_0
{
    @align(16) shellCount_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : GxtbTheoryParams_std140_0;
@binding(2) @group(0) var<storage, read> shellToAtom_0 : array<u32>;

@binding(1) @group(0) var<storage, read> shellMagnetization_0 : array<f32>;

@binding(3) @group(0) var<storage, read> shellSpinMatrix_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> spinEnergyPotential_0 : array<vec2<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_spin_energy_potential_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var shell_0 : u32 = dispatchThreadID_0.x;
    if(shell_0 >= (params_0.shellCount_0))
    {
        return;
    }
    var _S1 : u32 = shellToAtom_0[shell_0];
    var potential_0 : f32 = 0.0f;
    var sourceShell_0 : u32 = u32(0);
    for(;;)
    {
        if(sourceShell_0 < (params_0.shellCount_0))
        {
        }
        else
        {
            break;
        }
        if(shellToAtom_0[sourceShell_0] == _S1)
        {
            potential_0 = fma(shellMagnetization_0[sourceShell_0], shellSpinMatrix_0[sourceShell_0 * params_0.shellCount_0 + shell_0], potential_0);
        }
        sourceShell_0 = sourceShell_0 + u32(1);
    }
    spinEnergyPotential_0[shell_0] = vec2<f32>(0.5f * shellMagnetization_0[shell_0] * potential_0, potential_0);
    return;
}
