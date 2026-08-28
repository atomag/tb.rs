// Generated from Slang source `gxtb_charge.slang`, entry `gxtb_first_order_energy_potential_main`.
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
@binding(3) @group(0) var<storage, read> shellToAtom_0 : array<u32>;

@binding(4) @group(0) var<storage, read> onsiteChemicalPotential_0 : array<f32>;

@binding(2) @group(0) var<storage, read> atomicCharge_0 : array<f32>;

@binding(5) @group(0) var<storage, read> fixedOffsitePotential_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> firstOrderShellOutput_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> shellCharge_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> firstOrderAtomPotential_0 : array<f32>;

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

fn firstOrderSwitch_0( charge_0 : f32) -> f32
{
    return 1.0f + params_0.discontinuityWeight_0 * params_0.dampingStrength_0 * (portableErf_0((charge_0 - params_0.chargeOffset_0) * params_0.erfScale_0) + portableErf_0((charge_0 + params_0.chargeOffset_0) * params_0.erfScale_0));
}

fn portableErfDerivative_0( value_1 : f32) -> f32
{
    var magnitude_1 : f32 = abs(value_1);
    var t_1 : f32 = 1.0f / (1.0f + 0.32759109139442444f * magnitude_1);
    return exp(- magnitude_1 * magnitude_1) * (2.0f * magnitude_1 * (t_1 * (0.25482958555221558f + t_1 * (-0.2844967246055603f + t_1 * (1.42141377925872803f + t_1 * (-1.45315206050872803f + t_1 * 1.06140542030334473f))))) + 0.32759109139442444f * (t_1 * t_1) * (0.25482958555221558f + t_1 * (-0.56899344921112061f + t_1 * (4.26424121856689453f + t_1 * (-5.81260824203491211f + t_1 * 5.0f * 1.06140542030334473f)))));
}

fn firstOrderSwitchDerivative_0( charge_1 : f32) -> f32
{
    return params_0.discontinuityWeight_0 * params_0.dampingStrength_0 * params_0.erfScale_0 * (portableErfDerivative_0((charge_1 - params_0.chargeOffset_0) * params_0.erfScale_0) + portableErfDerivative_0((charge_1 + params_0.chargeOffset_0) * params_0.erfScale_0));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_first_order_energy_potential_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var index_0 : u32 = dispatchThreadID_0.x;
    if(index_0 < (params_0.shellCount_0))
    {
        var localPotential_0 : f32 = onsiteChemicalPotential_0[index_0] * firstOrderSwitch_0(atomicCharge_0[shellToAtom_0[index_0]]) + fixedOffsitePotential_0[index_0];
        firstOrderShellOutput_0[index_0] = vec2<f32>(shellCharge_0[index_0] * localPotential_0, localPotential_0);
    }
    if(index_0 < (params_0.atomCount_0))
    {
        var _S2 : f32 = firstOrderSwitchDerivative_0(atomicCharge_0[index_0]);
        var atomPotential_0 : f32 = 0.0f;
        var shell_0 : u32 = u32(0);
        for(;;)
        {
            if(shell_0 < (params_0.shellCount_0))
            {
            }
            else
            {
                break;
            }
            if(shellToAtom_0[shell_0] == index_0)
            {
                atomPotential_0 = fma(onsiteChemicalPotential_0[shell_0] * shellCharge_0[shell_0], _S2, atomPotential_0);
            }
            shell_0 = shell_0 + u32(1);
        }
        firstOrderAtomPotential_0[index_0] = atomPotential_0;
    }
    return;
}
