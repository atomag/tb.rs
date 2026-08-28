// Generated from Slang source `gxtb_pair.slang`, entry `gxtb_coordination_number_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct GxtbCnParams_std140_0
{
    @align(16) atomCount_0 : u32,
    @align(4) reserved0_0 : u32,
    @align(8) reserved1_0 : u32,
    @align(4) reserved2_0 : u32,
    @align(16) steepness_0 : f32,
    @align(4) distanceFloor_0 : f32,
    @align(8) cutoff_0 : f32,
    @align(4) reserved4_0 : f32,
};

@binding(0) @group(0) var<uniform> cnParams_0 : GxtbCnParams_std140_0;
@binding(3) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> covalentRadii_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> coordinationOutput_0 : array<f32>;

fn safeDistance_0( displacement_0 : vec3<f32>,  floorValue_0 : f32) -> f32
{
    return sqrt(max(dot(displacement_0, displacement_0), floorValue_0 * floorValue_0));
}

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

@compute
@workgroup_size(64, 1, 1)
fn gxtb_coordination_number_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var atom_0 : u32 = dispatchThreadID_0.x;
    if(atom_0 >= (cnParams_0.atomCount_0))
    {
        return;
    }
    var other_0 : u32 = u32(0);
    var value_1 : f32 = 0.0f;
    for(;;)
    {
        if(other_0 < (cnParams_0.atomCount_0))
        {
        }
        else
        {
            break;
        }
        if(other_0 == atom_0)
        {
            other_0 = other_0 + u32(1);
            continue;
        }
        var distance_0 : f32 = safeDistance_0(positions_0[other_0].xyz - positions_0[atom_0].xyz, cnParams_0.distanceFloor_0);
        if(distance_0 > (cnParams_0.cutoff_0))
        {
            other_0 = other_0 + u32(1);
            continue;
        }
        var reference_0 : f32 = covalentRadii_0[atom_0] + covalentRadii_0[other_0];
        value_1 = value_1 + 0.5f * (1.0f + portableErf_0(- cnParams_0.steepness_0 * (distance_0 - reference_0) / reference_0));
        other_0 = other_0 + u32(1);
    }
    coordinationOutput_0[atom_0] = value_1;
    return;
}
