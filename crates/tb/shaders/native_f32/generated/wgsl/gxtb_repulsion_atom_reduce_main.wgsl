// Generated from Slang source `gxtb_pair.slang`, entry `gxtb_repulsion_atom_reduce_main`.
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

struct RepulsionPairOutput_std430_0
{
    @align(16) energyCharge_0 : vec4<f32>,
    @align(16) kernelData_0 : vec4<f32>,
};

@binding(9) @group(0) var<storage, read_write> repulsionPairOutput_0 : array<RepulsionPairOutput_std430_0>;

@binding(10) @group(0) var<storage, read_write> repulsionAtomOutput_0 : array<vec2<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_repulsion_atom_reduce_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var atom_0 : u32 = dispatchThreadID_0.x;
    if(atom_0 >= (repulsionParams_0.atomCount_0))
    {
        return;
    }
    var pairIndex_0 : u32 = u32(0);
    var energy_0 : f32 = 0.0f;
    var chargePotential_0 : f32 = 0.0f;
    for(;;)
    {
        if(pairIndex_0 < (repulsionParams_0.pairCount_0))
        {
        }
        else
        {
            break;
        }
        var pair_0 : vec2<u32> = pairs_0[pairIndex_0];
        var pairValue_0 : vec4<f32> = repulsionPairOutput_0[pairIndex_0].energyCharge_0;
        if((pair_0.x) == atom_0)
        {
            var chargePotential_1 : f32 = chargePotential_0 + pairValue_0.y;
            energy_0 = energy_0 + 0.5f * pairValue_0.x;
            chargePotential_0 = chargePotential_1;
        }
        else
        {
            var energy_1 : f32;
            var chargePotential_2 : f32;
            if((pair_0.y) == atom_0)
            {
                var chargePotential_3 : f32 = chargePotential_0 + pairValue_0.z;
                energy_1 = energy_0 + 0.5f * pairValue_0.x;
                chargePotential_2 = chargePotential_3;
            }
            else
            {
                energy_1 = energy_0;
                chargePotential_2 = chargePotential_0;
            }
            energy_0 = energy_1;
            chargePotential_0 = chargePotential_2;
        }
        pairIndex_0 = pairIndex_0 + u32(1);
    }
    repulsionAtomOutput_0[atom_0] = vec2<f32>(energy_0, chargePotential_0);
    return;
}
