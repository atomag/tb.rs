// Generated from Slang source `geometry_basis.slang`, entry `qvszp_effective_charge_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct GeometryBasisParams_std140_0
{
    @align(16) pairCount_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) primitiveCount_0 : u32,
    @align(4) reserved0_0 : u32,
    @align(16) distanceFloor_0 : f32,
    @align(4) reserved1_0 : f32,
    @align(8) reserved2_0 : f32,
    @align(4) reserved3_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : GeometryBasisParams_std140_0;
@binding(3) @group(0) var<storage, read> charges_0 : array<f32>;

@binding(10) @group(0) var<storage, read> eeqbcCharges_0 : array<f32>;

@binding(4) @group(0) var<storage, read> coordinationNumbers_0 : array<f32>;

@binding(5) @group(0) var<storage, read> qvszpParameters_0 : array<vec4<f32>>;

@binding(13) @group(0) var<storage, read_write> effectiveChargeOutput_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn qvszp_effective_charge_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var atom_0 : u32 = dispatchThreadID_0.x;
    if(atom_0 >= (params_0.atomCount_0))
    {
        return;
    }
    var q_0 : f32 = charges_0[atom_0];
    var _S1 : f32 = max(coordinationNumbers_0[atom_0], 0.0f);
    var k_0 : vec4<f32> = qvszpParameters_0[atom_0];
    effectiveChargeOutput_0[atom_0] = k_0.x * (q_0 + k_0.y * q_0 * q_0) + k_0.z * sqrt(_S1) + k_0.w * _S1 * eeqbcCharges_0[atom_0];
    return;
}
