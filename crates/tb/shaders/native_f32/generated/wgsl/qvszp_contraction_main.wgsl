// Generated from Slang source `geometry_basis.slang`, entry `qvszp_contraction_main`.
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
@binding(8) @group(0) var<storage, read> primitiveAtoms_0 : array<u32>;

@binding(14) @group(0) var<storage, read_write> contractionOutput_0 : array<f32>;

@binding(7) @group(0) var<storage, read> contractionResponse_0 : array<f32>;

@binding(9) @group(0) var<storage, read> atomEffectiveCharge_0 : array<f32>;

@binding(6) @group(0) var<storage, read> contractionBase_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn qvszp_contraction_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var primitive_0 : u32 = dispatchThreadID_0.x;
    if(primitive_0 >= (params_0.primitiveCount_0))
    {
        return;
    }
    contractionOutput_0[primitive_0] = fma(contractionResponse_0[primitive_0], atomEffectiveCharge_0[primitiveAtoms_0[primitive_0]], contractionBase_0[primitive_0]);
    return;
}
