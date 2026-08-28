// Generated from Slang source `geometry_basis.slang`, entry `pair_geometry_main`.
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
@binding(2) @group(0) var<storage, read> pairs_0 : array<vec2<u32>>;

@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(11) @group(0) var<storage, read_write> pairDeltaDistance_0 : array<vec4<f32>>;

@binding(12) @group(0) var<storage, read_write> pairDirectionInverse_0 : array<vec4<f32>>;

fn rcp_0( x_0 : f32) -> f32
{
    return 1.0f / x_0;
}

@compute
@workgroup_size(64, 1, 1)
fn pair_geometry_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var pairIndex_0 : u32 = dispatchThreadID_0.x;
    if(pairIndex_0 >= (params_0.pairCount_0))
    {
        return;
    }
    var pair_0 : vec2<u32> = pairs_0[pairIndex_0];
    var displacement_0 : vec3<f32> = positions_0[pair_0.y].xyz - positions_0[pair_0.x].xyz;
    var distance_0 : f32 = sqrt(max(dot(displacement_0, displacement_0), params_0.distanceFloor_0 * params_0.distanceFloor_0));
    var inverseDistance_0 : f32 = rcp_0(distance_0);
    pairDeltaDistance_0[pairIndex_0] = vec4<f32>(displacement_0, distance_0);
    pairDirectionInverse_0[pairIndex_0] = vec4<f32>(displacement_0 * vec3<f32>(inverseDistance_0), inverseDistance_0);
    return;
}
