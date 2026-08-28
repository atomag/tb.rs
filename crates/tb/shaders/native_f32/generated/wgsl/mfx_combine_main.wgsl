// Generated from Slang source `electronic.slang`, entry `mfx_combine_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ElectronicParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) potentialCount_0 : u32,
    @align(4) elementCount_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : ElectronicParams_std140_0;
@binding(12) @group(0) var<storage, read> mfxTerms_0 : array<vec4<f32>>;

@binding(18) @group(0) var<storage, read_write> mfxOutput_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn mfx_combine_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var index_0 : u32 = dispatchThreadID_0.x;
    if(index_0 >= (params_0.elementCount_0))
    {
        return;
    }
    var terms_0 : vec4<f32> = mfxTerms_0[index_0];
    mfxOutput_0[index_0] = -0.125f * (terms_0.x + terms_0.y + terms_0.z + terms_0.w);
    return;
}
