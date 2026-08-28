// Generated from Slang source `electronic.slang`, entry `hadamard_main`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ElectronicParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) atomCount_0 : u32,
    @align(8) potentialCount_0 : u32,
    @align(4) elementCount_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : ElectronicParams_std140_0;
@binding(17) @group(0) var<storage, read_write> hadamardOutput_0 : array<f32>;

@binding(10) @group(0) var<storage, read> hadamardLeft_0 : array<f32>;

@binding(11) @group(0) var<storage, read> hadamardRight_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn hadamard_main(@builtin(global_invocation_id) dispatchThreadID_0 : vec3<u32>)
{
    var index_0 : u32 = dispatchThreadID_0.x;
    if(index_0 >= (params_0.elementCount_0))
    {
        return;
    }
    hadamardOutput_0[index_0] = hadamardLeft_0[index_0] * hadamardRight_0[index_0];
    return;
}
