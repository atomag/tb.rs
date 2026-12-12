// Generated from Slang source `gxtb_kfock_energy_reduce_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct KfockParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) atom_count_0 : u32,
    @align(4) nspin_0 : u32,
    @align(16) spin_scale_0 : f32,
    @align(4) r0_0 : f32,
    @align(8) r1_0 : f32,
    @align(4) r2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : KfockParams_std140_0;
@binding(1) @group(0) var<storage, read> fock_0 : array<f32>;

@binding(2) @group(0) var<storage, read> density_0 : array<f32>;

@binding(3) @group(0) var<storage, read_write> energy_0 : array<f32>;

var<workgroup> partial_0 : array<f32, i32(256)>;

@compute
@workgroup_size(256, 1, 1)
fn gxtb_kfock_energy_reduce_main(@builtin(local_invocation_id) local_id_0 : vec3<u32>)
{
    var _S1 : u32 = local_id_0.x;
    var _S2 : u32 = params_0.n_0 * params_0.n_0;
    var index_0 : u32 = _S1;
    var value_0 : f32 = 0.0f;
    for(;;)
    {
        if(index_0 < _S2)
        {
        }
        else
        {
            break;
        }
        var _S3 : f32 = fma(0.5f * fock_0[index_0], density_0[index_0], value_0);
        index_0 = index_0 + u32(256);
        value_0 = _S3;
    }
    partial_0[_S1] = value_0;
    workgroupBarrier();
    var stride_0 : u32 = u32(128);
    for(;;)
    {
        if(stride_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S1 < stride_0)
        {
            partial_0[_S1] = partial_0[_S1] + partial_0[_S1 + stride_0];
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(_S1 == u32(0))
    {
        energy_0[i32(0)] = partial_0[i32(0)];
    }
    return;
}
