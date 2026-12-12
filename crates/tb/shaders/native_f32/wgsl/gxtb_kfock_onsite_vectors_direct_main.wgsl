// Generated from Slang source `gxtb_kfock_onsite_vectors_direct_main.slang`.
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
@binding(6) @group(0) var<storage, read> source_shells_0 : array<u32>;

@binding(5) @group(0) var<storage, read> shell_scales_0 : array<vec2<f32>>;

struct ShellMeta_std430_0
{
    @align(8) owner_local_0 : vec2<u32>,
    @align(8) ao_range_0 : vec2<u32>,
    @align(8) angular_pad_0 : vec2<u32>,
    @align(8) reserved_0 : vec2<u32>,
};

@binding(4) @group(0) var<storage, read> shells_0 : array<ShellMeta_std430_0>;

@binding(7) @group(0) var<storage, read> density_0 : array<f32>;

@binding(8) @group(0) var<storage, read> ps_0 : array<f32>;

@binding(9) @group(0) var<storage, read> ps_transpose_s_0 : array<f32>;

@binding(3) @group(0) var<storage, read_write> onsite_vectors_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> onsite_lambda_0 : array<f32>;

@binding(2) @group(0) var<storage, read> source_vectors_0 : array<vec4<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_onsite_shell_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var ao_0 : u32;
    var _S1 : u32 = gid_0.x;
    if(_S1 >= (params_0.shell_count_0))
    {
        return;
    }
    var _S2 : u32 = source_shells_0[_S1];
    var value_0 : vec3<f32> = vec3<f32>(0.0f);
    var k_0 : u32 = _S2;
    for(;;)
    {
        if(k_0 < source_shells_0[_S1 + u32(1)])
        {
        }
        else
        {
            break;
        }
        var _S3 : u32 = source_shells_0[k_0];
        var _S4 : f32 = shell_scales_0[_S1 * params_0.shell_count_0 + _S3].y;
        if(_S4 == 0.0f)
        {
            k_0 = k_0 + u32(1);
            continue;
        }
        var _S5 : ShellMeta_std430_0 = shells_0[_S3];
        var _S6 : u32 = _S5.ao_range_0.x;
        var value_1 : vec3<f32> = value_0;
        ao_0 = _S6;
        for(;;)
        {
            if(ao_0 < (_S6 + _S5.ao_range_0.y))
            {
            }
            else
            {
                break;
            }
            var _S7 : u32 = ao_0 * (params_0.n_0 + u32(1));
            var _S8 : vec3<f32> = fma(vec3<f32>(_S4), vec3<f32>(density_0[_S7], ps_0[_S7], ps_transpose_s_0[_S7]), value_1);
            var _S9 : u32 = ao_0 + u32(1);
            value_1 = _S8;
            ao_0 = _S9;
        }
        value_0 = value_1;
        k_0 = k_0 + u32(1);
    }
    var _S10 : ShellMeta_std430_0 = shells_0[_S1];
    var _S11 : u32 = _S10.ao_range_0.x;
    ao_0 = _S11;
    for(;;)
    {
        if(ao_0 < (_S11 + _S10.ao_range_0.y))
        {
        }
        else
        {
            break;
        }
        onsite_vectors_0[ao_0] = vec4<f32>(value_0, 0.0f);
        ao_0 = ao_0 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_onsite_vectors_direct_main(@builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S12 : u32 = gid_1.x;
    if(_S12 >= (params_0.n_0))
    {
        return;
    }
    var _S13 : vec3<f32> = vec3<f32>(0.0f);
    var source_0 : u32 = u32(0);
    var value_2 : vec3<f32> = _S13;
    for(;;)
    {
        if(source_0 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        var _S14 : vec3<f32> = fma(vec3<f32>(onsite_lambda_0[_S12 * params_0.n_0 + source_0]), source_vectors_0[source_0].xyz, value_2);
        source_0 = source_0 + u32(1);
        value_2 = _S14;
    }
    onsite_vectors_0[_S12] = vec4<f32>(value_2, 0.0f);
    return;
}
