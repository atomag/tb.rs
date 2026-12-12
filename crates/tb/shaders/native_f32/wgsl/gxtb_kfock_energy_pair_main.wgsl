// Generated from Slang source `gxtb_kfock_energy_pair_main.slang`.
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

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((bitcast<u32>((params_0.r0_0))))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn add_pair_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : vec2<f32> = two_sum_0(a_1.x, b_1.x);
    return two_sum_0(_S3.x, rounded_0(rounded_0(_S3.y + a_1.y) + b_1.y));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(256)>;

@compute
@workgroup_size(256, 1, 1)
fn gxtb_kfock_energy_pair_main(@builtin(local_invocation_id) local_id_0 : vec3<u32>)
{
    var _S4 : u32 = local_id_0.x;
    var _S5 : u32 = params_0.n_0 * params_0.n_0;
    var _S6 : vec2<f32> = vec2<f32>(0.0f);
    var index_0 : u32 = _S4;
    var value_1 : vec2<f32> = _S6;
    for(;;)
    {
        if(index_0 < _S5)
        {
        }
        else
        {
            break;
        }
        var _S7 : f32 = 0.5f * fock_0[index_0];
        var _S8 : f32 = density_0[index_0];
        var _S9 : f32 = rounded_0(_S7 * _S8);
        var _S10 : vec2<f32> = add_pair_0(value_1, vec2<f32>(_S9, fma(_S7, _S8, - _S9)));
        index_0 = index_0 + u32(256);
        value_1 = _S10;
    }
    partial_0[_S4] = value_1;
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
        if(_S4 < stride_0)
        {
            partial_0[_S4] = add_pair_0(partial_0[_S4], partial_0[_S4 + stride_0]);
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(_S4 == u32(0))
    {
        var result_0 : vec2<f32> = partial_0[i32(0)];
        var result_1 : vec2<f32>;
        if((params_0.r1_0) != 0.0f)
        {
            result_1 = add_pair_0(vec2<f32>(energy_0[i32(0)], energy_0[i32(1)]), result_0);
        }
        else
        {
            result_1 = result_0;
        }
        energy_0[i32(0)] = result_1.x;
        energy_0[i32(1)] = result_1.y;
    }
    return;
}
