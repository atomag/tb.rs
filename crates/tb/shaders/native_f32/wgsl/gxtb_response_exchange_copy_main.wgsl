// Generated from Slang source `gxtb_response_exchange_copy_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) rounding_mask_0 : u32,
    @align(8) scale_0 : f32,
    @align(4) shell_count_0 : u32,
    @align(16) response_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

@binding(3) @group(0) var<storage, read_write> packed_density_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> overlap_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> packed_overlap_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_exchange_copy_main( _S1 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S2 : u32 = gid_0.x + gid_0.y * _S1.grid_0.x * u32(64);
    if(_S2 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S3 : vec2<f32> = vec2<f32>(density_0[_S2], 0.0f);
    var values_0 : vec2<f32> = _S3;
    packed_density_0[_S2] = _S3;
    if((params_0.response_0.x) == u32(0))
    {
        values_0[i32(1)] = overlap_0[_S2];
        packed_overlap_0[_S2] = vec2<f32>(values_0.y, 0.0f);
    }
    var _S4 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((values_0))) & (_S4))) == _S4))))
    {
        var _S5 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
    }
    return;
}
