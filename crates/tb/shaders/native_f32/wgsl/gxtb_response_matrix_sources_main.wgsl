// Generated from Slang source `gxtb_response_matrix_sources_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets0_0 : vec4<u32>,
    @align(16) offsets1_0 : vec4<u32>,
    @align(16) offsets2_0 : vec4<u32>,
    @align(16) offsets3_0 : vec4<u32>,
    @align(16) switch_values_0 : vec4<f32>,
    @align(16) magnetic_fields_0 : vec4<u32>,
    @align(16) magnetic_state_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

@binding(2) @group(0) var<storage, read> weighted_density_0 : array<f32>;

@binding(6) @group(0) var<storage, read> beta_density_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> sources_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read> beta_weighted_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(3) @group(0) var<storage, read> overlap_adjoint_0 : array<vec2<f32>>;

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.offsets3_0.w))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn finite_0( value_1 : vec2<f32>) -> bool
{
    var _S3 : vec2<u32> = vec2<u32>(u32(2139095040));
    return (all(((((bitcast<vec2<u32>>((value_1))) & (_S3))) != _S3)));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_matrix_sources_main( _S4 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S5 : u32 = gid_0.x + gid_0.y * _S4.grid_0.x * u32(64);
    if(_S5 >= (params_0.counts_0.x * params_0.counts_0.x))
    {
        return;
    }
    var _S6 : f32 = density_0[_S5];
    var p_0 : vec2<f32> = vec2<f32>(_S6, 0.0f);
    var _S7 : f32 = weighted_density_0[_S5];
    var energy_density_0 : vec2<f32> = vec2<f32>(_S7, 0.0f);
    var energy_density_1 : vec2<f32>;
    var p_1 : vec2<f32>;
    if((params_0.magnetic_fields_0.x) != u32(0))
    {
        var _S8 : f32 = beta_density_0[_S5];
        var _S9 : vec2<f32> = two_sum_0(_S6, - _S8);
        sources_0[params_0.magnetic_fields_0.x + _S5] = _S9;
        var _S10 : vec2<f32> = two_sum_0(_S6, _S8);
        var _S11 : vec2<f32> = two_sum_0(_S7, beta_weighted_0[_S5]);
        if(!finite_0(_S9))
        {
            var _S12 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        energy_density_1 = _S11;
        p_1 = _S10;
    }
    else
    {
        energy_density_1 = energy_density_0;
        p_1 = p_0;
    }
    var _S13 : vec2<f32> = overlap_adjoint_0[_S5];
    var _S14 : vec2<f32> = two_sum_0(energy_density_1.x, _S13.x);
    var _S15 : vec2<f32> = two_sum_0(_S14.x, rounded_0(rounded_0(_S14.y + energy_density_1.y) + _S13.y));
    sources_0[params_0.offsets0_0.x + _S5] = p_1;
    sources_0[params_0.offsets0_0.y + _S5] = _S15;
    var _S16 : bool;
    if(!finite_0(p_1))
    {
        _S16 = true;
    }
    else
    {
        _S16 = !finite_0(_S15);
    }
    if(_S16)
    {
        var _S17 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
    }
    return;
}
