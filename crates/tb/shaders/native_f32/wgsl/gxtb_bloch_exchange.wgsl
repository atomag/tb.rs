// Generated from Slang source `gxtb_bloch_exchange.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) shape_0 : vec4<u32>,
    @align(16) mesh_0 : vec4<u32>,
    @align(16) values_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> left_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> right_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

fn mul_0( a_0 : vec2<f32>,  b_0 : vec2<f32>) -> vec2<f32>
{
    var _S1 : f32 = a_0.x;
    var _S2 : f32 = b_0.x;
    var _S3 : f32 = a_0.y;
    var _S4 : f32 = b_0.y;
    return vec2<f32>(_S1 * _S2 - _S3 * _S4, _S1 * _S4 + _S3 * _S2);
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_bloch_algebra_main( _S5 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S6 : u32 = id_0.x + id_0.y * _S5.grid_0.x * u32(64);
    var _S7 : u32 = params_0.shape_0.x;
    var _S8 : u32 = _S7 * _S7;
    if(_S6 >= (_S8 * params_0.shape_0.y))
    {
        return;
    }
    var _S9 : vec2<f32> = vec2<f32>(0.0f);
    var value_0 : vec2<f32>;
    if((params_0.shape_0.z) == u32(0))
    {
        var _S10 : u32 = _S6 / _S8;
        var _S11 : u32 = _S10 * _S8;
        var _S12 : u32 = _S6 % _S8;
        var _S13 : u32 = _S12 / _S7;
        var _S14 : u32 = _S6 % _S7;
        value_0 = _S9;
        var a_1 : u32 = u32(0);
        var value_1 : vec2<f32> = _S9;
        for(;;)
        {
            if(a_1 < _S7)
            {
            }
            else
            {
                break;
            }
            var _S15 : vec2<f32> = mul_0(left_0[_S11 + _S13 * _S7 + a_1], right_0[_S11 + a_1 * _S7 + _S14]) - value_0;
            var _S16 : vec2<f32> = value_1 + _S15;
            var _S17 : vec2<f32> = _S16 - value_1 - _S15;
            var a_2 : u32 = a_1 + u32(1);
            value_0 = _S17;
            a_1 = a_2;
            value_1 = _S16;
        }
        value_0 = value_1 - value_0;
    }
    else
    {
        if((params_0.shape_0.z) == u32(1))
        {
            value_0 = mul_0(left_0[_S6], right_0[_S6]);
        }
        else
        {
            if((params_0.shape_0.z) == u32(3))
            {
                value_0 = vec2<f32>(dot(left_0[_S6], right_0[_S6]), 0.0f);
            }
            else
            {
                value_0 = left_0[_S6];
            }
        }
    }
    var _S18 : vec2<f32> = vec2<f32>(params_0.values_0.x) * value_0;
    if((params_0.values_0.y) == 0.0f)
    {
        output_0[_S6] = _S18;
    }
    else
    {
        output_0[_S6] = _S18 + vec2<f32>(params_0.values_0.y) * output_0[_S6];
    }
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_bloch_transform_main( _S19 : computeInput_1, @builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S20 : u32 = id_1.x + id_1.y * _S19.grid_1.x * u32(64);
    var _S21 : u32 = params_0.shape_0.x * params_0.shape_0.x;
    if(_S20 >= (_S21 * params_0.shape_0.y))
    {
        return;
    }
    var _S22 : u32 = _S20 / _S21;
    var _S23 : u32 = _S20 % _S21;
    var _S24 : vec3<u32> = params_0.mesh_0.xyz;
    var _S25 : u32 = _S24.y;
    var _S26 : u32 = _S24.z;
    var _S27 : u32 = _S22 / (_S25 * _S26);
    var _S28 : u32 = _S22 / _S26;
    var _S29 : u32 = _S28 % _S25;
    var _S30 : u32 = _S22 % _S26;
    var coordinate_0 : vec3<u32> = vec3<u32>(_S27, _S29, _S30);
    var _S31 : u32 = params_0.shape_0.w;
    var _S32 : u32 = coordinate_0[_S31];
    var _S33 : vec2<f32> = vec2<f32>(0.0f);
    var error_0 : vec2<f32> = _S33;
    var sum_0 : vec2<f32> = _S33;
    var source_0 : u32 = u32(0);
    for(;;)
    {
        if(source_0 < (_S24[_S31]))
        {
        }
        else
        {
            break;
        }
        coordinate_0[_S31] = source_0;
        var _S34 : u32 = (coordinate_0.x * _S25 + coordinate_0.y) * _S26 + coordinate_0.z;
        var _S35 : u32 = _S32 * source_0 % _S24[_S31];
        var _S36 : u32 = u32(2) * _S35;
        var _S37 : i32 = i32(_S35);
        var _S38 : f32 = 6.28318548202514648f * f32(select(_S37, _S37 - i32(_S24[_S31]), _S36 > (_S24[_S31]))) / f32(_S24[_S31]);
        var _S39 : vec2<f32> = vec2<f32>(cos(_S38), select(1.0f, -1.0f, (params_0.mesh_0.w) != u32(0)) * sin(_S38));
        var phase_0 : vec2<f32>;
        if(_S35 == u32(0))
        {
            phase_0 = vec2<f32>(1.0f, 0.0f);
        }
        else
        {
            if(_S36 == (_S24[_S31]))
            {
                phase_0 = vec2<f32>(-1.0f, 0.0f);
            }
            else
            {
                phase_0 = _S39;
            }
        }
        var _S40 : vec2<f32> = mul_0(phase_0, left_0[_S34 * _S21 + _S23]) - error_0;
        var _S41 : vec2<f32> = sum_0 + _S40;
        var _S42 : vec2<f32> = _S41 - sum_0 - _S40;
        var source_1 : u32 = source_0 + u32(1);
        error_0 = _S42;
        sum_0 = _S41;
        source_0 = source_1;
    }
    output_0[_S20] = (sum_0 - error_0) * vec2<f32>(select(1.0f, 1.0f / f32(_S24[_S31]), (params_0.mesh_0.w) != u32(0)));
    return;
}
