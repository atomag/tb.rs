// Generated from Slang source `gxtb_response_diatomic.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Pair_std430_0
{
    @align(16) info_0 : vec4<u32>,
    @align(16) image_scale_0 : vec4<i32>,
};

@binding(3) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

struct Shell_std430_0
{
    @align(16) indices_0 : vec4<u32>,
    @align(16) scales_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> shells_0 : array<Shell_std430_0>;

@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Jet_std430_0
{
    @align(16) g_0 : vec4<f32>,
    @align(16) q_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read> input_0 : array<Jet_std430_0>;

@binding(5) @group(0) var<storage, read_write> output_0 : array<Jet_std430_0>;

fn pairs_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S1.x;
}

fn shells_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&shells_0), 32);
    return _S2.x;
}

fn positions_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 16);
    return _S3.x;
}

fn input_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&input_0), 32);
    return _S4.x;
}

fn output_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 32);
    return _S5.x;
}

var<workgroup> valid_0 : u32;

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S6 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S6))) != _S6)));
}

var<workgroup> row_rotation_0 : array<vec4<f32>, i32(49)>;

fn constant_0( x_1 : f32) -> vec4<f32>
{
    return vec4<f32>(x_1, 0.0f, 0.0f, 0.0f);
}

fn multiply_0( a_0 : vec4<f32>,  b_0 : vec4<f32>) -> vec4<f32>
{
    var _S7 : f32 = a_0.x;
    var _S8 : f32 = b_0.x;
    return vec4<f32>(_S7 * _S8, a_0.yzw * vec3<f32>(_S8) + vec3<f32>(_S7) * b_0.yzw);
}

fn square_root_0( a_1 : vec4<f32>) -> vec4<f32>
{
    var _S9 : f32 = sqrt(a_1.x);
    return vec4<f32>(_S9, vec3<f32>(0.5f) * a_1.yzw / vec3<f32>(_S9));
}

fn reciprocal_0( a_2 : vec4<f32>) -> vec4<f32>
{
    var _S10 : f32 = a_2.x;
    return vec4<f32>(1.0f / _S10, (vec3<f32>(0) - a_2.yzw) / vec3<f32>((_S10 * _S10)));
}

fn normalize_dual_0( a_3 : array<vec4<f32>, i32(3)>,  _S11 : ptr<function, array<vec4<f32>, i32(3)>>)
{
    var _S12 : vec4<f32> = a_3[i32(0)];
    var _S13 : vec4<f32> = a_3[i32(1)];
    var _S14 : vec4<f32> = a_3[i32(2)];
    var _S15 : vec4<f32> = reciprocal_0(square_root_0(multiply_0(_S12, _S12) + multiply_0(_S13, _S13) + multiply_0(_S14, _S14)));
    var _S16 : vec4<f32> = multiply_0(a_3[i32(1)], _S15);
    var _S17 : vec4<f32> = multiply_0(a_3[i32(2)], _S15);
    (*_S11)[i32(0)] = multiply_0(a_3[i32(0)], _S15);
    (*_S11)[i32(1)] = _S16;
    (*_S11)[i32(2)] = _S17;
    return;
}

fn cross_dual_0( a_4 : array<vec4<f32>, i32(3)>,  b_1 : array<vec4<f32>, i32(3)>,  _S18 : ptr<function, array<vec4<f32>, i32(3)>>)
{
    var _S19 : vec4<f32> = multiply_0(a_4[i32(2)], b_1[i32(0)]) - multiply_0(a_4[i32(0)], b_1[i32(2)]);
    var _S20 : vec4<f32> = multiply_0(a_4[i32(0)], b_1[i32(1)]) - multiply_0(a_4[i32(1)], b_1[i32(0)]);
    (*_S18)[i32(0)] = multiply_0(a_4[i32(1)], b_1[i32(2)]) - multiply_0(a_4[i32(2)], b_1[i32(1)]);
    (*_S18)[i32(1)] = _S19;
    (*_S18)[i32(2)] = _S20;
    return;
}

fn rotation_0( l_0 : u32,  row_0 : u32,  col_0 : u32,  r_0 : vec3<f32>) -> vec4<f32>
{
    var _S21 : bool;
    if(l_0 == u32(0))
    {
        _S21 = true;
    }
    else
    {
        _S21 = l_0 == u32(3);
    }
    if(_S21)
    {
        _S21 = true;
    }
    else
    {
        _S21 = (dot(r_0, r_0)) <= 1.00000001954148138e-24f;
    }
    if(_S21)
    {
        return constant_0(select(0.0f, 1.0f, row_0 == col_0));
    }
    var _S22 : array<vec4<f32>, i32(3)> = array<vec4<f32>, i32(3)>( vec4<f32>(r_0.x, 1.0f, 0.0f, 0.0f), vec4<f32>(r_0.y, 0.0f, 1.0f, 0.0f), vec4<f32>(r_0.z, 0.0f, 0.0f, 1.0f) );
    var _S23 : array<vec4<f32>, i32(3)>;
    normalize_dual_0(_S22, &(_S23));
    var _S24 : array<vec4<f32>, i32(3)> = _S23;
    var _S25 : vec4<f32> = constant_0(1.0f);
    var _S26 : vec4<f32> = constant_0(0.0f);
    var axis_0 : array<vec4<f32>, i32(3)>;
    if((abs(_S23[i32(0)].x)) > 0.80000001192092896f)
    {
        axis_0[i32(0)] = _S26;
        axis_0[i32(1)] = _S25;
        axis_0[i32(2)] = _S26;
    }
    else
    {
        axis_0[i32(0)] = _S25;
        axis_0[i32(1)] = _S26;
        axis_0[i32(2)] = _S26;
    }
    var _S27 : array<vec4<f32>, i32(3)>;
    cross_dual_0(axis_0, _S24, &(_S27));
    var _S28 : array<vec4<f32>, i32(3)>;
    normalize_dual_0(_S27, &(_S28));
    var _S29 : array<vec4<f32>, i32(3)> = _S28;
    var _S30 : array<vec4<f32>, i32(3)>;
    cross_dual_0(_S24, _S28, &(_S30));
    var _S31 : array<vec4<f32>, i32(3)> = _S30;
    if(l_0 == u32(1))
    {
        var _S32 : array<u32, i32(3)> = array<u32, i32(3)>( u32(1), u32(2), u32(0) );
        if(col_0 == u32(0))
        {
            return _S31[_S32[row_0]];
        }
        if(col_0 == u32(1))
        {
            return _S24[_S32[row_0]];
        }
        return _S29[_S32[row_0]];
    }
    var _S33 : vec4<f32> = vec4<f32>(0.0f);
    var tensor_0 : array<vec4<f32>, i32(9)>;
    tensor_0[i32(0)] = _S33;
    tensor_0[i32(1)] = _S33;
    tensor_0[i32(2)] = _S33;
    tensor_0[i32(3)] = _S33;
    tensor_0[i32(4)] = _S33;
    tensor_0[i32(5)] = _S33;
    tensor_0[i32(6)] = _S33;
    tensor_0[i32(7)] = _S33;
    tensor_0[i32(8)] = _S33;
    var a_5 : u32 = u32(0);
    for(;;)
    {
        if(a_5 < u32(3))
        {
        }
        else
        {
            break;
        }
        var b_2 : u32 = u32(0);
        for(;;)
        {
            if(b_2 < u32(3))
            {
            }
            else
            {
                break;
            }
            var value_0 : vec4<f32>;
            switch(col_0)
            {
            case u32(0):
                {
                    value_0 = vec4<f32>(0.86602538824081421f) * (multiply_0(_S29[a_5], _S31[b_2]) + multiply_0(_S31[a_5], _S29[b_2]));
                    break;
                }
            case u32(1):
                {
                    value_0 = vec4<f32>(0.86602538824081421f) * (multiply_0(_S31[a_5], _S24[b_2]) + multiply_0(_S24[a_5], _S31[b_2]));
                    break;
                }
            case u32(2):
                {
                    value_0 = vec4<f32>(1.5f) * multiply_0(_S24[a_5], _S24[b_2]) - constant_0(select(0.0f, 0.5f, a_5 == b_2));
                    break;
                }
            case u32(3):
                {
                    value_0 = vec4<f32>(0.86602538824081421f) * (multiply_0(_S29[a_5], _S24[b_2]) + multiply_0(_S24[a_5], _S29[b_2]));
                    break;
                }
            default :
                {
                    value_0 = vec4<f32>(0.86602538824081421f) * (multiply_0(_S29[a_5], _S29[b_2]) - multiply_0(_S31[a_5], _S31[b_2]));
                    break;
                }
            }
            tensor_0[a_5 * u32(3) + b_2] = value_0;
            b_2 = b_2 + u32(1);
        }
        a_5 = a_5 + u32(1);
    }
    switch(row_0)
    {
    case u32(0):
        {
            return vec4<f32>(1.15470051765441895f) * tensor_0[i32(1)];
        }
    case u32(1):
        {
            return vec4<f32>(1.15470051765441895f) * tensor_0[i32(5)];
        }
    case u32(2):
        {
            return tensor_0[i32(8)];
        }
    case u32(3):
        {
            return vec4<f32>(1.15470051765441895f) * tensor_0[i32(2)];
        }
    default :
        {
            return vec4<f32>(0.57735025882720947f) * (tensor_0[i32(0)] - tensor_0[i32(4)]);
        }
    }
}

var<workgroup> col_rotation_0 : array<vec4<f32>, i32(49)>;

struct Jet_0
{
     g_0 : vec4<f32>,
     q_0 : vec4<f32>,
};

fn Jet_x24init_0( g_1 : vec4<f32>,  q_1 : vec4<f32>) -> Jet_0
{
    var _S34 : Jet_0;
    _S34.g_0 = g_1;
    _S34.q_0 = q_1;
    return _S34;
}

fn jmul_0( a_6 : ptr<function, Jet_std430_0>,  b_3 : vec4<f32>) -> Jet_0
{
    return Jet_x24init_0(multiply_0((*a_6).g_0, b_3), (*a_6).q_0 * vec4<f32>(b_3.x));
}

fn jmul_1( a_7 : Jet_0,  b_4 : vec4<f32>) -> Jet_0
{
    return Jet_x24init_0(multiply_0(a_7.g_0, b_4), a_7.q_0 * vec4<f32>(b_4.x));
}

fn jadd_0( a_8 : Jet_0,  b_5 : Jet_0) -> Jet_0
{
    return Jet_x24init_0(a_8.g_0 + b_5.g_0, a_8.q_0 + b_5.q_0);
}

var<workgroup> stage0_0 : array<Jet_0, i32(49)>;

var<workgroup> stage1_0 : array<Jet_0, i32(49)>;

fn orbital_0( l_1 : u32,  a_9 : u32) -> u32
{
    return l_1 * l_1 + a_9;
}

fn scale_0( lr_0 : u32,  lc_0 : u32,  a_10 : u32,  b_6 : u32,  s_0 : vec3<f32>) -> f32
{
    var _S35 : u32 = orbital_0(lr_0, a_10);
    var _S36 : u32 = orbital_0(lc_0, b_6);
    var _S37 : bool;
    if(_S35 == u32(0))
    {
        _S37 = true;
    }
    else
    {
        _S37 = _S35 == u32(2);
    }
    if(_S37)
    {
        _S37 = true;
    }
    else
    {
        _S37 = _S35 == u32(6);
    }
    var _S38 : bool;
    if(_S36 == u32(0))
    {
        _S38 = true;
    }
    else
    {
        _S38 = _S36 == u32(2);
    }
    if(_S38)
    {
        _S38 = true;
    }
    else
    {
        _S38 = _S36 == u32(6);
    }
    if(_S37)
    {
        _S37 = _S38;
    }
    else
    {
        _S37 = false;
    }
    if(_S37)
    {
        return s_0.x;
    }
    if(_S35 == u32(1))
    {
        _S37 = true;
    }
    else
    {
        _S37 = _S35 == u32(5);
    }
    if(_S37)
    {
        if(_S36 == u32(1))
        {
            _S37 = true;
        }
        else
        {
            _S37 = _S36 == u32(5);
        }
    }
    else
    {
        _S37 = false;
    }
    if(_S37)
    {
        _S37 = true;
    }
    else
    {
        if(_S35 == u32(3))
        {
            _S37 = true;
        }
        else
        {
            _S37 = _S35 == u32(7);
        }
        if(_S37)
        {
            if(_S36 == u32(3))
            {
                _S37 = true;
            }
            else
            {
                _S37 = _S36 == u32(7);
            }
        }
        else
        {
            _S37 = false;
        }
    }
    if(_S37)
    {
        return s_0.y;
    }
    if(_S35 == u32(4))
    {
        _S37 = _S36 == u32(4);
    }
    else
    {
        _S37 = false;
    }
    if(_S37)
    {
        _S37 = true;
    }
    else
    {
        if(_S35 == u32(8))
        {
            _S37 = _S36 == u32(8);
        }
        else
        {
            _S37 = false;
        }
    }
    if(_S37)
    {
        return s_0.z;
    }
    return 1.0f;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_diatomic_main( _S39 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S40 : u32 = group_0.x + group_0.y * _S39.grid_0.x;
    if(_S40 >= (params_0.counts_0.x))
    {
        return;
    }
    var scales_valid_0 : bool;
    if(_S40 >= (pairs_length_0()))
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = (params_0.counts_0.y) > (shells_length_0());
    }
    if(scales_valid_0)
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = (params_0.counts_0.z) > (positions_length_0());
    }
    if(scales_valid_0)
    {
        var _S41 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S42 : Pair_std430_0 = pairs_0[_S40];
    var _S43 : u32 = _S42.info_0.z;
    if(_S43 == u32(4294967295))
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = ((_S43 & (u32(1)))) == u32(0);
    }
    if(scales_valid_0)
    {
        return;
    }
    var _S44 : u32 = _S42.info_0.x;
    if(_S44 >= (params_0.counts_0.y))
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = (_S42.info_0.y) >= (params_0.counts_0.y);
    }
    if(scales_valid_0)
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = (params_0.counts_0.w) == u32(0);
    }
    if(scales_valid_0)
    {
        var _S45 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S46 : Shell_std430_0 = shells_0[_S44];
    var _S47 : Shell_std430_0 = shells_0[_S42.info_0.y];
    var _S48 : u32 = _S46.indices_0.y;
    var _S49 : u32 = _S47.indices_0.y;
    var _S50 : u32 = u32(2) * _S48 + u32(1);
    var _S51 : u32 = u32(2) * _S49 + u32(1);
    var _S52 : u32 = u32(4294967295) / params_0.counts_0.w;
    if(_S40 > _S52)
    {
        var _S53 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S54 : u32 = _S40 * params_0.counts_0.w;
    var _S55 : u32 = _S40 * params_0.counts_0.w;
    if(_S48 > u32(3))
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = _S49 > u32(3);
    }
    if(scales_valid_0)
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = (_S46.indices_0.x) >= (params_0.counts_0.z);
    }
    if(scales_valid_0)
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = (_S47.indices_0.x) >= (params_0.counts_0.z);
    }
    if(scales_valid_0)
    {
        scales_valid_0 = true;
    }
    else
    {
        scales_valid_0 = _S54 > (input_length_0());
    }
    if(scales_valid_0)
    {
        scales_valid_0 = true;
    }
    else
    {
        var _S56 : u32 = output_length_0();
        scales_valid_0 = _S55 > _S56;
    }
    if(scales_valid_0)
    {
        var _S57 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S58 : u32 = _S50 * _S51;
    if(_S58 > (input_length_0() - _S54))
    {
        scales_valid_0 = true;
    }
    else
    {
        var _S59 : u32 = output_length_0();
        scales_valid_0 = _S58 > (_S59 - _S55);
    }
    if(scales_valid_0)
    {
        var _S60 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S61 : vec3<i32> = _S42.image_scale_0.xyz;
    var _S62 : vec3<f32> = (bitcast<vec3<f32>>((_S61)));
    var r_1 : vec3<f32>;
    if(((_S43 & (u32(32)))) == u32(0))
    {
        var _S63 : vec3<f32> = vec3<f32>(_S61);
        r_1 = positions_0[_S47.indices_0.x].xyz - positions_0[_S46.indices_0.x].xyz - params_0.cell0_0.xyz * vec3<f32>(_S63.x) - params_0.cell1_0.xyz * vec3<f32>(_S63.y) - params_0.cell2_0.xyz * vec3<f32>(_S63.z);
    }
    else
    {
        r_1 = _S62;
    }
    var scaling_0 : vec3<f32> = vec3<f32>(1.0f);
    var _S64 : f32 = dot(r_1, r_1);
    if(_S64 > 1.00000001954148138e-24f)
    {
        scales_valid_0 = _S48 <= u32(2);
    }
    else
    {
        scales_valid_0 = false;
    }
    if(scales_valid_0)
    {
        scales_valid_0 = _S49 <= u32(2);
    }
    else
    {
        scales_valid_0 = false;
    }
    var b_7 : u32;
    if(scales_valid_0)
    {
        scales_valid_0 = true;
        b_7 = u32(0);
        for(;;)
        {
            if(b_7 <= (min(_S48, _S49)))
            {
            }
            else
            {
                break;
            }
            var _S65 : u32 = b_7;
            var _S66 : u32 = b_7;
            var _S67 : f32 = _S46.scales_0[b_7] + _S47.scales_0[b_7];
            if(_S67 <= 0.0f)
            {
                scales_valid_0 = false;
            }
            else
            {
                scaling_0[b_7] = 2.0f * _S46.scales_0[_S65] * _S47.scales_0[_S66] / _S67;
            }
            b_7 = b_7 + u32(1);
        }
    }
    else
    {
        scales_valid_0 = true;
    }
    if(lane_0 == u32(0))
    {
        valid_0 = u32(1);
        var _S68 : bool;
        if(!finite4_0(vec4<f32>(r_1, 0.0f)))
        {
            _S68 = true;
        }
        else
        {
            _S68 = !finite4_0(_S46.scales_0);
        }
        if(_S68)
        {
            _S68 = true;
        }
        else
        {
            _S68 = !finite4_0(_S47.scales_0);
        }
        if(_S68)
        {
            scales_valid_0 = true;
        }
        else
        {
            scales_valid_0 = !scales_valid_0;
        }
        if(scales_valid_0)
        {
            valid_0 = u32(0);
            var _S69 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
    }
    workgroupBarrier();
    if(lane_0 < (_S50 * _S50))
    {
        var _S70 : u32 = lane_0 / _S50;
        var _S71 : u32 = lane_0 % _S50;
        row_rotation_0[lane_0] = rotation_0(_S48, _S70, _S71, r_1);
    }
    if(lane_0 < (_S51 * _S51))
    {
        var _S72 : u32 = lane_0 / _S51;
        var _S73 : u32 = lane_0 % _S51;
        col_rotation_0[lane_0] = rotation_0(_S49, _S72, _S73, r_1);
    }
    workgroupBarrier();
    var _S74 : bool = lane_0 < _S58;
    var sum_0 : Jet_0;
    if(_S74)
    {
        var _S75 : u32 = lane_0 / _S51;
        var _S76 : u32 = lane_0 % _S51;
        var _S77 : vec4<f32> = vec4<f32>(0.0f);
        if(valid_0 != u32(0))
        {
            sum_0.g_0 = _S77;
            sum_0.q_0 = _S77;
            b_7 = u32(0);
            for(;;)
            {
                if(b_7 < _S50)
                {
                }
                else
                {
                    break;
                }
                var _S78 : Jet_std430_0 = input_0[_S54 + b_7 * _S51 + _S76];
                var _S79 : Jet_0 = jmul_0(&(_S78), row_rotation_0[b_7 * _S50 + _S75]);
                var _S80 : Jet_0 = jadd_0(sum_0, _S79);
                var row_1 : u32 = b_7 + u32(1);
                sum_0 = _S80;
                b_7 = row_1;
            }
        }
        else
        {
            sum_0.g_0 = _S77;
            sum_0.q_0 = _S77;
        }
        stage0_0[lane_0] = sum_0;
    }
    workgroupBarrier();
    if(_S74)
    {
        var _S81 : u32 = lane_0 / _S51;
        var _S82 : u32 = lane_0 % _S51;
        var _S83 : vec4<f32> = vec4<f32>(0.0f);
        sum_0.g_0 = _S83;
        sum_0.q_0 = _S83;
        b_7 = u32(0);
        for(;;)
        {
            if(b_7 < _S51)
            {
            }
            else
            {
                break;
            }
            var _S84 : Jet_0 = jadd_0(sum_0, jmul_1(stage0_0[_S81 * _S51 + b_7], col_rotation_0[b_7 * _S51 + _S82]));
            var c_0 : u32 = b_7 + u32(1);
            sum_0 = _S84;
            b_7 = c_0;
        }
        stage1_0[lane_0] = jmul_1(sum_0, constant_0(select(scale_0(_S48, _S49, _S81, _S82, scaling_0), 1.0f, _S64 <= 1.00000001954148138e-24f)));
    }
    workgroupBarrier();
    if(_S74)
    {
        var _S85 : u32 = lane_0 / _S51;
        var _S86 : u32 = lane_0 % _S51;
        var _S87 : vec4<f32> = vec4<f32>(0.0f);
        sum_0.g_0 = _S87;
        sum_0.q_0 = _S87;
        b_7 = u32(0);
        for(;;)
        {
            if(b_7 < _S50)
            {
            }
            else
            {
                break;
            }
            var _S88 : Jet_0 = jadd_0(sum_0, jmul_1(stage1_0[b_7 * _S51 + _S86], row_rotation_0[_S85 * _S50 + b_7]));
            var a_11 : u32 = b_7 + u32(1);
            sum_0 = _S88;
            b_7 = a_11;
        }
        stage0_0[lane_0] = sum_0;
    }
    workgroupBarrier();
    if(_S74)
    {
        var _S89 : u32 = lane_0 / _S51;
        var _S90 : u32 = lane_0 % _S51;
        var _S91 : vec4<f32> = vec4<f32>(0.0f);
        sum_0.g_0 = _S91;
        sum_0.q_0 = _S91;
        b_7 = u32(0);
        for(;;)
        {
            if(b_7 < _S51)
            {
            }
            else
            {
                break;
            }
            var _S92 : Jet_0 = jadd_0(sum_0, jmul_1(stage0_0[_S89 * _S51 + b_7], col_rotation_0[_S90 * _S51 + b_7]));
            var b_8 : u32 = b_7 + u32(1);
            sum_0 = _S92;
            b_7 = b_8;
        }
        if(!finite4_0(sum_0.g_0))
        {
            scales_valid_0 = true;
        }
        else
        {
            scales_valid_0 = !finite4_0(sum_0.q_0);
        }
        if(scales_valid_0)
        {
            var _S93 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            sum_0.g_0 = _S91;
            sum_0.q_0 = _S91;
        }
        output_0[_S55 + lane_0].g_0 = sum_0.g_0;
        output_0[_S55 + lane_0].q_0 = sum_0.q_0;
    }
    return;
}
