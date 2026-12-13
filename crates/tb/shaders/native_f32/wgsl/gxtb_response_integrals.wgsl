// Generated from Slang source `gxtb_response_integrals.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) values_0 : vec4<f32>,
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

@binding(4) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

struct Shell_std430_0
{
    @align(16) indices_0 : vec4<u32>,
};

@binding(2) @group(0) var<storage, read> shells_0 : array<Shell_std430_0>;

@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> primitives_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Jet_std430_0
{
    @align(16) g_0 : vec4<f32>,
    @align(16) q_0 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read_write> cartesian_0 : array<Jet_std430_0>;

@binding(6) @group(0) var<storage, read_write> spherical_0 : array<Jet_std430_0>;

var<private> F_TRAFO_0 : array<f32, i32(70)> = array<f32, i32(70)>( 0.0f, -0.79056942462921143f, 0.0f, 2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.87298345565795898f, 0.0f, -0.61237245798110962f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -1.5f, 0.0f, -1.5f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.93649172782897949f, 0.0f, -1.93649172782897949f, 0.0f, 0.0f, 0.0f, 0.79056942462921143f, 0.0f, 0.0f, 0.0f, 0.0f, -2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> D_TRAFO_0 : array<f32, i32(30)> = array<f32, i32(30)>( 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, -0.5f, -0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.86602538824081421f, -0.86602538824081421f, 0.0f, 0.0f, 0.0f, 0.0f );
fn pairs_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S1.x;
}

fn shells_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&shells_0), 16);
    return _S2.x;
}

fn positions_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 16);
    return _S3.x;
}

fn primitives_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&primitives_0), 16);
    return _S4.x;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S5 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S5))) != _S5)));
}

fn layout_valid_0() -> bool
{
    var _S6 : bool;
    if((params_0.counts_0.x) <= (pairs_length_0()))
    {
        _S6 = (params_0.counts_0.y) <= (shells_length_0());
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.counts_0.z) <= (positions_length_0());
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.counts_0.w) <= (primitives_length_0());
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = finite4_0(params_0.values_0);
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.values_0.x) > 0.0f;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.values_0.y) >= 1.0f;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.values_0.z) >= 1.0f;
    }
    else
    {
        _S6 = false;
    }
    return _S6;
}

fn channels_0() -> u32
{
    var _S7 : bool;
    if((params_0.values_0.w) == 1.0f)
    {
        _S7 = true;
    }
    else
    {
        _S7 = (params_0.values_0.w) == 3.0f;
    }
    return select(u32(19), u32(1), _S7);
}

fn integral_element_0( group_0 : vec3<u32>,  grid_0 : vec3<u32>,  lane_0 : u32,  stride_0 : f32) -> vec2<u32>
{
    var _S8 : u32 = group_0.x + group_0.y * grid_0.x;
    var _S9 : bool;
    if((params_0.counts_0.x) == u32(0))
    {
        _S9 = true;
    }
    else
    {
        _S9 = _S8 > u32(67108863);
    }
    if(_S9)
    {
        return vec2<u32>(params_0.counts_0.x, u32(0));
    }
    if(!layout_valid_0())
    {
        var _S10 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return vec2<u32>(params_0.counts_0.x, u32(0));
    }
    var _S11 : u32 = (u32(stride_0) - u32(1)) / channels_0();
    var _S12 : u32 = u32(1) + _S11;
    var _S13 : u32 = _S8 * u32(64) + lane_0;
    var _S14 : u32 = _S13 / _S12;
    var _S15 : u32 = _S13 % _S12;
    return vec2<u32>(_S14, _S15);
}

fn skip_integral_0( flags_0 : u32) -> bool
{
    var _S16 : bool;
    if(flags_0 == u32(4294967295))
    {
        _S16 = true;
    }
    else
    {
        if((params_0.values_0.w) == 1.0f)
        {
            _S16 = ((flags_0 & (u32(1)))) == u32(0);
        }
        else
        {
            _S16 = false;
        }
    }
    if(_S16)
    {
        _S16 = true;
    }
    else
    {
        if((params_0.values_0.w) == 2.0f)
        {
            _S16 = ((flags_0 & (u32(18)))) == u32(0);
        }
        else
        {
            _S16 = false;
        }
    }
    return _S16;
}

fn shell_valid_0( s_0 : ptr<function, Shell_std430_0>) -> bool
{
    var _S17 : vec4<u32> = (*s_0).indices_0;
    var _S18 : bool;
    if(((*s_0).indices_0.w) <= u32(3))
    {
        _S18 = (_S17.x) < (params_0.counts_0.z);
    }
    else
    {
        _S18 = false;
    }
    if(_S18)
    {
        _S18 = (_S17.z) > u32(0);
    }
    else
    {
        _S18 = false;
    }
    if(_S18)
    {
        _S18 = (_S17.y) <= (params_0.counts_0.w);
    }
    else
    {
        _S18 = false;
    }
    if(_S18)
    {
        _S18 = (_S17.z) <= (params_0.counts_0.w - _S17.y);
    }
    else
    {
        _S18 = false;
    }
    return _S18;
}

fn ncart_0( l_0 : u32) -> u32
{
    return (l_0 + u32(1)) * (l_0 + u32(2)) / u32(2);
}

fn nsph_0( l_1 : u32) -> u32
{
    return u32(2) * l_1 + u32(1);
}

fn cartesian_length_0() -> u32
{
    var _S19 : vec2<u32> = vec2<u32>(arrayLength(&cartesian_0), 32);
    return _S19.x;
}

fn spherical_length_0() -> u32
{
    var _S20 : vec2<u32> = vec2<u32>(arrayLength(&spherical_0), 32);
    return _S20.x;
}

fn pair_valid_0( pair_0 : ptr<function, Pair_std430_0>,  index_0 : u32) -> bool
{
    var _S21 : vec4<u32> = (*pair_0).info_0;
    var _S22 : u32 = (*pair_0).info_0.x;
    var _S23 : bool;
    if(_S22 >= (params_0.counts_0.y))
    {
        _S23 = true;
    }
    else
    {
        _S23 = (_S21.y) >= (params_0.counts_0.y);
    }
    if(_S23)
    {
        return false;
    }
    var _S24 : Shell_std430_0 = shells_0[_S22];
    var _S25 : Shell_std430_0 = shells_0[_S21.y];
    var _S26 : bool = shell_valid_0(&(_S24));
    if(!_S26)
    {
        _S23 = true;
    }
    else
    {
        var _S27 : bool = shell_valid_0(&(_S25));
        _S23 = !_S27;
    }
    if(_S23)
    {
        return false;
    }
    var _S28 : u32 = u32(params_0.values_0.y);
    var _S29 : u32 = u32(params_0.values_0.z);
    if(_S28 == u32(0))
    {
        _S23 = true;
    }
    else
    {
        _S23 = _S29 == u32(0);
    }
    if(_S23)
    {
        _S23 = true;
    }
    else
    {
        var _S30 : u32 = u32(4294967295) / _S28;
        _S23 = index_0 > _S30;
    }
    if(_S23)
    {
        _S23 = true;
    }
    else
    {
        var _S31 : u32 = u32(4294967295) / _S29;
        _S23 = index_0 > _S31;
    }
    if(_S23)
    {
        return false;
    }
    var _S32 : u32 = index_0 * _S28;
    var _S33 : u32 = index_0 * _S29;
    var _S34 : u32 = channels_0();
    var _S35 : u32 = _S24.indices_0.w;
    var _S36 : u32 = _S25.indices_0.w;
    var _S37 : u32 = _S34 * ncart_0(_S35) * ncart_0(_S36);
    var _S38 : u32 = _S34 * nsph_0(_S35) * nsph_0(_S36);
    if(_S37 <= _S28)
    {
        _S23 = _S38 <= _S29;
    }
    else
    {
        _S23 = false;
    }
    if(_S23)
    {
        var _S39 : u32 = cartesian_length_0();
        _S23 = _S32 <= _S39;
    }
    else
    {
        _S23 = false;
    }
    if(_S23)
    {
        var _S40 : u32 = spherical_length_0();
        _S23 = _S33 <= _S40;
    }
    else
    {
        _S23 = false;
    }
    if(_S23)
    {
        var _S41 : u32 = cartesian_length_0();
        _S23 = _S37 <= (_S41 - _S32);
    }
    else
    {
        _S23 = false;
    }
    if(_S23)
    {
        var _S42 : u32 = spherical_length_0();
        _S23 = _S38 <= (_S42 - _S33);
    }
    else
    {
        _S23 = false;
    }
    return _S23;
}

fn powers_0( l_2 : u32,  i_0 : u32) -> vec3<u32>
{
    if(l_2 == u32(0))
    {
        return vec3<u32>(u32(0));
    }
    if(l_2 == u32(1))
    {
        if(i_0 == u32(0))
        {
            return vec3<u32>(u32(0), u32(1), u32(0));
        }
        if(i_0 == u32(1))
        {
            return vec3<u32>(u32(0), u32(0), u32(1));
        }
        return vec3<u32>(u32(1), u32(0), u32(0));
    }
    if(l_2 == u32(2))
    {
        switch(i_0)
        {
        case u32(0):
            {
                return vec3<u32>(u32(2), u32(0), u32(0));
            }
        case u32(1):
            {
                return vec3<u32>(u32(0), u32(2), u32(0));
            }
        case u32(2):
            {
                return vec3<u32>(u32(0), u32(0), u32(2));
            }
        case u32(3):
            {
                return vec3<u32>(u32(1), u32(1), u32(0));
            }
        case u32(4):
            {
                return vec3<u32>(u32(1), u32(0), u32(1));
            }
        default :
            {
                return vec3<u32>(u32(0), u32(1), u32(1));
            }
        }
    }
    switch(i_0)
    {
    case u32(0):
        {
            return vec3<u32>(u32(3), u32(0), u32(0));
        }
    case u32(1):
        {
            return vec3<u32>(u32(0), u32(3), u32(0));
        }
    case u32(2):
        {
            return vec3<u32>(u32(0), u32(0), u32(3));
        }
    case u32(3):
        {
            return vec3<u32>(u32(2), u32(1), u32(0));
        }
    case u32(4):
        {
            return vec3<u32>(u32(2), u32(0), u32(1));
        }
    case u32(5):
        {
            return vec3<u32>(u32(1), u32(2), u32(0));
        }
    case u32(6):
        {
            return vec3<u32>(u32(0), u32(2), u32(1));
        }
    case u32(7):
        {
            return vec3<u32>(u32(1), u32(0), u32(2));
        }
    case u32(8):
        {
            return vec3<u32>(u32(0), u32(1), u32(2));
        }
    default :
        {
            return vec3<u32>(u32(1));
        }
    }
}

fn axis_moments_0( li_0 : u32,  lj_0 : u32,  r_0 : f32,  ai_0 : f32,  aj_0 : f32,  order_0 : u32,  _S43 : ptr<function, array<vec2<f32>, i32(5)>>)
{
    var _S44 : u32;
    var v_0 : f32;
    var _S45 : f32 = 1.0f / (ai_0 + aj_0);
    var _S46 : f32 = 0.5f * _S45;
    var _S47 : f32 = - r_0 * aj_0 * _S45;
    var _S48 : f32 = r_0 * ai_0 * _S45;
    var moments_0 : array<f32, i32(42)>;
    moments_0[i32(0)] = 0.0f;
    moments_0[i32(1)] = 0.0f;
    moments_0[i32(2)] = 0.0f;
    moments_0[i32(3)] = 0.0f;
    moments_0[i32(4)] = 0.0f;
    moments_0[i32(5)] = 0.0f;
    moments_0[i32(6)] = 0.0f;
    moments_0[i32(7)] = 0.0f;
    moments_0[i32(8)] = 0.0f;
    moments_0[i32(9)] = 0.0f;
    moments_0[i32(10)] = 0.0f;
    moments_0[i32(11)] = 0.0f;
    moments_0[i32(12)] = 0.0f;
    moments_0[i32(13)] = 0.0f;
    moments_0[i32(14)] = 0.0f;
    moments_0[i32(15)] = 0.0f;
    moments_0[i32(16)] = 0.0f;
    moments_0[i32(17)] = 0.0f;
    moments_0[i32(18)] = 0.0f;
    moments_0[i32(19)] = 0.0f;
    moments_0[i32(20)] = 0.0f;
    moments_0[i32(21)] = 0.0f;
    moments_0[i32(22)] = 0.0f;
    moments_0[i32(23)] = 0.0f;
    moments_0[i32(24)] = 0.0f;
    moments_0[i32(25)] = 0.0f;
    moments_0[i32(26)] = 0.0f;
    moments_0[i32(27)] = 0.0f;
    moments_0[i32(28)] = 0.0f;
    moments_0[i32(29)] = 0.0f;
    moments_0[i32(30)] = 0.0f;
    moments_0[i32(31)] = 0.0f;
    moments_0[i32(32)] = 0.0f;
    moments_0[i32(33)] = 0.0f;
    moments_0[i32(34)] = 0.0f;
    moments_0[i32(35)] = 0.0f;
    moments_0[i32(36)] = 0.0f;
    moments_0[i32(37)] = 0.0f;
    moments_0[i32(38)] = 0.0f;
    moments_0[i32(39)] = 0.0f;
    moments_0[i32(40)] = 0.0f;
    moments_0[i32(41)] = 0.0f;
    moments_0[i32(0)] = 1.0f;
    var a_0 : u32 = u32(1);
    for(;;)
    {
        var _S49 : u32 = li_0 + u32(1) + order_0;
        _S44 = _S49;
        if(a_0 <= _S49)
        {
        }
        else
        {
            break;
        }
        var _S50 : u32 = a_0 - u32(1);
        var v_1 : f32 = _S47 * moments_0[_S50 * u32(6)];
        if(a_0 > u32(1))
        {
            v_0 = v_1 + f32(_S50) * _S46 * moments_0[(a_0 - u32(2)) * u32(6)];
        }
        else
        {
            v_0 = v_1;
        }
        moments_0[a_0 * u32(6)] = v_0;
        a_0 = a_0 + u32(1);
    }
    var b_0 : u32 = u32(1);
    for(;;)
    {
        if(b_0 <= (lj_0 + order_0))
        {
        }
        else
        {
            break;
        }
        a_0 = u32(0);
        for(;;)
        {
            if(a_0 <= _S44)
            {
            }
            else
            {
                break;
            }
            var _S51 : u32 = a_0 * u32(6) + b_0;
            var v_2 : f32 = _S48 * moments_0[_S51 - u32(1)];
            if(a_0 > u32(0))
            {
                v_0 = v_2 + f32(a_0) * _S46 * moments_0[(a_0 - u32(1)) * u32(6) + b_0 - u32(1)];
            }
            else
            {
                v_0 = v_2;
            }
            var v_3 : f32;
            if(b_0 > u32(1))
            {
                v_3 = v_0 + f32(b_0 - u32(1)) * _S46 * moments_0[_S51 - u32(2)];
            }
            else
            {
                v_3 = v_0;
            }
            moments_0[_S51] = v_3;
            a_0 = a_0 + u32(1);
        }
        b_0 = b_0 + u32(1);
    }
    var _S52 : vec2<f32> = vec2<f32>(0.0f);
    var values_1 : array<vec2<f32>, i32(5)>;
    values_1[i32(0)] = _S52;
    values_1[i32(1)] = _S52;
    values_1[i32(2)] = _S52;
    values_1[i32(3)] = _S52;
    values_1[i32(4)] = _S52;
    var channel_0 : u32 = u32(0);
    for(;;)
    {
        if(channel_0 <= (u32(2) * order_0))
        {
        }
        else
        {
            break;
        }
        if(channel_0 <= u32(2))
        {
            a_0 = li_0 + channel_0;
            b_0 = lj_0;
        }
        else
        {
            var b_1 : u32 = lj_0 + (channel_0 - u32(2));
            a_0 = li_0;
            b_0 = b_1;
        }
        var derivative_0 : f32 = 2.0f * ai_0 * moments_0[(a_0 + u32(1)) * u32(6) + b_0];
        if(a_0 > u32(0))
        {
            v_0 = derivative_0 - f32(a_0) * moments_0[(a_0 - u32(1)) * u32(6) + b_0];
        }
        else
        {
            v_0 = derivative_0;
        }
        values_1[channel_0] = vec2<f32>(moments_0[a_0 * u32(6) + b_0], v_0);
        channel_0 = channel_0 + u32(1);
    }
    (*_S43) = values_1;
    return;
}

fn moment_power_0( channel_1 : u32) -> vec3<u32>
{
    var _S53 : u32 = select(channel_1, channel_1 - u32(9), channel_1 >= u32(10));
    if(_S53 == u32(0))
    {
        return vec3<u32>(u32(0));
    }
    if(_S53 < u32(4))
    {
        var v_4 : vec3<u32> = vec3<u32>(u32(0));
        v_4[_S53 - u32(1)] = u32(1);
        return v_4;
    }
    switch(_S53)
    {
    case u32(4):
        {
            return vec3<u32>(u32(2), u32(0), u32(0));
        }
    case u32(5):
        {
            return vec3<u32>(u32(1), u32(1), u32(0));
        }
    case u32(6):
        {
            return vec3<u32>(u32(0), u32(2), u32(0));
        }
    case u32(7):
        {
            return vec3<u32>(u32(1), u32(0), u32(1));
        }
    case u32(8):
        {
            return vec3<u32>(u32(0), u32(1), u32(1));
        }
    default :
        {
            return vec3<u32>(u32(0), u32(0), u32(2));
        }
    }
}

struct Jet_0
{
     g_0 : vec4<f32>,
     q_0 : vec4<f32>,
};

fn Jet_x24init_0( g_1 : vec4<f32>,  q_1 : vec4<f32>) -> Jet_0
{
    var _S54 : Jet_0;
    _S54.g_0 = g_1;
    _S54.q_0 = q_1;
    return _S54;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_integral_cartesian_packed_main( _S55 : computeInput_0, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var _S56 : vec2<u32> = integral_element_0(group_1, _S55.grid_1, lane_1, params_0.values_0.y);
    var _S57 : u32 = _S56.x;
    var _S58 : u32 = _S56.y;
    if(_S57 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S59 : Pair_std430_0 = pairs_0[_S57];
    var _S60 : vec4<u32> = _S59.info_0;
    var _S61 : u32 = _S59.info_0.z;
    if(skip_integral_0(_S61))
    {
        return;
    }
    var _S62 : bool = pair_valid_0(&(_S59), _S57);
    if(!_S62)
    {
        var _S63 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S64 : Shell_std430_0 = shells_0[_S60.x];
    var _S65 : Shell_std430_0 = shells_0[_S60.y];
    var _S66 : u32 = _S64.indices_0.w;
    var _S67 : u32 = _S65.indices_0.w;
    var _S68 : u32 = ncart_0(_S67);
    var _S69 : u32 = channels_0();
    var _S70 : u32 = select(u32(2), u32(0), _S69 == u32(1));
    var _S71 : u32 = _S57 * u32(params_0.values_0.y);
    if(_S58 < (_S68 * ncart_0(_S66)))
    {
        var _S72 : vec3<i32> = _S59.image_scale_0.xyz;
        var _S73 : vec3<f32> = (bitcast<vec3<f32>>((_S72)));
        var r_1 : vec3<f32>;
        if(((_S61 & (u32(32)))) == u32(0))
        {
            var _S74 : vec3<f32> = vec3<f32>(_S72);
            r_1 = positions_0[_S65.indices_0.x].xyz - positions_0[_S64.indices_0.x].xyz - params_0.cell0_0.xyz * vec3<f32>(_S74.x) - params_0.cell1_0.xyz * vec3<f32>(_S74.y) - params_0.cell2_0.xyz * vec3<f32>(_S74.z);
        }
        else
        {
            r_1 = _S73;
        }
        var _S75 : bool;
        if(!finite4_0(vec4<f32>(r_1, params_0.values_0.x)))
        {
            _S75 = true;
        }
        else
        {
            _S75 = (params_0.values_0.x) <= 0.0f;
        }
        var ch_0 : u32;
        if(_S75)
        {
            var _S76 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            ch_0 = u32(0);
            for(;;)
            {
                if(ch_0 < _S69)
                {
                }
                else
                {
                    break;
                }
                var _S77 : vec4<f32> = vec4<f32>(0.0f);
                cartesian_0[_S71 + _S69 * _S58 + ch_0].g_0 = _S77;
                cartesian_0[_S71 + _S69 * _S58 + ch_0].q_0 = _S77;
                ch_0 = ch_0 + u32(1);
            }
            return;
        }
        var _S78 : u32 = _S58 % _S68;
        var _S79 : vec3<u32> = powers_0(_S67, _S78);
        var _S80 : u32 = _S58 / _S68;
        var _S81 : vec3<u32> = powers_0(_S66, _S80);
        var _S82 : vec4<f32> = vec4<f32>(0.0f);
        var _S83 : Jet_0 = Jet_0( _S82, _S82 );
        var sums_0 : array<Jet_0, i32(19)>;
        sums_0[i32(0)] = _S83;
        sums_0[i32(1)] = _S83;
        sums_0[i32(2)] = _S83;
        sums_0[i32(3)] = _S83;
        sums_0[i32(4)] = _S83;
        sums_0[i32(5)] = _S83;
        sums_0[i32(6)] = _S83;
        sums_0[i32(7)] = _S83;
        sums_0[i32(8)] = _S83;
        sums_0[i32(9)] = _S83;
        sums_0[i32(10)] = _S83;
        sums_0[i32(11)] = _S83;
        sums_0[i32(12)] = _S83;
        sums_0[i32(13)] = _S83;
        sums_0[i32(14)] = _S83;
        sums_0[i32(15)] = _S83;
        sums_0[i32(16)] = _S83;
        sums_0[i32(17)] = _S83;
        sums_0[i32(18)] = _S83;
        var errors_0 : array<Jet_0, i32(19)>;
        errors_0[i32(0)] = _S83;
        errors_0[i32(1)] = _S83;
        errors_0[i32(2)] = _S83;
        errors_0[i32(3)] = _S83;
        errors_0[i32(4)] = _S83;
        errors_0[i32(5)] = _S83;
        errors_0[i32(6)] = _S83;
        errors_0[i32(7)] = _S83;
        errors_0[i32(8)] = _S83;
        errors_0[i32(9)] = _S83;
        errors_0[i32(10)] = _S83;
        errors_0[i32(11)] = _S83;
        errors_0[i32(12)] = _S83;
        errors_0[i32(13)] = _S83;
        errors_0[i32(14)] = _S83;
        errors_0[i32(15)] = _S83;
        errors_0[i32(16)] = _S83;
        errors_0[i32(17)] = _S83;
        errors_0[i32(18)] = _S83;
        var ip_0 : u32 = u32(0);
        for(;;)
        {
            if(ip_0 < (_S65.indices_0.z))
            {
            }
            else
            {
                break;
            }
            var _S84 : vec4<f32> = primitives_0[_S65.indices_0.y + ip_0];
            ch_0 = u32(0);
            for(;;)
            {
                if(ch_0 < (_S64.indices_0.z))
                {
                }
                else
                {
                    break;
                }
                var _S85 : vec4<f32> = primitives_0[_S64.indices_0.y + ch_0];
                if(!finite4_0(_S84))
                {
                    _S75 = true;
                }
                else
                {
                    _S75 = !finite4_0(_S85);
                }
                var _S86 : bool;
                if(_S75)
                {
                    _S86 = true;
                }
                else
                {
                    _S86 = (_S84.x) <= 0.0f;
                }
                var _S87 : bool;
                if(_S86)
                {
                    _S87 = true;
                }
                else
                {
                    _S87 = (_S85.x) <= 0.0f;
                }
                if(_S87)
                {
                    var _S88 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                    ch_0 = ch_0 + u32(1);
                    continue;
                }
                var _S89 : f32 = _S84.x;
                var _S90 : f32 = _S85.x;
                var _S91 : f32 = _S89 + _S90;
                var _S92 : f32 = _S89 * _S90 / _S91 * dot(r_1, r_1);
                if(_S92 > (params_0.values_0.x))
                {
                    ch_0 = ch_0 + u32(1);
                    continue;
                }
                var _S93 : f32 = 5.56832790374755859f * exp(- _S92) / (_S91 * sqrt(_S91));
                var _S94 : f32 = _S84.y;
                var _S95 : f32 = _S85.y;
                var _S96 : f32 = _S93 * _S94 * _S95;
                var _S97 : vec4<f32> = vec4<f32>(_S93) * vec4<f32>(_S84.z * _S95, _S94 * _S85.z, 0.0f, 0.0f);
                var _S98 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S79.x, _S81.x, r_1.x, _S89, _S90, _S70, &(_S98));
                var _S99 : array<vec2<f32>, i32(5)> = _S98;
                var _S100 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S79.y, _S81.y, r_1.y, _S89, _S90, _S70, &(_S100));
                var _S101 : array<vec2<f32>, i32(5)> = _S100;
                var _S102 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S79.z, _S81.z, r_1.z, _S89, _S90, _S70, &(_S102));
                var _S103 : array<vec2<f32>, i32(5)> = _S102;
                var ch_1 : u32 = u32(0);
                for(;;)
                {
                    if(ch_1 < _S69)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S104 : vec3<u32> = moment_power_0(ch_1);
                    var _S105 : bool = ch_1 >= u32(10);
                    var _S106 : u32 = _S104.x;
                    var _S107 : bool;
                    if(_S105)
                    {
                        _S107 = _S106 > u32(0);
                    }
                    else
                    {
                        _S107 = false;
                    }
                    var _S108 : u32 = _S106 + select(u32(0), u32(2), _S107);
                    var _S109 : u32 = _S104.y;
                    var _S110 : bool;
                    if(_S105)
                    {
                        _S110 = _S109 > u32(0);
                    }
                    else
                    {
                        _S110 = false;
                    }
                    var _S111 : u32 = _S109 + select(u32(0), u32(2), _S110);
                    var _S112 : u32 = _S104.z;
                    var _S113 : bool;
                    if(_S105)
                    {
                        _S113 = _S112 > u32(0);
                    }
                    else
                    {
                        _S113 = false;
                    }
                    var _S114 : u32 = _S112 + select(u32(0), u32(2), _S113);
                    var _S115 : f32 = _S99[_S108].x;
                    var _S116 : f32 = _S101[_S111].x;
                    var _S117 : f32 = _S115 * _S116;
                    var _S118 : f32 = _S103[_S114].x;
                    var _S119 : f32 = _S117 * _S118;
                    var _S120 : vec4<f32> = vec4<f32>(_S96) * vec4<f32>(_S119, _S99[_S108].y * _S116 * _S118, _S115 * _S101[_S111].y * _S118, _S117 * _S103[_S114].y) - errors_0[ch_1].g_0;
                    var _S121 : vec4<f32> = sums_0[ch_1].g_0 + _S120;
                    errors_0[ch_1].g_0 = _S121 - sums_0[ch_1].g_0 - _S120;
                    sums_0[ch_1].g_0 = _S121;
                    var _S122 : vec4<f32> = _S97 * vec4<f32>(_S119) - errors_0[ch_1].q_0;
                    var _S123 : vec4<f32> = sums_0[ch_1].q_0 + _S122;
                    errors_0[ch_1].q_0 = _S123 - sums_0[ch_1].q_0 - _S122;
                    sums_0[ch_1].q_0 = _S123;
                    ch_1 = ch_1 + u32(1);
                }
                ch_0 = ch_0 + u32(1);
            }
            ip_0 = ip_0 + u32(1);
        }
        ch_0 = u32(0);
        for(;;)
        {
            if(ch_0 < _S69)
            {
            }
            else
            {
                break;
            }
            var _S124 : Jet_0 = Jet_x24init_0(sums_0[ch_0].g_0 - errors_0[ch_0].g_0, sums_0[ch_0].q_0 - errors_0[ch_0].q_0);
            if(!finite4_0(_S124.g_0))
            {
                _S75 = true;
            }
            else
            {
                _S75 = !finite4_0(_S124.q_0);
            }
            if(_S75)
            {
                var _S125 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                cartesian_0[_S71 + _S69 * _S58 + ch_0].g_0 = _S82;
                cartesian_0[_S71 + _S69 * _S58 + ch_0].q_0 = _S82;
            }
            else
            {
                cartesian_0[_S71 + _S69 * _S58 + ch_0].g_0 = _S124.g_0;
                cartesian_0[_S71 + _S69 * _S58 + ch_0].q_0 = _S124.q_0;
            }
            ch_0 = ch_0 + u32(1);
        }
    }
    return;
}

fn transform_0( l_3 : u32,  s_1 : u32,  c_0 : u32) -> f32
{
    if(l_3 < u32(2))
    {
        return select(0.0f, 1.0f, s_1 == c_0);
    }
    if(l_3 == u32(2))
    {
        return D_TRAFO_0[s_1 * u32(6) + c_0];
    }
    return F_TRAFO_0[s_1 * u32(10) + c_0];
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_integral_spherical_packed_main( _S126 : computeInput_1, @builtin(workgroup_id) group_2 : vec3<u32>, @builtin(local_invocation_index) lane_2 : u32)
{
    var c_1 : u32;
    var ch_2 : u32;
    var _S127 : bool;
    var _S128 : vec2<u32> = integral_element_0(group_2, _S126.grid_2, lane_2, params_0.values_0.z);
    var _S129 : u32 = _S128.x;
    var _S130 : u32 = _S128.y;
    if(_S129 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S131 : Pair_std430_0 = pairs_0[_S129];
    var _S132 : vec4<u32> = _S131.info_0;
    if(skip_integral_0(_S131.info_0.z))
    {
        return;
    }
    var _S133 : bool = pair_valid_0(&(_S131), _S129);
    if(!_S133)
    {
        var _S134 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S135 : u32 = shells_0[_S132.x].indices_0.w;
    var _S136 : u32 = shells_0[_S132.y].indices_0.w;
    var _S137 : u32 = nsph_0(_S136);
    var _S138 : u32 = channels_0();
    var _S139 : u32 = _S129 * u32(params_0.values_0.y);
    var _S140 : u32 = _S129 * u32(params_0.values_0.z);
    if(_S130 < (nsph_0(_S135) * _S137))
    {
        var _S141 : vec4<f32> = vec4<f32>(0.0f);
        var _S142 : Jet_0 = Jet_0( _S141, _S141 );
        var values_2 : array<Jet_0, i32(19)>;
        values_2[i32(0)] = _S142;
        values_2[i32(1)] = _S142;
        values_2[i32(2)] = _S142;
        values_2[i32(3)] = _S142;
        values_2[i32(4)] = _S142;
        values_2[i32(5)] = _S142;
        values_2[i32(6)] = _S142;
        values_2[i32(7)] = _S142;
        values_2[i32(8)] = _S142;
        values_2[i32(9)] = _S142;
        values_2[i32(10)] = _S142;
        values_2[i32(11)] = _S142;
        values_2[i32(12)] = _S142;
        values_2[i32(13)] = _S142;
        values_2[i32(14)] = _S142;
        values_2[i32(15)] = _S142;
        values_2[i32(16)] = _S142;
        values_2[i32(17)] = _S142;
        values_2[i32(18)] = _S142;
        var r_2 : u32 = u32(0);
        for(;;)
        {
            if(r_2 < (ncart_0(_S135)))
            {
            }
            else
            {
                break;
            }
            var _S143 : u32 = _S130 / _S137;
            var _S144 : f32 = transform_0(_S135, _S143, r_2);
            if(_S144 == 0.0f)
            {
                r_2 = r_2 + u32(1);
                continue;
            }
            c_1 = u32(0);
            for(;;)
            {
                var _S145 : u32 = ncart_0(_S136);
                if(c_1 < _S145)
                {
                }
                else
                {
                    break;
                }
                var _S146 : u32 = _S130 % _S137;
                var _S147 : f32 = _S144 * transform_0(_S136, _S146, c_1);
                if(_S147 == 0.0f)
                {
                    c_1 = c_1 + u32(1);
                    continue;
                }
                ch_2 = u32(0);
                for(;;)
                {
                    if(ch_2 < _S138)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S148 : vec4<f32> = vec4<f32>(_S147);
                    values_2[ch_2].g_0 = values_2[ch_2].g_0 + _S148 * cartesian_0[_S139 + _S138 * (r_2 * _S145 + c_1) + ch_2].g_0;
                    values_2[ch_2].q_0 = values_2[ch_2].q_0 + _S148 * cartesian_0[_S139 + _S138 * (r_2 * _S145 + c_1) + ch_2].q_0;
                    ch_2 = ch_2 + u32(1);
                }
                c_1 = c_1 + u32(1);
            }
            r_2 = r_2 + u32(1);
        }
        c_1 = u32(0);
        for(;;)
        {
            if(c_1 < u32(2))
            {
                _S127 = _S138 == u32(19);
            }
            else
            {
                _S127 = false;
            }
            if(_S127)
            {
            }
            else
            {
                break;
            }
            var _S149 : u32 = u32(4) + u32(9) * c_1;
            var _S150 : Jet_0 = Jet_x24init_0(values_2[_S149].g_0 + values_2[_S149 + u32(2)].g_0 + values_2[_S149 + u32(5)].g_0, values_2[_S149].q_0 + values_2[_S149 + u32(2)].q_0 + values_2[_S149 + u32(5)].q_0);
            ch_2 = u32(0);
            for(;;)
            {
                if(ch_2 < u32(6))
                {
                }
                else
                {
                    break;
                }
                var _S151 : vec4<f32> = vec4<f32>(1.5f);
                values_2[_S149 + ch_2].g_0 = values_2[_S149 + ch_2].g_0 * _S151;
                values_2[_S149 + ch_2].q_0 = values_2[_S149 + ch_2].q_0 * _S151;
                var _S152 : bool;
                if(ch_2 == u32(0))
                {
                    _S152 = true;
                }
                else
                {
                    _S152 = ch_2 == u32(2);
                }
                var _S153 : bool;
                if(_S152)
                {
                    _S153 = true;
                }
                else
                {
                    _S153 = ch_2 == u32(5);
                }
                if(_S153)
                {
                    var _S154 : vec4<f32> = vec4<f32>(0.5f);
                    values_2[_S149 + ch_2].g_0 = values_2[_S149 + ch_2].g_0 - _S154 * _S150.g_0;
                    values_2[_S149 + ch_2].q_0 = values_2[_S149 + ch_2].q_0 - _S154 * _S150.q_0;
                }
                ch_2 = ch_2 + u32(1);
            }
            c_1 = c_1 + u32(1);
        }
        ch_2 = u32(0);
        for(;;)
        {
            if(ch_2 < _S138)
            {
            }
            else
            {
                break;
            }
            var _S155 : Jet_0 = values_2[ch_2];
            if(!finite4_0(values_2[ch_2].g_0))
            {
                _S127 = true;
            }
            else
            {
                _S127 = !finite4_0(_S155.q_0);
            }
            if(_S127)
            {
                var _S156 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            }
            spherical_0[_S140 + _S138 * _S130 + ch_2].g_0 = _S155.g_0;
            spherical_0[_S140 + _S138 * _S130 + ch_2].q_0 = _S155.q_0;
            ch_2 = ch_2 + u32(1);
        }
    }
    return;
}
