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

fn skip_integral_0( flags_0 : u32) -> bool
{
    var _S7 : bool;
    if(flags_0 == u32(4294967295))
    {
        _S7 = true;
    }
    else
    {
        if((params_0.values_0.w) == 1.0f)
        {
            _S7 = ((flags_0 & (u32(1)))) == u32(0);
        }
        else
        {
            _S7 = false;
        }
    }
    if(_S7)
    {
        _S7 = true;
    }
    else
    {
        if((params_0.values_0.w) == 2.0f)
        {
            _S7 = ((flags_0 & (u32(18)))) == u32(0);
        }
        else
        {
            _S7 = false;
        }
    }
    return _S7;
}

fn shell_valid_0( s_0 : ptr<function, Shell_std430_0>) -> bool
{
    var _S8 : vec4<u32> = (*s_0).indices_0;
    var _S9 : bool;
    if(((*s_0).indices_0.w) <= u32(3))
    {
        _S9 = (_S8.x) < (params_0.counts_0.z);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (_S8.z) > u32(0);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (_S8.y) <= (params_0.counts_0.w);
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (_S8.z) <= (params_0.counts_0.w - _S8.y);
    }
    else
    {
        _S9 = false;
    }
    return _S9;
}

fn channels_0() -> u32
{
    var _S10 : bool;
    if((params_0.values_0.w) == 1.0f)
    {
        _S10 = true;
    }
    else
    {
        _S10 = (params_0.values_0.w) == 3.0f;
    }
    return select(u32(19), u32(1), _S10);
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
    var _S11 : vec2<u32> = vec2<u32>(arrayLength(&cartesian_0), 32);
    return _S11.x;
}

fn spherical_length_0() -> u32
{
    var _S12 : vec2<u32> = vec2<u32>(arrayLength(&spherical_0), 32);
    return _S12.x;
}

fn pair_valid_0( pair_0 : ptr<function, Pair_std430_0>,  index_0 : u32) -> bool
{
    var _S13 : vec4<u32> = (*pair_0).info_0;
    var _S14 : u32 = (*pair_0).info_0.x;
    var _S15 : bool;
    if(_S14 >= (params_0.counts_0.y))
    {
        _S15 = true;
    }
    else
    {
        _S15 = (_S13.y) >= (params_0.counts_0.y);
    }
    if(_S15)
    {
        return false;
    }
    var _S16 : Shell_std430_0 = shells_0[_S14];
    var _S17 : Shell_std430_0 = shells_0[_S13.y];
    var _S18 : bool = shell_valid_0(&(_S16));
    if(!_S18)
    {
        _S15 = true;
    }
    else
    {
        var _S19 : bool = shell_valid_0(&(_S17));
        _S15 = !_S19;
    }
    if(_S15)
    {
        return false;
    }
    var _S20 : u32 = u32(params_0.values_0.y);
    var _S21 : u32 = u32(params_0.values_0.z);
    if(_S20 == u32(0))
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S21 == u32(0);
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S22 : u32 = u32(4294967295) / _S20;
        _S15 = index_0 > _S22;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S23 : u32 = u32(4294967295) / _S21;
        _S15 = index_0 > _S23;
    }
    if(_S15)
    {
        return false;
    }
    var _S24 : u32 = index_0 * _S20;
    var _S25 : u32 = index_0 * _S21;
    var _S26 : u32 = channels_0();
    var _S27 : u32 = _S16.indices_0.w;
    var _S28 : u32 = _S17.indices_0.w;
    var _S29 : u32 = _S26 * ncart_0(_S27) * ncart_0(_S28);
    var _S30 : u32 = _S26 * nsph_0(_S27) * nsph_0(_S28);
    if(_S29 <= _S20)
    {
        _S15 = _S30 <= _S21;
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        var _S31 : u32 = cartesian_length_0();
        _S15 = _S24 <= _S31;
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        var _S32 : u32 = spherical_length_0();
        _S15 = _S25 <= _S32;
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        var _S33 : u32 = cartesian_length_0();
        _S15 = _S29 <= (_S33 - _S24);
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        var _S34 : u32 = spherical_length_0();
        _S15 = _S30 <= (_S34 - _S25);
    }
    else
    {
        _S15 = false;
    }
    return _S15;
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

fn axis_moments_0( li_0 : u32,  lj_0 : u32,  r_0 : f32,  ai_0 : f32,  aj_0 : f32,  order_0 : u32,  _S35 : ptr<function, array<vec2<f32>, i32(5)>>)
{
    var _S36 : u32;
    var v_0 : f32;
    var _S37 : f32 = 1.0f / (ai_0 + aj_0);
    var _S38 : f32 = 0.5f * _S37;
    var _S39 : f32 = - r_0 * aj_0 * _S37;
    var _S40 : f32 = r_0 * ai_0 * _S37;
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
        var _S41 : u32 = li_0 + u32(1) + order_0;
        _S36 = _S41;
        if(a_0 <= _S41)
        {
        }
        else
        {
            break;
        }
        var _S42 : u32 = a_0 - u32(1);
        var v_1 : f32 = _S39 * moments_0[_S42 * u32(6)];
        if(a_0 > u32(1))
        {
            v_0 = v_1 + f32(_S42) * _S38 * moments_0[(a_0 - u32(2)) * u32(6)];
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
            if(a_0 <= _S36)
            {
            }
            else
            {
                break;
            }
            var _S43 : u32 = a_0 * u32(6) + b_0;
            var v_2 : f32 = _S40 * moments_0[_S43 - u32(1)];
            if(a_0 > u32(0))
            {
                v_0 = v_2 + f32(a_0) * _S38 * moments_0[(a_0 - u32(1)) * u32(6) + b_0 - u32(1)];
            }
            else
            {
                v_0 = v_2;
            }
            var v_3 : f32;
            if(b_0 > u32(1))
            {
                v_3 = v_0 + f32(b_0 - u32(1)) * _S38 * moments_0[_S43 - u32(2)];
            }
            else
            {
                v_3 = v_0;
            }
            moments_0[_S43] = v_3;
            a_0 = a_0 + u32(1);
        }
        b_0 = b_0 + u32(1);
    }
    var _S44 : vec2<f32> = vec2<f32>(0.0f);
    var values_1 : array<vec2<f32>, i32(5)>;
    values_1[i32(0)] = _S44;
    values_1[i32(1)] = _S44;
    values_1[i32(2)] = _S44;
    values_1[i32(3)] = _S44;
    values_1[i32(4)] = _S44;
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
    (*_S35) = values_1;
    return;
}

fn moment_power_0( channel_1 : u32) -> vec3<u32>
{
    var _S45 : u32 = select(channel_1, channel_1 - u32(9), channel_1 >= u32(10));
    if(_S45 == u32(0))
    {
        return vec3<u32>(u32(0));
    }
    if(_S45 < u32(4))
    {
        var v_4 : vec3<u32> = vec3<u32>(u32(0));
        v_4[_S45 - u32(1)] = u32(1);
        return v_4;
    }
    switch(_S45)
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
    var _S46 : Jet_0;
    _S46.g_0 = g_1;
    _S46.q_0 = q_1;
    return _S46;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_integral_cartesian_main( _S47 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S48 : bool;
    var _S49 : u32 = group_0.x + group_0.y * _S47.grid_0.x;
    if(_S49 >= (params_0.counts_0.x))
    {
        return;
    }
    if(!layout_valid_0())
    {
        var _S50 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S51 : Pair_std430_0 = pairs_0[_S49];
    var _S52 : vec4<u32> = _S51.info_0;
    var _S53 : u32 = _S51.info_0.z;
    if(skip_integral_0(_S53))
    {
        return;
    }
    var _S54 : bool = pair_valid_0(&(_S51), _S49);
    if(!_S54)
    {
        var _S55 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S56 : Shell_std430_0 = shells_0[_S52.x];
    var _S57 : Shell_std430_0 = shells_0[_S52.y];
    var _S58 : u32 = _S56.indices_0.w;
    var _S59 : u32 = ncart_0(_S58);
    var _S60 : u32 = _S57.indices_0.w;
    var _S61 : u32 = ncart_0(_S60);
    var _S62 : u32 = channels_0();
    var _S63 : u32 = select(u32(2), u32(0), _S62 == u32(1));
    var _S64 : u32 = _S49 * u32(params_0.values_0.y);
    var element_0 : u32 = lane_0;
    for(;;)
    {
        if(element_0 < (_S61 * _S59))
        {
        }
        else
        {
            break;
        }
        var _S65 : vec3<i32> = _S51.image_scale_0.xyz;
        var _S66 : vec3<f32> = (bitcast<vec3<f32>>((_S65)));
        var r_1 : vec3<f32>;
        if(((_S53 & (u32(32)))) == u32(0))
        {
            var _S67 : vec3<f32> = vec3<f32>(_S65);
            r_1 = positions_0[_S57.indices_0.x].xyz - positions_0[_S56.indices_0.x].xyz - params_0.cell0_0.xyz * vec3<f32>(_S67.x) - params_0.cell1_0.xyz * vec3<f32>(_S67.y) - params_0.cell2_0.xyz * vec3<f32>(_S67.z);
        }
        else
        {
            r_1 = _S66;
        }
        var _S68 : bool;
        if(!finite4_0(vec4<f32>(r_1, params_0.values_0.x)))
        {
            _S68 = true;
        }
        else
        {
            _S68 = (params_0.values_0.x) <= 0.0f;
        }
        var ch_0 : u32;
        if(_S68)
        {
            var _S69 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            ch_0 = u32(0);
            for(;;)
            {
                if(ch_0 < _S62)
                {
                }
                else
                {
                    break;
                }
                var _S70 : vec4<f32> = vec4<f32>(0.0f);
                cartesian_0[_S64 + _S62 * element_0 + ch_0].g_0 = _S70;
                cartesian_0[_S64 + _S62 * element_0 + ch_0].q_0 = _S70;
                ch_0 = ch_0 + u32(1);
            }
            element_0 = element_0 + u32(64);
            continue;
        }
        var _S71 : u32 = element_0 % _S61;
        var _S72 : vec3<u32> = powers_0(_S60, _S71);
        var _S73 : u32 = element_0 / _S61;
        var _S74 : vec3<u32> = powers_0(_S58, _S73);
        var _S75 : vec4<f32> = vec4<f32>(0.0f);
        var _S76 : Jet_0 = Jet_0( _S75, _S75 );
        var sums_0 : array<Jet_0, i32(19)>;
        sums_0[i32(0)] = _S76;
        sums_0[i32(1)] = _S76;
        sums_0[i32(2)] = _S76;
        sums_0[i32(3)] = _S76;
        sums_0[i32(4)] = _S76;
        sums_0[i32(5)] = _S76;
        sums_0[i32(6)] = _S76;
        sums_0[i32(7)] = _S76;
        sums_0[i32(8)] = _S76;
        sums_0[i32(9)] = _S76;
        sums_0[i32(10)] = _S76;
        sums_0[i32(11)] = _S76;
        sums_0[i32(12)] = _S76;
        sums_0[i32(13)] = _S76;
        sums_0[i32(14)] = _S76;
        sums_0[i32(15)] = _S76;
        sums_0[i32(16)] = _S76;
        sums_0[i32(17)] = _S76;
        sums_0[i32(18)] = _S76;
        var errors_0 : array<Jet_0, i32(19)>;
        errors_0[i32(0)] = _S76;
        errors_0[i32(1)] = _S76;
        errors_0[i32(2)] = _S76;
        errors_0[i32(3)] = _S76;
        errors_0[i32(4)] = _S76;
        errors_0[i32(5)] = _S76;
        errors_0[i32(6)] = _S76;
        errors_0[i32(7)] = _S76;
        errors_0[i32(8)] = _S76;
        errors_0[i32(9)] = _S76;
        errors_0[i32(10)] = _S76;
        errors_0[i32(11)] = _S76;
        errors_0[i32(12)] = _S76;
        errors_0[i32(13)] = _S76;
        errors_0[i32(14)] = _S76;
        errors_0[i32(15)] = _S76;
        errors_0[i32(16)] = _S76;
        errors_0[i32(17)] = _S76;
        errors_0[i32(18)] = _S76;
        var ip_0 : u32 = u32(0);
        for(;;)
        {
            if(ip_0 < (_S57.indices_0.z))
            {
            }
            else
            {
                break;
            }
            var _S77 : vec4<f32> = primitives_0[_S57.indices_0.y + ip_0];
            ch_0 = u32(0);
            for(;;)
            {
                if(ch_0 < (_S56.indices_0.z))
                {
                }
                else
                {
                    break;
                }
                var _S78 : vec4<f32> = primitives_0[_S56.indices_0.y + ch_0];
                if(!finite4_0(_S77))
                {
                    _S48 = true;
                }
                else
                {
                    _S48 = !finite4_0(_S78);
                }
                var _S79 : bool;
                if(_S48)
                {
                    _S79 = true;
                }
                else
                {
                    _S79 = (_S77.x) <= 0.0f;
                }
                var _S80 : bool;
                if(_S79)
                {
                    _S80 = true;
                }
                else
                {
                    _S80 = (_S78.x) <= 0.0f;
                }
                if(_S80)
                {
                    var _S81 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                    ch_0 = ch_0 + u32(1);
                    continue;
                }
                var _S82 : f32 = _S77.x;
                var _S83 : f32 = _S78.x;
                var _S84 : f32 = _S82 + _S83;
                var _S85 : f32 = _S82 * _S83 / _S84 * dot(r_1, r_1);
                if(_S85 > (params_0.values_0.x))
                {
                    ch_0 = ch_0 + u32(1);
                    continue;
                }
                var _S86 : f32 = 5.56832790374755859f * exp(- _S85) / (_S84 * sqrt(_S84));
                var _S87 : f32 = _S77.y;
                var _S88 : f32 = _S78.y;
                var _S89 : f32 = _S86 * _S87 * _S88;
                var _S90 : vec4<f32> = vec4<f32>(_S86) * vec4<f32>(_S77.z * _S88, _S87 * _S78.z, 0.0f, 0.0f);
                var _S91 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S72.x, _S74.x, r_1.x, _S82, _S83, _S63, &(_S91));
                var _S92 : array<vec2<f32>, i32(5)> = _S91;
                var _S93 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S72.y, _S74.y, r_1.y, _S82, _S83, _S63, &(_S93));
                var _S94 : array<vec2<f32>, i32(5)> = _S93;
                var _S95 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S72.z, _S74.z, r_1.z, _S82, _S83, _S63, &(_S95));
                var _S96 : array<vec2<f32>, i32(5)> = _S95;
                var ch_1 : u32 = u32(0);
                for(;;)
                {
                    if(ch_1 < _S62)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S97 : vec3<u32> = moment_power_0(ch_1);
                    var _S98 : bool = ch_1 >= u32(10);
                    var _S99 : u32 = _S97.x;
                    var _S100 : bool;
                    if(_S98)
                    {
                        _S100 = _S99 > u32(0);
                    }
                    else
                    {
                        _S100 = false;
                    }
                    var _S101 : u32 = _S99 + select(u32(0), u32(2), _S100);
                    var _S102 : u32 = _S97.y;
                    var _S103 : bool;
                    if(_S98)
                    {
                        _S103 = _S102 > u32(0);
                    }
                    else
                    {
                        _S103 = false;
                    }
                    var _S104 : u32 = _S102 + select(u32(0), u32(2), _S103);
                    var _S105 : u32 = _S97.z;
                    var _S106 : bool;
                    if(_S98)
                    {
                        _S106 = _S105 > u32(0);
                    }
                    else
                    {
                        _S106 = false;
                    }
                    var _S107 : u32 = _S105 + select(u32(0), u32(2), _S106);
                    var _S108 : f32 = _S92[_S101].x;
                    var _S109 : f32 = _S94[_S104].x;
                    var _S110 : f32 = _S108 * _S109;
                    var _S111 : f32 = _S96[_S107].x;
                    var _S112 : f32 = _S110 * _S111;
                    var _S113 : vec4<f32> = vec4<f32>(_S89) * vec4<f32>(_S112, _S92[_S101].y * _S109 * _S111, _S108 * _S94[_S104].y * _S111, _S110 * _S96[_S107].y) - errors_0[ch_1].g_0;
                    var _S114 : vec4<f32> = sums_0[ch_1].g_0 + _S113;
                    errors_0[ch_1].g_0 = _S114 - sums_0[ch_1].g_0 - _S113;
                    sums_0[ch_1].g_0 = _S114;
                    var _S115 : vec4<f32> = _S90 * vec4<f32>(_S112) - errors_0[ch_1].q_0;
                    var _S116 : vec4<f32> = sums_0[ch_1].q_0 + _S115;
                    errors_0[ch_1].q_0 = _S116 - sums_0[ch_1].q_0 - _S115;
                    sums_0[ch_1].q_0 = _S116;
                    ch_1 = ch_1 + u32(1);
                }
                ch_0 = ch_0 + u32(1);
            }
            ip_0 = ip_0 + u32(1);
        }
        ch_0 = u32(0);
        for(;;)
        {
            if(ch_0 < _S62)
            {
            }
            else
            {
                break;
            }
            var _S117 : Jet_0 = Jet_x24init_0(sums_0[ch_0].g_0 - errors_0[ch_0].g_0, sums_0[ch_0].q_0 - errors_0[ch_0].q_0);
            if(!finite4_0(_S117.g_0))
            {
                _S48 = true;
            }
            else
            {
                _S48 = !finite4_0(_S117.q_0);
            }
            if(_S48)
            {
                var _S118 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                cartesian_0[_S64 + _S62 * element_0 + ch_0].g_0 = _S75;
                cartesian_0[_S64 + _S62 * element_0 + ch_0].q_0 = _S75;
            }
            else
            {
                cartesian_0[_S64 + _S62 * element_0 + ch_0].g_0 = _S117.g_0;
                cartesian_0[_S64 + _S62 * element_0 + ch_0].q_0 = _S117.q_0;
            }
            ch_0 = ch_0 + u32(1);
        }
        element_0 = element_0 + u32(64);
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
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_integral_spherical_main( _S119 : computeInput_1, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var c_1 : u32;
    var ch_2 : u32;
    var _S120 : bool;
    var _S121 : u32 = group_1.x + group_1.y * _S119.grid_1.x;
    if(_S121 >= (params_0.counts_0.x))
    {
        return;
    }
    if(!layout_valid_0())
    {
        var _S122 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S123 : Pair_std430_0 = pairs_0[_S121];
    var _S124 : vec4<u32> = _S123.info_0;
    if(skip_integral_0(_S123.info_0.z))
    {
        return;
    }
    var _S125 : bool = pair_valid_0(&(_S123), _S121);
    if(!_S125)
    {
        var _S126 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S127 : u32 = shells_0[_S124.x].indices_0.w;
    var _S128 : u32 = nsph_0(_S127);
    var _S129 : u32 = shells_0[_S124.y].indices_0.w;
    var _S130 : u32 = nsph_0(_S129);
    var _S131 : u32 = channels_0();
    var _S132 : u32 = _S121 * u32(params_0.values_0.y);
    var _S133 : u32 = _S121 * u32(params_0.values_0.z);
    var element_1 : u32 = lane_1;
    for(;;)
    {
        if(element_1 < (_S128 * _S130))
        {
        }
        else
        {
            break;
        }
        var _S134 : vec4<f32> = vec4<f32>(0.0f);
        var _S135 : Jet_0 = Jet_0( _S134, _S134 );
        var values_2 : array<Jet_0, i32(19)>;
        values_2[i32(0)] = _S135;
        values_2[i32(1)] = _S135;
        values_2[i32(2)] = _S135;
        values_2[i32(3)] = _S135;
        values_2[i32(4)] = _S135;
        values_2[i32(5)] = _S135;
        values_2[i32(6)] = _S135;
        values_2[i32(7)] = _S135;
        values_2[i32(8)] = _S135;
        values_2[i32(9)] = _S135;
        values_2[i32(10)] = _S135;
        values_2[i32(11)] = _S135;
        values_2[i32(12)] = _S135;
        values_2[i32(13)] = _S135;
        values_2[i32(14)] = _S135;
        values_2[i32(15)] = _S135;
        values_2[i32(16)] = _S135;
        values_2[i32(17)] = _S135;
        values_2[i32(18)] = _S135;
        var r_2 : u32 = u32(0);
        for(;;)
        {
            if(r_2 < (ncart_0(_S127)))
            {
            }
            else
            {
                break;
            }
            var _S136 : u32 = element_1 / _S130;
            var _S137 : f32 = transform_0(_S127, _S136, r_2);
            if(_S137 == 0.0f)
            {
                r_2 = r_2 + u32(1);
                continue;
            }
            c_1 = u32(0);
            for(;;)
            {
                var _S138 : u32 = ncart_0(_S129);
                if(c_1 < _S138)
                {
                }
                else
                {
                    break;
                }
                var _S139 : u32 = element_1 % _S130;
                var _S140 : f32 = _S137 * transform_0(_S129, _S139, c_1);
                if(_S140 == 0.0f)
                {
                    c_1 = c_1 + u32(1);
                    continue;
                }
                ch_2 = u32(0);
                for(;;)
                {
                    if(ch_2 < _S131)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S141 : vec4<f32> = vec4<f32>(_S140);
                    values_2[ch_2].g_0 = values_2[ch_2].g_0 + _S141 * cartesian_0[_S132 + _S131 * (r_2 * _S138 + c_1) + ch_2].g_0;
                    values_2[ch_2].q_0 = values_2[ch_2].q_0 + _S141 * cartesian_0[_S132 + _S131 * (r_2 * _S138 + c_1) + ch_2].q_0;
                    ch_2 = ch_2 + u32(1);
                }
                c_1 = c_1 + u32(1);
            }
            r_2 = r_2 + u32(1);
        }
        c_1 = u32(0);
        for(;;)
        {
            var _S142 : bool;
            if(c_1 < u32(2))
            {
                _S142 = _S131 == u32(19);
            }
            else
            {
                _S142 = false;
            }
            if(_S142)
            {
            }
            else
            {
                break;
            }
            var _S143 : u32 = u32(4) + u32(9) * c_1;
            var _S144 : Jet_0 = Jet_x24init_0(values_2[_S143].g_0 + values_2[_S143 + u32(2)].g_0 + values_2[_S143 + u32(5)].g_0, values_2[_S143].q_0 + values_2[_S143 + u32(2)].q_0 + values_2[_S143 + u32(5)].q_0);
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
                var _S145 : vec4<f32> = vec4<f32>(1.5f);
                values_2[_S143 + ch_2].g_0 = values_2[_S143 + ch_2].g_0 * _S145;
                values_2[_S143 + ch_2].q_0 = values_2[_S143 + ch_2].q_0 * _S145;
                if(ch_2 == u32(0))
                {
                    _S120 = true;
                }
                else
                {
                    _S120 = ch_2 == u32(2);
                }
                var _S146 : bool;
                if(_S120)
                {
                    _S146 = true;
                }
                else
                {
                    _S146 = ch_2 == u32(5);
                }
                if(_S146)
                {
                    var _S147 : vec4<f32> = vec4<f32>(0.5f);
                    values_2[_S143 + ch_2].g_0 = values_2[_S143 + ch_2].g_0 - _S147 * _S144.g_0;
                    values_2[_S143 + ch_2].q_0 = values_2[_S143 + ch_2].q_0 - _S147 * _S144.q_0;
                }
                ch_2 = ch_2 + u32(1);
            }
            c_1 = c_1 + u32(1);
        }
        ch_2 = u32(0);
        for(;;)
        {
            if(ch_2 < _S131)
            {
            }
            else
            {
                break;
            }
            var _S148 : Jet_0 = values_2[ch_2];
            if(!finite4_0(values_2[ch_2].g_0))
            {
                _S120 = true;
            }
            else
            {
                _S120 = !finite4_0(_S148.q_0);
            }
            if(_S120)
            {
                var _S149 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            }
            spherical_0[_S133 + _S131 * element_1 + ch_2].g_0 = _S148.g_0;
            spherical_0[_S133 + _S131 * element_1 + ch_2].q_0 = _S148.q_0;
            ch_2 = ch_2 + u32(1);
        }
        element_1 = element_1 + u32(64);
    }
    return;
}
