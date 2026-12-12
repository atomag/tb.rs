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

fn shell_valid_0( s_0 : ptr<function, Shell_std430_0>) -> bool
{
    var _S7 : vec4<u32> = (*s_0).indices_0;
    var _S8 : bool;
    if(((*s_0).indices_0.w) <= u32(3))
    {
        _S8 = (_S7.x) < (params_0.counts_0.z);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = (_S7.z) > u32(0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = (_S7.y) <= (params_0.counts_0.w);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = (_S7.z) <= (params_0.counts_0.w - _S7.y);
    }
    else
    {
        _S8 = false;
    }
    return _S8;
}

fn cartesian_length_0() -> u32
{
    var _S9 : vec2<u32> = vec2<u32>(arrayLength(&cartesian_0), 32);
    return _S9.x;
}

fn spherical_length_0() -> u32
{
    var _S10 : vec2<u32> = vec2<u32>(arrayLength(&spherical_0), 32);
    return _S10.x;
}

fn ncart_0( l_0 : u32) -> u32
{
    return (l_0 + u32(1)) * (l_0 + u32(2)) / u32(2);
}

fn nsph_0( l_1 : u32) -> u32
{
    return u32(2) * l_1 + u32(1);
}

fn pair_valid_0( pair_0 : ptr<function, Pair_std430_0>,  index_0 : u32) -> bool
{
    var _S11 : vec4<u32> = (*pair_0).info_0;
    var _S12 : u32 = (*pair_0).info_0.x;
    var _S13 : bool;
    if(_S12 >= (params_0.counts_0.y))
    {
        _S13 = true;
    }
    else
    {
        _S13 = (_S11.y) >= (params_0.counts_0.y);
    }
    if(_S13)
    {
        return false;
    }
    var _S14 : Shell_std430_0 = shells_0[_S12];
    var _S15 : Shell_std430_0 = shells_0[_S11.y];
    var _S16 : bool = shell_valid_0(&(_S14));
    if(!_S16)
    {
        _S13 = true;
    }
    else
    {
        var _S17 : bool = shell_valid_0(&(_S15));
        _S13 = !_S17;
    }
    if(_S13)
    {
        return false;
    }
    var _S18 : u32 = u32(params_0.values_0.y);
    var _S19 : u32 = u32(params_0.values_0.z);
    if(_S18 == u32(0))
    {
        _S13 = true;
    }
    else
    {
        _S13 = _S19 == u32(0);
    }
    if(_S13)
    {
        _S13 = true;
    }
    else
    {
        var _S20 : u32 = u32(4294967295) / _S18;
        _S13 = index_0 > _S20;
    }
    if(_S13)
    {
        _S13 = true;
    }
    else
    {
        var _S21 : u32 = u32(4294967295) / _S19;
        _S13 = index_0 > _S21;
    }
    if(_S13)
    {
        return false;
    }
    var _S22 : u32 = index_0 * _S18;
    var _S23 : u32 = index_0 * _S19;
    var _S24 : u32 = cartesian_length_0();
    if(_S22 <= _S24)
    {
        var _S25 : u32 = spherical_length_0();
        _S13 = _S23 <= _S25;
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        var _S26 : u32 = u32(19) * ncart_0(_S14.indices_0.w) * ncart_0(_S15.indices_0.w);
        var _S27 : u32 = cartesian_length_0();
        _S13 = _S26 <= (_S27 - _S22);
    }
    else
    {
        _S13 = false;
    }
    if(_S13)
    {
        var _S28 : u32 = u32(19) * nsph_0(_S14.indices_0.w) * nsph_0(_S15.indices_0.w);
        var _S29 : u32 = spherical_length_0();
        _S13 = _S28 <= (_S29 - _S23);
    }
    else
    {
        _S13 = false;
    }
    return _S13;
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

fn axis_moments_0( li_0 : u32,  lj_0 : u32,  r_0 : f32,  ai_0 : f32,  aj_0 : f32,  _S30 : ptr<function, array<vec2<f32>, i32(5)>>)
{
    var _S31 : u32;
    var v_0 : f32;
    var _S32 : f32 = 1.0f / (ai_0 + aj_0);
    var _S33 : f32 = 0.5f * _S32;
    var _S34 : f32 = - r_0 * aj_0 * _S32;
    var _S35 : f32 = r_0 * ai_0 * _S32;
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
        var _S36 : u32 = li_0 + u32(3);
        _S31 = _S36;
        if(a_0 <= _S36)
        {
        }
        else
        {
            break;
        }
        var _S37 : u32 = a_0 - u32(1);
        var v_1 : f32 = _S34 * moments_0[_S37 * u32(6)];
        if(a_0 > u32(1))
        {
            v_0 = v_1 + f32(_S37) * _S33 * moments_0[(a_0 - u32(2)) * u32(6)];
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
        if(b_0 <= (lj_0 + u32(2)))
        {
        }
        else
        {
            break;
        }
        a_0 = u32(0);
        for(;;)
        {
            if(a_0 <= _S31)
            {
            }
            else
            {
                break;
            }
            var _S38 : u32 = a_0 * u32(6) + b_0;
            var v_2 : f32 = _S35 * moments_0[_S38 - u32(1)];
            if(a_0 > u32(0))
            {
                v_0 = v_2 + f32(a_0) * _S33 * moments_0[(a_0 - u32(1)) * u32(6) + b_0 - u32(1)];
            }
            else
            {
                v_0 = v_2;
            }
            var v_3 : f32;
            if(b_0 > u32(1))
            {
                v_3 = v_0 + f32(b_0 - u32(1)) * _S33 * moments_0[_S38 - u32(2)];
            }
            else
            {
                v_3 = v_0;
            }
            moments_0[_S38] = v_3;
            a_0 = a_0 + u32(1);
        }
        b_0 = b_0 + u32(1);
    }
    var _S39 : vec2<f32> = vec2<f32>(0.0f);
    var values_1 : array<vec2<f32>, i32(5)>;
    values_1[i32(0)] = _S39;
    values_1[i32(1)] = _S39;
    values_1[i32(2)] = _S39;
    values_1[i32(3)] = _S39;
    values_1[i32(4)] = _S39;
    var channel_0 : u32 = u32(0);
    for(;;)
    {
        if(channel_0 < u32(5))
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
    (*_S30) = values_1;
    return;
}

fn moment_power_0( channel_1 : u32) -> vec3<u32>
{
    var _S40 : u32 = select(channel_1, channel_1 - u32(9), channel_1 >= u32(10));
    if(_S40 == u32(0))
    {
        return vec3<u32>(u32(0));
    }
    if(_S40 < u32(4))
    {
        var v_4 : vec3<u32> = vec3<u32>(u32(0));
        v_4[_S40 - u32(1)] = u32(1);
        return v_4;
    }
    switch(_S40)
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
    var _S41 : Jet_0;
    _S41.g_0 = g_1;
    _S41.q_0 = q_1;
    return _S41;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_integral_cartesian_main( _S42 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var jp_0 : u32;
    var _S43 : bool;
    var _S44 : u32 = group_0.x + group_0.y * _S42.grid_0.x;
    if(_S44 >= (params_0.counts_0.x))
    {
        return;
    }
    if(!layout_valid_0())
    {
        var _S45 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S46 : Pair_std430_0 = pairs_0[_S44];
    var _S47 : vec4<u32> = _S46.info_0;
    if((_S46.info_0.z) == u32(4294967295))
    {
        return;
    }
    var _S48 : bool = pair_valid_0(&(_S46), _S44);
    if(!_S48)
    {
        var _S49 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S50 : Shell_std430_0 = shells_0[_S47.x];
    var _S51 : Shell_std430_0 = shells_0[_S47.y];
    var _S52 : u32 = _S50.indices_0.w;
    var _S53 : u32 = ncart_0(_S52);
    var _S54 : u32 = _S51.indices_0.w;
    var _S55 : u32 = ncart_0(_S54);
    var _S56 : u32 = _S44 * u32(params_0.values_0.y);
    var element_0 : u32 = lane_0;
    for(;;)
    {
        if(element_0 < (_S55 * _S53))
        {
        }
        else
        {
            break;
        }
        var ch_0 : u32 = u32(0);
        for(;;)
        {
            if(ch_0 < u32(19))
            {
            }
            else
            {
                break;
            }
            var _S57 : vec4<f32> = vec4<f32>(0.0f);
            cartesian_0[_S56 + u32(19) * element_0 + ch_0].g_0 = _S57;
            cartesian_0[_S56 + u32(19) * element_0 + ch_0].q_0 = _S57;
            ch_0 = ch_0 + u32(1);
        }
        var _S58 : vec3<f32> = vec3<f32>(_S46.image_scale_0.xyz);
        var _S59 : vec3<f32> = positions_0[_S51.indices_0.x].xyz - positions_0[_S50.indices_0.x].xyz - params_0.cell0_0.xyz * vec3<f32>(_S58.x) - params_0.cell1_0.xyz * vec3<f32>(_S58.y) - params_0.cell2_0.xyz * vec3<f32>(_S58.z);
        var _S60 : bool;
        if(!finite4_0(vec4<f32>(_S59, params_0.values_0.x)))
        {
            _S60 = true;
        }
        else
        {
            _S60 = (params_0.values_0.x) <= 0.0f;
        }
        if(_S60)
        {
            var _S61 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            element_0 = element_0 + u32(64);
            continue;
        }
        var _S62 : u32 = element_0 % _S55;
        var _S63 : vec3<u32> = powers_0(_S54, _S62);
        var _S64 : u32 = element_0 / _S55;
        var _S65 : vec3<u32> = powers_0(_S52, _S64);
        var _S66 : vec4<f32> = vec4<f32>(0.0f);
        var _S67 : Jet_0 = Jet_0( _S66, _S66 );
        var sums_0 : array<Jet_0, i32(19)>;
        sums_0[i32(0)] = _S67;
        sums_0[i32(1)] = _S67;
        sums_0[i32(2)] = _S67;
        sums_0[i32(3)] = _S67;
        sums_0[i32(4)] = _S67;
        sums_0[i32(5)] = _S67;
        sums_0[i32(6)] = _S67;
        sums_0[i32(7)] = _S67;
        sums_0[i32(8)] = _S67;
        sums_0[i32(9)] = _S67;
        sums_0[i32(10)] = _S67;
        sums_0[i32(11)] = _S67;
        sums_0[i32(12)] = _S67;
        sums_0[i32(13)] = _S67;
        sums_0[i32(14)] = _S67;
        sums_0[i32(15)] = _S67;
        sums_0[i32(16)] = _S67;
        sums_0[i32(17)] = _S67;
        sums_0[i32(18)] = _S67;
        var errors_0 : array<Jet_0, i32(19)>;
        errors_0[i32(0)] = _S67;
        errors_0[i32(1)] = _S67;
        errors_0[i32(2)] = _S67;
        errors_0[i32(3)] = _S67;
        errors_0[i32(4)] = _S67;
        errors_0[i32(5)] = _S67;
        errors_0[i32(6)] = _S67;
        errors_0[i32(7)] = _S67;
        errors_0[i32(8)] = _S67;
        errors_0[i32(9)] = _S67;
        errors_0[i32(10)] = _S67;
        errors_0[i32(11)] = _S67;
        errors_0[i32(12)] = _S67;
        errors_0[i32(13)] = _S67;
        errors_0[i32(14)] = _S67;
        errors_0[i32(15)] = _S67;
        errors_0[i32(16)] = _S67;
        errors_0[i32(17)] = _S67;
        errors_0[i32(18)] = _S67;
        var ip_0 : u32 = u32(0);
        for(;;)
        {
            if(ip_0 < (_S51.indices_0.z))
            {
            }
            else
            {
                break;
            }
            var _S68 : vec4<f32> = primitives_0[_S51.indices_0.y + ip_0];
            jp_0 = u32(0);
            for(;;)
            {
                if(jp_0 < (_S50.indices_0.z))
                {
                }
                else
                {
                    break;
                }
                var _S69 : vec4<f32> = primitives_0[_S50.indices_0.y + jp_0];
                if(!finite4_0(_S68))
                {
                    _S43 = true;
                }
                else
                {
                    _S43 = !finite4_0(_S69);
                }
                var _S70 : bool;
                if(_S43)
                {
                    _S70 = true;
                }
                else
                {
                    _S70 = (_S68.x) <= 0.0f;
                }
                var _S71 : bool;
                if(_S70)
                {
                    _S71 = true;
                }
                else
                {
                    _S71 = (_S69.x) <= 0.0f;
                }
                if(_S71)
                {
                    var _S72 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                    jp_0 = jp_0 + u32(1);
                    continue;
                }
                var _S73 : f32 = _S68.x;
                var _S74 : f32 = _S69.x;
                var _S75 : f32 = _S73 + _S74;
                var _S76 : f32 = _S73 * _S74 / _S75 * dot(_S59, _S59);
                if(_S76 > (params_0.values_0.x))
                {
                    jp_0 = jp_0 + u32(1);
                    continue;
                }
                var _S77 : f32 = 5.56832790374755859f * exp(- _S76) / (_S75 * sqrt(_S75));
                var _S78 : f32 = _S68.y;
                var _S79 : f32 = _S69.y;
                var _S80 : f32 = _S77 * _S78 * _S79;
                var _S81 : vec4<f32> = vec4<f32>(_S77) * vec4<f32>(_S68.z * _S79, _S78 * _S69.z, 0.0f, 0.0f);
                var _S82 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S63.x, _S65.x, _S59.x, _S73, _S74, &(_S82));
                var _S83 : array<vec2<f32>, i32(5)> = _S82;
                var _S84 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S63.y, _S65.y, _S59.y, _S73, _S74, &(_S84));
                var _S85 : array<vec2<f32>, i32(5)> = _S84;
                var _S86 : array<vec2<f32>, i32(5)>;
                axis_moments_0(_S63.z, _S65.z, _S59.z, _S73, _S74, &(_S86));
                var _S87 : array<vec2<f32>, i32(5)> = _S86;
                var ch_1 : u32 = u32(0);
                for(;;)
                {
                    if(ch_1 < u32(19))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S88 : vec3<u32> = moment_power_0(ch_1);
                    var _S89 : bool = ch_1 >= u32(10);
                    var _S90 : u32 = _S88.x;
                    var _S91 : bool;
                    if(_S89)
                    {
                        _S91 = _S90 > u32(0);
                    }
                    else
                    {
                        _S91 = false;
                    }
                    var _S92 : u32 = _S90 + select(u32(0), u32(2), _S91);
                    var _S93 : u32 = _S88.y;
                    var _S94 : bool;
                    if(_S89)
                    {
                        _S94 = _S93 > u32(0);
                    }
                    else
                    {
                        _S94 = false;
                    }
                    var _S95 : u32 = _S93 + select(u32(0), u32(2), _S94);
                    var _S96 : u32 = _S88.z;
                    var _S97 : bool;
                    if(_S89)
                    {
                        _S97 = _S96 > u32(0);
                    }
                    else
                    {
                        _S97 = false;
                    }
                    var _S98 : u32 = _S96 + select(u32(0), u32(2), _S97);
                    var _S99 : f32 = _S83[_S92].x;
                    var _S100 : f32 = _S85[_S95].x;
                    var _S101 : f32 = _S99 * _S100;
                    var _S102 : f32 = _S87[_S98].x;
                    var _S103 : f32 = _S101 * _S102;
                    var _S104 : vec4<f32> = vec4<f32>(_S80) * vec4<f32>(_S103, _S83[_S92].y * _S100 * _S102, _S99 * _S85[_S95].y * _S102, _S101 * _S87[_S98].y) - errors_0[ch_1].g_0;
                    var _S105 : vec4<f32> = sums_0[ch_1].g_0 + _S104;
                    errors_0[ch_1].g_0 = _S105 - sums_0[ch_1].g_0 - _S104;
                    sums_0[ch_1].g_0 = _S105;
                    var _S106 : vec4<f32> = _S81 * vec4<f32>(_S103) - errors_0[ch_1].q_0;
                    var _S107 : vec4<f32> = sums_0[ch_1].q_0 + _S106;
                    errors_0[ch_1].q_0 = _S107 - sums_0[ch_1].q_0 - _S106;
                    sums_0[ch_1].q_0 = _S107;
                    ch_1 = ch_1 + u32(1);
                }
                jp_0 = jp_0 + u32(1);
            }
            ip_0 = ip_0 + u32(1);
        }
        jp_0 = u32(0);
        for(;;)
        {
            if(jp_0 < u32(19))
            {
            }
            else
            {
                break;
            }
            var _S108 : Jet_0 = Jet_x24init_0(sums_0[jp_0].g_0 - errors_0[jp_0].g_0, sums_0[jp_0].q_0 - errors_0[jp_0].q_0);
            if(!finite4_0(_S108.g_0))
            {
                _S43 = true;
            }
            else
            {
                _S43 = !finite4_0(_S108.q_0);
            }
            if(_S43)
            {
                var _S109 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            }
            else
            {
                cartesian_0[_S56 + u32(19) * element_0 + jp_0].g_0 = _S108.g_0;
                cartesian_0[_S56 + u32(19) * element_0 + jp_0].q_0 = _S108.q_0;
            }
            jp_0 = jp_0 + u32(1);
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
fn gxtb_response_integral_spherical_main( _S110 : computeInput_1, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var c_1 : u32;
    var ch_2 : u32;
    var _S111 : bool;
    var _S112 : u32 = group_1.x + group_1.y * _S110.grid_1.x;
    if(_S112 >= (params_0.counts_0.x))
    {
        return;
    }
    if(!layout_valid_0())
    {
        var _S113 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S114 : Pair_std430_0 = pairs_0[_S112];
    var _S115 : vec4<u32> = _S114.info_0;
    if((_S114.info_0.z) == u32(4294967295))
    {
        return;
    }
    var _S116 : bool = pair_valid_0(&(_S114), _S112);
    if(!_S116)
    {
        var _S117 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S118 : u32 = shells_0[_S115.x].indices_0.w;
    var _S119 : u32 = nsph_0(_S118);
    var _S120 : u32 = shells_0[_S115.y].indices_0.w;
    var _S121 : u32 = nsph_0(_S120);
    var _S122 : u32 = _S112 * u32(params_0.values_0.y);
    var _S123 : u32 = _S112 * u32(params_0.values_0.z);
    var element_1 : u32 = lane_1;
    for(;;)
    {
        if(element_1 < (_S119 * _S121))
        {
        }
        else
        {
            break;
        }
        var _S124 : vec4<f32> = vec4<f32>(0.0f);
        var _S125 : Jet_0 = Jet_0( _S124, _S124 );
        var values_2 : array<Jet_0, i32(19)>;
        values_2[i32(0)] = _S125;
        values_2[i32(1)] = _S125;
        values_2[i32(2)] = _S125;
        values_2[i32(3)] = _S125;
        values_2[i32(4)] = _S125;
        values_2[i32(5)] = _S125;
        values_2[i32(6)] = _S125;
        values_2[i32(7)] = _S125;
        values_2[i32(8)] = _S125;
        values_2[i32(9)] = _S125;
        values_2[i32(10)] = _S125;
        values_2[i32(11)] = _S125;
        values_2[i32(12)] = _S125;
        values_2[i32(13)] = _S125;
        values_2[i32(14)] = _S125;
        values_2[i32(15)] = _S125;
        values_2[i32(16)] = _S125;
        values_2[i32(17)] = _S125;
        values_2[i32(18)] = _S125;
        var r_1 : u32 = u32(0);
        for(;;)
        {
            if(r_1 < (ncart_0(_S118)))
            {
            }
            else
            {
                break;
            }
            var _S126 : u32 = element_1 / _S121;
            var _S127 : f32 = transform_0(_S118, _S126, r_1);
            if(_S127 == 0.0f)
            {
                r_1 = r_1 + u32(1);
                continue;
            }
            c_1 = u32(0);
            for(;;)
            {
                var _S128 : u32 = ncart_0(_S120);
                if(c_1 < _S128)
                {
                }
                else
                {
                    break;
                }
                var _S129 : u32 = element_1 % _S121;
                var _S130 : f32 = _S127 * transform_0(_S120, _S129, c_1);
                if(_S130 == 0.0f)
                {
                    c_1 = c_1 + u32(1);
                    continue;
                }
                ch_2 = u32(0);
                for(;;)
                {
                    if(ch_2 < u32(19))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S131 : vec4<f32> = vec4<f32>(_S130);
                    values_2[ch_2].g_0 = values_2[ch_2].g_0 + _S131 * cartesian_0[_S122 + u32(19) * (r_1 * _S128 + c_1) + ch_2].g_0;
                    values_2[ch_2].q_0 = values_2[ch_2].q_0 + _S131 * cartesian_0[_S122 + u32(19) * (r_1 * _S128 + c_1) + ch_2].q_0;
                    ch_2 = ch_2 + u32(1);
                }
                c_1 = c_1 + u32(1);
            }
            r_1 = r_1 + u32(1);
        }
        c_1 = u32(0);
        for(;;)
        {
            if(c_1 < u32(2))
            {
            }
            else
            {
                break;
            }
            var _S132 : u32 = u32(4) + u32(9) * c_1;
            var _S133 : Jet_0 = Jet_x24init_0(values_2[_S132].g_0 + values_2[_S132 + u32(2)].g_0 + values_2[_S132 + u32(5)].g_0, values_2[_S132].q_0 + values_2[_S132 + u32(2)].q_0 + values_2[_S132 + u32(5)].q_0);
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
                var _S134 : vec4<f32> = vec4<f32>(1.5f);
                values_2[_S132 + ch_2].g_0 = values_2[_S132 + ch_2].g_0 * _S134;
                values_2[_S132 + ch_2].q_0 = values_2[_S132 + ch_2].q_0 * _S134;
                if(ch_2 == u32(0))
                {
                    _S111 = true;
                }
                else
                {
                    _S111 = ch_2 == u32(2);
                }
                var _S135 : bool;
                if(_S111)
                {
                    _S135 = true;
                }
                else
                {
                    _S135 = ch_2 == u32(5);
                }
                if(_S135)
                {
                    var _S136 : vec4<f32> = vec4<f32>(0.5f);
                    values_2[_S132 + ch_2].g_0 = values_2[_S132 + ch_2].g_0 - _S136 * _S133.g_0;
                    values_2[_S132 + ch_2].q_0 = values_2[_S132 + ch_2].q_0 - _S136 * _S133.q_0;
                }
                ch_2 = ch_2 + u32(1);
            }
            c_1 = c_1 + u32(1);
        }
        ch_2 = u32(0);
        for(;;)
        {
            if(ch_2 < u32(19))
            {
            }
            else
            {
                break;
            }
            var _S137 : Jet_0 = values_2[ch_2];
            if(!finite4_0(values_2[ch_2].g_0))
            {
                _S111 = true;
            }
            else
            {
                _S111 = !finite4_0(_S137.q_0);
            }
            if(_S111)
            {
                var _S138 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            }
            spherical_0[_S123 + u32(19) * element_1 + ch_2].g_0 = _S137.g_0;
            spherical_0[_S123 + u32(19) * element_1 + ch_2].q_0 = _S137.q_0;
            ch_2 = ch_2 + u32(1);
        }
        element_1 = element_1 + u32(64);
    }
    return;
}
