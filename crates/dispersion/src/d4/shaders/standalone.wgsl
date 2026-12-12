// Generated from Slang source `d4/shaders/standalone.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Config_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) cutoffs_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> config_0 : Config_std140_0;
struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read_write> atoms_0 : array<Atom_std430_0>;

@binding(6) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> metadata_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read> charges_0 : array<f32>;

struct Response_std430_0
{
    @align(16) gi_0 : vec4<f32>,
    @align(16) gj_0 : vec4<f32>,
    @align(16) gk_0 : vec4<f32>,
    @align(16) sigma0_0 : vec4<f32>,
    @align(16) sigma1_0 : vec4<f32>,
    @align(16) sigma2_0 : vec4<f32>,
    @align(16) cn_0 : vec4<f32>,
    @align(16) q_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> direct_0 : array<Response_std430_0>;

@binding(4) @group(0) var<storage, read_write> result_0 : array<Response_std430_0>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

fn atoms_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S1.x;
}

fn positions_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 16);
    return _S2.x;
}

fn metadata_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&metadata_0), 16);
    return _S3.x;
}

fn charges_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&charges_0), 4);
    return _S4.x;
}

fn direct_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&direct_0), 128);
    return _S5.x;
}

fn result_length_0() -> u32
{
    var _S6 : vec2<u32> = vec2<u32>(arrayLength(&result_0), 128);
    return _S6.x;
}

fn dimensions_0() -> bool
{
    var _S7 : u32 = config_0.counts_0.x;
    var _S8 : bool;
    if(_S7 > u32(0))
    {
        var _S9 : u32 = atoms_length_0();
        _S8 = _S7 <= _S9;
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = _S7 <= (positions_length_0());
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = _S7 <= (metadata_length_0());
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = _S7 <= (charges_length_0());
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = _S7 <= (direct_length_0() / u32(2));
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        var _S10 : u32 = _S7 + u32(1);
        var _S11 : u32 = result_length_0();
        _S8 = _S10 <= (_S11 / u32(2));
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = u32(config_0.cutoffs_0.y) <= ((metadata_length_0() - _S7) / u32(2));
    }
    else
    {
        _S8 = false;
    }
    return _S8;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S12 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S12))) != _S12)));
}

fn finite_0( x_1 : f32) -> bool
{
    return (((bitcast<u32>((x_1))) & (u32(2139095040)))) != u32(2139095040);
}

struct Pair1_0
{
     hi_0 : f32,
     lo_0 : f32,
};

fn Pair1_x24init_0( hi_1 : f32,  lo_1 : f32) -> Pair1_0
{
    var _S13 : Pair1_0;
    _S13.hi_0 = hi_1;
    _S13.lo_0 = lo_1;
    return _S13;
}

fn image_count_0() -> u32
{
    return max(u32(1), u32(config_0.cutoffs_0.y));
}

fn image_0( t_0 : u32) -> vec3<f32>
{
    if((config_0.cutoffs_0.y) == 0.0f)
    {
        return vec3<f32>(0.0f);
    }
    return metadata_0[config_0.counts_0.x + t_0].xyz;
}

fn cn_en_0( en_i_0 : f32,  en_j_0 : f32) -> f32
{
    if((config_0.counts_0.y) == u32(3))
    {
        return 1.0f;
    }
    var _S14 : f32 = abs(en_i_0 - en_j_0) + 19.08856964111328125f;
    return 4.10450983047485352f * exp(_S14 * _S14 * -0.00392841920256615f);
}

fn erf_value_0( x_2 : f32) -> f32
{
    var _S15 : f32 = abs(x_2);
    if(_S15 == 0.0f)
    {
        return 0.0f;
    }
    var _S16 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S15);
    return f32((i32(sign((x_2))))) * (1.0f - _S16 * (0.25482958555221558f + _S16 * (-0.2844967246055603f + _S16 * (1.42141377925872803f + _S16 * (-1.45315206050872803f + _S16 * 1.06140542030334473f)))) * exp(- _S15 * _S15));
}

fn cn_value_0( meta_i_0 : vec2<f32>,  meta_j_0 : vec2<f32>,  r_0 : f32) -> f32
{
    return 0.5f * cn_en_0(meta_i_0.y, meta_j_0.y) * (1.0f + erf_value_0(7.5f - r_0 * (7.5f * (1.0f / (meta_i_0.x + meta_j_0.x)))));
}

fn d4_round1_0( value_0 : f32,  zero_0 : u32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ (zero_0)))));
}

fn add1_0( a_0 : Pair1_0,  value_1 : f32) -> Pair1_0
{
    if((config_0.counts_0.z) == u32(0))
    {
        return Pair1_x24init_0(a_0.hi_0 + value_1, 0.0f);
    }
    var _S17 : u32 = config_0.counts_0.w;
    var _S18 : f32 = d4_round1_0(value_1, _S17);
    var _S19 : f32 = d4_round1_0(a_0.hi_0 + _S18, _S17);
    var _S20 : bool = (abs(a_0.hi_0)) >= (abs(_S18));
    return Pair1_x24init_0(_S19, d4_round1_0(a_0.lo_0 + d4_round1_0(d4_round1_0(select(_S18, a_0.hi_0, _S20) - _S19, _S17) + select(a_0.hi_0, _S18, _S20), _S17), _S17));
}

struct Chain4_0
{
     v0_0 : vec4<f32>,
     v1_0 : vec4<f32>,
     v2_0 : vec4<f32>,
     v3_0 : vec4<f32>,
};

var<workgroup> wg_hi_0 : array<Chain4_0, i32(64)>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

struct Atom_0
{
     position_0 : vec4<f32>,
     descriptor_0 : vec4<f32>,
     coefficients_0 : vec4<f32>,
     adjoint_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_coordination_main( _S21 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var _S22 : u32 = local_0.x;
    var _S23 : bool = dimensions_0();
    if(!_S23)
    {
        if(_S22 == u32(0))
        {
            var _S24 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S25 : u32 = config_0.counts_0.x;
    var _S26 : u32 = group_0.x + group_0.y * _S21.grid_0.x;
    if(_S26 >= _S25)
    {
        return;
    }
    var _S27 : vec4<f32> = positions_0[_S26];
    var _S28 : f32 = charges_0[_S26];
    var _S29 : vec4<f32> = metadata_0[_S26];
    var _S30 : bool;
    if(finite4_0(_S27))
    {
        _S30 = (all(((abs(_S27.xyz)) <= vec3<f32>(4096.0f))));
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        _S30 = finite_0(_S28);
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        _S30 = (abs(_S28)) <= 128.0f;
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        _S30 = finite4_0(_S29);
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        _S30 = (_S29.x) > 0.0f;
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        _S30 = (_S29.z) > 0.0f;
    }
    else
    {
        _S30 = false;
    }
    var _S31 : bool;
    if(!_S30)
    {
        _S31 = _S22 == u32(0);
    }
    else
    {
        _S31 = false;
    }
    if(_S31)
    {
        var _S32 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
    }
    var _S33 : bool = (config_0.counts_0.z) != u32(0);
    var _S34 : bool = (config_0.cutoffs_0.y) != 0.0f;
    var _S35 : f32 = config_0.cutoffs_0.x * config_0.cutoffs_0.x;
    var _S36 : Pair1_0 = Pair1_x24init_0(0.0f, 0.0f);
    var cn_1 : Pair1_0;
    var stride_0 : u32;
    if(_S30)
    {
        var _S37 : u32 = _S25 * image_count_0();
        cn_1 = _S36;
        stride_0 = _S22;
        for(;;)
        {
            if(stride_0 < _S37)
            {
            }
            else
            {
                break;
            }
            var _S38 : vec3<f32> = vec3<f32>(0.0f);
            var j_0 : u32;
            var shift_0 : vec3<f32>;
            if(_S34)
            {
                var _S39 : u32 = stride_0 / _S25;
                var j_1 : u32 = stride_0 - _S39 * _S25;
                var shift_1 : vec3<f32> = image_0(_S39);
                if(_S26 == j_1)
                {
                    _S31 = (all((shift_1 == _S38)));
                }
                else
                {
                    _S31 = false;
                }
                if(_S31)
                {
                    stride_0 = stride_0 + u32(64);
                    continue;
                }
                j_0 = j_1;
                shift_0 = shift_1;
            }
            else
            {
                if(_S26 == stride_0)
                {
                    stride_0 = stride_0 + u32(64);
                    continue;
                }
                j_0 = stride_0;
                shift_0 = _S38;
            }
            var _S40 : vec3<f32> = _S27.xyz - positions_0[j_0].xyz - shift_0;
            var _S41 : f32 = dot(_S40, _S40);
            if(!finite_0(_S41))
            {
                _S31 = true;
            }
            else
            {
                _S31 = _S41 < 0.00009999999747379f;
            }
            if(_S31)
            {
                var _S42 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                stride_0 = stride_0 + u32(64);
                continue;
            }
            if(_S41 > _S35)
            {
                stride_0 = stride_0 + u32(64);
                continue;
            }
            cn_1 = add1_0(cn_1, cn_value_0(_S29.xy, metadata_0[j_0].xy, sqrt(_S41)));
            stride_0 = stride_0 + u32(64);
        }
    }
    else
    {
        cn_1 = _S36;
    }
    wg_hi_0[_S22].v0_0 = vec4<f32>(cn_1.hi_0, cn_1.lo_0, 0.0f, 0.0f);
    workgroupBarrier();
    stride_0 = u32(32);
    for(;;)
    {
        if(stride_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S22 < stride_0)
        {
            if(_S33)
            {
                var _S43 : vec2<f32> = wg_hi_0[_S22].v0_0.xy;
                var _S44 : vec2<f32> = wg_hi_0[_S22 + stride_0].v0_0.xy;
                var _S45 : Pair1_0 = add1_0(add1_0(Pair1_x24init_0(_S43.x, _S43.y), _S44.x), _S44.y);
                wg_hi_0[_S22].v0_0 = vec4<f32>(_S45.hi_0, _S45.lo_0, 0.0f, 0.0f);
            }
            else
            {
                wg_hi_0[_S22].v0_0[i32(0)] = wg_hi_0[_S22].v0_0[i32(0)] + wg_hi_0[_S22 + stride_0].v0_0.x;
            }
        }
        workgroupBarrier();
        stride_0 = (stride_0 >> (u32(1)));
    }
    if(_S22 == u32(0))
    {
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        var _S46 : vec2<f32> = wg_hi_0[i32(0)].v0_0.xy;
        var _S47 : vec4<f32> = vec4<f32>(0.0f);
        var a_1 : Atom_0;
        a_1.position_0 = _S47;
        a_1.descriptor_0 = _S47;
        a_1.coefficients_0 = _S47;
        a_1.adjoint_0 = _S47;
        a_1.position_0 = _S27;
        a_1.descriptor_0 = vec4<f32>(_S46.x + _S46.y, _S28, _S29.z, 0.0f);
        a_1.coefficients_0 = vec4<f32>(1.0f, 0.0f, 0.0f, 0.0f);
        a_1.adjoint_0 = _S47;
        atoms_0[_S26].position_0 = a_1.position_0;
        atoms_0[_S26].descriptor_0 = a_1.descriptor_0;
        atoms_0[_S26].coefficients_0 = a_1.coefficients_0;
        atoms_0[_S26].adjoint_0 = a_1.adjoint_0;
    }
    return;
}

struct D4Sum4_0
{
     hi_2 : vec4<f32>,
     lo_2 : vec4<f32>,
};

fn D4Sum4_x24init_0( hi_3 : vec4<f32>,  lo_3 : vec4<f32>) -> D4Sum4_0
{
    var _S48 : D4Sum4_0;
    _S48.hi_2 = hi_3;
    _S48.lo_2 = lo_3;
    return _S48;
}

fn cn_deriv_0( meta_i_1 : vec2<f32>,  meta_j_1 : vec2<f32>,  r_1 : f32) -> f32
{
    var _S49 : f32 = 1.0f / (meta_i_1.x + meta_j_1.x);
    var _S50 : f32 = 7.5f - r_1 * (7.5f * _S49);
    return - cn_en_0(meta_i_1.y, meta_j_1.y) * 4.23142194747924805f * _S49 * exp(- _S50 * _S50);
}

fn d4_round4_0( value_2 : vec4<f32>,  zero_1 : u32) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_2))) ^ (vec4<u32>(zero_1))))));
}

fn d4_accumulate4_0( a_2 : D4Sum4_0,  value_3 : vec4<f32>,  zero_2 : u32) -> D4Sum4_0
{
    var _S51 : vec4<f32> = d4_round4_0(value_3, zero_2);
    var _S52 : vec4<f32> = d4_round4_0(a_2.hi_2 + _S51, zero_2);
    var _S53 : vec4<bool> = (abs(a_2.hi_2)) >= (abs(_S51));
    return D4Sum4_x24init_0(_S52, d4_round4_0(a_2.lo_2 + d4_round4_0(d4_round4_0(select(_S51, a_2.hi_2, _S53) - _S52, zero_2) + select(a_2.hi_2, _S51, _S53), zero_2), zero_2));
}

fn add4_0( a_3 : D4Sum4_0,  b_0 : vec4<f32>) -> D4Sum4_0
{
    if((config_0.counts_0.z) == u32(0))
    {
        return D4Sum4_x24init_0(a_3.hi_2 + b_0, vec4<f32>(0.0f));
    }
    return d4_accumulate4_0(a_3, b_0, config_0.counts_0.w);
}

var<workgroup> wg_lo_0 : array<Chain4_0, i32(64)>;

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

struct Response_0
{
     gi_0 : vec4<f32>,
     gj_0 : vec4<f32>,
     gk_0 : vec4<f32>,
     sigma0_0 : vec4<f32>,
     sigma1_0 : vec4<f32>,
     sigma2_0 : vec4<f32>,
     cn_0 : vec4<f32>,
     q_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_cn_chain_main( _S54 : computeInput_1, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_id) local_1 : vec3<u32>)
{
    var g_0 : D4Sum4_0;
    var s0_0 : D4Sum4_0;
    var s1_0 : D4Sum4_0;
    var s2_0 : D4Sum4_0;
    var j_2 : u32;
    var _S55 : u32 = local_1.x;
    var _S56 : bool = dimensions_0();
    if(!_S56)
    {
        if(_S55 == u32(0))
        {
            var _S57 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S58 : u32 = config_0.counts_0.x;
    var _S59 : u32 = group_1.x + group_1.y * _S54.grid_1.x;
    if(_S59 >= _S58)
    {
        return;
    }
    var _S60 : bool = (config_0.counts_0.z) != u32(0);
    var _S61 : bool = (config_0.cutoffs_0.z) != 0.0f;
    var _S62 : bool = (config_0.cutoffs_0.y) != 0.0f;
    var _S63 : f32 = config_0.cutoffs_0.x * config_0.cutoffs_0.x;
    var _S64 : vec3<f32> = positions_0[_S59].xyz;
    var _S65 : vec2<f32> = metadata_0[_S59].xy;
    var ci_0 : f32 = direct_0[_S59].cn_0.x;
    var ci_1 : f32;
    if(_S60)
    {
        ci_1 = ci_0 + direct_0[_S58 + _S59].cn_0.x;
    }
    else
    {
        ci_1 = ci_0;
    }
    var _S66 : vec4<f32> = vec4<f32>(0.0f);
    var _S67 : D4Sum4_0 = D4Sum4_x24init_0(_S66, _S66);
    var _S68 : u32 = _S58 * image_count_0();
    var g_1 : D4Sum4_0 = _S67;
    var s0_1 : D4Sum4_0 = _S67;
    var s1_1 : D4Sum4_0 = _S67;
    var s2_1 : D4Sum4_0 = _S67;
    var site_0 : u32 = _S55;
    for(;;)
    {
        if(site_0 < _S68)
        {
        }
        else
        {
            break;
        }
        var _S69 : vec3<f32> = vec3<f32>(0.0f);
        var _S70 : bool;
        var shift_2 : vec3<f32>;
        if(_S62)
        {
            var _S71 : u32 = site_0 / _S58;
            var j_3 : u32 = site_0 - _S71 * _S58;
            var shift_3 : vec3<f32> = image_0(_S71);
            if(_S59 == j_3)
            {
                _S70 = (all((shift_3 == _S69)));
            }
            else
            {
                _S70 = false;
            }
            if(_S70)
            {
                site_0 = site_0 + u32(64);
                continue;
            }
            j_2 = j_3;
            shift_2 = shift_3;
        }
        else
        {
            if(_S59 == site_0)
            {
                site_0 = site_0 + u32(64);
                continue;
            }
            j_2 = site_0;
            shift_2 = _S69;
        }
        var _S72 : vec3<f32> = _S64 - positions_0[j_2].xyz - shift_2;
        var _S73 : f32 = dot(_S72, _S72);
        if(_S73 < 0.00009999999747379f)
        {
            _S70 = true;
        }
        else
        {
            _S70 = _S73 > _S63;
        }
        if(_S70)
        {
            site_0 = site_0 + u32(64);
            continue;
        }
        var _S74 : f32 = inverseSqrt(_S73);
        var _S75 : f32 = _S73 * _S74;
        var cj_0 : f32 = direct_0[j_2].cn_0.x;
        var cj_1 : f32;
        if(_S60)
        {
            cj_1 = cj_0 + direct_0[_S58 + j_2].cn_0.x;
        }
        else
        {
            cj_1 = cj_0;
        }
        var _S76 : vec3<f32> = vec3<f32>(((ci_1 + cj_1) * cn_deriv_0(_S65, metadata_0[j_2].xy, _S75) * _S74)) * _S72;
        if(_S59 != j_2)
        {
            g_0 = add4_0(g_1, vec4<f32>(_S76, 0.0f));
        }
        else
        {
            g_0 = g_1;
        }
        if(!_S61)
        {
            var _S77 : D4Sum4_0 = add4_0(s1_1, vec4<f32>(vec3<f32>((0.5f * _S76.y)) * _S72, 0.0f));
            var _S78 : D4Sum4_0 = add4_0(s2_1, vec4<f32>(vec3<f32>((0.5f * _S76.z)) * _S72, 0.0f));
            s0_0 = add4_0(s0_1, vec4<f32>(vec3<f32>((0.5f * _S76.x)) * _S72, 0.0f));
            s1_0 = _S77;
            s2_0 = _S78;
        }
        else
        {
            s0_0 = s0_1;
            s1_0 = s1_1;
            s2_0 = s2_1;
        }
        g_1 = g_0;
        s0_1 = s0_0;
        s1_1 = s1_0;
        s2_1 = s2_0;
        site_0 = site_0 + u32(64);
    }
    wg_hi_0[_S55].v0_0 = g_1.hi_2;
    var _S79 : bool = !_S61;
    if(_S79)
    {
        wg_hi_0[_S55].v1_0 = s0_1.hi_2;
        wg_hi_0[_S55].v2_0 = s1_1.hi_2;
        wg_hi_0[_S55].v3_0 = s2_1.hi_2;
    }
    if(_S60)
    {
        wg_lo_0[_S55].v0_0 = g_1.lo_2;
        if(_S79)
        {
            wg_lo_0[_S55].v1_0 = s0_1.lo_2;
            wg_lo_0[_S55].v2_0 = s1_1.lo_2;
            wg_lo_0[_S55].v3_0 = s2_1.lo_2;
        }
    }
    workgroupBarrier();
    j_2 = u32(32);
    for(;;)
    {
        if(j_2 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S55 < j_2)
        {
            if(_S60)
            {
                var _S80 : u32 = _S55 + j_2;
                var _S81 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S55].v0_0, wg_lo_0[_S55].v0_0), wg_hi_0[_S80].v0_0), wg_lo_0[_S80].v0_0);
                wg_hi_0[_S55].v0_0 = _S81.hi_2;
                wg_lo_0[_S55].v0_0 = _S81.lo_2;
                if(_S79)
                {
                    var _S82 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S55].v1_0, wg_lo_0[_S55].v1_0), wg_hi_0[_S80].v1_0), wg_lo_0[_S80].v1_0);
                    var _S83 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S55].v2_0, wg_lo_0[_S55].v2_0), wg_hi_0[_S80].v2_0), wg_lo_0[_S80].v2_0);
                    var _S84 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S55].v3_0, wg_lo_0[_S55].v3_0), wg_hi_0[_S80].v3_0), wg_lo_0[_S80].v3_0);
                    wg_hi_0[_S55].v1_0 = _S82.hi_2;
                    wg_lo_0[_S55].v1_0 = _S82.lo_2;
                    wg_hi_0[_S55].v2_0 = _S83.hi_2;
                    wg_lo_0[_S55].v2_0 = _S83.lo_2;
                    wg_hi_0[_S55].v3_0 = _S84.hi_2;
                    wg_lo_0[_S55].v3_0 = _S84.lo_2;
                }
            }
            else
            {
                wg_hi_0[_S55].v0_0 = wg_hi_0[_S55].v0_0 + wg_hi_0[_S55 + j_2].v0_0;
                if(_S79)
                {
                    wg_hi_0[_S55].v1_0 = wg_hi_0[_S55].v1_0 + wg_hi_0[_S55 + j_2].v1_0;
                    wg_hi_0[_S55].v2_0 = wg_hi_0[_S55].v2_0 + wg_hi_0[_S55 + j_2].v2_0;
                    wg_hi_0[_S55].v3_0 = wg_hi_0[_S55].v3_0 + wg_hi_0[_S55 + j_2].v3_0;
                }
            }
        }
        workgroupBarrier();
        j_2 = (j_2 >> (u32(1)));
    }
    if(_S55 == u32(0))
    {
        var _S85 : Response_std430_0 = direct_0[_S59];
        var h_0 : Response_0;
        h_0.gi_0 = _S85.gi_0;
        h_0.gj_0 = _S85.gj_0;
        h_0.gk_0 = _S85.gk_0;
        h_0.sigma0_0 = _S85.sigma0_0;
        h_0.sigma1_0 = _S85.sigma1_0;
        h_0.sigma2_0 = _S85.sigma2_0;
        h_0.cn_0 = _S85.cn_0;
        h_0.q_0 = _S85.q_0;
        var _S86 : Response_std430_0 = direct_0[_S58 + _S59];
        var l_0 : Response_0;
        l_0.gi_0 = _S86.gi_0;
        l_0.gj_0 = _S86.gj_0;
        l_0.gk_0 = _S86.gk_0;
        l_0.sigma0_0 = _S86.sigma0_0;
        l_0.sigma1_0 = _S86.sigma1_0;
        l_0.sigma2_0 = _S86.sigma2_0;
        l_0.cn_0 = _S86.cn_0;
        l_0.q_0 = _S86.q_0;
        var mg_0 : D4Sum4_0 = add4_0(D4Sum4_x24init_0(h_0.gi_0, l_0.gi_0), wg_hi_0[i32(0)].v0_0);
        if(_S60)
        {
            g_0 = add4_0(mg_0, wg_lo_0[i32(0)].v0_0);
        }
        else
        {
            g_0 = mg_0;
        }
        h_0.gi_0 = g_0.hi_2;
        l_0.gi_0 = g_0.lo_2;
        if(_S61)
        {
            h_0.sigma0_0 = _S66;
            l_0.sigma0_0 = _S66;
            h_0.sigma1_0 = _S66;
            l_0.sigma1_0 = _S66;
            h_0.sigma2_0 = _S66;
            l_0.sigma2_0 = _S66;
        }
        else
        {
            var ms0_0 : D4Sum4_0 = add4_0(D4Sum4_x24init_0(h_0.sigma0_0, l_0.sigma0_0), wg_hi_0[i32(0)].v1_0);
            var ms1_0 : D4Sum4_0 = add4_0(D4Sum4_x24init_0(h_0.sigma1_0, l_0.sigma1_0), wg_hi_0[i32(0)].v2_0);
            var ms2_0 : D4Sum4_0 = add4_0(D4Sum4_x24init_0(h_0.sigma2_0, l_0.sigma2_0), wg_hi_0[i32(0)].v3_0);
            if(_S60)
            {
                var _S87 : D4Sum4_0 = add4_0(ms1_0, wg_lo_0[i32(0)].v2_0);
                var _S88 : D4Sum4_0 = add4_0(ms2_0, wg_lo_0[i32(0)].v3_0);
                s0_0 = add4_0(ms0_0, wg_lo_0[i32(0)].v1_0);
                s1_0 = _S87;
                s2_0 = _S88;
            }
            else
            {
                s0_0 = ms0_0;
                s1_0 = ms1_0;
                s2_0 = ms2_0;
            }
            h_0.sigma0_0 = s0_0.hi_2;
            l_0.sigma0_0 = s0_0.lo_2;
            h_0.sigma1_0 = s1_0.hi_2;
            l_0.sigma1_0 = s1_0.lo_2;
            h_0.sigma2_0 = s2_0.hi_2;
            l_0.sigma2_0 = s2_0.lo_2;
        }
        h_0.cn_0[i32(2)] = atoms_0[_S59].descriptor_0.x;
        l_0.cn_0[i32(2)] = 0.0f;
        result_0[u32(2) + _S59].gi_0 = h_0.gi_0;
        result_0[u32(2) + _S59].gj_0 = h_0.gj_0;
        result_0[u32(2) + _S59].gk_0 = h_0.gk_0;
        result_0[u32(2) + _S59].sigma0_0 = h_0.sigma0_0;
        result_0[u32(2) + _S59].sigma1_0 = h_0.sigma1_0;
        result_0[u32(2) + _S59].sigma2_0 = h_0.sigma2_0;
        result_0[u32(2) + _S59].cn_0 = h_0.cn_0;
        result_0[u32(2) + _S59].q_0 = h_0.q_0;
        result_0[u32(2) + _S58 + _S59].gi_0 = l_0.gi_0;
        result_0[u32(2) + _S58 + _S59].gj_0 = l_0.gj_0;
        result_0[u32(2) + _S58 + _S59].gk_0 = l_0.gk_0;
        result_0[u32(2) + _S58 + _S59].sigma0_0 = l_0.sigma0_0;
        result_0[u32(2) + _S58 + _S59].sigma1_0 = l_0.sigma1_0;
        result_0[u32(2) + _S58 + _S59].sigma2_0 = l_0.sigma2_0;
        result_0[u32(2) + _S58 + _S59].cn_0 = l_0.cn_0;
        result_0[u32(2) + _S58 + _S59].q_0 = l_0.q_0;
    }
    return;
}

fn Chain4_x24init_0( v0_1 : vec4<f32>,  v1_1 : vec4<f32>,  v2_1 : vec4<f32>,  v3_1 : vec4<f32>) -> Chain4_0
{
    var _S89 : Chain4_0;
    _S89.v0_0 = v0_1;
    _S89.v1_0 = v1_1;
    _S89.v2_0 = v2_1;
    _S89.v3_0 = v3_1;
    return _S89;
}

fn Response_x24init_0( gi_1 : vec4<f32>,  gj_1 : vec4<f32>,  gk_1 : vec4<f32>,  sigma0_1 : vec4<f32>,  sigma1_1 : vec4<f32>,  sigma2_1 : vec4<f32>,  cn_2 : vec4<f32>,  q_1 : vec4<f32>) -> Response_0
{
    var _S90 : Response_0;
    _S90.gi_0 = gi_1;
    _S90.gj_0 = gj_1;
    _S90.gk_0 = gk_1;
    _S90.sigma0_0 = sigma0_1;
    _S90.sigma1_0 = sigma1_1;
    _S90.sigma2_0 = sigma2_1;
    _S90.cn_0 = cn_2;
    _S90.q_0 = q_1;
    return _S90;
}

@compute
@workgroup_size(64, 1, 1)
fn d4_reduce_main(@builtin(local_invocation_id) local_2 : vec3<u32>)
{
    var _S91 : u32 = local_2.x;
    var _S92 : bool = dimensions_0();
    if(!_S92)
    {
        if(_S91 == u32(0))
        {
            var _S93 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S94 : u32 = config_0.counts_0.x;
    var _S95 : bool = (config_0.counts_0.z) != u32(0);
    var _S96 : vec4<f32> = vec4<f32>(0.0f);
    var _S97 : D4Sum4_0 = D4Sum4_x24init_0(_S96, _S96);
    var s0_2 : D4Sum4_0 = _S97;
    var s1_2 : D4Sum4_0 = _S97;
    var s2_2 : D4Sum4_0 = _S97;
    var s3_0 : D4Sum4_0 = _S97;
    var s4_0 : D4Sum4_0 = _S97;
    var s5_0 : D4Sum4_0 = _S97;
    var s6_0 : D4Sum4_0 = _S97;
    var s7_0 : D4Sum4_0 = _S97;
    var i_0 : u32 = _S91;
    for(;;)
    {
        if(i_0 < _S94)
        {
        }
        else
        {
            break;
        }
        var _S98 : Response_std430_0 = result_0[u32(2) + i_0];
        var _S99 : Response_std430_0 = result_0[u32(2) + _S94 + i_0];
        var _S100 : bool;
        if(finite4_0(result_0[u32(2) + i_0].gi_0))
        {
            _S100 = finite4_0(_S98.gj_0);
        }
        else
        {
            _S100 = false;
        }
        var _S101 : bool;
        if(_S100)
        {
            _S101 = finite4_0(_S98.gk_0);
        }
        else
        {
            _S101 = false;
        }
        var _S102 : bool;
        if(_S101)
        {
            _S102 = finite4_0(_S98.sigma0_0);
        }
        else
        {
            _S102 = false;
        }
        var _S103 : bool;
        if(_S102)
        {
            _S103 = finite4_0(_S98.sigma1_0);
        }
        else
        {
            _S103 = false;
        }
        var _S104 : bool;
        if(_S103)
        {
            _S104 = finite4_0(_S98.sigma2_0);
        }
        else
        {
            _S104 = false;
        }
        var _S105 : bool;
        if(_S104)
        {
            _S105 = finite4_0(_S98.cn_0);
        }
        else
        {
            _S105 = false;
        }
        var _S106 : bool;
        if(_S105)
        {
            _S106 = finite4_0(_S98.q_0);
        }
        else
        {
            _S106 = false;
        }
        var _S107 : bool;
        if(_S106)
        {
            _S107 = finite4_0(_S99.gi_0);
        }
        else
        {
            _S107 = false;
        }
        var _S108 : bool;
        if(_S107)
        {
            _S108 = finite4_0(_S99.gj_0);
        }
        else
        {
            _S108 = false;
        }
        var _S109 : bool;
        if(_S108)
        {
            _S109 = finite4_0(_S99.gk_0);
        }
        else
        {
            _S109 = false;
        }
        var _S110 : bool;
        if(_S109)
        {
            _S110 = finite4_0(_S99.sigma0_0);
        }
        else
        {
            _S110 = false;
        }
        var _S111 : bool;
        if(_S110)
        {
            _S111 = finite4_0(_S99.sigma1_0);
        }
        else
        {
            _S111 = false;
        }
        var _S112 : bool;
        if(_S111)
        {
            _S112 = finite4_0(_S99.sigma2_0);
        }
        else
        {
            _S112 = false;
        }
        var _S113 : bool;
        if(_S112)
        {
            _S113 = finite4_0(_S99.cn_0);
        }
        else
        {
            _S113 = false;
        }
        var _S114 : bool;
        if(_S113)
        {
            _S114 = finite4_0(_S99.q_0);
        }
        else
        {
            _S114 = false;
        }
        if(!_S114)
        {
            var _S115 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        }
        var _S116 : D4Sum4_0 = add4_0(add4_0(s0_2, _S98.gi_0), _S99.gi_0);
        var _S117 : D4Sum4_0 = add4_0(add4_0(s1_2, _S98.gj_0), _S99.gj_0);
        var _S118 : D4Sum4_0 = add4_0(add4_0(s2_2, _S98.gk_0), _S99.gk_0);
        var _S119 : D4Sum4_0 = add4_0(add4_0(s3_0, _S98.sigma0_0), _S99.sigma0_0);
        var _S120 : D4Sum4_0 = add4_0(add4_0(s4_0, _S98.sigma1_0), _S99.sigma1_0);
        var _S121 : D4Sum4_0 = add4_0(add4_0(s5_0, _S98.sigma2_0), _S99.sigma2_0);
        var _S122 : D4Sum4_0 = add4_0(add4_0(s6_0, _S98.cn_0), _S99.cn_0);
        var _S123 : D4Sum4_0 = add4_0(add4_0(s7_0, _S98.q_0), _S99.q_0);
        var i_1 : u32 = i_0 + u32(64);
        s0_2 = _S116;
        s1_2 = _S117;
        s2_2 = _S118;
        s3_0 = _S119;
        s4_0 = _S120;
        s5_0 = _S121;
        s6_0 = _S122;
        s7_0 = _S123;
        i_0 = i_1;
    }
    wg_hi_0[_S91] = Chain4_x24init_0(s0_2.hi_2, s1_2.hi_2, s2_2.hi_2, s3_0.hi_2);
    if(_S95)
    {
        wg_lo_0[_S91] = Chain4_x24init_0(s0_2.lo_2, s1_2.lo_2, s2_2.lo_2, s3_0.lo_2);
    }
    workgroupBarrier();
    var stride_1 : u32 = u32(32);
    for(;;)
    {
        if(stride_1 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S91 < stride_1)
        {
            if(_S95)
            {
                var _S124 : u32 = _S91 + stride_1;
                var _S125 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v0_0, wg_lo_0[_S91].v0_0), wg_hi_0[_S124].v0_0), wg_lo_0[_S124].v0_0);
                var _S126 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v1_0, wg_lo_0[_S91].v1_0), wg_hi_0[_S124].v1_0), wg_lo_0[_S124].v1_0);
                var _S127 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v2_0, wg_lo_0[_S91].v2_0), wg_hi_0[_S124].v2_0), wg_lo_0[_S124].v2_0);
                var _S128 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v3_0, wg_lo_0[_S91].v3_0), wg_hi_0[_S124].v3_0), wg_lo_0[_S124].v3_0);
                wg_hi_0[_S91] = Chain4_x24init_0(_S125.hi_2, _S126.hi_2, _S127.hi_2, _S128.hi_2);
                wg_lo_0[_S91] = Chain4_x24init_0(_S125.lo_2, _S126.lo_2, _S127.lo_2, _S128.lo_2);
            }
            else
            {
                wg_hi_0[_S91].v0_0 = wg_hi_0[_S91].v0_0 + wg_hi_0[_S91 + stride_1].v0_0;
                wg_hi_0[_S91].v1_0 = wg_hi_0[_S91].v1_0 + wg_hi_0[_S91 + stride_1].v1_0;
                wg_hi_0[_S91].v2_0 = wg_hi_0[_S91].v2_0 + wg_hi_0[_S91 + stride_1].v2_0;
                wg_hi_0[_S91].v3_0 = wg_hi_0[_S91].v3_0 + wg_hi_0[_S91 + stride_1].v3_0;
            }
        }
        workgroupBarrier();
        stride_1 = (stride_1 >> (u32(1)));
    }
    var _S129 : bool = _S91 == u32(0);
    var out_hi0_0 : Chain4_0;
    var out_lo0_0 : Chain4_0;
    if(_S129)
    {
        var _S130 : Chain4_0 = wg_hi_0[i32(0)];
        if(_S95)
        {
            out_hi0_0 = wg_lo_0[i32(0)];
        }
        else
        {
            out_hi0_0.v0_0 = _S96;
            out_hi0_0.v1_0 = _S96;
            out_hi0_0.v2_0 = _S96;
            out_hi0_0.v3_0 = _S96;
        }
        var _S131 : Chain4_0 = out_hi0_0;
        out_hi0_0 = _S130;
        out_lo0_0 = _S131;
    }
    else
    {
        out_hi0_0.v0_0 = _S96;
        out_hi0_0.v1_0 = _S96;
        out_hi0_0.v2_0 = _S96;
        out_hi0_0.v3_0 = _S96;
        out_lo0_0.v0_0 = _S96;
        out_lo0_0.v1_0 = _S96;
        out_lo0_0.v2_0 = _S96;
        out_lo0_0.v3_0 = _S96;
    }
    workgroupBarrier();
    wg_hi_0[_S91] = Chain4_x24init_0(s4_0.hi_2, s5_0.hi_2, s6_0.hi_2, s7_0.hi_2);
    if(_S95)
    {
        wg_lo_0[_S91] = Chain4_x24init_0(s4_0.lo_2, s5_0.lo_2, s6_0.lo_2, s7_0.lo_2);
    }
    workgroupBarrier();
    stride_1 = u32(32);
    for(;;)
    {
        if(stride_1 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S91 < stride_1)
        {
            if(_S95)
            {
                var _S132 : u32 = _S91 + stride_1;
                var _S133 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v0_0, wg_lo_0[_S91].v0_0), wg_hi_0[_S132].v0_0), wg_lo_0[_S132].v0_0);
                var _S134 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v1_0, wg_lo_0[_S91].v1_0), wg_hi_0[_S132].v1_0), wg_lo_0[_S132].v1_0);
                var _S135 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v2_0, wg_lo_0[_S91].v2_0), wg_hi_0[_S132].v2_0), wg_lo_0[_S132].v2_0);
                var _S136 : D4Sum4_0 = add4_0(add4_0(D4Sum4_x24init_0(wg_hi_0[_S91].v3_0, wg_lo_0[_S91].v3_0), wg_hi_0[_S132].v3_0), wg_lo_0[_S132].v3_0);
                wg_hi_0[_S91] = Chain4_x24init_0(_S133.hi_2, _S134.hi_2, _S135.hi_2, _S136.hi_2);
                wg_lo_0[_S91] = Chain4_x24init_0(_S133.lo_2, _S134.lo_2, _S135.lo_2, _S136.lo_2);
            }
            else
            {
                wg_hi_0[_S91].v0_0 = wg_hi_0[_S91].v0_0 + wg_hi_0[_S91 + stride_1].v0_0;
                wg_hi_0[_S91].v1_0 = wg_hi_0[_S91].v1_0 + wg_hi_0[_S91 + stride_1].v1_0;
                wg_hi_0[_S91].v2_0 = wg_hi_0[_S91].v2_0 + wg_hi_0[_S91 + stride_1].v2_0;
                wg_hi_0[_S91].v3_0 = wg_hi_0[_S91].v3_0 + wg_hi_0[_S91 + stride_1].v3_0;
            }
        }
        workgroupBarrier();
        stride_1 = (stride_1 >> (u32(1)));
    }
    if(_S129)
    {
        var _S137 : Chain4_0 = wg_hi_0[i32(0)];
        var out_lo1_0 : Chain4_0;
        if(_S95)
        {
            out_lo1_0 = wg_lo_0[i32(0)];
        }
        else
        {
            out_lo1_0.v0_0 = _S96;
            out_lo1_0.v1_0 = _S96;
            out_lo1_0.v2_0 = _S96;
            out_lo1_0.v3_0 = _S96;
        }
        var _S138 : Response_0 = Response_x24init_0(out_hi0_0.v0_0, out_hi0_0.v1_0, out_hi0_0.v2_0, out_hi0_0.v3_0, _S137.v0_0, _S137.v1_0, _S137.v2_0, _S137.v3_0);
        result_0[i32(0)].gi_0 = _S138.gi_0;
        result_0[i32(0)].gj_0 = _S138.gj_0;
        result_0[i32(0)].gk_0 = _S138.gk_0;
        result_0[i32(0)].sigma0_0 = _S138.sigma0_0;
        result_0[i32(0)].sigma1_0 = _S138.sigma1_0;
        result_0[i32(0)].sigma2_0 = _S138.sigma2_0;
        result_0[i32(0)].cn_0 = _S138.cn_0;
        result_0[i32(0)].q_0 = _S138.q_0;
        var _S139 : Response_0 = Response_x24init_0(out_lo0_0.v0_0, out_lo0_0.v1_0, out_lo0_0.v2_0, out_lo0_0.v3_0, out_lo1_0.v0_0, out_lo1_0.v1_0, out_lo1_0.v2_0, out_lo1_0.v3_0);
        result_0[i32(1)].gi_0 = _S139.gi_0;
        result_0[i32(1)].gj_0 = _S139.gj_0;
        result_0[i32(1)].gk_0 = _S139.gk_0;
        result_0[i32(1)].sigma0_0 = _S139.sigma0_0;
        result_0[i32(1)].sigma1_0 = _S139.sigma1_0;
        result_0[i32(1)].sigma2_0 = _S139.sigma2_0;
        result_0[i32(1)].cn_0 = _S139.cn_0;
        result_0[i32(1)].q_0 = _S139.q_0;
    }
    return;
}
