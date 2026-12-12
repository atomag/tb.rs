// Generated from Slang source `d3/webgpu/periodic.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(8) @group(0) var<storage, read_write> images_0 : array<vec4<f32>>;

struct Config_std140_0
{
    @align(16) dims_0 : vec4<u32>,
    @align(16) scales_0 : vec4<f32>,
    @align(16) damping_0 : vec4<f32>,
    @align(16) cutoffs_0 : vec4<f32>,
    @align(16) flags_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> cfg_0 : Config_std140_0;
@binding(1) @group(0) var<storage, read> pos_0 : array<vec4<f32>>;

struct Atom_std430_0
{
    @align(16) radial_0 : vec4<f32>,
    @align(16) info_0 : vec4<u32>,
    @align(16) refs_0 : array<vec4<f32>, i32(2)>,
};

@binding(2) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

@binding(6) @group(0) var<storage, read_write> partial_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read_write> weights_0 : array<f32>;

@binding(3) @group(0) var<storage, read> tables_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> link_0 : array<u32>;

@binding(7) @group(0) var<storage, read_write> output_0 : array<vec4<f32>>;

fn valid_position_0( p_0 : vec3<f32>) -> bool
{
    var _S1 : vec3<u32> = vec3<u32>(u32(2139095040));
    var _S2 : bool;
    if((all(((((bitcast<vec3<u32>>((p_0))) & (_S1))) != _S1))))
    {
        _S2 = (all(((abs(p_0)) <= vec3<f32>(4096.0f))));
    }
    else
    {
        _S2 = false;
    }
    return _S2;
}

@compute
@workgroup_size(1, 1, 1)
fn periodic_cell()
{
    var _S3 : vec3<f32> = images_0[i32(0)].xyz;
    var _S4 : vec3<f32> = images_0[i32(1)].xyz;
    var _S5 : vec3<f32> = images_0[i32(2)].xyz;
    images_0[i32(3)] = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
    images_0[i32(7)] = vec4<f32>(0.0f);
    var _S6 : bool;
    if(!valid_position_0(_S3))
    {
        _S6 = true;
    }
    else
    {
        if((cfg_0.dims_0.w) != u32(1))
        {
            _S6 = !valid_position_0(_S4);
        }
        else
        {
            _S6 = false;
        }
    }
    if(_S6)
    {
        _S6 = true;
    }
    else
    {
        if((cfg_0.dims_0.w) == u32(7))
        {
            _S6 = !valid_position_0(_S5);
        }
        else
        {
            _S6 = false;
        }
    }
    if(_S6)
    {
        return;
    }
    var _S7 : vec3<f32> = vec3<f32>(0.0f);
    var u_0 : vec3<f32>;
    var v_0 : vec3<f32>;
    var w_0 : vec3<f32>;
    if((cfg_0.dims_0.w) == u32(1))
    {
        if((length(_S3)) < 0.00100000004749745f)
        {
            return;
        }
        u_0 = _S3 / vec3<f32>(dot(_S3, _S3));
        v_0 = _S7;
        w_0 = _S7;
    }
    else
    {
        if((cfg_0.dims_0.w) == u32(3))
        {
            var _S8 : vec3<f32> = cross(_S3, _S4);
            if((length(_S8)) < 0.00100000004749745f)
            {
                return;
            }
            var _S9 : vec3<f32> = vec3<f32>(dot(_S8, _S8));
            var _S10 : vec3<f32> = cross(_S8, _S3) / _S9;
            u_0 = cross(_S4, _S8) / _S9;
            v_0 = _S10;
            w_0 = _S7;
        }
        else
        {
            var _S11 : vec3<f32> = cross(_S4, _S5);
            var _S12 : f32 = dot(_S3, _S11);
            if((abs(_S12)) < 0.00100000004749745f)
            {
                return;
            }
            var _S13 : vec3<f32> = vec3<f32>(_S12);
            var _S14 : vec3<f32> = cross(_S5, _S3) / _S13;
            var _S15 : vec3<f32> = cross(_S3, _S4) / _S13;
            u_0 = _S11 / _S13;
            v_0 = _S14;
            w_0 = _S15;
        }
    }
    var _S16 : f32 = sqrt(max(cfg_0.cutoffs_0.x, max(cfg_0.cutoffs_0.y, select(0.0f, cfg_0.cutoffs_0.z, (cfg_0.scales_0.z) != 0.0f))));
    var _S17 : f32 = length(u_0);
    var _S18 : f32 = length(v_0);
    var _S19 : f32 = length(w_0);
    var _S20 : vec3<f32> = vec3<f32>(_S17, _S18, _S19);
    var k_0 : u32 = u32(0);
    for(;;)
    {
        if(k_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        if((((cfg_0.dims_0.w) & (((u32(1) << (k_0)))))) != u32(0))
        {
            _S6 = (ceil(_S16 * _S20[k_0]) + 1.0f) > 32.0f;
        }
        else
        {
            _S6 = false;
        }
        if(_S6)
        {
            return;
        }
        k_0 = k_0 + u32(1);
    }
    images_0[i32(4)] = vec4<f32>(u_0, _S17);
    images_0[i32(5)] = vec4<f32>(v_0, _S18);
    if((cfg_0.dims_0.w) != u32(7))
    {
        var _S21 : vec3<f32> = select(_S4, _S3, (cfg_0.dims_0.w) == u32(1));
        var _S22 : f32 = 1.0f / length(_S21);
        images_0[i32(6)] = vec4<f32>(_S21 * vec3<f32>(_S22), _S22);
    }
    else
    {
        images_0[i32(6)] = vec4<f32>(w_0, _S19);
    }
    var _S23 : f32 = length(_S3);
    var scale_0 : f32 = _S23 * _S17;
    var scale_1 : f32;
    if((cfg_0.dims_0.w) != u32(1))
    {
        scale_1 = scale_0 + length(_S4) * _S18;
    }
    else
    {
        scale_1 = scale_0;
    }
    if((cfg_0.dims_0.w) == u32(7))
    {
        scale_1 = scale_1 + length(_S5) * _S19;
    }
    images_0[i32(3)] = vec4<f32>(select(sqrt(cfg_0.cutoffs_0.y), _S16, (cfg_0.scales_0.z) != 0.0f), _S23, 1.9073486328125e-06f * (1.0f + scale_1), 0.0f);
    return;
}

fn cn_radius_0( a_0 : vec2<f32>,  b_0 : vec2<f32>) -> vec3<f32>
{
    var _S24 : u32 = cfg_0.flags_0.z;
    var _S25 : f32 = a_0.x;
    var _S26 : f32 = b_0.x;
    var _S27 : f32 = (bitcast<f32>((((bitcast<u32>((_S25 + _S26))) ^ (_S24)))));
    var _S28 : f32 = (bitcast<f32>((((bitcast<u32>((_S27))) & (u32(4294963200))))));
    var _S29 : f32 = (bitcast<f32>((((bitcast<u32>((_S27 - _S28))) ^ (_S24))))) + ((bitcast<f32>((((bitcast<u32>(((bitcast<f32>((((bitcast<u32>((max(_S25, _S26) - _S27))) ^ (_S24))))) + min(_S25, _S26)))) ^ (_S24))))) + (a_0.y + b_0.y));
    return vec3<f32>(_S27, _S28 * _S28, _S29 * (2.0f * _S28 + _S29));
}

fn image_interval_0( center_0 : f32,  radius_0 : f32) -> vec2<i32>
{
    var _S30 : f32 = radius_0 + 1.9073486328125e-06f * (abs(center_0) + radius_0 + 1.0f);
    return vec2<i32>(i32(ceil(center_0 - _S30)), i32(floor(center_0 + _S30)));
}

fn line_bounds_0( v_1 : vec3<f32>,  r_0 : f32,  scale_2 : f32) -> vec2<i32>
{
    var _S31 : vec4<f32> = images_0[i32(6)];
    var _S32 : vec3<f32> = images_0[i32(6)].xyz;
    var _S33 : vec3<f32> = cross(v_1, _S32);
    var _S34 : f32 = r_0 + 1.9073486328125e-06f * (r_0 + scale_2);
    var _S35 : f32 = _S34 * _S34 - dot(_S33, _S33);
    if(_S35 < 0.0f)
    {
        return vec2<i32>(i32(1), i32(0));
    }
    var _S36 : f32 = _S31.w;
    return image_interval_0(- dot(v_1, _S32) * _S36, sqrt(_S35) * _S36);
}

struct Bounds_0
{
     lo_0 : vec3<i32>,
     hi_0 : vec3<i32>,
     scale_3 : f32,
};

fn image_bounds_0( v_2 : vec3<f32>,  r_1 : f32) -> Bounds_0
{
    var _S37 : vec3<i32> = vec3<i32>(i32(0));
    var limits_0 : Bounds_0;
    limits_0.lo_0 = _S37;
    limits_0.hi_0 = _S37;
    limits_0.scale_3 = 0.0f;
    limits_0.scale_3 = length(v_2);
    if((cfg_0.dims_0.w) == u32(1))
    {
        var _S38 : vec2<i32> = line_bounds_0(v_2, r_1, limits_0.scale_3);
        limits_0.lo_0[i32(0)] = _S38.x;
        limits_0.hi_0[i32(0)] = _S38.y;
        return limits_0;
    }
    var _S39 : u32 = select(u32(3), u32(1), (cfg_0.dims_0.w) == u32(3));
    var _S40 : f32 = r_1 + images_0[i32(3)].z * (r_1 + limits_0.scale_3);
    var a_1 : u32 = u32(0);
    for(;;)
    {
        if(a_1 < _S39)
        {
        }
        else
        {
            break;
        }
        var _S41 : vec2<i32> = image_interval_0(- dot(images_0[u32(4) + a_1].xyz, v_2), _S40 * images_0[u32(4) + a_1].w);
        limits_0.lo_0[a_1] = _S41.x;
        limits_0.hi_0[a_1] = _S41.y;
        a_1 = a_1 + u32(1);
    }
    return limits_0;
}

fn y_bounds_0( bounds_0 : Bounds_0,  v_3 : vec3<f32>,  x_0 : i32,  r_2 : f32) -> vec2<i32>
{
    if((cfg_0.dims_0.w) != u32(3))
    {
        return vec2<i32>(bounds_0.lo_0.y, bounds_0.hi_0.y);
    }
    var _S42 : f32 = f32(x_0);
    return line_bounds_0(v_3 + images_0[i32(0)].xyz * vec3<f32>(_S42), r_2, bounds_0.scale_3 + abs(_S42) * images_0[i32(3)].y);
}

fn d4_round4_0( value_0 : vec4<f32>,  zero_0 : u32) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_0))) ^ (vec4<u32>(zero_0))))));
}

fn image_sample_0( d_0 : vec3<f32>,  t_0 : vec3<i32>) -> vec4<f32>
{
    var _S43 : u32 = cfg_0.flags_0.z;
    var v_4 : vec4<f32> = d4_round4_0(images_0[i32(0)] * vec4<f32>(f32(t_0.x)), _S43);
    var v_5 : vec4<f32>;
    if((cfg_0.dims_0.w) != u32(1))
    {
        v_5 = d4_round4_0(v_4 + d4_round4_0(images_0[i32(1)] * vec4<f32>(f32(t_0.y)), _S43), _S43);
    }
    else
    {
        v_5 = v_4;
    }
    if((cfg_0.dims_0.w) == u32(7))
    {
        v_5 = d4_round4_0(v_5 + d4_round4_0(images_0[i32(2)] * vec4<f32>(f32(t_0.z)), _S43), _S43);
    }
    var v_6 : vec4<f32> = d4_round4_0(v_5 + vec4<f32>(d_0, 0.0f), _S43);
    var _S44 : vec4<f32> = d4_round4_0(v_6 * v_6, _S43);
    return vec4<f32>(v_6.xyz, (bitcast<f32>((((bitcast<u32>(((bitcast<f32>((((bitcast<u32>((_S44.x + _S44.y))) ^ (_S43))))) + _S44.z))) ^ (_S43))))));
}

fn cn_factor_0( rc_0 : vec3<f32>,  rr_0 : f32,  r_3 : f32) -> vec3<f32>
{
    var _S45 : u32 = cfg_0.flags_0.z;
    var _S46 : f32 = 16.0f * ((bitcast<f32>((((bitcast<u32>((rc_0.y - rr_0))) ^ (_S45))))) + rc_0.z) / (rr_0 + rc_0.x * r_3);
    var _S47 : f32 = abs(_S46);
    if(_S47 <= 0.25f)
    {
        var _S48 : f32 = _S46 * _S46;
        var _S49 : f32 = _S46 * (0.25f + _S48 * (-0.02083333395421505f + _S48 * (0.00208333344198763f - _S48 * 0.00021081349404994f)));
        var _S50 : f32 = (bitcast<f32>((((bitcast<u32>((0.5f + _S49))) ^ (_S45)))));
        return vec3<f32>(_S50, (bitcast<f32>((((bitcast<u32>((0.5f - _S50))) ^ (_S45))))) + _S49, 0.25f - _S49 * _S49);
    }
    var _S51 : f32 = exp(- _S47);
    var _S52 : f32 = 1.0f / (1.0f + _S51);
    var _S53 : f32 = _S51 * _S52;
    return vec3<f32>(select(_S53, 0.5f + 0.5f * (1.0f - _S51) * _S52, _S46 >= 0.0f), 0.0f, _S53 * _S52);
}

struct D4Sum4_0
{
     hi_1 : vec4<f32>,
     lo_1 : vec4<f32>,
};

fn D4Sum4_x24init_0( hi_2 : vec4<f32>,  lo_2 : vec4<f32>) -> D4Sum4_0
{
    var _S54 : D4Sum4_0;
    _S54.hi_1 = hi_2;
    _S54.lo_1 = lo_2;
    return _S54;
}

fn d4_accumulate4_0( a_2 : D4Sum4_0,  value_1 : vec4<f32>,  zero_1 : u32) -> D4Sum4_0
{
    var _S55 : vec4<f32> = d4_round4_0(value_1, zero_1);
    var _S56 : vec4<f32> = d4_round4_0(a_2.hi_1 + _S55, zero_1);
    var _S57 : vec4<bool> = (abs(a_2.hi_1)) >= (abs(_S55));
    return D4Sum4_x24init_0(_S56, d4_round4_0(a_2.lo_1 + d4_round4_0(d4_round4_0(select(_S55, a_2.hi_1, _S57) - _S56, zero_1) + select(a_2.hi_1, _S55, _S57), zero_1), zero_1));
}

fn atm_edge_0( rr_1 : f32) -> bool
{
    var _S58 : bool;
    if((cfg_0.scales_0.z) != 0.0f)
    {
        _S58 = rr_1 >= 0.00009999999747379f;
    }
    else
    {
        _S58 = false;
    }
    if(_S58)
    {
        _S58 = rr_1 <= (cfg_0.cutoffs_0.z);
    }
    else
    {
        _S58 = false;
    }
    return _S58;
}

var<workgroup> red0_0 : array<vec4<f32>, i32(64)>;

var<workgroup> counts_0 : array<vec4<u32>, i32(64)>;

fn atom_partial_0( i_0 : u32) -> u32
{
    return cfg_0.dims_0.z * i_0;
}

fn lane_offsets_0( i_1 : u32) -> u32
{
    return atom_partial_0(i_1) + cfg_0.dims_0.z - u32(64);
}

fn ref_cn_0( i_2 : u32,  r_4 : u32) -> f32
{
    return atoms_0[i_2].refs_0[r_4 / u32(4)][r_4 % u32(4)];
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_count(@builtin(workgroup_id) gid_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var bad_0 : f32;
    var bad_1 : f32;
    var bad_2 : f32;
    var bad_3 : f32;
    var c_0 : u32;
    var c_1 : u32;
    var c_2 : u32;
    var _S59 : u32 = gid_0.x;
    var _S60 : u32 = cfg_0.dims_0.x;
    var _S61 : vec3<f32> = pos_0[_S59].xyz;
    var _S62 : vec2<f32> = atoms_0[_S59].radial_0.xz;
    var _S63 : bool = (cfg_0.scales_0.z) != 0.0f;
    var _S64 : f32 = select(sqrt(cfg_0.cutoffs_0.x), images_0[i32(3)].x, _S63);
    var _S65 : vec4<f32> = vec4<f32>(0.0f);
    var cn_0 : D4Sum4_0;
    cn_0.hi_1 = _S65;
    cn_0.lo_1 = _S65;
    var _S66 : f32 = images_0[i32(3)].w;
    var cnt_0 : array<u32, i32(4)>;
    cnt_0[i32(0)] = u32(0);
    cnt_0[i32(1)] = u32(0);
    cnt_0[i32(2)] = u32(0);
    cnt_0[i32(3)] = u32(0);
    var bad_4 : f32 = _S66;
    var j_0 : u32 = lane_0;
    var m_0 : u32 = u32(0);
    for(;;)
    {
        if(j_0 < _S60)
        {
        }
        else
        {
            break;
        }
        var _S67 : u32 = (m_0 & (u32(3)));
        var _S68 : u32 = m_0 + u32(1);
        var _S69 : bool;
        if(!valid_position_0(pos_0[j_0].xyz))
        {
            _S69 = true;
        }
        else
        {
            _S69 = !valid_position_0(_S61);
        }
        if(_S69)
        {
            bad_0 = 1.0f;
        }
        else
        {
            bad_0 = bad_4;
        }
        if(bad_0 != 0.0f)
        {
            bad_2 = bad_0;
            var j_1 : u32 = j_0 + u32(64);
            bad_4 = bad_2;
            j_0 = j_1;
            m_0 = _S68;
            continue;
        }
        var _S70 : vec3<f32> = pos_0[j_0].xyz - _S61;
        var _S71 : vec3<f32> = cn_radius_0(_S62, atoms_0[j_0].radial_0.xz);
        var _S72 : Bounds_0 = image_bounds_0(_S70, _S64);
        var _S73 : i32 = _S72.lo_0.x;
        bad_1 = bad_0;
        var x_1 : i32 = _S73;
        c_0 = u32(0);
        for(;;)
        {
            if(x_1 <= (_S72.hi_0.x))
            {
            }
            else
            {
                break;
            }
            var _S74 : vec2<i32> = y_bounds_0(_S72, _S70, x_1, _S64);
            var y_0 : i32 = _S74.x;
            for(;;)
            {
                if(y_0 <= (_S74.y))
                {
                }
                else
                {
                    break;
                }
                var _S75 : i32 = _S72.lo_0.z;
                bad_2 = bad_1;
                var z_0 : i32 = _S75;
                c_1 = c_0;
                for(;;)
                {
                    if(z_0 <= (_S72.hi_0.z))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S76 : vec3<i32> = vec3<i32>(x_1, y_0, z_0);
                    var _S77 : f32 = image_sample_0(_S70, _S76).w;
                    if(_S77 < 0.00009999999747379f)
                    {
                        var _S78 : bool;
                        if(_S59 != j_0)
                        {
                            _S78 = true;
                        }
                        else
                        {
                            _S78 = (any((_S76 != vec3<i32>(i32(0)))));
                        }
                        if(_S78)
                        {
                            bad_3 = 1.0f;
                        }
                        else
                        {
                            bad_3 = bad_2;
                        }
                        bad_2 = bad_3;
                        z_0 = z_0 + i32(1);
                        continue;
                    }
                    if(_S77 <= (cfg_0.cutoffs_0.x))
                    {
                        var _S79 : vec3<f32> = cn_factor_0(_S71, _S77, sqrt(_S77));
                        cn_0 = d4_accumulate4_0(cn_0, vec4<f32>(_S79.x, 0.0f, 0.0f, 0.0f), cfg_0.flags_0.z);
                        cn_0.lo_1[i32(0)] = (bitcast<f32>((((bitcast<u32>((cn_0.lo_1.x + _S79.y))) ^ ((cfg_0.flags_0.z))))));
                    }
                    if(atm_edge_0(_S77))
                    {
                        c_2 = c_1 + u32(1);
                    }
                    else
                    {
                        c_2 = c_1;
                    }
                    c_1 = c_2;
                    z_0 = z_0 + i32(1);
                }
                var _S80 : i32 = y_0 + i32(1);
                bad_1 = bad_2;
                y_0 = _S80;
                c_0 = c_1;
            }
            x_1 = x_1 + i32(1);
        }
        if(c_0 > select(select(u32(63), u32(3969), (cfg_0.dims_0.w) == u32(3)), u32(250047), (cfg_0.dims_0.w) == u32(7)))
        {
            bad_2 = 1.0f;
        }
        else
        {
            cnt_0[_S67] = cnt_0[_S67] + c_0;
            bad_2 = bad_1;
        }
        var j_1 : u32 = j_0 + u32(64);
        bad_4 = bad_2;
        j_0 = j_1;
        m_0 = _S68;
    }
    red0_0[lane_0] = vec4<f32>(cn_0.hi_1.x, bad_4, cn_0.lo_1.x, 0.0f);
    if(_S63)
    {
        var _S81 : vec4<u32> = vec4<u32>(cnt_0[i32(0)], cnt_0[i32(1)], cnt_0[i32(2)], cnt_0[i32(3)]);
        counts_0[lane_0] = _S81;
        workgroupBarrier();
        c_0 = u32(1);
        for(;;)
        {
            if(c_0 < u32(64))
            {
            }
            else
            {
                break;
            }
            var _S82 : vec4<u32> = vec4<u32>(u32(0));
            var add_0 : vec4<u32>;
            if(lane_0 >= c_0)
            {
                add_0 = counts_0[lane_0 - c_0];
            }
            else
            {
                add_0 = _S82;
            }
            workgroupBarrier();
            counts_0[lane_0] = counts_0[lane_0] + add_0;
            workgroupBarrier();
            c_0 = c_0 * u32(2);
        }
        var _S83 : vec4<u32> = counts_0[i32(63)];
        var _S84 : u32 = counts_0[i32(63)].x;
        var _S85 : u32 = _S84 + counts_0[i32(63)].y;
        var _S86 : u32 = _S85 + counts_0[i32(63)].z;
        partial_0[lane_offsets_0(_S59) + lane_0] = (bitcast<vec4<f32>>((vec4<u32>(u32(0), _S84, _S85, _S86) + counts_0[lane_0] - _S81)));
        if(lane_0 == u32(0))
        {
            images_0[u32(8) + _S59] = (bitcast<vec4<f32>>((vec4<u32>(_S86 + _S83.w, u32(0), u32(0), u32(0)))));
        }
    }
    workgroupBarrier();
    c_0 = u32(32);
    for(;;)
    {
        if(c_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < c_0)
        {
            var _S87 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(vec4<f32>(red0_0[lane_0].x, 0.0f, 0.0f, 0.0f), vec4<f32>(red0_0[lane_0].z + red0_0[lane_0 + c_0].z, 0.0f, 0.0f, 0.0f)), vec4<f32>(red0_0[lane_0 + c_0].x, 0.0f, 0.0f, 0.0f), cfg_0.flags_0.z);
            red0_0[lane_0] = vec4<f32>(_S87.hi_1.x, red0_0[lane_0].y + red0_0[lane_0 + c_0].y, _S87.lo_1.x, 0.0f);
        }
        workgroupBarrier();
        c_0 = c_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        c_1 = u32(0);
        for(;;)
        {
            if(c_1 < u32(16))
            {
            }
            else
            {
                break;
            }
            weights_0[u32(16) * _S59 + c_1] = 0.0f;
            c_1 = c_1 + u32(1);
        }
        var _S88 : vec2<f32> = red0_0[i32(0)].xz;
        var _S89 : u32 = u32(16) * _S59;
        var _S90 : f32 = _S88.x;
        var _S91 : f32 = _S88.y;
        weights_0[_S89 + u32(14)] = _S90 + _S91;
        var _S92 : u32 = _S89 + u32(15);
        weights_0[_S92] = red0_0[i32(0)].y;
        if((red0_0[i32(0)].y) == 0.0f)
        {
            var logs_0 : array<f32, i32(7)>;
            logs_0[i32(0)] = 0.0f;
            logs_0[i32(1)] = 0.0f;
            logs_0[i32(2)] = 0.0f;
            logs_0[i32(3)] = 0.0f;
            logs_0[i32(4)] = 0.0f;
            logs_0[i32(5)] = 0.0f;
            logs_0[i32(6)] = 0.0f;
            bad_0 = -1.00000001504746622e+30f;
            c_2 = u32(0);
            c_1 = u32(0);
            for(;;)
            {
                if(c_1 < (atoms_0[_S59].info_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S93 : f32 = (bitcast<f32>((((bitcast<u32>((_S90 - ref_cn_0(_S59, c_1)))) ^ ((cfg_0.flags_0.z)))))) + _S91;
                var _S94 : f32 = -4.0f * _S93 * _S93;
                logs_0[c_1] = _S94;
                if(_S94 > bad_0)
                {
                    bad_0 = logs_0[c_1];
                    c_2 = c_1;
                }
                c_1 = c_1 + u32(1);
            }
            if(bad_0 < -700.0f)
            {
                weights_0[_S92] = 1.0f;
            }
            else
            {
                var _S95 : f32 = ref_cn_0(_S59, c_2);
                c_1 = u32(0);
                bad_1 = 0.0f;
                bad_2 = 0.0f;
                for(;;)
                {
                    if(c_1 < (atoms_0[_S59].info_0.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S96 : f32 = exp(logs_0[c_1] - bad_0);
                    logs_0[c_1] = _S96;
                    var norm_0 : f32 = bad_1 + _S96;
                    var mean_0 : f32 = bad_2 + _S96 * (ref_cn_0(_S59, c_1) - _S95);
                    c_1 = c_1 + u32(1);
                    bad_1 = norm_0;
                    bad_2 = mean_0;
                }
                var mean_1 : f32 = bad_2 / bad_1;
                c_1 = u32(0);
                bad_3 = 0.0f;
                for(;;)
                {
                    if(c_1 < (atoms_0[_S59].info_0.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S97 : f32 = logs_0[c_1] / bad_1;
                    weights_0[_S89 + c_1] = _S97;
                    if(c_1 != c_2)
                    {
                        var _S98 : f32 = 8.0f * _S97 * (ref_cn_0(_S59, c_1) - _S95 - mean_1);
                        weights_0[_S89 + u32(7) + c_1] = _S98;
                        bad_3 = bad_3 + _S98;
                    }
                    c_1 = c_1 + u32(1);
                }
                weights_0[_S89 + u32(7) + c_2] = - bad_3;
            }
        }
    }
    return;
}

var<workgroup> scan64_0 : array<vec2<u32>, i32(64)>;

fn add64_0( a_3 : vec2<u32>,  b_1 : vec2<u32>) -> vec2<u32>
{
    var _S99 : u32 = a_3.x;
    var _S100 : u32 = _S99 + b_1.x;
    return vec2<u32>(_S100, a_3.y + b_1.y + select(u32(0), u32(1), _S100 < _S99));
}

fn partial_length_0() -> u32
{
    var _S101 : vec2<u32> = vec2<u32>(arrayLength(&partial_0), 16);
    return _S101.x;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_scan(@builtin(local_invocation_index) lane_1 : u32)
{
    var _S102 : bool = lane_1 == u32(0);
    if(_S102)
    {
        scan64_0[i32(0)] = (bitcast<vec2<u32>>((images_0[i32(7)].zw)));
    }
    workgroupBarrier();
    var _S103 : u32 = scan64_0[i32(0)].y + lane_1;
    var count_0 : u32;
    if(_S103 < (cfg_0.dims_0.x))
    {
        count_0 = (bitcast<u32>((images_0[u32(8) + _S103].x)));
    }
    else
    {
        count_0 = u32(0);
    }
    workgroupBarrier();
    scan64_0[lane_1] = vec2<u32>(count_0, u32(0));
    workgroupBarrier();
    var step_0 : u32 = u32(1);
    for(;;)
    {
        if(step_0 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S104 : vec2<u32> = vec2<u32>(u32(0));
        var add_1 : vec2<u32>;
        if(lane_1 >= step_0)
        {
            add_1 = scan64_0[lane_1 - step_0];
        }
        else
        {
            add_1 = _S104;
        }
        workgroupBarrier();
        scan64_0[lane_1] = add64_0(scan64_0[lane_1], add_1);
        workgroupBarrier();
        step_0 = step_0 * u32(2);
    }
    if(_S103 < (cfg_0.dims_0.x))
    {
        images_0[u32(8) + _S103][i32(1)] = (bitcast<f32>((scan64_0[lane_1].x - count_0)));
    }
    if(_S102)
    {
        var _S105 : vec2<u32> = scan64_0[i32(63)];
        var _S106 : vec2<u32> = (bitcast<vec2<u32>>((images_0[i32(7)].xy)));
        var _S107 : u32 = scan64_0[i32(63)].y;
        var _S108 : u32 = _S106.y;
        var _S109 : bool;
        if(_S107 > _S108)
        {
            _S109 = true;
        }
        else
        {
            if(_S107 == _S108)
            {
                _S109 = (_S105.x) > (_S106.x);
            }
            else
            {
                _S109 = false;
            }
        }
        var _S110 : vec2<u32> = select(_S106, _S105, _S109);
        var _S111 : u32 = partial_length_0();
        var _S112 : u32 = (_S111 - atom_partial_0(cfg_0.dims_0.x)) / u32(2);
        if((_S110.y) != u32(0))
        {
            _S109 = true;
        }
        else
        {
            _S109 = (_S110.x) > _S112;
        }
        images_0[i32(7)] = (bitcast<vec4<f32>>((vec4<u32>(_S110, u32(_S109), _S103 + u32(64)))));
    }
    return;
}

fn store_pair_0( i_3 : u32,  j_2 : u32,  v_7 : vec4<f32>)
{
    var _S113 : u32 = u32(4) * (i_3 * cfg_0.dims_0.x + j_2);
    var _S114 : vec4<u32> = (bitcast<vec4<u32>>((v_7)));
    link_0[_S113] = _S114.x;
    link_0[_S113 + u32(1)] = _S114.y;
    link_0[_S113 + u32(2)] = _S114.z;
    link_0[_S113 + u32(3)] = _S114.w;
    return;
}

@compute
@workgroup_size(8, 8, 1)
fn periodic_c6_pairs(@builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S115 : u32 = gid_1.x;
    var _S116 : u32 = gid_1.y;
    var _S117 : u32 = cfg_0.dims_0.x;
    var _S118 : u32 = cfg_0.dims_0.y;
    var _S119 : bool;
    if(_S115 >= _S117)
    {
        _S119 = true;
    }
    else
    {
        _S119 = _S116 >= _S117;
    }
    if(_S119)
    {
        _S119 = true;
    }
    else
    {
        _S119 = _S116 < _S115;
    }
    if(_S119)
    {
        return;
    }
    var _S120 : u32 = atoms_0[_S115].info_0.x * _S118 + atoms_0[_S116].info_0.x;
    var _S121 : u32 = u32(16) * _S115;
    if(weights_0[_S121 + u32(15)] == 0.0f)
    {
        _S119 = weights_0[u32(16) * _S116 + u32(15)] == 0.0f;
    }
    else
    {
        _S119 = false;
    }
    var c6_0 : f32;
    var di_0 : f32;
    var dj_0 : f32;
    if(_S119)
    {
        var _S122 : u32 = _S118 * _S118 + u32(49) * _S120;
        var first_row_0 : f32 = 0.0f;
        var a_4 : u32 = u32(0);
        c6_0 = 0.0f;
        di_0 = 0.0f;
        dj_0 = 0.0f;
        for(;;)
        {
            if(a_4 < (atoms_0[_S115].info_0.y))
            {
            }
            else
            {
                break;
            }
            var _S123 : u32 = _S122 + u32(7) * a_4;
            var _S124 : f32 = tables_0[_S123];
            var _S125 : u32 = u32(16) * _S116;
            var _S126 : f32 = _S124 * weights_0[_S125];
            var b_2 : u32 = u32(1);
            var row_0 : f32 = _S126;
            var drow_0 : f32 = 0.0f;
            for(;;)
            {
                if(b_2 < (atoms_0[_S116].info_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S127 : f32 = tables_0[_S123 + b_2];
                var row_1 : f32 = row_0 + _S127 * weights_0[_S125 + b_2];
                var drow_1 : f32 = drow_0 + (_S127 - _S124) * weights_0[_S125 + u32(7) + b_2];
                b_2 = b_2 + u32(1);
                row_0 = row_1;
                drow_0 = drow_1;
            }
            var _S128 : u32 = _S121 + a_4;
            var c6_1 : f32 = c6_0 + weights_0[_S128] * row_0;
            if(a_4 == u32(0))
            {
                first_row_0 = row_0;
            }
            else
            {
                di_0 = di_0 + weights_0[_S121 + u32(7) + a_4] * (row_0 - first_row_0);
            }
            var dj_1 : f32 = dj_0 + weights_0[_S128] * drow_0;
            a_4 = a_4 + u32(1);
            c6_0 = c6_1;
            dj_0 = dj_1;
        }
    }
    else
    {
        c6_0 = 0.0f;
        di_0 = 0.0f;
        dj_0 = 0.0f;
    }
    var _S129 : f32 = inverseSqrt(max(c6_0, 1.00000000317107685e-30f));
    var _S130 : f32 = 1.33333337306976318f * tables_0[_S120];
    var _S131 : f32 = c6_0 * _S129;
    var _S132 : f32 = di_0 * _S129;
    var _S133 : f32 = dj_0 * _S129;
    store_pair_0(_S115, _S116, vec4<f32>(_S131, _S132, _S133, _S130));
    if(_S115 != _S116)
    {
        store_pair_0(_S116, _S115, vec4<f32>(_S131, _S133, _S132, _S130));
    }
    return;
}

fn admitted_0() -> bool
{
    return (bitcast<u32>((images_0[i32(7)].z))) == u32(0);
}

fn row_start_0( i_4 : u32) -> u32
{
    return (bitcast<u32>((images_0[u32(8) + i_4].y)));
}

fn pair_rec_0( i_5 : u32,  j_3 : u32) -> vec4<f32>
{
    var _S134 : u32 = u32(4) * (i_5 * cfg_0.dims_0.x + j_3);
    return (bitcast<vec4<f32>>((vec4<u32>(link_0[_S134], link_0[_S134 + u32(1)], link_0[_S134 + u32(2)], link_0[_S134 + u32(3)]))));
}

fn edge_slot_0( edge_0 : u32) -> u32
{
    return atom_partial_0(cfg_0.dims_0.x) + u32(2) * edge_0;
}

fn sigmoid_0( t_1 : f32) -> vec2<f32>
{
    var _S135 : f32 = exp(- abs(t_1));
    var _S136 : f32 = 1.0f / (1.0f + _S135);
    var _S137 : f32 = _S135 * _S136;
    return vec2<f32>(select(_S137, _S136, t_1 >= 0.0f), _S137 * _S136);
}

fn pair_damping_0( i_6 : u32,  j_4 : u32,  x_2 : f32,  ratio_0 : f32,  rvdw_0 : f32,  c6_2 : f32) -> vec3<f32>
{
    var _S138 : u32 = cfg_0.flags_0.x;
    var _S139 : f32 = 1.0f / x_2;
    var _S140 : f32 = _S139 * _S139 * _S139;
    var _S141 : f32 = _S140 * _S139;
    var _S142 : f32 = sqrt(x_2);
    if(_S138 == u32(0))
    {
        var _S143 : f32 = cfg_0.damping_0.x * sqrt(ratio_0) + cfg_0.damping_0.y;
        var _S144 : f32 = _S143 * _S143;
        var _S145 : f32 = max(x_2, _S144);
        var _S146 : f32 = x_2 / _S145;
        var _S147 : f32 = _S144 / _S145;
        var _S148 : f32 = 1.0f / _S145;
        var _S149 : f32 = _S148 * _S148 * _S148;
        var _S150 : f32 = _S146 * _S146 * _S146;
        var _S151 : f32 = _S147 * _S147 * _S147;
        var _S152 : f32 = _S149 / (_S150 + _S151);
        var _S153 : f32 = _S149 * _S148 / (_S150 * _S146 + _S151 * _S147);
        var _S154 : f32 = cfg_0.scales_0.x * _S152 + cfg_0.scales_0.y * ratio_0 * _S153;
        var _S155 : f32 = x_2 * _S152;
        var _S156 : f32 = x_2 * _S153;
        return vec3<f32>(_S154, -6.0f * cfg_0.scales_0.x * _S155 * _S155 - 8.0f * cfg_0.scales_0.y * ratio_0 * _S156 * _S156 * x_2, - _S154);
    }
    var _S157 : f32 = cfg_0.scales_0.w - 2.0f;
    var _S158 : f32 = cfg_0.scales_0.w;
    if(_S138 == u32(1))
    {
        var _S159 : vec2<f32> = sigmoid_0(_S157 * log(_S142 / (cfg_0.damping_0.x * rvdw_0)) - 1.79175949096679688f);
        var _S160 : vec2<f32> = sigmoid_0(_S158 * log(_S142 / (cfg_0.damping_0.y * rvdw_0)) - 1.79175949096679688f);
        var _S161 : f32 = _S159.x;
        var _S162 : f32 = _S160.x;
        var _S163 : f32 = cfg_0.scales_0.x * _S161 * _S140 + cfg_0.scales_0.y * ratio_0 * _S162 * _S141;
        return vec3<f32>(_S163, cfg_0.scales_0.x * ((-6.0f * _S161 + _S157 * _S159.y) * _S140 * _S139) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S162 + _S158 * _S160.y) * _S141 * _S139), - _S163);
    }
    if(_S138 == u32(2))
    {
        var _S164 : f32 = cfg_0.damping_0.z;
        var _S165 : f32 = _S164 * rvdw_0;
        var _S166 : vec2<f32> = sigmoid_0(_S157 * log(_S142 / (cfg_0.damping_0.x * rvdw_0) + _S165) - 1.79175949096679688f);
        var _S167 : vec2<f32> = sigmoid_0(_S158 * log(_S142 / (cfg_0.damping_0.y * rvdw_0) + _S165) - 1.79175949096679688f);
        var _S168 : f32 = _S166.x;
        var _S169 : f32 = _S167.x;
        var _S170 : f32 = cfg_0.scales_0.x * _S168 * _S140 + cfg_0.scales_0.y * ratio_0 * _S169 * _S141;
        return vec3<f32>(_S170, cfg_0.scales_0.x * ((-6.0f * _S168 * _S139 + _S157 * _S166.y / (x_2 + cfg_0.damping_0.x * _S164 * rvdw_0 * rvdw_0 * _S142)) * _S140) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S169 * _S139 + _S158 * _S167.y / (x_2 + cfg_0.damping_0.y * _S164 * rvdw_0 * rvdw_0 * _S142)) * _S141), - _S170);
    }
    if(_S138 == u32(3))
    {
        var _S171 : f32 = cfg_0.damping_0.x * sqrt(ratio_0) + cfg_0.damping_0.y;
        var _S172 : f32 = cfg_0.damping_0.z;
        var _S173 : f32 = _S172 + 6.0f;
        var _S174 : vec2<f32> = sigmoid_0(_S173 * log(_S142 / _S171));
        var _S175 : f32 = _S172 + 8.0f;
        var _S176 : vec2<f32> = sigmoid_0(_S175 * log(_S142 / _S171));
        var _S177 : f32 = _S174.x;
        var _S178 : f32 = _S176.x;
        var _S179 : f32 = cfg_0.scales_0.x * _S177 * _S140 + cfg_0.scales_0.y * ratio_0 * _S178 * _S141;
        return vec3<f32>(_S179, cfg_0.scales_0.x * ((-6.0f * _S177 + _S173 * _S174.y) * _S140 * _S139) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S178 + _S175 * _S176.y) * _S141 * _S139), - _S179);
    }
    if(_S138 == u32(4))
    {
        var _S180 : f32 = sqrt(ratio_0);
        var _S181 : f32 = cfg_0.damping_0.z * _S180 + cfg_0.damping_0.w;
        var _S182 : f32 = _S181 * _S181;
        var _S183 : f32 = max(x_2, _S182);
        var _S184 : f32 = x_2 / _S183;
        var _S185 : f32 = _S182 / _S183;
        var _S186 : f32 = 1.0f / _S183;
        var _S187 : f32 = _S186 * _S186 * _S186 / (_S184 * _S184 * _S184 + _S185 * _S185 * _S185);
        var _S188 : vec2<f32> = sigmoid_0(cfg_0.damping_0.y * _S180 - _S142);
        var _S189 : f32 = cfg_0.scales_0.x + cfg_0.damping_0.x * _S188.x;
        var _S190 : f32 = x_2 * _S187;
        var _S191 : f32 = _S189 * _S187;
        return vec3<f32>(_S191, - cfg_0.damping_0.x * _S188.y / _S142 * _S187 + _S189 * (-6.0f * _S190 * _S190), - _S191);
    }
    var _S192 : f32 = x_2 * x_2 * x_2;
    var _S193 : f32 = _S192 * x_2;
    var _S194 : f32 = cfg_0.damping_0.x / f32(atoms_0[i_6].info_0.x + atoms_0[j_4].info_0.x + u32(2)) * c6_2;
    var _S195 : f32 = _S194 * ratio_0;
    var _S196 : f32 = max(_S192, _S194);
    var _S197 : f32 = max(_S193, _S195);
    var _S198 : f32 = 1.0f / _S196 / (_S192 / _S196 + _S194 / _S196);
    var _S199 : f32 = 1.0f / _S197 / (_S193 / _S197 + _S195 / _S197);
    return vec3<f32>(cfg_0.scales_0.x * _S198 + cfg_0.scales_0.y * ratio_0 * _S199, -6.0f * cfg_0.scales_0.x * x_2 * x_2 * _S198 * _S198 - 8.0f * cfg_0.scales_0.y * ratio_0 * _S192 * _S199 * _S199, - (cfg_0.scales_0.x * _S192 * _S198 * _S198 + cfg_0.scales_0.y * ratio_0 * _S193 * _S199 * _S199));
}

var<workgroup> red1_0 : array<vec4<f32>, i32(64)>;

var<workgroup> red2_0 : array<vec4<f32>, i32(64)>;

var<workgroup> red3_0 : array<vec4<f32>, i32(64)>;

var<workgroup> red4_0 : array<vec4<f32>, i32(64)>;

fn reduce_five_0( lane_2 : u32)
{
    workgroupBarrier();
    var step_1 : u32 = u32(32);
    for(;;)
    {
        if(step_1 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_2 < step_1)
        {
            var _S200 : u32 = lane_2 + step_1;
            red0_0[lane_2] = red0_0[lane_2] + red0_0[_S200];
            red1_0[lane_2] = red1_0[lane_2] + red1_0[_S200];
            red2_0[lane_2] = red2_0[lane_2] + red2_0[_S200];
            red3_0[lane_2] = red3_0[lane_2] + red3_0[_S200];
            red4_0[lane_2] = red4_0[lane_2] + red4_0[_S200];
        }
        workgroupBarrier();
        step_1 = step_1 / u32(2);
    }
    return;
}

fn save_partial_0( b_3 : u32)
{
    partial_0[b_3] = red0_0[i32(0)];
    partial_0[b_3 + u32(1)] = red1_0[i32(0)];
    partial_0[b_3 + u32(2)] = red2_0[i32(0)];
    partial_0[b_3 + u32(3)] = red3_0[i32(0)];
    partial_0[b_3 + u32(4)] = red4_0[i32(0)];
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_fill(@builtin(workgroup_id) gid_2 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    var _S201 : bool = (cfg_0.scales_0.z) != 0.0f;
    var _S202 : u32 = gid_2.x + (bitcast<u32>((images_0[i32(7)].w))) - select(u32(0), u32(64), _S201);
    var _S203 : u32 = cfg_0.dims_0.x;
    var _S204 : u32 = gid_2.y;
    var _S205 : vec3<f32> = vec3<f32>(0.0f);
    var _S206 : bool;
    if(admitted_0())
    {
        _S206 = weights_0[u32(16) * _S202 + u32(15)] == 0.0f;
    }
    else
    {
        _S206 = false;
    }
    var mismatch_0 : f32;
    var bj_0 : f32;
    var dc_0 : f32;
    var grad_0 : vec3<f32>;
    var sx_0 : vec3<f32>;
    var sy_0 : vec3<f32>;
    var sz_0 : vec3<f32>;
    if(_S206)
    {
        var stop_0 : u32;
        var edge_1 : u32;
        if(_S201)
        {
            var _S207 : u32 = lane_offsets_0(_S202);
            var _S208 : u32 = row_start_0(_S202);
            var _S209 : u32 = _S207 + lane_3;
            var _S210 : u32 = _S208 + (bitcast<vec4<u32>>((partial_0[_S209])))[_S204];
            if(lane_3 < u32(63))
            {
                stop_0 = _S208 + (bitcast<vec4<u32>>((partial_0[_S209 + u32(1)])))[_S204];
            }
            else
            {
                var _S211 : u32 = _S204 + u32(1);
                if(_S211 < u32(4))
                {
                    stop_0 = _S208 + (bitcast<vec4<u32>>((partial_0[_S207])))[_S211];
                }
                else
                {
                    stop_0 = _S208 + (bitcast<u32>((images_0[u32(8) + _S202].x)));
                }
            }
            edge_1 = _S210;
        }
        else
        {
            stop_0 = u32(0);
            edge_1 = u32(0);
        }
        var _S212 : vec3<f32> = pos_0[_S202].xyz;
        var _S213 : u32 = atoms_0[_S202].info_0.x;
        var _S214 : f32 = 3.0f * atoms_0[_S202].radial_0.y;
        var _S215 : u32 = _S204 * u32(64) + lane_3;
        mismatch_0 = 0.0f;
        var j_5 : u32 = _S215;
        bj_0 = 0.0f;
        grad_0 = _S205;
        dc_0 = 0.0f;
        sx_0 = _S205;
        sy_0 = _S205;
        sz_0 = _S205;
        for(;;)
        {
            if(j_5 < _S203)
            {
            }
            else
            {
                break;
            }
            var _S216 : vec4<f32> = pair_rec_0(_S202, j_5);
            var _S217 : f32 = _S216.x;
            var _S218 : f32 = _S217 * _S217;
            var _S219 : f32 = _S216.y;
            var _S220 : f32 = _S219 * _S217;
            var _S221 : vec4<f32> = vec4<f32>(_S216.w, _S217, _S219, (bitcast<f32>((j_5))));
            var _S222 : vec3<f32> = pos_0[j_5].xyz - _S212;
            var _S223 : Bounds_0 = image_bounds_0(_S222, images_0[i32(3)].x);
            var _S224 : f32 = tables_0[_S213 * cfg_0.dims_0.y + atoms_0[j_5].info_0.x];
            var _S225 : f32 = _S214 * atoms_0[j_5].radial_0.y;
            var x_3 : i32 = _S223.lo_0.x;
            for(;;)
            {
                if(x_3 <= (_S223.hi_0.x))
                {
                }
                else
                {
                    break;
                }
                var _S226 : vec2<i32> = y_bounds_0(_S223, _S222, x_3, images_0[i32(3)].x);
                var _S227 : i32 = _S226.x;
                var mismatch_1 : f32 = mismatch_0;
                var y_1 : i32 = _S227;
                var edge_2 : u32 = edge_1;
                var bj_1 : f32 = bj_0;
                var grad_1 : vec3<f32> = grad_0;
                var dc_1 : f32 = dc_0;
                var sx_1 : vec3<f32> = sx_0;
                var sy_1 : vec3<f32> = sy_0;
                var sz_1 : vec3<f32> = sz_0;
                for(;;)
                {
                    if(y_1 <= (_S226.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S228 : i32 = _S223.lo_0.z;
                    var mismatch_2 : f32 = mismatch_1;
                    var z_1 : i32 = _S228;
                    var edge_3 : u32 = edge_2;
                    var bj_2 : f32 = bj_1;
                    var grad_2 : vec3<f32> = grad_1;
                    var dc_2 : f32 = dc_1;
                    var sx_2 : vec3<f32> = sx_1;
                    var sy_2 : vec3<f32> = sy_1;
                    var sz_2 : vec3<f32> = sz_1;
                    for(;;)
                    {
                        if(z_1 <= (_S223.hi_0.z))
                        {
                        }
                        else
                        {
                            break;
                        }
                        var _S229 : vec4<f32> = image_sample_0(_S222, vec3<i32>(x_3, y_1, z_1));
                        var _S230 : vec3<f32> = _S229.xyz;
                        var _S231 : f32 = _S229.w;
                        var edge_4 : u32;
                        var mismatch_3 : f32;
                        if(_S231 < 0.00009999999747379f)
                        {
                            mismatch_3 = mismatch_2;
                            edge_4 = edge_3;
                            var _S232 : i32 = z_1 + i32(1);
                            mismatch_2 = mismatch_3;
                            z_1 = _S232;
                            edge_3 = edge_4;
                            continue;
                        }
                        if(atm_edge_0(_S231))
                        {
                            if(edge_3 < stop_0)
                            {
                                var _S233 : u32 = edge_slot_0(edge_3);
                                var _S234 : f32 = inverseSqrt(_S231);
                                partial_0[_S233] = vec4<f32>(_S230, _S234);
                                partial_0[_S233 + u32(1)] = _S221;
                                var _S235 : u32 = edge_3 + u32(1);
                                mismatch_3 = mismatch_2;
                                edge_4 = _S235;
                            }
                            else
                            {
                                mismatch_3 = 1.0f;
                                edge_4 = edge_3;
                            }
                        }
                        else
                        {
                            mismatch_3 = mismatch_2;
                            edge_4 = edge_3;
                        }
                        if(_S218 > 0.0f)
                        {
                            _S206 = _S231 <= (cfg_0.cutoffs_0.y);
                        }
                        else
                        {
                            _S206 = false;
                        }
                        var bj_3 : f32;
                        var dc_3 : f32;
                        var grad_3 : vec3<f32>;
                        var sx_3 : vec3<f32>;
                        var sy_3 : vec3<f32>;
                        var sz_3 : vec3<f32>;
                        if(_S206)
                        {
                            var _S236 : vec3<f32> = pair_damping_0(_S202, j_5, _S231, _S225, _S224, _S218);
                            var _S237 : vec3<f32> = vec3<f32>((_S218 * _S236.y)) * _S230;
                            var grad_4 : vec3<f32> = grad_2 + _S237;
                            var dc_4 : f32 = dc_2 + _S220 * _S236.z;
                            var sx_4 : vec3<f32> = sx_2 - vec3<f32>((0.5f * _S237.x)) * _S230;
                            var sy_4 : vec3<f32> = sy_2 - vec3<f32>((0.5f * _S237.y)) * _S230;
                            var sz_4 : vec3<f32> = sz_2 - vec3<f32>((0.5f * _S237.z)) * _S230;
                            bj_3 = bj_2 - 0.5f * _S218 * _S236.x;
                            grad_3 = grad_4;
                            dc_3 = dc_4;
                            sx_3 = sx_4;
                            sy_3 = sy_4;
                            sz_3 = sz_4;
                        }
                        else
                        {
                            bj_3 = bj_2;
                            grad_3 = grad_2;
                            dc_3 = dc_2;
                            sx_3 = sx_2;
                            sy_3 = sy_2;
                            sz_3 = sz_2;
                        }
                        bj_2 = bj_3;
                        grad_2 = grad_3;
                        dc_2 = dc_3;
                        sx_2 = sx_3;
                        sy_2 = sy_3;
                        sz_2 = sz_3;
                        var _S232 : i32 = z_1 + i32(1);
                        mismatch_2 = mismatch_3;
                        z_1 = _S232;
                        edge_3 = edge_4;
                    }
                    var _S238 : i32 = y_1 + i32(1);
                    mismatch_1 = mismatch_2;
                    y_1 = _S238;
                    edge_2 = edge_3;
                    bj_1 = bj_2;
                    grad_1 = grad_2;
                    dc_1 = dc_2;
                    sx_1 = sx_2;
                    sy_1 = sy_2;
                    sz_1 = sz_2;
                }
                var _S239 : i32 = x_3 + i32(1);
                mismatch_0 = mismatch_1;
                x_3 = _S239;
                edge_1 = edge_2;
                bj_0 = bj_1;
                grad_0 = grad_1;
                dc_0 = dc_1;
                sx_0 = sx_1;
                sy_0 = sy_1;
                sz_0 = sz_1;
            }
            j_5 = j_5 + u32(256);
        }
        if(edge_1 != stop_0)
        {
            mismatch_0 = 1.0f;
        }
    }
    else
    {
        mismatch_0 = 0.0f;
        bj_0 = 0.0f;
        grad_0 = _S205;
        dc_0 = 0.0f;
        sx_0 = _S205;
        sy_0 = _S205;
        sz_0 = _S205;
    }
    red0_0[lane_3] = vec4<f32>(bj_0, bj_0, 0.0f, mismatch_0);
    red1_0[lane_3] = vec4<f32>(grad_0, dc_0);
    red2_0[lane_3] = vec4<f32>(sx_0, 0.0f);
    red3_0[lane_3] = vec4<f32>(sy_0, 0.0f);
    red4_0[lane_3] = vec4<f32>(sz_0, 0.0f);
    reduce_five_0(lane_3);
    if(lane_3 == u32(0))
    {
        save_partial_0(atom_partial_0(_S202) + u32(5) * _S204);
    }
    return;
}

struct AtmTerm_0
{
     energy_0 : f32,
     dedcn_0 : f32,
     wlx_0 : f32,
     wly_0 : f32,
};

fn atm_triangle_0( x_4 : f32,  y_2 : f32,  z_2 : f32,  irij_0 : f32,  irik_0 : f32,  irjk_0 : f32,  r0_0 : f32,  s9s_0 : f32,  s9d_0 : f32,  sik_0 : f32,  dik_0 : f32,  sjk_0 : f32) -> AtmTerm_0
{
    var _S240 : f32 = irij_0 * irik_0;
    var _S241 : f32 = irij_0 * irjk_0;
    var _S242 : f32 = irik_0 * irjk_0;
    var _S243 : f32 = (x_4 + y_2 - z_2) * (0.5f * _S240);
    var _S244 : f32 = (x_4 + z_2 - y_2) * (0.5f * _S241);
    var _S245 : f32 = (y_2 + z_2 - x_4) * (0.5f * _S242);
    var _S246 : f32 = _S240 * irjk_0;
    var _S247 : f32 = _S243 * _S244 * _S245;
    var _S248 : f32 = 1.0f + 3.0f * _S247;
    var _S249 : f32 = log2(r0_0 * _S246) * (cfg_0.scales_0.w / 3.0f) + 2.58496260643005371f;
    var _S250 : f32 = exp2(- abs(_S249));
    var _S251 : f32 = 1.0f / (1.0f + _S250);
    var _S252 : f32 = _S250 * _S251;
    var _S253 : bool = _S249 >= 0.0f;
    var _S254 : f32 = select(_S251, _S252, _S253) * (_S246 * _S246 * _S246);
    var _S255 : f32 = s9s_0 * sik_0 * sjk_0 * _S254;
    var _S256 : f32 = cfg_0.scales_0.w / 6.0f * _S248 * select(_S252, _S251, _S253) - 1.5f - 7.5f * _S247;
    var _S257 : f32 = _S240 * _S244 * _S245;
    var _S258 : f32 = _S241 * _S243 * _S245;
    var _S259 : f32 = _S242 * _S243 * _S244;
    var result_value_0 : AtmTerm_0;
    result_value_0.energy_0 = 0.0f;
    result_value_0.dedcn_0 = 0.0f;
    result_value_0.wlx_0 = 0.0f;
    result_value_0.wly_0 = 0.0f;
    result_value_0.energy_0 = _S255 * _S248;
    result_value_0.dedcn_0 = sjk_0 * _S254 * _S248 * (s9d_0 * sik_0 + 0.5f * s9s_0 * dik_0);
    result_value_0.wlx_0 = _S255 * (_S256 + 1.5f * x_4 * (_S257 + _S258 - _S259));
    result_value_0.wly_0 = _S255 * (_S256 + 1.5f * y_2 * (_S257 + _S259 - _S258));
    return result_value_0;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_atm(@builtin(workgroup_id) gid_3 : vec3<u32>, @builtin(local_invocation_index) lane_4 : u32)
{
    var _S260 : u32 = gid_3.x + (bitcast<u32>((images_0[i32(7)].w))) - u32(64);
    var _S261 : u32 = gid_3.y;
    var live_0 : bool;
    if(admitted_0())
    {
        live_0 = weights_0[u32(16) * _S260 + u32(15)] == 0.0f;
    }
    else
    {
        live_0 = false;
    }
    var s_0 : u32 = u32(0);
    for(;;)
    {
        if(s_0 < (min((cfg_0.dims_0.x + u32(63)) / u32(64), u32(4))))
        {
        }
        else
        {
            break;
        }
        if((partial_0[atom_partial_0(_S260) + u32(5) * s_0].w) != 0.0f)
        {
            live_0 = false;
        }
        s_0 = s_0 + u32(1);
    }
    var _S262 : u32 = select(u32(0), (bitcast<u32>((images_0[u32(8) + _S260].x))), live_0);
    var _S263 : u32 = row_start_0(_S260);
    var _S264 : f32 = cfg_0.scales_0.z;
    var _S265 : bool = (cfg_0.flags_0.y) == u32(0);
    var _S266 : vec3<f32> = vec3<f32>(0.0f);
    var a_5 : u32 = _S261 * u32(64) + lane_4;
    var energy_1 : f32 = 0.0f;
    var dedcn_1 : f32 = 0.0f;
    var grad_5 : vec3<f32> = _S266;
    var sx_5 : vec3<f32> = _S266;
    var sy_5 : vec3<f32> = _S266;
    var sz_5 : vec3<f32> = _S266;
    for(;;)
    {
        if(a_5 < _S262)
        {
        }
        else
        {
            break;
        }
        var _S267 : u32 = edge_slot_0(_S263 + a_5);
        var _S268 : vec3<f32> = partial_0[_S267].xyz;
        var _S269 : f32 = partial_0[_S267].w;
        var _S270 : f32 = dot(_S268, _S268);
        var _S271 : u32 = (bitcast<u32>((partial_0[_S267 + u32(1)].w)));
        var _S272 : f32 = _S264 * partial_0[_S267 + u32(1)].y;
        var _S273 : f32 = 0.5f * _S264 * partial_0[_S267 + u32(1)].z;
        var _S274 : f32 = partial_0[_S267 + u32(1)].x;
        var b_4 : u32 = a_5 + u32(1);
        var energy_2 : f32 = energy_1;
        var dedcn_2 : f32 = dedcn_1;
        var cx_0 : f32 = 0.0f;
        var cs_0 : f32 = 0.0f;
        var grad_6 : vec3<f32> = grad_5;
        var sx_6 : vec3<f32> = sx_5;
        var sy_6 : vec3<f32> = sy_5;
        var sz_6 : vec3<f32> = sz_5;
        for(;;)
        {
            if(b_4 < _S262)
            {
            }
            else
            {
                break;
            }
            var _S275 : u32 = edge_slot_0(_S263 + b_4);
            var _S276 : vec4<f32> = partial_0[_S275];
            var _S277 : vec3<f32> = partial_0[_S275].xyz;
            var _S278 : vec3<f32> = _S277 - _S268;
            var _S279 : f32 = dot(_S278, _S278);
            if(_S279 > (cfg_0.cutoffs_0.z))
            {
                live_0 = true;
            }
            else
            {
                live_0 = _S279 < 0.00009999999747379f;
            }
            if(live_0)
            {
                b_4 = b_4 + u32(1);
                continue;
            }
            var _S280 : u32 = (bitcast<u32>((partial_0[_S275 + u32(1)].w)));
            var _S281 : vec4<f32> = pair_rec_0(_S271, _S280);
            var _S282 : f32 = _S276.w;
            var _S283 : f32 = dot(_S277, _S277);
            var _S284 : f32 = inverseSqrt(_S279);
            var _S285 : AtmTerm_0 = atm_triangle_0(_S270, _S283, _S279, _S269, _S282, _S284, _S274 * partial_0[_S275 + u32(1)].x * _S281.w, _S272, _S273, partial_0[_S275 + u32(1)].y, partial_0[_S275 + u32(1)].z, _S281.x);
            var gm_0 : f32;
            if(_S265)
            {
                var _S286 : bool = _S260 == _S271;
                var _S287 : bool;
                if(_S286)
                {
                    _S287 = _S271 == _S280;
                }
                else
                {
                    _S287 = false;
                }
                if(_S287)
                {
                    gm_0 = 6.0f;
                }
                else
                {
                    var _S288 : bool;
                    if(_S286)
                    {
                        _S288 = true;
                    }
                    else
                    {
                        _S288 = _S260 == _S280;
                    }
                    var _S289 : bool;
                    if(_S288)
                    {
                        _S289 = true;
                    }
                    else
                    {
                        _S289 = _S271 == _S280;
                    }
                    if(_S289)
                    {
                        gm_0 = 2.0f;
                    }
                    else
                    {
                        gm_0 = 1.0f;
                    }
                }
            }
            else
            {
                gm_0 = 1.0f;
            }
            var dedcn_3 : f32 = dedcn_2 + _S285.dedcn_0;
            var cx_1 : f32 = cx_0 + gm_0 * _S285.wlx_0;
            var cs_1 : f32 = cs_0 + _S285.wlx_0;
            var _S290 : vec3<f32> = _S277 * vec3<f32>(_S282);
            var grad_7 : vec3<f32> = grad_6 - vec3<f32>((2.0f * gm_0 * _S285.wly_0 * _S282)) * _S290;
            var _S291 : vec3<f32> = vec3<f32>(_S285.wly_0) * _S290;
            var sx_7 : vec3<f32> = sx_6 + vec3<f32>(_S291.x) * _S290;
            var sy_7 : vec3<f32> = sy_6 + vec3<f32>(_S291.y) * _S290;
            var sz_7 : vec3<f32> = sz_6 + vec3<f32>(_S291.z) * _S290;
            energy_2 = energy_2 + _S285.energy_0;
            dedcn_2 = dedcn_3;
            cx_0 = cx_1;
            cs_0 = cs_1;
            grad_6 = grad_7;
            sx_6 = sx_7;
            sy_6 = sy_7;
            sz_6 = sz_7;
            b_4 = b_4 + u32(1);
        }
        var _S292 : vec3<f32> = _S268 * vec3<f32>(_S269);
        var grad_8 : vec3<f32> = grad_6 - vec3<f32>((2.0f * cx_0 * _S269)) * _S292;
        var _S293 : vec3<f32> = vec3<f32>(cs_0) * _S292;
        var sx_8 : vec3<f32> = sx_6 + vec3<f32>(_S293.x) * _S292;
        var sy_8 : vec3<f32> = sy_6 + vec3<f32>(_S293.y) * _S292;
        var sz_8 : vec3<f32> = sz_6 + vec3<f32>(_S293.z) * _S292;
        a_5 = a_5 + u32(256);
        energy_1 = energy_2;
        dedcn_1 = dedcn_2;
        grad_5 = grad_8;
        sx_5 = sx_8;
        sy_5 = sy_8;
        sz_5 = sz_8;
    }
    red0_0[lane_4] = vec4<f32>(energy_1 / 3.0f, 0.0f, energy_1 / 3.0f, 0.0f);
    red1_0[lane_4] = vec4<f32>(grad_5, dedcn_1);
    red2_0[lane_4] = vec4<f32>(sx_5, 0.0f);
    red3_0[lane_4] = vec4<f32>(sy_5, 0.0f);
    red4_0[lane_4] = vec4<f32>(sz_5, 0.0f);
    reduce_five_0(lane_4);
    if(lane_4 == u32(0))
    {
        save_partial_0(lane_offsets_0(_S260) + u32(5) * _S261);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_gather(@builtin(global_invocation_id) gid_4 : vec3<u32>)
{
    var r_5 : u32;
    var _S294 : u32 = gid_4.x;
    if(_S294 >= (cfg_0.dims_0.x))
    {
        return;
    }
    var _S295 : vec4<f32> = vec4<f32>(0.0f);
    var _S296 : D4Sum4_0 = D4Sum4_0( _S295, _S295 );
    var acc_0 : array<D4Sum4_0, i32(5)>;
    acc_0[i32(0)] = _S296;
    acc_0[i32(1)] = _S296;
    acc_0[i32(2)] = _S296;
    acc_0[i32(3)] = _S296;
    acc_0[i32(4)] = _S296;
    var _S297 : u32 = atom_partial_0(_S294);
    var _S298 : u32 = min((cfg_0.dims_0.x + u32(63)) / u32(64), u32(4)) + select(u32(0), u32(4), (cfg_0.scales_0.z) != 0.0f);
    var s_1 : u32 = u32(0);
    for(;;)
    {
        if(s_1 < _S298)
        {
        }
        else
        {
            break;
        }
        var _S299 : u32 = _S297 + u32(5) * s_1;
        r_5 = u32(0);
        for(;;)
        {
            if(r_5 < u32(5))
            {
            }
            else
            {
                break;
            }
            acc_0[r_5] = d4_accumulate4_0(acc_0[r_5], partial_0[_S299 + r_5], cfg_0.flags_0.z);
            r_5 = r_5 + u32(1);
        }
        s_1 = s_1 + u32(1);
    }
    r_5 = u32(0);
    for(;;)
    {
        if(r_5 < u32(5))
        {
        }
        else
        {
            break;
        }
        partial_0[_S297 + r_5] = acc_0[r_5].hi_1 + acc_0[r_5].lo_1;
        r_5 = r_5 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_cn_gradient(@builtin(workgroup_id) gid_5 : vec3<u32>, @builtin(local_invocation_index) lane_5 : u32)
{
    var _S300 : u32 = gid_5.x;
    var _S301 : u32 = cfg_0.dims_0.x;
    var _S302 : u32 = atom_partial_0(_S300);
    var _S303 : vec3<f32> = vec3<f32>(0.0f);
    var _S304 : u32 = u32(16) * _S300;
    var g_0 : vec3<f32>;
    var sx_9 : vec3<f32>;
    var sy_9 : vec3<f32>;
    var sz_9 : vec3<f32>;
    if(weights_0[_S304 + u32(15)] == 0.0f)
    {
        var _S305 : f32 = partial_0[_S302 + u32(1)].w;
        var j_6 : u32 = lane_5;
        var g_1 : vec3<f32> = _S303;
        var sx_10 : vec3<f32> = _S303;
        var sy_10 : vec3<f32> = _S303;
        var sz_10 : vec3<f32> = _S303;
        for(;;)
        {
            if(j_6 < _S301)
            {
            }
            else
            {
                break;
            }
            if(weights_0[u32(16) * j_6 + u32(15)] != 0.0f)
            {
                g_0 = g_1;
                sx_9 = sx_10;
                sy_9 = sy_10;
                sz_9 = sz_10;
                j_6 = j_6 + u32(64);
                g_1 = g_0;
                sx_10 = sx_9;
                sy_10 = sy_9;
                sz_10 = sz_9;
                continue;
            }
            var _S306 : f32 = _S305 + partial_0[atom_partial_0(j_6) + u32(1)].w;
            if(_S306 == 0.0f)
            {
                g_0 = g_1;
                sx_9 = sx_10;
                sy_9 = sy_10;
                sz_9 = sz_10;
                j_6 = j_6 + u32(64);
                g_1 = g_0;
                sx_10 = sx_9;
                sy_10 = sy_9;
                sz_10 = sz_9;
                continue;
            }
            var _S307 : vec3<f32> = pos_0[j_6].xyz - pos_0[_S300].xyz;
            var _S308 : Bounds_0 = image_bounds_0(_S307, sqrt(cfg_0.cutoffs_0.x));
            var _S309 : vec3<f32> = cn_radius_0(atoms_0[_S300].radial_0.xz, atoms_0[j_6].radial_0.xz);
            var x_5 : i32 = _S308.lo_0.x;
            g_0 = g_1;
            sx_9 = sx_10;
            sy_9 = sy_10;
            sz_9 = sz_10;
            for(;;)
            {
                if(x_5 <= (_S308.hi_0.x))
                {
                }
                else
                {
                    break;
                }
                var _S310 : vec2<i32> = y_bounds_0(_S308, _S307, x_5, sqrt(cfg_0.cutoffs_0.x));
                var y_3 : i32 = _S310.x;
                for(;;)
                {
                    if(y_3 <= (_S310.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var z_3 : i32 = _S308.lo_0.z;
                    var g_2 : vec3<f32> = g_0;
                    var sx_11 : vec3<f32> = sx_9;
                    var sy_11 : vec3<f32> = sy_9;
                    var sz_11 : vec3<f32> = sz_9;
                    for(;;)
                    {
                        if(z_3 <= (_S308.hi_0.z))
                        {
                        }
                        else
                        {
                            break;
                        }
                        var _S311 : vec4<f32> = image_sample_0(_S307, vec3<i32>(x_5, y_3, z_3));
                        var _S312 : vec3<f32> = _S311.xyz;
                        var _S313 : f32 = _S311.w;
                        var _S314 : bool;
                        if(_S313 < 0.00009999999747379f)
                        {
                            _S314 = true;
                        }
                        else
                        {
                            _S314 = _S313 > (cfg_0.cutoffs_0.x);
                        }
                        if(_S314)
                        {
                            z_3 = z_3 + i32(1);
                            continue;
                        }
                        var _S315 : f32 = sqrt(_S313);
                        var _S316 : vec3<f32> = vec3<f32>((-16.0f * _S309.x * cn_factor_0(_S309, _S313, _S315).z / (_S313 * _S315) * _S306)) * _S312;
                        var sx_12 : vec3<f32> = sx_11 + vec3<f32>((0.5f * _S316.x)) * _S312;
                        var sy_12 : vec3<f32> = sy_11 + vec3<f32>((0.5f * _S316.y)) * _S312;
                        var sz_12 : vec3<f32> = sz_11 + vec3<f32>((0.5f * _S316.z)) * _S312;
                        g_2 = g_2 - _S316;
                        sx_11 = sx_12;
                        sy_11 = sy_12;
                        sz_11 = sz_12;
                        z_3 = z_3 + i32(1);
                    }
                    y_3 = y_3 + i32(1);
                    g_0 = g_2;
                    sx_9 = sx_11;
                    sy_9 = sy_11;
                    sz_9 = sz_11;
                }
                x_5 = x_5 + i32(1);
            }
            j_6 = j_6 + u32(64);
            g_1 = g_0;
            sx_10 = sx_9;
            sy_10 = sy_9;
            sz_10 = sz_9;
        }
        g_0 = g_1;
        sx_9 = sx_10;
        sy_9 = sy_10;
        sz_9 = sz_10;
    }
    else
    {
        g_0 = _S303;
        sx_9 = _S303;
        sy_9 = _S303;
        sz_9 = _S303;
    }
    red0_0[lane_5] = vec4<f32>(g_0, 0.0f);
    red1_0[lane_5] = vec4<f32>(sx_9, 0.0f);
    red2_0[lane_5] = vec4<f32>(sy_9, 0.0f);
    red3_0[lane_5] = vec4<f32>(sz_9, 0.0f);
    red4_0[lane_5] = vec4<f32>(0.0f);
    reduce_five_0(lane_5);
    if(lane_5 == u32(0))
    {
        var _S317 : u32 = u32(2) * _S300;
        output_0[u32(5) + _S317] = vec4<f32>(partial_0[_S302].xyz, weights_0[_S304 + u32(14)]);
        output_0[u32(6) + _S317] = partial_0[_S302 + u32(1)] + red0_0[i32(0)];
        partial_0[_S302 + u32(2)] = partial_0[_S302 + u32(2)] + red1_0[i32(0)];
        partial_0[_S302 + u32(3)] = partial_0[_S302 + u32(3)] + red2_0[i32(0)];
        partial_0[_S302 + u32(4)] = partial_0[_S302 + u32(4)] + red3_0[i32(0)];
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_result(@builtin(local_invocation_index) lane_6 : u32)
{
    var _S318 : vec4<f32> = vec4<f32>(0.0f);
    var _S319 : D4Sum4_0 = D4Sum4_0( _S318, _S318 );
    var totals_0 : array<D4Sum4_0, i32(5)>;
    totals_0[i32(0)] = _S319;
    totals_0[i32(1)] = _S319;
    totals_0[i32(2)] = _S319;
    totals_0[i32(3)] = _S319;
    totals_0[i32(4)] = _S319;
    var i_7 : u32 = lane_6;
    for(;;)
    {
        if(i_7 < (cfg_0.dims_0.x))
        {
        }
        else
        {
            break;
        }
        var _S320 : u32 = atom_partial_0(i_7);
        var _S321 : u32 = cfg_0.flags_0.z;
        var _S322 : u32 = u32(2) * i_7;
        totals_0[i32(0)] = d4_accumulate4_0(totals_0[i32(0)], vec4<f32>(output_0[u32(5) + _S322].xyz, weights_0[u32(16) * i_7 + u32(15)] + partial_0[_S320].w), _S321);
        totals_0[i32(1)] = d4_accumulate4_0(totals_0[i32(1)], partial_0[_S320 + u32(2)], _S321);
        totals_0[i32(2)] = d4_accumulate4_0(totals_0[i32(2)], partial_0[_S320 + u32(3)], _S321);
        totals_0[i32(3)] = d4_accumulate4_0(totals_0[i32(3)], partial_0[_S320 + u32(4)], _S321);
        totals_0[i32(4)] = d4_accumulate4_0(totals_0[i32(4)], vec4<f32>(output_0[u32(6) + _S322].xyz, 0.0f), _S321);
        i_7 = i_7 + u32(64);
    }
    red0_0[lane_6] = totals_0[i32(0)].hi_1 + totals_0[i32(0)].lo_1;
    red1_0[lane_6] = totals_0[i32(1)].hi_1 + totals_0[i32(1)].lo_1;
    red2_0[lane_6] = totals_0[i32(2)].hi_1 + totals_0[i32(2)].lo_1;
    red3_0[lane_6] = totals_0[i32(3)].hi_1 + totals_0[i32(3)].lo_1;
    red4_0[lane_6] = totals_0[i32(4)].hi_1 + totals_0[i32(4)].lo_1;
    reduce_five_0(lane_6);
    if(lane_6 == u32(0))
    {
        output_0[i32(0)] = red0_0[i32(0)];
        output_0[i32(1)] = red1_0[i32(0)];
        output_0[i32(2)] = red2_0[i32(0)];
        output_0[i32(3)] = red3_0[i32(0)];
        output_0[i32(4)] = red4_0[i32(0)];
        if(!admitted_0())
        {
            var _S323 : vec2<u32> = (bitcast<vec2<u32>>((images_0[i32(7)].xy)));
            output_0[i32(0)][i32(3)] = -1.0f;
            var _S324 : u32 = _S323.x;
            output_0[i32(1)][i32(3)] = f32((_S324 & (u32(65535))));
            output_0[i32(2)][i32(3)] = f32((_S324 >> (u32(16))));
            output_0[i32(3)][i32(3)] = f32(_S323.y);
        }
    }
    return;
}
