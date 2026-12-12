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
    var _S6 : bool;
    if(!valid_position_0(_S3))
    {
        _S6 = true;
    }
    else
    {
        _S6 = !valid_position_0(_S4);
    }
    if(_S6)
    {
        _S6 = true;
    }
    else
    {
        _S6 = !valid_position_0(_S5);
    }
    if(_S6)
    {
        return;
    }
    var _S7 : vec3<f32> = cross(_S4, _S5);
    var _S8 : f32 = dot(_S3, _S7);
    if((abs(_S8)) < 0.00100000004749745f)
    {
        return;
    }
    var _S9 : vec3<f32> = vec3<f32>(_S8);
    var _S10 : vec3<f32> = _S7 / _S9;
    var _S11 : vec3<f32> = cross(_S5, _S3) / _S9;
    var _S12 : vec3<f32> = cross(_S3, _S4) / _S9;
    var _S13 : f32 = sqrt(max(cfg_0.cutoffs_0.x, max(cfg_0.cutoffs_0.y, select(0.0f, cfg_0.cutoffs_0.z, (cfg_0.scales_0.z) != 0.0f))));
    var _S14 : f32 = length(_S10);
    var _S15 : f32 = length(_S11);
    var _S16 : f32 = length(_S12);
    var _S17 : vec3<f32> = vec3<f32>(_S14, _S15, _S16);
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
            _S6 = (ceil(_S13 * _S17[k_0]) + 1.0f) > 32.0f;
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
    images_0[i32(4)] = vec4<f32>(_S10, _S14);
    images_0[i32(5)] = vec4<f32>(_S11, _S15);
    images_0[i32(6)] = vec4<f32>(_S12, _S16);
    images_0[i32(3)] = vec4<f32>(_S13, 0.0f, 0.0f, 0.0f);
    return;
}

struct Bounds_0
{
     lo_0 : vec3<i32>,
     hi_0 : vec3<i32>,
};

fn image_bounds_0( v_0 : vec3<f32>,  r_0 : f32) -> Bounds_0
{
    var _S18 : vec3<i32> = vec3<i32>(i32(0));
    var limits_0 : Bounds_0;
    limits_0.lo_0 = _S18;
    limits_0.hi_0 = _S18;
    var a_0 : u32 = u32(0);
    for(;;)
    {
        if(a_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        if((((cfg_0.dims_0.w) & (((u32(1) << (a_0)))))) != u32(0))
        {
            var _S19 : f32 = - dot(images_0[u32(4) + a_0].xyz, v_0);
            var _S20 : f32 = r_0 * images_0[u32(4) + a_0].w + 0.00009999999747379f;
            limits_0.lo_0[a_0] = i32(ceil(_S19 - _S20));
            limits_0.hi_0[a_0] = i32(floor(_S19 + _S20));
        }
        a_0 = a_0 + u32(1);
    }
    return limits_0;
}

fn lattice_mul_0( t_0 : vec3<i32>) -> vec3<f32>
{
    return images_0[i32(0)].xyz * vec3<f32>(f32(t_0.x)) + images_0[i32(1)].xyz * vec3<f32>(f32(t_0.y)) + images_0[i32(2)].xyz * vec3<f32>(f32(t_0.z));
}

fn sigmoid_0( t_1 : f32) -> vec2<f32>
{
    var _S21 : f32 = exp(- abs(t_1));
    var _S22 : f32 = 1.0f / (1.0f + _S21);
    var _S23 : f32 = _S21 * _S22;
    return vec2<f32>(select(_S23, _S22, t_1 >= 0.0f), _S23 * _S22);
}

var<workgroup> counts_0 : array<vec4<u32>, i32(64)>;

var<workgroup> red0_0 : array<vec4<f32>, i32(64)>;

fn lane_offsets_0( i_0 : u32) -> u32
{
    return u32(45) * cfg_0.dims_0.x + u32(64) * i_0;
}

fn ref_cn_0( i_1 : u32,  r_1 : u32) -> f32
{
    return atoms_0[i_1].refs_0[r_1 / u32(4)][r_1 % u32(4)];
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_count(@builtin(workgroup_id) gid_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var bad_0 : f32;
    var bad_1 : f32;
    var cn_0 : f32;
    var c_0 : u32;
    var c_1 : u32;
    var _S24 : u32 = gid_0.x;
    var _S25 : u32 = cfg_0.dims_0.x;
    var _S26 : vec3<f32> = pos_0[_S24].xyz;
    var _S27 : f32 = atoms_0[_S24].radial_0.x;
    var _S28 : bool = (cfg_0.scales_0.z) != 0.0f;
    var _S29 : f32 = sqrt(max(cfg_0.cutoffs_0.x, select(0.0f, cfg_0.cutoffs_0.z, _S28)));
    var _S30 : f32 = images_0[i32(3)].w;
    var cnt_0 : array<u32, i32(4)>;
    cnt_0[i32(0)] = u32(0);
    cnt_0[i32(1)] = u32(0);
    cnt_0[i32(2)] = u32(0);
    cnt_0[i32(3)] = u32(0);
    var bad_2 : f32 = _S30;
    var j_0 : u32 = lane_0;
    var m_0 : u32 = u32(0);
    var cn_1 : f32 = 0.0f;
    for(;;)
    {
        if(j_0 < _S25)
        {
        }
        else
        {
            break;
        }
        var _S31 : u32 = (m_0 & (u32(3)));
        var _S32 : u32 = m_0 + u32(1);
        var _S33 : bool;
        if(!valid_position_0(pos_0[j_0].xyz))
        {
            _S33 = true;
        }
        else
        {
            _S33 = !valid_position_0(_S26);
        }
        if(_S33)
        {
            bad_0 = 1.0f;
        }
        else
        {
            bad_0 = bad_2;
        }
        if(bad_0 != 0.0f)
        {
            bad_1 = bad_0;
            cn_0 = cn_1;
            var j_1 : u32 = j_0 + u32(64);
            bad_2 = bad_1;
            j_0 = j_1;
            m_0 = _S32;
            cn_1 = cn_0;
            continue;
        }
        var _S34 : vec3<f32> = pos_0[j_0].xyz - _S26;
        var _S35 : f32 = _S27 + atoms_0[j_0].radial_0.x;
        var _S36 : Bounds_0 = image_bounds_0(_S34, _S29);
        var _S37 : i32 = _S36.lo_0.x;
        bad_1 = bad_0;
        var x_0 : i32 = _S37;
        cn_0 = cn_1;
        c_0 = u32(0);
        for(;;)
        {
            if(x_0 <= (_S36.hi_0.x))
            {
            }
            else
            {
                break;
            }
            var y_0 : i32 = _S36.lo_0.y;
            for(;;)
            {
                if(y_0 <= (_S36.hi_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S38 : i32 = _S36.lo_0.z;
                var bad_3 : f32 = bad_1;
                var z_0 : i32 = _S38;
                var cn_2 : f32 = cn_0;
                c_1 = c_0;
                for(;;)
                {
                    if(z_0 <= (_S36.hi_0.z))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S39 : vec3<i32> = vec3<i32>(x_0, y_0, z_0);
                    var _S40 : vec3<f32> = _S34 + lattice_mul_0(_S39);
                    var _S41 : f32 = dot(_S40, _S40);
                    var bad_4 : f32;
                    var _S42 : bool;
                    if(_S41 < 0.00009999999747379f)
                    {
                        if(_S24 != j_0)
                        {
                            _S42 = true;
                        }
                        else
                        {
                            _S42 = (any((_S39 != vec3<i32>(i32(0)))));
                        }
                        if(_S42)
                        {
                            bad_4 = 1.0f;
                        }
                        else
                        {
                            bad_4 = bad_3;
                        }
                        bad_3 = bad_4;
                        z_0 = z_0 + i32(1);
                        continue;
                    }
                    if(_S41 <= (cfg_0.cutoffs_0.x))
                    {
                        var _S43 : f32 = inverseSqrt(_S41);
                        bad_4 = cn_2 + sigmoid_0(16.0f * (_S35 * _S43 - 1.0f)).x;
                    }
                    else
                    {
                        bad_4 = cn_2;
                    }
                    if(_S28)
                    {
                        _S42 = _S41 <= (cfg_0.cutoffs_0.z);
                    }
                    else
                    {
                        _S42 = false;
                    }
                    var c_2 : u32;
                    if(_S42)
                    {
                        c_2 = c_1 + u32(1);
                    }
                    else
                    {
                        c_2 = c_1;
                    }
                    cn_2 = bad_4;
                    c_1 = c_2;
                    z_0 = z_0 + i32(1);
                }
                var _S44 : i32 = y_0 + i32(1);
                bad_1 = bad_3;
                y_0 = _S44;
                cn_0 = cn_2;
                c_0 = c_1;
            }
            x_0 = x_0 + i32(1);
        }
        cnt_0[_S31] = cnt_0[_S31] + c_0;
        var j_1 : u32 = j_0 + u32(64);
        bad_2 = bad_1;
        j_0 = j_1;
        m_0 = _S32;
        cn_1 = cn_0;
    }
    var _S45 : vec4<u32> = vec4<u32>(cnt_0[i32(0)], cnt_0[i32(1)], cnt_0[i32(2)], cnt_0[i32(3)]);
    counts_0[lane_0] = _S45;
    red0_0[lane_0] = vec4<f32>(cn_1, bad_2, 0.0f, 0.0f);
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
        var _S46 : vec4<u32> = vec4<u32>(u32(0));
        var add_0 : vec4<u32>;
        if(lane_0 >= c_0)
        {
            add_0 = counts_0[lane_0 - c_0];
        }
        else
        {
            add_0 = _S46;
        }
        workgroupBarrier();
        counts_0[lane_0] = counts_0[lane_0] + add_0;
        workgroupBarrier();
        c_0 = c_0 * u32(2);
    }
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
            red0_0[lane_0] = red0_0[lane_0] + red0_0[lane_0 + c_0];
        }
        workgroupBarrier();
        c_0 = c_0 / u32(2);
    }
    var _S47 : vec4<u32> = counts_0[i32(63)];
    var _S48 : u32 = counts_0[i32(63)].x;
    var _S49 : u32 = _S48 + counts_0[i32(63)].y;
    var _S50 : u32 = _S49 + counts_0[i32(63)].z;
    partial_0[lane_offsets_0(_S24) + lane_0] = (bitcast<vec4<f32>>((vec4<u32>(u32(0), _S48, _S49, _S50) + counts_0[lane_0] - _S45)));
    if(lane_0 == u32(0))
    {
        images_0[u32(8) + _S24] = (bitcast<vec4<f32>>((vec4<u32>(_S50 + _S47.w, u32(0), u32(0), u32(0)))));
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
            weights_0[u32(16) * _S24 + c_1] = 0.0f;
            c_1 = c_1 + u32(1);
        }
        var _S51 : f32 = red0_0[i32(0)].x;
        var _S52 : u32 = u32(16) * _S24;
        weights_0[_S52 + u32(14)] = _S51;
        var _S53 : u32 = _S52 + u32(15);
        weights_0[_S53] = red0_0[i32(0)].y;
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
            c_1 = u32(0);
            for(;;)
            {
                if(c_1 < (atoms_0[_S24].info_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S54 : f32 = _S51 - ref_cn_0(_S24, c_1);
                var _S55 : f32 = -4.0f * _S54 * _S54;
                logs_0[c_1] = _S55;
                var _S56 : f32 = max(bad_0, _S55);
                var _S57 : u32 = c_1 + u32(1);
                bad_0 = _S56;
                c_1 = _S57;
            }
            if(bad_0 < -700.0f)
            {
                weights_0[_S53] = 1.0f;
            }
            else
            {
                c_1 = u32(0);
                bad_1 = 0.0f;
                cn_0 = 0.0f;
                for(;;)
                {
                    if(c_1 < (atoms_0[_S24].info_0.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S58 : f32 = exp(logs_0[c_1] - bad_0);
                    logs_0[c_1] = _S58;
                    var norm_0 : f32 = bad_1 + _S58;
                    var mean_0 : f32 = cn_0 + _S58 * ref_cn_0(_S24, c_1);
                    c_1 = c_1 + u32(1);
                    bad_1 = norm_0;
                    cn_0 = mean_0;
                }
                var mean_1 : f32 = cn_0 / bad_1;
                c_1 = u32(0);
                for(;;)
                {
                    if(c_1 < (atoms_0[_S24].info_0.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S59 : f32 = logs_0[c_1] / bad_1;
                    weights_0[_S52 + c_1] = _S59;
                    weights_0[_S52 + u32(7) + c_1] = 8.0f * _S59 * (ref_cn_0(_S24, c_1) - mean_1);
                    c_1 = c_1 + u32(1);
                }
            }
        }
    }
    return;
}

fn add64_0( a_1 : vec2<u32>,  b_0 : vec2<u32>) -> vec2<u32>
{
    var _S60 : u32 = a_1.x;
    var _S61 : u32 = _S60 + b_0.x;
    return vec2<u32>(_S61, a_1.y + b_0.y + select(u32(0), u32(1), _S61 < _S60));
}

var<workgroup> scan64_0 : array<vec2<u32>, i32(64)>;

fn partial_length_0() -> u32
{
    var _S62 : vec2<u32> = vec2<u32>(arrayLength(&partial_0), 16);
    return _S62.x;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_scan(@builtin(local_invocation_index) lane_1 : u32)
{
    var add_1 : vec2<u32>;
    var _S63 : u32 = cfg_0.dims_0.x;
    var _S64 : u32 = (_S63 + u32(63)) / u32(64);
    var _S65 : u32 = min(lane_1 * _S64, _S63);
    var _S66 : u32 = min(_S65 + _S64, _S63);
    var _S67 : vec2<u32> = vec2<u32>(u32(0));
    var sum_0 : vec2<u32> = _S67;
    var i_2 : u32 = _S65;
    for(;;)
    {
        if(i_2 < _S66)
        {
        }
        else
        {
            break;
        }
        var _S68 : vec2<u32> = add64_0(sum_0, vec2<u32>((bitcast<u32>((images_0[u32(8) + i_2].x))), u32(0)));
        var _S69 : u32 = i_2 + u32(1);
        sum_0 = _S68;
        i_2 = _S69;
    }
    scan64_0[lane_1] = sum_0;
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
        if(lane_1 >= step_0)
        {
            add_1 = scan64_0[lane_1 - step_0];
        }
        else
        {
            add_1 = _S67;
        }
        workgroupBarrier();
        scan64_0[lane_1] = add64_0(scan64_0[lane_1], add_1);
        workgroupBarrier();
        step_0 = step_0 * u32(2);
    }
    var _S70 : vec2<u32> = scan64_0[i32(63)];
    add_1 = select(_S67, scan64_0[max(lane_1, u32(1)) - u32(1)], lane_1 > u32(0));
    i_2 = _S65;
    for(;;)
    {
        if(i_2 < _S66)
        {
        }
        else
        {
            break;
        }
        var _S71 : u32 = u32(8) + i_2;
        images_0[_S71][i32(1)] = (bitcast<f32>((add_1.x)));
        var _S72 : vec2<u32> = add64_0(add_1, vec2<u32>((bitcast<u32>((images_0[_S71].x))), u32(0)));
        var _S73 : u32 = i_2 + u32(1);
        add_1 = _S72;
        i_2 = _S73;
    }
    if(lane_1 == u32(0))
    {
        var _S74 : u32 = partial_length_0();
        var _S75 : u32 = (_S74 - u32(109) * _S63) / u32(2);
        var _S76 : u32 = _S70.x;
        var _S77 : u32 = _S70.y;
        var _S78 : bool;
        if(_S77 != u32(0))
        {
            _S78 = true;
        }
        else
        {
            _S78 = _S76 > _S75;
        }
        images_0[i32(7)] = (bitcast<vec4<f32>>((vec4<u32>(_S76, _S77, u32(_S78), u32(0)))));
    }
    return;
}

fn store_pair_0( i_3 : u32,  j_2 : u32,  v_1 : vec4<f32>)
{
    var _S79 : u32 = u32(4) * (i_3 * cfg_0.dims_0.x + j_2);
    var _S80 : vec4<u32> = (bitcast<vec4<u32>>((v_1)));
    link_0[_S79] = _S80.x;
    link_0[_S79 + u32(1)] = _S80.y;
    link_0[_S79 + u32(2)] = _S80.z;
    link_0[_S79 + u32(3)] = _S80.w;
    return;
}

@compute
@workgroup_size(8, 8, 1)
fn periodic_c6_pairs(@builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S81 : u32 = gid_1.x;
    var _S82 : u32 = gid_1.y;
    var _S83 : u32 = cfg_0.dims_0.x;
    var _S84 : u32 = cfg_0.dims_0.y;
    var _S85 : bool;
    if(_S81 >= _S83)
    {
        _S85 = true;
    }
    else
    {
        _S85 = _S82 >= _S83;
    }
    if(_S85)
    {
        _S85 = true;
    }
    else
    {
        _S85 = _S82 < _S81;
    }
    if(_S85)
    {
        return;
    }
    var _S86 : u32 = atoms_0[_S81].info_0.x * _S84 + atoms_0[_S82].info_0.x;
    var _S87 : u32 = u32(16) * _S81;
    if(weights_0[_S87 + u32(15)] == 0.0f)
    {
        _S85 = weights_0[u32(16) * _S82 + u32(15)] == 0.0f;
    }
    else
    {
        _S85 = false;
    }
    var c6_0 : f32;
    var di_0 : f32;
    var dj_0 : f32;
    if(_S85)
    {
        var _S88 : u32 = _S84 * _S84 + u32(49) * _S86;
        var a_2 : u32 = u32(0);
        c6_0 = 0.0f;
        di_0 = 0.0f;
        dj_0 = 0.0f;
        for(;;)
        {
            if(a_2 < (atoms_0[_S81].info_0.y))
            {
            }
            else
            {
                break;
            }
            var b_1 : u32 = u32(0);
            var row_0 : f32 = 0.0f;
            var drow_0 : f32 = 0.0f;
            for(;;)
            {
                if(b_1 < (atoms_0[_S82].info_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S89 : f32 = tables_0[_S88 + u32(7) * a_2 + b_1];
                var _S90 : u32 = u32(16) * _S82;
                var row_1 : f32 = row_0 + _S89 * weights_0[_S90 + b_1];
                var drow_1 : f32 = drow_0 + _S89 * weights_0[_S90 + u32(7) + b_1];
                b_1 = b_1 + u32(1);
                row_0 = row_1;
                drow_0 = drow_1;
            }
            var _S91 : u32 = _S87 + a_2;
            var c6_1 : f32 = c6_0 + weights_0[_S91] * row_0;
            var di_1 : f32 = di_0 + weights_0[_S87 + u32(7) + a_2] * row_0;
            var dj_1 : f32 = dj_0 + weights_0[_S91] * drow_0;
            a_2 = a_2 + u32(1);
            c6_0 = c6_1;
            di_0 = di_1;
            dj_0 = dj_1;
        }
    }
    else
    {
        c6_0 = 0.0f;
        di_0 = 0.0f;
        dj_0 = 0.0f;
    }
    var _S92 : f32 = inverseSqrt(max(c6_0, 1.00000000317107685e-30f));
    var _S93 : f32 = 1.33333337306976318f * tables_0[_S86];
    var _S94 : f32 = c6_0 * _S92;
    var _S95 : f32 = di_0 * _S92;
    var _S96 : f32 = dj_0 * _S92;
    store_pair_0(_S81, _S82, vec4<f32>(_S94, _S95, _S96, _S93));
    if(_S81 != _S82)
    {
        store_pair_0(_S82, _S81, vec4<f32>(_S94, _S96, _S95, _S93));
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
    var _S97 : u32 = u32(4) * (i_5 * cfg_0.dims_0.x + j_3);
    return (bitcast<vec4<f32>>((vec4<u32>(link_0[_S97], link_0[_S97 + u32(1)], link_0[_S97 + u32(2)], link_0[_S97 + u32(3)]))));
}

fn edge_slot_0( edge_0 : u32) -> u32
{
    return u32(109) * cfg_0.dims_0.x + u32(2) * edge_0;
}

fn pair_damping_0( i_6 : u32,  j_4 : u32,  x_1 : f32,  ratio_0 : f32,  rvdw_0 : f32,  c6_2 : f32) -> vec3<f32>
{
    var _S98 : u32 = cfg_0.flags_0.x;
    var _S99 : f32 = 1.0f / x_1;
    var _S100 : f32 = _S99 * _S99 * _S99;
    var _S101 : f32 = _S100 * _S99;
    var _S102 : f32 = sqrt(x_1);
    if(_S98 == u32(0))
    {
        var _S103 : f32 = cfg_0.damping_0.x * sqrt(ratio_0) + cfg_0.damping_0.y;
        var _S104 : f32 = _S103 * _S103;
        var _S105 : f32 = max(x_1, _S104);
        var _S106 : f32 = x_1 / _S105;
        var _S107 : f32 = _S104 / _S105;
        var _S108 : f32 = 1.0f / _S105;
        var _S109 : f32 = _S108 * _S108 * _S108;
        var _S110 : f32 = _S106 * _S106 * _S106;
        var _S111 : f32 = _S107 * _S107 * _S107;
        var _S112 : f32 = _S109 / (_S110 + _S111);
        var _S113 : f32 = _S109 * _S108 / (_S110 * _S106 + _S111 * _S107);
        var _S114 : f32 = cfg_0.scales_0.x * _S112 + cfg_0.scales_0.y * ratio_0 * _S113;
        var _S115 : f32 = x_1 * _S112;
        var _S116 : f32 = x_1 * _S113;
        return vec3<f32>(_S114, -6.0f * cfg_0.scales_0.x * _S115 * _S115 - 8.0f * cfg_0.scales_0.y * ratio_0 * _S116 * _S116 * x_1, - _S114);
    }
    var _S117 : f32 = cfg_0.scales_0.w - 2.0f;
    var _S118 : f32 = cfg_0.scales_0.w;
    if(_S98 == u32(1))
    {
        var _S119 : vec2<f32> = sigmoid_0(_S117 * log(_S102 / (cfg_0.damping_0.x * rvdw_0)) - 1.79175949096679688f);
        var _S120 : vec2<f32> = sigmoid_0(_S118 * log(_S102 / (cfg_0.damping_0.y * rvdw_0)) - 1.79175949096679688f);
        var _S121 : f32 = _S119.x;
        var _S122 : f32 = _S120.x;
        var _S123 : f32 = cfg_0.scales_0.x * _S121 * _S100 + cfg_0.scales_0.y * ratio_0 * _S122 * _S101;
        return vec3<f32>(_S123, cfg_0.scales_0.x * ((-6.0f * _S121 + _S117 * _S119.y) * _S100 * _S99) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S122 + _S118 * _S120.y) * _S101 * _S99), - _S123);
    }
    if(_S98 == u32(2))
    {
        var _S124 : f32 = cfg_0.damping_0.z;
        var _S125 : f32 = _S124 * rvdw_0;
        var _S126 : vec2<f32> = sigmoid_0(_S117 * log(_S102 / (cfg_0.damping_0.x * rvdw_0) + _S125) - 1.79175949096679688f);
        var _S127 : vec2<f32> = sigmoid_0(_S118 * log(_S102 / (cfg_0.damping_0.y * rvdw_0) + _S125) - 1.79175949096679688f);
        var _S128 : f32 = _S126.x;
        var _S129 : f32 = _S127.x;
        var _S130 : f32 = cfg_0.scales_0.x * _S128 * _S100 + cfg_0.scales_0.y * ratio_0 * _S129 * _S101;
        return vec3<f32>(_S130, cfg_0.scales_0.x * ((-6.0f * _S128 * _S99 + _S117 * _S126.y / (x_1 + cfg_0.damping_0.x * _S124 * rvdw_0 * rvdw_0 * _S102)) * _S100) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S129 * _S99 + _S118 * _S127.y / (x_1 + cfg_0.damping_0.y * _S124 * rvdw_0 * rvdw_0 * _S102)) * _S101), - _S130);
    }
    if(_S98 == u32(3))
    {
        var _S131 : f32 = cfg_0.damping_0.x * sqrt(ratio_0) + cfg_0.damping_0.y;
        var _S132 : f32 = cfg_0.damping_0.z;
        var _S133 : f32 = _S132 + 6.0f;
        var _S134 : vec2<f32> = sigmoid_0(_S133 * log(_S102 / _S131));
        var _S135 : f32 = _S132 + 8.0f;
        var _S136 : vec2<f32> = sigmoid_0(_S135 * log(_S102 / _S131));
        var _S137 : f32 = _S134.x;
        var _S138 : f32 = _S136.x;
        var _S139 : f32 = cfg_0.scales_0.x * _S137 * _S100 + cfg_0.scales_0.y * ratio_0 * _S138 * _S101;
        return vec3<f32>(_S139, cfg_0.scales_0.x * ((-6.0f * _S137 + _S133 * _S134.y) * _S100 * _S99) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S138 + _S135 * _S136.y) * _S101 * _S99), - _S139);
    }
    if(_S98 == u32(4))
    {
        var _S140 : f32 = sqrt(ratio_0);
        var _S141 : f32 = cfg_0.damping_0.z * _S140 + cfg_0.damping_0.w;
        var _S142 : f32 = _S141 * _S141;
        var _S143 : f32 = max(x_1, _S142);
        var _S144 : f32 = x_1 / _S143;
        var _S145 : f32 = _S142 / _S143;
        var _S146 : f32 = 1.0f / _S143;
        var _S147 : f32 = _S146 * _S146 * _S146 / (_S144 * _S144 * _S144 + _S145 * _S145 * _S145);
        var _S148 : vec2<f32> = sigmoid_0(cfg_0.damping_0.y * _S140 - _S102);
        var _S149 : f32 = cfg_0.scales_0.x + cfg_0.damping_0.x * _S148.x;
        var _S150 : f32 = x_1 * _S147;
        var _S151 : f32 = _S149 * _S147;
        return vec3<f32>(_S151, - cfg_0.damping_0.x * _S148.y / _S102 * _S147 + _S149 * (-6.0f * _S150 * _S150), - _S151);
    }
    var _S152 : f32 = x_1 * x_1 * x_1;
    var _S153 : f32 = _S152 * x_1;
    var _S154 : f32 = cfg_0.damping_0.x / f32(atoms_0[i_6].info_0.x + atoms_0[j_4].info_0.x + u32(2)) * c6_2;
    var _S155 : f32 = _S154 * ratio_0;
    var _S156 : f32 = max(_S152, _S154);
    var _S157 : f32 = max(_S153, _S155);
    var _S158 : f32 = 1.0f / _S156 / (_S152 / _S156 + _S154 / _S156);
    var _S159 : f32 = 1.0f / _S157 / (_S153 / _S157 + _S155 / _S157);
    return vec3<f32>(cfg_0.scales_0.x * _S158 + cfg_0.scales_0.y * ratio_0 * _S159, -6.0f * cfg_0.scales_0.x * x_1 * x_1 * _S158 * _S158 - 8.0f * cfg_0.scales_0.y * ratio_0 * _S152 * _S159 * _S159, - (cfg_0.scales_0.x * _S152 * _S158 * _S158 + cfg_0.scales_0.y * ratio_0 * _S153 * _S159 * _S159));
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
            var _S160 : u32 = lane_2 + step_1;
            red0_0[lane_2] = red0_0[lane_2] + red0_0[_S160];
            red1_0[lane_2] = red1_0[lane_2] + red1_0[_S160];
            red2_0[lane_2] = red2_0[lane_2] + red2_0[_S160];
            red3_0[lane_2] = red3_0[lane_2] + red3_0[_S160];
            red4_0[lane_2] = red4_0[lane_2] + red4_0[_S160];
        }
        workgroupBarrier();
        step_1 = step_1 / u32(2);
    }
    return;
}

fn save_partial_0( b_2 : u32)
{
    partial_0[b_2] = red0_0[i32(0)];
    partial_0[b_2 + u32(1)] = red1_0[i32(0)];
    partial_0[b_2 + u32(2)] = red2_0[i32(0)];
    partial_0[b_2 + u32(3)] = red3_0[i32(0)];
    partial_0[b_2 + u32(4)] = red4_0[i32(0)];
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_fill(@builtin(workgroup_id) gid_2 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    var _S161 : u32 = gid_2.x;
    var _S162 : u32 = cfg_0.dims_0.x;
    var _S163 : u32 = gid_2.y;
    var _S164 : vec3<f32> = vec3<f32>(0.0f);
    var _S165 : bool;
    if(admitted_0())
    {
        _S165 = weights_0[u32(16) * _S161 + u32(15)] == 0.0f;
    }
    else
    {
        _S165 = false;
    }
    var bj_0 : f32;
    var dc_0 : f32;
    var grad_0 : vec3<f32>;
    var sx_0 : vec3<f32>;
    var sy_0 : vec3<f32>;
    var sz_0 : vec3<f32>;
    if(_S165)
    {
        var _S166 : u32 = row_start_0(_S161) + (bitcast<vec4<u32>>((partial_0[lane_offsets_0(_S161) + lane_3])))[_S163];
        var _S167 : vec3<f32> = pos_0[_S161].xyz;
        var _S168 : u32 = atoms_0[_S161].info_0.x;
        var _S169 : f32 = 3.0f * atoms_0[_S161].radial_0.y;
        var _S170 : bool = (cfg_0.scales_0.z) != 0.0f;
        var j_5 : u32 = _S163 * u32(64) + lane_3;
        var edge_1 : u32 = _S166;
        bj_0 = 0.0f;
        grad_0 = _S164;
        dc_0 = 0.0f;
        sx_0 = _S164;
        sy_0 = _S164;
        sz_0 = _S164;
        for(;;)
        {
            if(j_5 < _S162)
            {
            }
            else
            {
                break;
            }
            var _S171 : vec4<f32> = pair_rec_0(_S161, j_5);
            var _S172 : f32 = _S171.x;
            var _S173 : f32 = _S172 * _S172;
            var _S174 : f32 = _S171.y;
            var _S175 : f32 = _S174 * _S172;
            var _S176 : vec4<f32> = vec4<f32>(_S171.w, _S172, _S174, (bitcast<f32>((j_5))));
            var _S177 : vec3<f32> = pos_0[j_5].xyz - _S167;
            var _S178 : Bounds_0 = image_bounds_0(_S177, images_0[i32(3)].x);
            var _S179 : f32 = tables_0[_S168 * cfg_0.dims_0.y + atoms_0[j_5].info_0.x];
            var _S180 : f32 = _S169 * atoms_0[j_5].radial_0.y;
            var x_2 : i32 = _S178.lo_0.x;
            for(;;)
            {
                if(x_2 <= (_S178.hi_0.x))
                {
                }
                else
                {
                    break;
                }
                var y_1 : i32 = _S178.lo_0.y;
                var edge_2 : u32 = edge_1;
                var bj_1 : f32 = bj_0;
                var grad_1 : vec3<f32> = grad_0;
                var dc_1 : f32 = dc_0;
                var sx_1 : vec3<f32> = sx_0;
                var sy_1 : vec3<f32> = sy_0;
                var sz_1 : vec3<f32> = sz_0;
                for(;;)
                {
                    if(y_1 <= (_S178.hi_0.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var z_1 : i32 = _S178.lo_0.z;
                    var edge_3 : u32 = edge_2;
                    var bj_2 : f32 = bj_1;
                    var grad_2 : vec3<f32> = grad_1;
                    var dc_2 : f32 = dc_1;
                    var sx_2 : vec3<f32> = sx_1;
                    var sy_2 : vec3<f32> = sy_1;
                    var sz_2 : vec3<f32> = sz_1;
                    for(;;)
                    {
                        if(z_1 <= (_S178.hi_0.z))
                        {
                        }
                        else
                        {
                            break;
                        }
                        var _S181 : vec3<f32> = _S177 + lattice_mul_0(vec3<i32>(x_2, y_1, z_1));
                        var _S182 : f32 = dot(_S181, _S181);
                        if(_S182 < 0.00009999999747379f)
                        {
                            z_1 = z_1 + i32(1);
                            continue;
                        }
                        if(_S170)
                        {
                            _S165 = _S182 <= (cfg_0.cutoffs_0.z);
                        }
                        else
                        {
                            _S165 = false;
                        }
                        var edge_4 : u32;
                        if(_S165)
                        {
                            var _S183 : u32 = edge_slot_0(edge_3);
                            var _S184 : f32 = inverseSqrt(_S182);
                            partial_0[_S183] = vec4<f32>(_S181, _S184);
                            partial_0[_S183 + u32(1)] = _S176;
                            edge_4 = edge_3 + u32(1);
                        }
                        else
                        {
                            edge_4 = edge_3;
                        }
                        var _S185 : bool;
                        if(_S173 > 0.0f)
                        {
                            _S185 = _S182 <= (cfg_0.cutoffs_0.y);
                        }
                        else
                        {
                            _S185 = false;
                        }
                        var bj_3 : f32;
                        var dc_3 : f32;
                        var grad_3 : vec3<f32>;
                        var sx_3 : vec3<f32>;
                        var sy_3 : vec3<f32>;
                        var sz_3 : vec3<f32>;
                        if(_S185)
                        {
                            var _S186 : vec3<f32> = pair_damping_0(_S161, j_5, _S182, _S180, _S179, _S173);
                            var _S187 : vec3<f32> = vec3<f32>((_S173 * _S186.y)) * _S181;
                            var grad_4 : vec3<f32> = grad_2 + _S187;
                            var dc_4 : f32 = dc_2 + _S175 * _S186.z;
                            var sx_4 : vec3<f32> = sx_2 - vec3<f32>((0.5f * _S187.x)) * _S181;
                            var sy_4 : vec3<f32> = sy_2 - vec3<f32>((0.5f * _S187.y)) * _S181;
                            var sz_4 : vec3<f32> = sz_2 - vec3<f32>((0.5f * _S187.z)) * _S181;
                            bj_3 = bj_2 - 0.5f * _S173 * _S186.x;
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
                        edge_3 = edge_4;
                        bj_2 = bj_3;
                        grad_2 = grad_3;
                        dc_2 = dc_3;
                        sx_2 = sx_3;
                        sy_2 = sy_3;
                        sz_2 = sz_3;
                        z_1 = z_1 + i32(1);
                    }
                    y_1 = y_1 + i32(1);
                    edge_2 = edge_3;
                    bj_1 = bj_2;
                    grad_1 = grad_2;
                    dc_1 = dc_2;
                    sx_1 = sx_2;
                    sy_1 = sy_2;
                    sz_1 = sz_2;
                }
                x_2 = x_2 + i32(1);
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
    }
    else
    {
        bj_0 = 0.0f;
        grad_0 = _S164;
        dc_0 = 0.0f;
        sx_0 = _S164;
        sy_0 = _S164;
        sz_0 = _S164;
    }
    red0_0[lane_3] = vec4<f32>(bj_0, bj_0, 0.0f, 0.0f);
    red1_0[lane_3] = vec4<f32>(grad_0, dc_0);
    red2_0[lane_3] = vec4<f32>(sx_0, 0.0f);
    red3_0[lane_3] = vec4<f32>(sy_0, 0.0f);
    red4_0[lane_3] = vec4<f32>(sz_0, 0.0f);
    reduce_five_0(lane_3);
    if(lane_3 == u32(0))
    {
        save_partial_0(u32(5) * (u32(8) * _S161 + _S163));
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

fn atm_triangle_0( x_3 : f32,  y_2 : f32,  z_2 : f32,  irij_0 : f32,  irik_0 : f32,  irjk_0 : f32,  r0_0 : f32,  s9s_0 : f32,  s9d_0 : f32,  sik_0 : f32,  dik_0 : f32,  sjk_0 : f32) -> AtmTerm_0
{
    var _S188 : f32 = irij_0 * irik_0;
    var _S189 : f32 = irij_0 * irjk_0;
    var _S190 : f32 = irik_0 * irjk_0;
    var _S191 : f32 = (x_3 + y_2 - z_2) * (0.5f * _S188);
    var _S192 : f32 = (x_3 + z_2 - y_2) * (0.5f * _S189);
    var _S193 : f32 = (y_2 + z_2 - x_3) * (0.5f * _S190);
    var _S194 : f32 = _S188 * irjk_0;
    var _S195 : f32 = _S191 * _S192 * _S193;
    var _S196 : f32 = 1.0f + 3.0f * _S195;
    var _S197 : f32 = log2(r0_0 * _S194) * (cfg_0.scales_0.w / 3.0f) + 2.58496260643005371f;
    var _S198 : f32 = exp2(- abs(_S197));
    var _S199 : f32 = 1.0f / (1.0f + _S198);
    var _S200 : f32 = _S198 * _S199;
    var _S201 : bool = _S197 >= 0.0f;
    var _S202 : f32 = select(_S199, _S200, _S201) * (_S194 * _S194 * _S194);
    var _S203 : f32 = s9s_0 * sik_0 * sjk_0 * _S202;
    var _S204 : f32 = cfg_0.scales_0.w / 6.0f * _S196 * select(_S200, _S199, _S201) - 1.5f - 7.5f * _S195;
    var _S205 : f32 = _S188 * _S192 * _S193;
    var _S206 : f32 = _S189 * _S191 * _S193;
    var _S207 : f32 = _S190 * _S191 * _S192;
    var result_value_0 : AtmTerm_0;
    result_value_0.energy_0 = 0.0f;
    result_value_0.dedcn_0 = 0.0f;
    result_value_0.wlx_0 = 0.0f;
    result_value_0.wly_0 = 0.0f;
    result_value_0.energy_0 = _S203 * _S196;
    result_value_0.dedcn_0 = sjk_0 * _S202 * _S196 * (s9d_0 * sik_0 + 0.5f * s9s_0 * dik_0);
    result_value_0.wlx_0 = _S203 * (_S204 + 1.5f * x_3 * (_S205 + _S206 - _S207));
    result_value_0.wly_0 = _S203 * (_S204 + 1.5f * y_2 * (_S205 + _S207 - _S206));
    return result_value_0;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_atm(@builtin(workgroup_id) gid_3 : vec3<u32>, @builtin(local_invocation_index) lane_4 : u32)
{
    var _S208 : u32 = gid_3.x;
    var _S209 : u32 = gid_3.y;
    var _S210 : bool;
    if(admitted_0())
    {
        _S210 = weights_0[u32(16) * _S208 + u32(15)] == 0.0f;
    }
    else
    {
        _S210 = false;
    }
    if(_S210)
    {
        _S210 = (cfg_0.scales_0.z) != 0.0f;
    }
    else
    {
        _S210 = false;
    }
    var _S211 : u32 = select(u32(0), (bitcast<u32>((images_0[u32(8) + _S208].x))), _S210);
    var _S212 : u32 = row_start_0(_S208);
    var _S213 : f32 = cfg_0.scales_0.z;
    var _S214 : bool = (cfg_0.flags_0.y) == u32(0);
    var _S215 : vec3<f32> = vec3<f32>(0.0f);
    var a_3 : u32 = _S209 * u32(64) + lane_4;
    var energy_1 : f32 = 0.0f;
    var dedcn_1 : f32 = 0.0f;
    var grad_5 : vec3<f32> = _S215;
    var sx_5 : vec3<f32> = _S215;
    var sy_5 : vec3<f32> = _S215;
    var sz_5 : vec3<f32> = _S215;
    for(;;)
    {
        if(a_3 < _S211)
        {
        }
        else
        {
            break;
        }
        var _S216 : u32 = edge_slot_0(_S212 + a_3);
        var _S217 : vec3<f32> = partial_0[_S216].xyz;
        var _S218 : f32 = partial_0[_S216].w;
        var _S219 : f32 = dot(_S217, _S217);
        var _S220 : u32 = (bitcast<u32>((partial_0[_S216 + u32(1)].w)));
        var _S221 : f32 = _S213 * partial_0[_S216 + u32(1)].y;
        var _S222 : f32 = 0.5f * _S213 * partial_0[_S216 + u32(1)].z;
        var _S223 : f32 = partial_0[_S216 + u32(1)].x;
        var b_3 : u32 = a_3 + u32(1);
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
            if(b_3 < _S211)
            {
            }
            else
            {
                break;
            }
            var _S224 : u32 = edge_slot_0(_S212 + b_3);
            var _S225 : vec4<f32> = partial_0[_S224];
            var _S226 : vec3<f32> = partial_0[_S224].xyz;
            var _S227 : vec3<f32> = _S226 - _S217;
            var _S228 : f32 = dot(_S227, _S227);
            if(_S228 > (cfg_0.cutoffs_0.z))
            {
                _S210 = true;
            }
            else
            {
                _S210 = _S228 < 0.00009999999747379f;
            }
            if(_S210)
            {
                b_3 = b_3 + u32(1);
                continue;
            }
            var _S229 : u32 = (bitcast<u32>((partial_0[_S224 + u32(1)].w)));
            var _S230 : vec4<f32> = pair_rec_0(_S220, _S229);
            var _S231 : f32 = _S225.w;
            var _S232 : f32 = dot(_S226, _S226);
            var _S233 : f32 = inverseSqrt(_S228);
            var _S234 : AtmTerm_0 = atm_triangle_0(_S219, _S232, _S228, _S218, _S231, _S233, _S223 * partial_0[_S224 + u32(1)].x * _S230.w, _S221, _S222, partial_0[_S224 + u32(1)].y, partial_0[_S224 + u32(1)].z, _S230.x);
            var gm_0 : f32;
            if(_S214)
            {
                var _S235 : bool = _S208 == _S220;
                var _S236 : bool;
                if(_S235)
                {
                    _S236 = _S220 == _S229;
                }
                else
                {
                    _S236 = false;
                }
                if(_S236)
                {
                    gm_0 = 6.0f;
                }
                else
                {
                    var _S237 : bool;
                    if(_S235)
                    {
                        _S237 = true;
                    }
                    else
                    {
                        _S237 = _S208 == _S229;
                    }
                    var _S238 : bool;
                    if(_S237)
                    {
                        _S238 = true;
                    }
                    else
                    {
                        _S238 = _S220 == _S229;
                    }
                    if(_S238)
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
            var dedcn_3 : f32 = dedcn_2 + _S234.dedcn_0;
            var cx_1 : f32 = cx_0 + gm_0 * _S234.wlx_0;
            var cs_1 : f32 = cs_0 + _S234.wlx_0;
            var _S239 : vec3<f32> = _S226 * vec3<f32>(_S231);
            var grad_7 : vec3<f32> = grad_6 - vec3<f32>((2.0f * gm_0 * _S234.wly_0 * _S231)) * _S239;
            var _S240 : vec3<f32> = vec3<f32>(_S234.wly_0) * _S239;
            var sx_7 : vec3<f32> = sx_6 + vec3<f32>(_S240.x) * _S239;
            var sy_7 : vec3<f32> = sy_6 + vec3<f32>(_S240.y) * _S239;
            var sz_7 : vec3<f32> = sz_6 + vec3<f32>(_S240.z) * _S239;
            energy_2 = energy_2 + _S234.energy_0;
            dedcn_2 = dedcn_3;
            cx_0 = cx_1;
            cs_0 = cs_1;
            grad_6 = grad_7;
            sx_6 = sx_7;
            sy_6 = sy_7;
            sz_6 = sz_7;
            b_3 = b_3 + u32(1);
        }
        var _S241 : vec3<f32> = _S217 * vec3<f32>(_S218);
        var grad_8 : vec3<f32> = grad_6 - vec3<f32>((2.0f * cx_0 * _S218)) * _S241;
        var _S242 : vec3<f32> = vec3<f32>(cs_0) * _S241;
        var sx_8 : vec3<f32> = sx_6 + vec3<f32>(_S242.x) * _S241;
        var sy_8 : vec3<f32> = sy_6 + vec3<f32>(_S242.y) * _S241;
        var sz_8 : vec3<f32> = sz_6 + vec3<f32>(_S242.z) * _S241;
        a_3 = a_3 + u32(256);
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
        save_partial_0(u32(5) * (u32(8) * _S208 + u32(4) + _S209));
    }
    return;
}

fn atom_partial_0( i_7 : u32) -> u32
{
    return u32(5) * (u32(8) * cfg_0.dims_0.x + i_7);
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_gather(@builtin(global_invocation_id) gid_4 : vec3<u32>)
{
    var r_2 : u32;
    var _S243 : u32 = gid_4.x;
    if(_S243 >= (cfg_0.dims_0.x))
    {
        return;
    }
    var _S244 : vec4<f32> = vec4<f32>(0.0f);
    var acc_0 : array<vec4<f32>, i32(5)>;
    acc_0[i32(0)] = _S244;
    acc_0[i32(1)] = _S244;
    acc_0[i32(2)] = _S244;
    acc_0[i32(3)] = _S244;
    acc_0[i32(4)] = _S244;
    var s_0 : u32 = u32(0);
    for(;;)
    {
        if(s_0 < u32(8))
        {
        }
        else
        {
            break;
        }
        var _S245 : u32 = u32(5) * (u32(8) * _S243 + s_0);
        r_2 = u32(0);
        for(;;)
        {
            if(r_2 < u32(5))
            {
            }
            else
            {
                break;
            }
            acc_0[r_2] = acc_0[r_2] + partial_0[_S245 + r_2];
            r_2 = r_2 + u32(1);
        }
        s_0 = s_0 + u32(1);
    }
    var _S246 : u32 = atom_partial_0(_S243);
    r_2 = u32(0);
    for(;;)
    {
        if(r_2 < u32(5))
        {
        }
        else
        {
            break;
        }
        partial_0[_S246 + r_2] = acc_0[r_2];
        r_2 = r_2 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_cn_gradient(@builtin(workgroup_id) gid_5 : vec3<u32>, @builtin(local_invocation_index) lane_5 : u32)
{
    var _S247 : u32 = gid_5.x;
    var _S248 : u32 = cfg_0.dims_0.x;
    var _S249 : u32 = atom_partial_0(_S247);
    var _S250 : vec3<f32> = vec3<f32>(0.0f);
    var _S251 : u32 = u32(16) * _S247;
    var g_0 : vec3<f32>;
    var sx_9 : vec3<f32>;
    var sy_9 : vec3<f32>;
    var sz_9 : vec3<f32>;
    if(weights_0[_S251 + u32(15)] == 0.0f)
    {
        var _S252 : f32 = partial_0[_S249 + u32(1)].w;
        var j_6 : u32 = lane_5;
        var g_1 : vec3<f32> = _S250;
        var sx_10 : vec3<f32> = _S250;
        var sy_10 : vec3<f32> = _S250;
        var sz_10 : vec3<f32> = _S250;
        for(;;)
        {
            if(j_6 < _S248)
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
            var _S253 : f32 = _S252 + partial_0[atom_partial_0(j_6) + u32(1)].w;
            if(_S253 == 0.0f)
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
            var _S254 : vec3<f32> = pos_0[j_6].xyz - pos_0[_S247].xyz;
            var _S255 : Bounds_0 = image_bounds_0(_S254, sqrt(cfg_0.cutoffs_0.x));
            var _S256 : f32 = atoms_0[_S247].radial_0.x + atoms_0[j_6].radial_0.x;
            var x_4 : i32 = _S255.lo_0.x;
            g_0 = g_1;
            sx_9 = sx_10;
            sy_9 = sy_10;
            sz_9 = sz_10;
            for(;;)
            {
                if(x_4 <= (_S255.hi_0.x))
                {
                }
                else
                {
                    break;
                }
                var y_3 : i32 = _S255.lo_0.y;
                for(;;)
                {
                    if(y_3 <= (_S255.hi_0.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var z_3 : i32 = _S255.lo_0.z;
                    var g_2 : vec3<f32> = g_0;
                    var sx_11 : vec3<f32> = sx_9;
                    var sy_11 : vec3<f32> = sy_9;
                    var sz_11 : vec3<f32> = sz_9;
                    for(;;)
                    {
                        if(z_3 <= (_S255.hi_0.z))
                        {
                        }
                        else
                        {
                            break;
                        }
                        var _S257 : vec3<f32> = _S254 + lattice_mul_0(vec3<i32>(x_4, y_3, z_3));
                        var _S258 : f32 = dot(_S257, _S257);
                        var _S259 : bool;
                        if(_S258 < 0.00009999999747379f)
                        {
                            _S259 = true;
                        }
                        else
                        {
                            _S259 = _S258 > (cfg_0.cutoffs_0.x);
                        }
                        if(_S259)
                        {
                            z_3 = z_3 + i32(1);
                            continue;
                        }
                        var _S260 : f32 = inverseSqrt(_S258);
                        var _S261 : vec3<f32> = vec3<f32>((-16.0f * _S256 * _S260 * _S260 * _S260 * sigmoid_0(16.0f * (_S256 * _S260 - 1.0f)).y * _S253)) * _S257;
                        var sx_12 : vec3<f32> = sx_11 + vec3<f32>((0.5f * _S261.x)) * _S257;
                        var sy_12 : vec3<f32> = sy_11 + vec3<f32>((0.5f * _S261.y)) * _S257;
                        var sz_12 : vec3<f32> = sz_11 + vec3<f32>((0.5f * _S261.z)) * _S257;
                        g_2 = g_2 - _S261;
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
                x_4 = x_4 + i32(1);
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
        g_0 = _S250;
        sx_9 = _S250;
        sy_9 = _S250;
        sz_9 = _S250;
    }
    red0_0[lane_5] = vec4<f32>(g_0, 0.0f);
    red1_0[lane_5] = vec4<f32>(sx_9, 0.0f);
    red2_0[lane_5] = vec4<f32>(sy_9, 0.0f);
    red3_0[lane_5] = vec4<f32>(sz_9, 0.0f);
    red4_0[lane_5] = vec4<f32>(0.0f);
    reduce_five_0(lane_5);
    if(lane_5 == u32(0))
    {
        var _S262 : u32 = u32(2) * _S247;
        output_0[u32(5) + _S262] = vec4<f32>(partial_0[_S249].xyz, weights_0[_S251 + u32(14)]);
        output_0[u32(6) + _S262] = partial_0[_S249 + u32(1)] + red0_0[i32(0)];
        partial_0[_S249 + u32(2)] = partial_0[_S249 + u32(2)] + red1_0[i32(0)];
        partial_0[_S249 + u32(3)] = partial_0[_S249 + u32(3)] + red2_0[i32(0)];
        partial_0[_S249 + u32(4)] = partial_0[_S249 + u32(4)] + red3_0[i32(0)];
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn periodic_result(@builtin(local_invocation_index) lane_6 : u32)
{
    var _S263 : vec4<f32> = vec4<f32>(0.0f);
    var i_8 : u32 = lane_6;
    var e_0 : vec4<f32> = _S263;
    var sx_13 : vec4<f32> = _S263;
    var sy_13 : vec4<f32> = _S263;
    var sz_13 : vec4<f32> = _S263;
    var net_0 : vec4<f32> = _S263;
    for(;;)
    {
        if(i_8 < (cfg_0.dims_0.x))
        {
        }
        else
        {
            break;
        }
        var _S264 : u32 = u32(2) * i_8;
        var e_1 : vec4<f32> = e_0 + vec4<f32>(output_0[u32(5) + _S264].xyz, weights_0[u32(16) * i_8 + u32(15)]);
        var _S265 : u32 = atom_partial_0(i_8);
        var sx_14 : vec4<f32> = sx_13 + partial_0[_S265 + u32(2)];
        var sy_14 : vec4<f32> = sy_13 + partial_0[_S265 + u32(3)];
        var sz_14 : vec4<f32> = sz_13 + partial_0[_S265 + u32(4)];
        var net_1 : vec4<f32> = net_0 + vec4<f32>(output_0[u32(6) + _S264].xyz, 0.0f);
        i_8 = i_8 + u32(64);
        e_0 = e_1;
        sx_13 = sx_14;
        sy_13 = sy_14;
        sz_13 = sz_14;
        net_0 = net_1;
    }
    red0_0[lane_6] = e_0;
    red1_0[lane_6] = sx_13;
    red2_0[lane_6] = sy_13;
    red3_0[lane_6] = sz_13;
    red4_0[lane_6] = net_0;
    reduce_five_0(lane_6);
    if(lane_6 == u32(0))
    {
        output_0[i32(0)] = red0_0[i32(0)] + vec4<f32>(0.0f, 0.0f, 0.0f, f32((bitcast<u32>((images_0[i32(7)].z)))));
        output_0[i32(1)] = red1_0[i32(0)];
        output_0[i32(2)] = red2_0[i32(0)];
        output_0[i32(3)] = red3_0[i32(0)];
        output_0[i32(4)] = red4_0[i32(0)];
    }
    return;
}
