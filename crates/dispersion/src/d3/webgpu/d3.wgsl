// Generated from Slang source `d3/webgpu/d3.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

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

@binding(5) @group(0) var<storage, read_write> link_0 : array<u32>;

@binding(4) @group(0) var<storage, read_write> weights_0 : array<f32>;

@binding(3) @group(0) var<storage, read> tables_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> partial_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> output_0 : array<vec4<f32>>;

fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstTrailingBit(value_0);
    return _S1;
}

fn valid_position_0( p_0 : vec3<f32>) -> bool
{
    var _S2 : vec3<u32> = vec3<u32>(u32(2139095040));
    var _S3 : bool;
    if((all(((((bitcast<vec3<u32>>((p_0))) & (_S2))) != _S2))))
    {
        _S3 = (all(((abs(p_0)) <= vec3<f32>(4096.0f))));
    }
    else
    {
        _S3 = false;
    }
    return _S3;
}

var<workgroup> tile_0 : array<vec4<f32>, i32(64)>;

fn sigmoid_0( t_0 : f32) -> vec2<f32>
{
    var _S4 : f32 = exp(- abs(t_0));
    var _S5 : f32 = 1.0f / (1.0f + _S4);
    var _S6 : f32 = _S4 * _S5;
    return vec2<f32>(select(_S6, _S5, t_0 >= 0.0f), _S6 * _S5);
}

fn ref_cn_0( i_0 : u32,  r_0 : u32) -> f32
{
    return atoms_0[i_0].refs_0[r_0 / u32(4)][r_0 % u32(4)];
}

fn proj_base_0( a_0 : u32,  s_0 : u32) -> u32
{
    return u32(2) * cfg_0.dims_0.x + u32(2) * (a_0 * cfg_0.dims_0.y + s_0);
}

@compute
@workgroup_size(64, 1, 1)
fn coordination_weights(@builtin(workgroup_id) gid_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var error_0 : f32;
    var cn_0 : f32;
    var cn_1 : f32;
    var t_1 : u32;
    var lo_0 : u32;
    var hi_0 : u32;
    var _S7 : u32 = cfg_0.dims_0.x;
    var _S8 : u32 = (_S7 + u32(31)) / u32(32);
    var _S9 : u32 = gid_0.x * u32(64) + lane_0;
    var _S10 : bool = _S9 < _S7;
    var _S11 : u32 = min(_S9, _S7 - u32(1));
    var _S12 : vec3<f32> = pos_0[_S11].xyz;
    var _S13 : f32 = atoms_0[_S11].radial_0.x;
    var error_1 : f32 = select(1.0f, 0.0f, valid_position_0(_S12));
    var base_0 : u32 = u32(0);
    var cn_2 : f32 = 0.0f;
    for(;;)
    {
        if(base_0 < _S7)
        {
        }
        else
        {
            break;
        }
        var _S14 : u32 = base_0 + lane_0;
        if(_S14 < _S7)
        {
            var _S15 : vec3<f32> = pos_0[_S14].xyz;
            tile_0[lane_0] = vec4<f32>(_S15, select(-1.0f, atoms_0[_S14].radial_0.x, valid_position_0(_S15)));
        }
        workgroupBarrier();
        var _S16 : u32 = min(u32(64), _S7 - base_0);
        error_0 = error_1;
        t_1 = u32(0);
        cn_0 = cn_2;
        lo_0 = u32(0);
        hi_0 = u32(0);
        for(;;)
        {
            if(t_1 < _S16)
            {
            }
            else
            {
                break;
            }
            var _S17 : vec4<f32> = tile_0[t_1];
            var _S18 : f32 = tile_0[t_1].w;
            var lo_1 : u32;
            var hi_1 : u32;
            if(_S18 < 0.0f)
            {
                error_0 = 1.0f;
                lo_1 = lo_0;
                hi_1 = hi_0;
                t_1 = t_1 + u32(1);
                lo_0 = lo_1;
                hi_0 = hi_1;
                continue;
            }
            if((base_0 + t_1) == _S9)
            {
                lo_1 = lo_0;
                hi_1 = hi_0;
                t_1 = t_1 + u32(1);
                lo_0 = lo_1;
                hi_0 = hi_1;
                continue;
            }
            var _S19 : vec3<f32> = _S12 - _S17.xyz;
            var _S20 : f32 = dot(_S19, _S19);
            if(_S20 < 0.00009999999747379f)
            {
                error_0 = 1.0f;
                lo_1 = lo_0;
                hi_1 = hi_0;
                t_1 = t_1 + u32(1);
                lo_0 = lo_1;
                hi_0 = hi_1;
                continue;
            }
            if(_S20 <= (cfg_0.cutoffs_0.x))
            {
                var _S21 : f32 = _S13 + _S18;
                var _S22 : f32 = inverseSqrt(_S20);
                cn_1 = cn_0 + sigmoid_0(16.0f * (_S21 * _S22 - 1.0f)).x;
            }
            else
            {
                cn_1 = cn_0;
            }
            if(_S20 <= (cfg_0.cutoffs_0.z))
            {
                if(t_1 < u32(32))
                {
                    lo_1 = (lo_0 | (((u32(1) << (t_1)))));
                    hi_1 = hi_0;
                }
                else
                {
                    var hi_2 : u32 = (hi_0 | (((u32(1) << ((t_1 - u32(32)))))));
                    lo_1 = lo_0;
                    hi_1 = hi_2;
                }
            }
            else
            {
                lo_1 = lo_0;
                hi_1 = hi_0;
            }
            cn_0 = cn_1;
            t_1 = t_1 + u32(1);
            lo_0 = lo_1;
            hi_0 = hi_1;
        }
        if(_S10)
        {
            var _S23 : u32 = base_0 / u32(32);
            var _S24 : u32 = _S9 * _S8 + _S23;
            link_0[_S24] = lo_0;
            if((_S23 + u32(1)) < _S8)
            {
                link_0[_S24 + u32(1)] = hi_0;
            }
        }
        workgroupBarrier();
        var base_1 : u32 = base_0 + u32(64);
        error_1 = error_0;
        base_0 = base_1;
        cn_2 = cn_0;
    }
    if(!_S10)
    {
        return;
    }
    var w_0 : array<f32, i32(7)>;
    w_0[i32(0)] = 0.0f;
    w_0[i32(1)] = 0.0f;
    w_0[i32(2)] = 0.0f;
    w_0[i32(3)] = 0.0f;
    w_0[i32(4)] = 0.0f;
    w_0[i32(5)] = 0.0f;
    w_0[i32(6)] = 0.0f;
    var dw_0 : array<f32, i32(7)>;
    dw_0[i32(0)] = 0.0f;
    dw_0[i32(1)] = 0.0f;
    dw_0[i32(2)] = 0.0f;
    dw_0[i32(3)] = 0.0f;
    dw_0[i32(4)] = 0.0f;
    dw_0[i32(5)] = 0.0f;
    dw_0[i32(6)] = 0.0f;
    var _S25 : u32 = atoms_0[_S9].info_0.y;
    if(error_1 == 0.0f)
    {
        var logs_0 : array<f32, i32(7)>;
        logs_0[i32(0)] = 0.0f;
        logs_0[i32(1)] = 0.0f;
        logs_0[i32(2)] = 0.0f;
        logs_0[i32(3)] = 0.0f;
        logs_0[i32(4)] = 0.0f;
        logs_0[i32(5)] = 0.0f;
        logs_0[i32(6)] = 0.0f;
        error_0 = -1.00000001504746622e+30f;
        t_1 = u32(0);
        for(;;)
        {
            if(t_1 < _S25)
            {
            }
            else
            {
                break;
            }
            var _S26 : f32 = cn_2 - ref_cn_0(_S9, t_1);
            var _S27 : f32 = -4.0f * _S26 * _S26;
            logs_0[t_1] = _S27;
            var _S28 : f32 = max(error_0, _S27);
            var _S29 : u32 = t_1 + u32(1);
            error_0 = _S28;
            t_1 = _S29;
        }
        if(error_0 < -700.0f)
        {
            error_1 = 1.0f;
        }
        else
        {
            t_1 = u32(0);
            cn_0 = 0.0f;
            cn_1 = 0.0f;
            for(;;)
            {
                if(t_1 < _S25)
                {
                }
                else
                {
                    break;
                }
                var _S30 : f32 = exp(logs_0[t_1] - error_0);
                logs_0[t_1] = _S30;
                var norm_0 : f32 = cn_0 + _S30;
                var mean_cn_0 : f32 = cn_1 + _S30 * ref_cn_0(_S9, t_1);
                t_1 = t_1 + u32(1);
                cn_0 = norm_0;
                cn_1 = mean_cn_0;
            }
            var mean_cn_1 : f32 = cn_1 / cn_0;
            t_1 = u32(0);
            for(;;)
            {
                if(t_1 < _S25)
                {
                }
                else
                {
                    break;
                }
                var _S31 : f32 = logs_0[t_1] / cn_0;
                w_0[t_1] = _S31;
                dw_0[t_1] = 8.0f * _S31 * (ref_cn_0(_S9, t_1) - mean_cn_1);
                t_1 = t_1 + u32(1);
            }
        }
    }
    t_1 = u32(0);
    for(;;)
    {
        if(t_1 < u32(7))
        {
        }
        else
        {
            break;
        }
        var _S32 : u32 = u32(16) * _S9;
        weights_0[_S32 + t_1] = w_0[t_1];
        weights_0[_S32 + u32(7) + t_1] = dw_0[t_1];
        t_1 = t_1 + u32(1);
    }
    var _S33 : u32 = u32(16) * _S9;
    weights_0[_S33 + u32(14)] = cn_2;
    weights_0[_S33 + u32(15)] = error_1;
    var _S34 : u32 = cfg_0.dims_0.y;
    var _S35 : u32 = atoms_0[_S9].info_0.x;
    lo_0 = u32(0);
    for(;;)
    {
        if(lo_0 < _S34)
        {
        }
        else
        {
            break;
        }
        var _S36 : u32 = _S35 * _S34 + lo_0;
        var _S37 : u32 = _S34 * _S34 + u32(49) * _S36;
        var _S38 : vec4<f32> = vec4<f32>(0.0f);
        var yhi_0 : vec4<f32> = _S38;
        hi_0 = u32(0);
        var ylo_0 : vec4<f32> = _S38;
        for(;;)
        {
            if(hi_0 < _S25)
            {
            }
            else
            {
                break;
            }
            var _S39 : u32 = _S37 + u32(7) * hi_0;
            var ylo_1 : vec4<f32> = ylo_0 + vec4<f32>(w_0[hi_0]) * vec4<f32>(tables_0[_S39], tables_0[_S39 + u32(1)], tables_0[_S39 + u32(2)], tables_0[_S39 + u32(3)]);
            yhi_0 = yhi_0 + vec4<f32>(w_0[hi_0]) * vec4<f32>(tables_0[_S39 + u32(4)], tables_0[_S39 + u32(5)], tables_0[_S39 + u32(6)], 0.0f);
            hi_0 = hi_0 + u32(1);
            ylo_0 = ylo_1;
        }
        yhi_0[i32(3)] = 1.33333337306976318f * tables_0[_S36];
        var _S40 : u32 = proj_base_0(_S9, lo_0);
        partial_0[_S40] = ylo_0;
        partial_0[_S40 + u32(1)] = yhi_0;
        lo_0 = lo_0 + u32(1);
    }
    return;
}

struct Ref8_0
{
     lo_2 : vec4<f32>,
     hi_3 : vec4<f32>,
};

fn Ref8_x24init_0( lo_3 : vec4<f32>,  hi_4 : vec4<f32>) -> Ref8_0
{
    var _S41 : Ref8_0;
    _S41.lo_2 = lo_3;
    _S41.hi_3 = hi_4;
    return _S41;
}

fn load_ref8_0( i_1 : u32,  offset_0 : u32) -> Ref8_0
{
    var _S42 : u32 = u32(16) * i_1 + offset_0;
    return Ref8_x24init_0(vec4<f32>(weights_0[_S42], weights_0[_S42 + u32(1)], weights_0[_S42 + u32(2)], weights_0[_S42 + u32(3)]), vec4<f32>(weights_0[_S42 + u32(4)], weights_0[_S42 + u32(5)], weights_0[_S42 + u32(6)], 0.0f));
}

var<workgroup> tile_aux_0 : array<f32, i32(64)>;

fn dot8_0( lo_4 : vec4<f32>,  hi_5 : vec4<f32>,  w_1 : Ref8_0) -> f32
{
    return dot(lo_4, w_1.lo_2) + dot(hi_5, w_1.hi_3);
}

fn pair_damping_0( i_2 : u32,  j_0 : u32,  x_0 : f32,  ratio_0 : f32,  rvdw_0 : f32,  c6_0 : f32) -> vec3<f32>
{
    var _S43 : u32 = cfg_0.flags_0.x;
    var _S44 : f32 = 1.0f / x_0;
    var _S45 : f32 = _S44 * _S44 * _S44;
    var _S46 : f32 = _S45 * _S44;
    var _S47 : f32 = sqrt(x_0);
    if(_S43 == u32(0))
    {
        var _S48 : f32 = cfg_0.damping_0.x * sqrt(ratio_0) + cfg_0.damping_0.y;
        var _S49 : f32 = _S48 * _S48;
        var _S50 : f32 = max(x_0, _S49);
        var _S51 : f32 = x_0 / _S50;
        var _S52 : f32 = _S49 / _S50;
        var _S53 : f32 = 1.0f / _S50;
        var _S54 : f32 = _S53 * _S53 * _S53;
        var _S55 : f32 = _S51 * _S51 * _S51;
        var _S56 : f32 = _S52 * _S52 * _S52;
        var _S57 : f32 = _S54 / (_S55 + _S56);
        var _S58 : f32 = _S54 * _S53 / (_S55 * _S51 + _S56 * _S52);
        var _S59 : f32 = cfg_0.scales_0.x * _S57 + cfg_0.scales_0.y * ratio_0 * _S58;
        var _S60 : f32 = x_0 * _S57;
        var _S61 : f32 = x_0 * _S58;
        return vec3<f32>(_S59, -6.0f * cfg_0.scales_0.x * _S60 * _S60 - 8.0f * cfg_0.scales_0.y * ratio_0 * _S61 * _S61 * x_0, - _S59);
    }
    var _S62 : f32 = cfg_0.scales_0.w - 2.0f;
    var _S63 : f32 = cfg_0.scales_0.w;
    if(_S43 == u32(1))
    {
        var _S64 : vec2<f32> = sigmoid_0(_S62 * log(_S47 / (cfg_0.damping_0.x * rvdw_0)) - 1.79175949096679688f);
        var _S65 : vec2<f32> = sigmoid_0(_S63 * log(_S47 / (cfg_0.damping_0.y * rvdw_0)) - 1.79175949096679688f);
        var _S66 : f32 = _S64.x;
        var _S67 : f32 = _S65.x;
        var _S68 : f32 = cfg_0.scales_0.x * _S66 * _S45 + cfg_0.scales_0.y * ratio_0 * _S67 * _S46;
        return vec3<f32>(_S68, cfg_0.scales_0.x * ((-6.0f * _S66 + _S62 * _S64.y) * _S45 * _S44) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S67 + _S63 * _S65.y) * _S46 * _S44), - _S68);
    }
    if(_S43 == u32(2))
    {
        var _S69 : f32 = cfg_0.damping_0.z;
        var _S70 : f32 = _S69 * rvdw_0;
        var _S71 : vec2<f32> = sigmoid_0(_S62 * log(_S47 / (cfg_0.damping_0.x * rvdw_0) + _S70) - 1.79175949096679688f);
        var _S72 : vec2<f32> = sigmoid_0(_S63 * log(_S47 / (cfg_0.damping_0.y * rvdw_0) + _S70) - 1.79175949096679688f);
        var _S73 : f32 = _S71.x;
        var _S74 : f32 = _S72.x;
        var _S75 : f32 = cfg_0.scales_0.x * _S73 * _S45 + cfg_0.scales_0.y * ratio_0 * _S74 * _S46;
        return vec3<f32>(_S75, cfg_0.scales_0.x * ((-6.0f * _S73 * _S44 + _S62 * _S71.y / (x_0 + cfg_0.damping_0.x * _S69 * rvdw_0 * rvdw_0 * _S47)) * _S45) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S74 * _S44 + _S63 * _S72.y / (x_0 + cfg_0.damping_0.y * _S69 * rvdw_0 * rvdw_0 * _S47)) * _S46), - _S75);
    }
    if(_S43 == u32(3))
    {
        var _S76 : f32 = cfg_0.damping_0.x * sqrt(ratio_0) + cfg_0.damping_0.y;
        var _S77 : f32 = cfg_0.damping_0.z;
        var _S78 : f32 = _S77 + 6.0f;
        var _S79 : vec2<f32> = sigmoid_0(_S78 * log(_S47 / _S76));
        var _S80 : f32 = _S77 + 8.0f;
        var _S81 : vec2<f32> = sigmoid_0(_S80 * log(_S47 / _S76));
        var _S82 : f32 = _S79.x;
        var _S83 : f32 = _S81.x;
        var _S84 : f32 = cfg_0.scales_0.x * _S82 * _S45 + cfg_0.scales_0.y * ratio_0 * _S83 * _S46;
        return vec3<f32>(_S84, cfg_0.scales_0.x * ((-6.0f * _S82 + _S78 * _S79.y) * _S45 * _S44) + cfg_0.scales_0.y * ratio_0 * ((-8.0f * _S83 + _S80 * _S81.y) * _S46 * _S44), - _S84);
    }
    if(_S43 == u32(4))
    {
        var _S85 : f32 = sqrt(ratio_0);
        var _S86 : f32 = cfg_0.damping_0.z * _S85 + cfg_0.damping_0.w;
        var _S87 : f32 = _S86 * _S86;
        var _S88 : f32 = max(x_0, _S87);
        var _S89 : f32 = x_0 / _S88;
        var _S90 : f32 = _S87 / _S88;
        var _S91 : f32 = 1.0f / _S88;
        var _S92 : f32 = _S91 * _S91 * _S91 / (_S89 * _S89 * _S89 + _S90 * _S90 * _S90);
        var _S93 : vec2<f32> = sigmoid_0(cfg_0.damping_0.y * _S85 - _S47);
        var _S94 : f32 = cfg_0.scales_0.x + cfg_0.damping_0.x * _S93.x;
        var _S95 : f32 = x_0 * _S92;
        var _S96 : f32 = _S94 * _S92;
        return vec3<f32>(_S96, - cfg_0.damping_0.x * _S93.y / _S47 * _S92 + _S94 * (-6.0f * _S95 * _S95), - _S96);
    }
    var _S97 : f32 = x_0 * x_0 * x_0;
    var _S98 : f32 = _S97 * x_0;
    var _S99 : f32 = cfg_0.damping_0.x / f32(atoms_0[i_2].info_0.x + atoms_0[j_0].info_0.x + u32(2)) * c6_0;
    var _S100 : f32 = _S99 * ratio_0;
    var _S101 : f32 = max(_S97, _S99);
    var _S102 : f32 = max(_S98, _S100);
    var _S103 : f32 = 1.0f / _S101 / (_S97 / _S101 + _S99 / _S101);
    var _S104 : f32 = 1.0f / _S102 / (_S98 / _S102 + _S100 / _S102);
    return vec3<f32>(cfg_0.scales_0.x * _S103 + cfg_0.scales_0.y * ratio_0 * _S104, -6.0f * cfg_0.scales_0.x * x_0 * x_0 * _S103 * _S103 - 8.0f * cfg_0.scales_0.y * ratio_0 * _S97 * _S104 * _S104, - (cfg_0.scales_0.x * _S97 * _S103 * _S103 + cfg_0.scales_0.y * ratio_0 * _S98 * _S104 * _S104));
}

@compute
@workgroup_size(64, 1, 1)
fn two_body(@builtin(workgroup_id) gid_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var _S105 : u32 = cfg_0.dims_0.x;
    var _S106 : u32 = cfg_0.dims_0.y;
    var _S107 : u32 = gid_1.x * u32(64) + lane_1;
    var _S108 : bool = _S107 < _S105;
    var _S109 : u32 = min(_S107, _S105 - u32(1));
    var _S110 : vec3<f32> = pos_0[_S109].xyz;
    var _S111 : u32 = atoms_0[_S109].info_0.x;
    var _S112 : f32 = 3.0f * atoms_0[_S109].radial_0.y;
    var _S113 : Ref8_0 = load_ref8_0(_S109, u32(0));
    var _S114 : Ref8_0 = load_ref8_0(_S109, u32(7));
    var _S115 : vec3<f32> = vec3<f32>(0.0f);
    var base_2 : u32 = u32(0);
    var bj_0 : f32 = 0.0f;
    var grad_0 : vec3<f32> = _S115;
    var dedcn_0 : f32 = 0.0f;
    for(;;)
    {
        if(base_2 < _S105)
        {
        }
        else
        {
            break;
        }
        var _S116 : u32 = base_2 + lane_1;
        if(_S116 < _S105)
        {
            tile_0[lane_1] = vec4<f32>(pos_0[_S116].xyz, (bitcast<f32>((atoms_0[_S116].info_0.x))));
            tile_aux_0[lane_1] = atoms_0[_S116].radial_0.y;
        }
        workgroupBarrier();
        var _S117 : u32 = min(u32(64), _S105 - base_2);
        var t_2 : u32 = u32(0);
        var bj_1 : f32 = bj_0;
        var grad_1 : vec3<f32> = grad_0;
        var dedcn_1 : f32 = dedcn_0;
        for(;;)
        {
            if(t_2 < _S117)
            {
            }
            else
            {
                break;
            }
            var _S118 : u32 = base_2 + t_2;
            var _S119 : vec4<f32> = tile_0[t_2];
            var _S120 : vec3<f32> = tile_0[t_2].xyz - _S110;
            var _S121 : f32 = dot(_S120, _S120);
            var _S122 : bool;
            if(!_S108)
            {
                _S122 = true;
            }
            else
            {
                _S122 = _S118 == _S107;
            }
            var _S123 : bool;
            if(_S122)
            {
                _S123 = true;
            }
            else
            {
                _S123 = _S121 < 0.00009999999747379f;
            }
            var _S124 : bool;
            if(_S123)
            {
                _S124 = true;
            }
            else
            {
                _S124 = _S121 > (cfg_0.cutoffs_0.y);
            }
            if(_S124)
            {
                t_2 = t_2 + u32(1);
                continue;
            }
            var _S125 : u32 = proj_base_0(_S118, _S111);
            var _S126 : vec4<f32> = partial_0[_S125];
            var _S127 : vec4<f32> = partial_0[_S125 + u32(1)];
            var _S128 : f32 = dot8_0(partial_0[_S125], partial_0[_S125 + u32(1)], _S113);
            if(_S128 <= 0.0f)
            {
                t_2 = t_2 + u32(1);
                continue;
            }
            var _S129 : vec3<f32> = pair_damping_0(_S107, _S118, _S121, _S112 * tile_aux_0[t_2], tables_0[_S111 * _S106 + (bitcast<u32>((_S119.w)))], _S128);
            var grad_2 : vec3<f32> = grad_1 + vec3<f32>((_S128 * _S129.y)) * _S120;
            var dedcn_2 : f32 = dedcn_1 + dot8_0(_S126, _S127, _S114) * _S129.z;
            bj_1 = bj_1 - 0.5f * _S128 * _S129.x;
            grad_1 = grad_2;
            dedcn_1 = dedcn_2;
            t_2 = t_2 + u32(1);
        }
        workgroupBarrier();
        base_2 = base_2 + u32(64);
        bj_0 = bj_1;
        grad_0 = grad_1;
        dedcn_0 = dedcn_1;
    }
    if(_S108)
    {
        var _S130 : u32 = u32(2) * _S107;
        partial_0[_S130] = vec4<f32>(bj_0, bj_0, 0.0f, 0.0f);
        partial_0[_S130 + u32(1)] = vec4<f32>(grad_0, dedcn_0);
    }
    return;
}

struct AtmTerm_0
{
     energy_0 : f32,
     dedcn_3 : f32,
     wlx_0 : f32,
     wly_0 : f32,
};

fn atm_triangle_0( x_1 : f32,  y_0 : f32,  z_0 : f32,  irij_0 : f32,  irik_0 : f32,  irjk_0 : f32,  r0_0 : f32,  s9s_0 : f32,  s9d_0 : f32,  sik_0 : f32,  dik_0 : f32,  sjk_0 : f32) -> AtmTerm_0
{
    var _S131 : f32 = irij_0 * irik_0;
    var _S132 : f32 = irij_0 * irjk_0;
    var _S133 : f32 = irik_0 * irjk_0;
    var _S134 : f32 = (x_1 + y_0 - z_0) * (0.5f * _S131);
    var _S135 : f32 = (x_1 + z_0 - y_0) * (0.5f * _S132);
    var _S136 : f32 = (y_0 + z_0 - x_1) * (0.5f * _S133);
    var _S137 : f32 = _S131 * irjk_0;
    var _S138 : f32 = _S134 * _S135 * _S136;
    var _S139 : f32 = 1.0f + 3.0f * _S138;
    var _S140 : f32 = log2(r0_0 * _S137) * (cfg_0.scales_0.w / 3.0f) + 2.58496260643005371f;
    var _S141 : f32 = exp2(- abs(_S140));
    var _S142 : f32 = 1.0f / (1.0f + _S141);
    var _S143 : f32 = _S141 * _S142;
    var _S144 : bool = _S140 >= 0.0f;
    var _S145 : f32 = select(_S142, _S143, _S144) * (_S137 * _S137 * _S137);
    var _S146 : f32 = s9s_0 * sik_0 * sjk_0 * _S145;
    var _S147 : f32 = cfg_0.scales_0.w / 6.0f * _S139 * select(_S143, _S142, _S144) - 1.5f - 7.5f * _S138;
    var _S148 : f32 = _S131 * _S135 * _S136;
    var _S149 : f32 = _S132 * _S134 * _S136;
    var _S150 : f32 = _S133 * _S134 * _S135;
    var result_value_0 : AtmTerm_0;
    result_value_0.energy_0 = 0.0f;
    result_value_0.dedcn_3 = 0.0f;
    result_value_0.wlx_0 = 0.0f;
    result_value_0.wly_0 = 0.0f;
    result_value_0.energy_0 = _S146 * _S139;
    result_value_0.dedcn_3 = sjk_0 * _S145 * _S139 * (s9d_0 * sik_0 + 0.5f * s9s_0 * dik_0);
    result_value_0.wlx_0 = _S146 * (_S147 + 1.5f * x_1 * (_S148 + _S149 - _S150));
    result_value_0.wly_0 = _S146 * (_S147 + 1.5f * y_0 * (_S148 + _S150 - _S149));
    return result_value_0;
}

var<workgroup> red0_0 : array<vec4<f32>, i32(64)>;

var<workgroup> red1_0 : array<vec4<f32>, i32(64)>;

@compute
@workgroup_size(64, 1, 1)
fn bj_atm(@builtin(workgroup_id) gid_2 : vec3<u32>, @builtin(local_invocation_index) lane_2 : u32)
{
    var _S151 : bool;
    var word_0 : u32;
    var stride_0 : u32;
    if((cfg_0.scales_0.z) == 0.0f)
    {
        return;
    }
    var _S152 : u32 = gid_2.x;
    var _S153 : u32 = (cfg_0.dims_0.x + u32(31)) / u32(32);
    var _S154 : u32 = _S152 * _S153;
    var _S155 : vec3<f32> = pos_0[_S152].xyz;
    var _S156 : u32 = atoms_0[_S152].info_0.x;
    var _S157 : Ref8_0 = load_ref8_0(_S152, u32(0));
    var _S158 : Ref8_0 = load_ref8_0(_S152, u32(7));
    var _S159 : f32 = cfg_0.scales_0.z;
    var _S160 : vec3<f32> = vec3<f32>(0.0f);
    var wj_0 : u32 = u32(0);
    var goal_0 : u32 = lane_2;
    var before_0 : u32 = u32(0);
    var energy_1 : f32 = 0.0f;
    var dedcn_4 : f32 = 0.0f;
    var grad_3 : vec3<f32> = _S160;
    for(;;)
    {
        var word_1 : u32 = u32(0);
        for(;;)
        {
            var _S161 : bool = wj_0 >= _S153;
            _S151 = _S161;
            if(_S161)
            {
                word_0 = word_1;
                break;
            }
            var word_2 : u32 = link_0[_S154 + wj_0];
            var _S162 : u32 = before_0 + countOneBits(link_0[_S154 + wj_0]);
            if(goal_0 < _S162)
            {
                word_0 = word_2;
                break;
            }
            wj_0 = wj_0 + u32(1);
            before_0 = _S162;
            word_1 = word_2;
        }
        if(_S151)
        {
            break;
        }
        stride_0 = before_0;
        var word_3 : u32 = word_0;
        for(;;)
        {
            if(stride_0 < goal_0)
            {
            }
            else
            {
                break;
            }
            var word_4 : u32 = (word_3 & ((word_3 - u32(1))));
            stride_0 = stride_0 + u32(1);
            word_3 = word_4;
        }
        var _S163 : u32 = u32(32) * wj_0 + firstbitlow_0(word_3);
        var _S164 : vec3<f32> = pos_0[_S163].xyz;
        var _S165 : u32 = atoms_0[_S163].info_0.x;
        var _S166 : u32 = proj_base_0(_S163, _S156);
        var _S167 : vec4<f32> = partial_0[_S166];
        var _S168 : vec4<f32> = partial_0[_S166 + u32(1)];
        var _S169 : f32 = dot8_0(partial_0[_S166], partial_0[_S166 + u32(1)], _S157);
        var energy_2 : f32;
        var dedcn_5 : f32;
        var grad_4 : vec3<f32>;
        if(_S169 <= 0.0f)
        {
            energy_2 = energy_1;
            dedcn_5 = dedcn_4;
            grad_4 = grad_3;
            goal_0 = goal_0 + u32(64);
            energy_1 = energy_2;
            dedcn_4 = dedcn_5;
            grad_3 = grad_4;
            continue;
        }
        var _S170 : f32 = inverseSqrt(_S169);
        var _S171 : f32 = _S159 * (_S169 * _S170);
        var _S172 : f32 = 0.5f * _S159 * dot8_0(_S167, _S168, _S158) * _S170;
        var _S173 : vec3<f32> = _S164 - _S155;
        var _S174 : f32 = dot(_S173, _S173);
        var _S175 : f32 = inverseSqrt(_S174);
        var _S176 : f32 = _S168.w;
        var _S177 : Ref8_0 = load_ref8_0(_S163, u32(0));
        var _S178 : u32 = _S163 * _S153;
        var _S179 : u32 = _S163 + u32(1);
        var _S180 : u32 = _S179 / u32(32);
        var wk_0 : u32 = _S180;
        energy_2 = energy_1;
        dedcn_5 = dedcn_4;
        var cx_0 : f32 = 0.0f;
        grad_4 = grad_3;
        for(;;)
        {
            if(wk_0 < _S153)
            {
            }
            else
            {
                break;
            }
            var bits_0 : u32 = (link_0[_S154 + wk_0] & (link_0[_S178 + wk_0]));
            var bits_1 : u32;
            if(wk_0 == _S180)
            {
                bits_1 = (bits_0 & ((~(((u32(1) << (((_S179 & (u32(31))))))) - u32(1)))));
            }
            else
            {
                bits_1 = bits_0;
            }
            var bits_2 : u32 = bits_1;
            for(;;)
            {
                if(bits_2 == u32(0))
                {
                    break;
                }
                var _S181 : u32 = u32(32) * wk_0 + firstbitlow_0(bits_2);
                var bits_3 : u32 = (bits_2 & ((bits_2 - u32(1))));
                var _S182 : vec3<f32> = pos_0[_S181].xyz;
                var _S183 : vec3<f32> = _S182 - _S155;
                var _S184 : f32 = dot(_S183, _S183);
                var _S185 : vec3<f32> = _S182 - _S164;
                var _S186 : f32 = dot(_S185, _S185);
                var _S187 : f32 = inverseSqrt(_S184);
                var _S188 : u32 = proj_base_0(_S181, _S156);
                var _S189 : u32 = proj_base_0(_S181, _S165);
                var _S190 : f32 = dot8_0(partial_0[_S188], partial_0[_S188 + u32(1)], _S157);
                var _S191 : f32 = inverseSqrt(max(_S190, 1.00000000317107685e-30f));
                var _S192 : f32 = dot8_0(partial_0[_S189], partial_0[_S189 + u32(1)], _S177);
                var _S193 : f32 = inverseSqrt(_S186);
                var _S194 : AtmTerm_0 = atm_triangle_0(_S174, _S184, _S186, _S175, _S187, _S193, _S176 * partial_0[_S188 + u32(1)].w * partial_0[_S189 + u32(1)].w, _S171, _S172, _S190 * _S191, dot8_0(partial_0[_S188], partial_0[_S188 + u32(1)], _S158) * _S191, sqrt(max(_S192, 0.0f)));
                var energy_3 : f32 = energy_2 + _S194.energy_0;
                var dedcn_6 : f32 = dedcn_5 + _S194.dedcn_3;
                var cx_1 : f32 = cx_0 + _S194.wlx_0;
                var grad_5 : vec3<f32> = grad_4 - vec3<f32>((2.0f * _S194.wly_0 * _S187)) * (_S183 * vec3<f32>(_S187));
                bits_2 = bits_3;
                energy_2 = energy_3;
                dedcn_5 = dedcn_6;
                cx_0 = cx_1;
                grad_4 = grad_5;
            }
            wk_0 = wk_0 + u32(1);
        }
        grad_4 = grad_4 - vec3<f32>((2.0f * cx_0 * _S175)) * (_S173 * vec3<f32>(_S175));
        goal_0 = goal_0 + u32(64);
        energy_1 = energy_2;
        dedcn_4 = dedcn_5;
        grad_3 = grad_4;
    }
    red0_0[lane_2] = vec4<f32>(energy_1 / 3.0f, 0.0f, energy_1 / 3.0f, 0.0f);
    red1_0[lane_2] = vec4<f32>(grad_3, dedcn_4);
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
        if(lane_2 < stride_0)
        {
            red0_0[lane_2] = red0_0[lane_2] + red0_0[lane_2 + stride_0];
            red1_0[lane_2] = red1_0[lane_2] + red1_0[lane_2 + stride_0];
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_2 == u32(0))
    {
        var _S195 : u32 = u32(2) * _S152;
        partial_0[_S195] = partial_0[_S195] + red0_0[i32(0)];
        partial_0[_S195 + u32(1)] = partial_0[_S195 + u32(1)] + red1_0[i32(0)];
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn cn_gradient(@builtin(workgroup_id) gid_3 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    var _S196 : u32 = cfg_0.dims_0.x;
    var _S197 : u32 = gid_3.x * u32(64) + lane_3;
    var _S198 : bool = _S197 < _S196;
    var _S199 : u32 = min(_S197, _S196 - u32(1));
    var _S200 : vec3<f32> = pos_0[_S199].xyz;
    var _S201 : f32 = atoms_0[_S199].radial_0.x;
    var _S202 : bool;
    if(_S198)
    {
        _S202 = weights_0[u32(16) * _S199 + u32(15)] == 0.0f;
    }
    else
    {
        _S202 = false;
    }
    var _S203 : f32 = select(0.0f, partial_0[u32(2) * _S199 + u32(1)].w, _S202);
    var _S204 : vec3<f32> = vec3<f32>(0.0f);
    var base_3 : u32 = u32(0);
    var grad_6 : vec3<f32> = _S204;
    for(;;)
    {
        if(base_3 < _S196)
        {
        }
        else
        {
            break;
        }
        var _S205 : u32 = base_3 + lane_3;
        if(_S205 < _S196)
        {
            var _S206 : bool = weights_0[u32(16) * _S205 + u32(15)] == 0.0f;
            tile_0[lane_3] = vec4<f32>(pos_0[_S205].xyz, select(0.0f, partial_0[u32(2) * _S205 + u32(1)].w, _S206));
            tile_aux_0[lane_3] = select(-1.0f, atoms_0[_S205].radial_0.x, _S206);
        }
        workgroupBarrier();
        var _S207 : u32 = min(u32(64), _S196 - base_3);
        var t_3 : u32 = u32(0);
        var grad_7 : vec3<f32> = grad_6;
        for(;;)
        {
            if(t_3 < _S207)
            {
            }
            else
            {
                break;
            }
            var _S208 : vec4<f32> = tile_0[t_3];
            var _S209 : f32 = _S203 + tile_0[t_3].w;
            var _S210 : bool;
            if(!_S202)
            {
                _S210 = true;
            }
            else
            {
                _S210 = (tile_aux_0[t_3]) < 0.0f;
            }
            var _S211 : bool;
            if(_S210)
            {
                _S211 = true;
            }
            else
            {
                _S211 = (base_3 + t_3) == _S197;
            }
            var _S212 : bool;
            if(_S211)
            {
                _S212 = true;
            }
            else
            {
                _S212 = _S209 == 0.0f;
            }
            if(_S212)
            {
                t_3 = t_3 + u32(1);
                continue;
            }
            var _S213 : vec3<f32> = _S200 - _S208.xyz;
            var _S214 : f32 = dot(_S213, _S213);
            var _S215 : bool;
            if(_S214 < 0.00009999999747379f)
            {
                _S215 = true;
            }
            else
            {
                _S215 = _S214 > (cfg_0.cutoffs_0.x);
            }
            if(_S215)
            {
                t_3 = t_3 + u32(1);
                continue;
            }
            var _S216 : f32 = inverseSqrt(_S214);
            var _S217 : f32 = _S201 + tile_aux_0[t_3];
            grad_7 = grad_7 + vec3<f32>((-16.0f * _S217 * _S216 * _S216 * _S216 * sigmoid_0(16.0f * (_S217 * _S216 - 1.0f)).y * _S209)) * _S213;
            t_3 = t_3 + u32(1);
        }
        workgroupBarrier();
        base_3 = base_3 + u32(64);
        grad_6 = grad_7;
    }
    if(_S198)
    {
        var _S218 : u32 = u32(2) * _S197;
        output_0[u32(5) + _S218] = vec4<f32>(partial_0[_S218].xyz, weights_0[u32(16) * _S197 + u32(14)]);
        output_0[u32(6) + _S218] = partial_0[_S218 + u32(1)] + vec4<f32>(grad_6, 0.0f);
    }
    return;
}

var<workgroup> red2_0 : array<vec4<f32>, i32(64)>;

var<workgroup> red3_0 : array<vec4<f32>, i32(64)>;

var<workgroup> red4_0 : array<vec4<f32>, i32(64)>;

@compute
@workgroup_size(64, 1, 1)
fn reduce_result(@builtin(local_invocation_index) lane_4 : u32)
{
    var _S219 : vec4<f32> = vec4<f32>(0.0f);
    var i_3 : u32 = lane_4;
    var e_0 : vec4<f32> = _S219;
    var sx_0 : vec4<f32> = _S219;
    var sy_0 : vec4<f32> = _S219;
    var sz_0 : vec4<f32> = _S219;
    var net_0 : vec4<f32> = _S219;
    for(;;)
    {
        if(i_3 < (cfg_0.dims_0.x))
        {
        }
        else
        {
            break;
        }
        var _S220 : u32 = u32(2) * i_3;
        var e_1 : vec4<f32> = e_0 + vec4<f32>(output_0[u32(5) + _S220].xyz, weights_0[u32(16) * i_3 + u32(15)]);
        var _S221 : vec3<f32> = output_0[u32(6) + _S220].xyz;
        var _S222 : vec3<f32> = pos_0[i_3].xyz - pos_0[i32(0)].xyz;
        var sx_1 : vec4<f32> = sx_0 + vec4<f32>(vec3<f32>(_S221.x) * _S222, 0.0f);
        var sy_1 : vec4<f32> = sy_0 + vec4<f32>(vec3<f32>(_S221.y) * _S222, 0.0f);
        var sz_1 : vec4<f32> = sz_0 + vec4<f32>(vec3<f32>(_S221.z) * _S222, 0.0f);
        var net_1 : vec4<f32> = net_0 + vec4<f32>(_S221, 0.0f);
        i_3 = i_3 + u32(64);
        e_0 = e_1;
        sx_0 = sx_1;
        sy_0 = sy_1;
        sz_0 = sz_1;
        net_0 = net_1;
    }
    red0_0[lane_4] = e_0;
    red1_0[lane_4] = sx_0;
    red2_0[lane_4] = sy_0;
    red3_0[lane_4] = sz_0;
    red4_0[lane_4] = net_0;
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
        if(lane_4 < stride_1)
        {
            red0_0[lane_4] = red0_0[lane_4] + red0_0[lane_4 + stride_1];
            red1_0[lane_4] = red1_0[lane_4] + red1_0[lane_4 + stride_1];
            red2_0[lane_4] = red2_0[lane_4] + red2_0[lane_4 + stride_1];
            red3_0[lane_4] = red3_0[lane_4] + red3_0[lane_4 + stride_1];
            red4_0[lane_4] = red4_0[lane_4] + red4_0[lane_4 + stride_1];
        }
        workgroupBarrier();
        stride_1 = stride_1 / u32(2);
    }
    if(lane_4 == u32(0))
    {
        output_0[i32(0)] = red0_0[i32(0)];
        output_0[i32(1)] = red1_0[i32(0)];
        output_0[i32(2)] = red2_0[i32(0)];
        output_0[i32(3)] = red3_0[i32(0)];
        output_0[i32(4)] = red4_0[i32(0)];
    }
    return;
}
