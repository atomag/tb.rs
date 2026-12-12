// Generated from Slang source `d4/shaders/gxtb_response_d4_factors.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) bases_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(4) @group(0) var<storage, read> tables_0 : array<f32>;

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

@binding(2) @group(0) var<storage, read> atom_species_0 : array<u32>;

struct Species_std430_0
{
    @align(16) ref_info_0 : vec4<u32>,
    @align(16) charge_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> species_0 : array<Species_std430_0>;

@binding(6) @group(0) var<storage, read_write> factors_0 : array<vec4<f32>>;

@binding(5) @group(0) var<storage, read_write> weights_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

fn tables_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&tables_0), 4);
    return _S1.x;
}

fn atoms_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S2.x;
}

fn atom_species_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&atom_species_0), 4);
    return _S3.x;
}

fn species_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&species_0), 32);
    return _S4.x;
}

fn fits_0( a_0 : u32,  b_0 : u32,  limit_0 : u32) -> bool
{
    var _S5 : bool;
    if(a_0 == u32(0))
    {
        _S5 = true;
    }
    else
    {
        var _S6 : u32 = limit_0 / a_0;
        _S5 = b_0 <= _S6;
    }
    return _S5;
}

fn compact_mode_0() -> bool
{
    return (((params_0.bases_0.w) & (u32(2048)))) != u32(0);
}

fn factors_length_0() -> u32
{
    var _S7 : vec2<u32> = vec2<u32>(arrayLength(&factors_0), 16);
    return _S7.x;
}

fn coupling_count_0() -> u32
{
    return select(params_0.counts_0.y, u32(1), (((params_0.bases_0.w) & (u32(256)))) != u32(0));
}

fn weights_length_0() -> u32
{
    var _S8 : vec2<u32> = vec2<u32>(arrayLength(&weights_0), 8);
    return _S8.x;
}

fn model_kind_0() -> u32
{
    return ((params_0.bases_0.w) & (u32(3)));
}

fn coefficient_planes_0() -> u32
{
    var _S9 : bool;
    if((model_kind_0()) == u32(0))
    {
        _S9 = true;
    }
    else
    {
        _S9 = (((params_0.bases_0.w) & (u32(512)))) != u32(0);
    }
    return select(u32(2), u32(1), _S9);
}

fn weight_planes_0() -> u32
{
    return select(u32(1) + coefficient_planes_0(), u32(1), (model_kind_0()) == u32(0));
}

fn layout_ok_0() -> bool
{
    var _S10 : u32 = params_0.counts_0.x;
    var _S11 : u32 = params_0.counts_0.y;
    var _S12 : u32 = params_0.counts_0.z;
    var _S13 : u32 = params_0.counts_0.w;
    var _S14 : u32 = tables_length_0();
    var _S15 : bool;
    if(_S10 == u32(0))
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S11 == u32(0);
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S12 == u32(0);
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S13 == u32(0);
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S10 > (atoms_length_0());
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S10 > (atom_species_length_0());
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = _S11 > (species_length_0());
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = (any(((params_0.bases_0.xyz) > vec3<u32>(_S14))));
    }
    if(_S15)
    {
        return false;
    }
    var _S16 : bool = fits_0(_S13, u32(4), _S14 - params_0.bases_0.x);
    if(!_S16)
    {
        _S15 = true;
    }
    else
    {
        var _S17 : bool = fits_0(_S11, _S11, _S14 - params_0.bases_0.y);
        _S15 = !_S17;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S18 : bool = fits_0(_S13, _S13, _S14 - params_0.bases_0.z);
        _S15 = !_S18;
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        if(!compact_mode_0())
        {
            var _S19 : u32 = factors_length_0();
            var _S20 : bool = fits_0(_S10, _S10, _S19);
            _S15 = !_S20;
        }
        else
        {
            _S15 = false;
        }
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        if(compact_mode_0())
        {
            var _S21 : u32 = u32(2) * _S12 + u32(1);
            var _S22 : u32 = factors_length_0();
            var _S23 : bool = fits_0(_S10, _S21, _S22);
            _S15 = !_S23;
        }
        else
        {
            _S15 = false;
        }
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        var _S24 : u32 = coupling_count_0();
        var _S25 : u32 = weights_length_0();
        var _S26 : bool = fits_0(_S24, _S12, _S25);
        _S15 = !_S26;
    }
    if(_S15)
    {
        return false;
    }
    if((((params_0.bases_0.w) & (u32(4294963452)))) != u32(0))
    {
        _S15 = true;
    }
    else
    {
        if((model_kind_0()) == u32(0))
        {
            _S15 = (params_0.bases_0.w) != u32(0);
        }
        else
        {
            _S15 = false;
        }
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        if((((params_0.bases_0.w) & (u32(256)))) != u32(0))
        {
            _S15 = (model_kind_0()) != u32(1);
        }
        else
        {
            _S15 = false;
        }
    }
    if(_S15)
    {
        return false;
    }
    var _S27 : u32 = coupling_count_0() * _S12;
    var _S28 : u32 = weights_length_0();
    var _S29 : u32 = _S28 / weight_planes_0();
    var _S30 : bool = fits_0(_S10, _S27, _S29);
    if(_S30)
    {
        if(compact_mode_0())
        {
            _S15 = true;
        }
        else
        {
            var _S31 : u32 = factors_length_0();
            var _S32 : u32 = _S31 / coefficient_planes_0();
            var _S33 : bool = fits_0(_S10, _S10, _S32);
            _S15 = _S33;
        }
    }
    else
    {
        _S15 = false;
    }
    return _S15;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S34 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S34))) != _S34)));
}

fn valid_species_0( s_0 : ptr<function, Species_std430_0>) -> bool
{
    var _S35 : vec4<u32> = (*s_0).ref_info_0;
    var _S36 : u32 = (*s_0).ref_info_0.x;
    var _S37 : bool;
    if(_S36 <= (params_0.counts_0.w))
    {
        _S37 = (_S35.y) > u32(0);
    }
    else
    {
        _S37 = false;
    }
    if(_S37)
    {
        _S37 = (_S35.y) <= (params_0.counts_0.z);
    }
    else
    {
        _S37 = false;
    }
    if(_S37)
    {
        _S37 = (_S35.y) <= (params_0.counts_0.w - _S36);
    }
    else
    {
        _S37 = false;
    }
    if(_S37)
    {
        _S37 = finite4_0((*s_0).charge_0);
    }
    else
    {
        _S37 = false;
    }
    return _S37;
}

fn finite_0( x_1 : f32) -> bool
{
    return (((bitcast<u32>((x_1))) & (u32(2139095040)))) != u32(2139095040);
}

fn reference_0( global_ref_0 : u32) -> vec4<f32>
{
    var _S38 : u32 = params_0.bases_0.x + u32(4) * global_ref_0;
    return vec4<f32>(tables_0[_S38], tables_0[_S38 + u32(1)], tables_0[_S38 + u32(2)], tables_0[_S38 + u32(3)]);
}

fn reference_charge_scale_0( p_0 : vec4<f32>,  qr_0 : f32,  q_0 : f32) -> vec2<f32>
{
    if(!finite_0(q_0))
    {
        var _S39 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return vec2<f32>(0.0f);
    }
    if((model_kind_0()) == u32(3))
    {
        var _S40 : f32 = p_0.x;
        var _S41 : f32 = p_0.y;
        var _S42 : f32 = p_0.z;
        var _S43 : f32 = p_0.w;
        var _S44 : f32 = _S40 + _S41 * tanh(_S42 * qr_0 + _S43);
        var _S45 : bool;
        if(!finite_0(_S44))
        {
            _S45 = true;
        }
        else
        {
            _S45 = _S44 == 0.0f;
        }
        if(_S45)
        {
            var _S46 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return vec2<f32>(0.0f);
        }
        var _S47 : f32 = 1.0f / _S44;
        var _S48 : f32 = _S42 * q_0 + _S43;
        var _S49 : f32 = tanh(_S48);
        var _S50 : f32 = 1.0f - _S49 * _S49;
        var _S51 : f32 = abs(_S48);
        var sech2_0 : f32;
        if(_S51 > 2.0f)
        {
            var _S52 : f32 = exp(-2.0f * _S51);
            var _S53 : f32 = 1.0f / (1.0f + _S52);
            sech2_0 = 4.0f * _S52 * _S53 * _S53;
        }
        else
        {
            sech2_0 = _S50;
        }
        return vec2<f32>(_S40 + _S41 * _S49, _S41 * _S42 * sech2_0) * vec2<f32>(_S47);
    }
    var _S54 : f32 = p_0.z;
    var _S55 : f32 = q_0 + _S54;
    var _S56 : f32 = qr_0 + _S54;
    if(_S55 < 0.0f)
    {
        return vec2<f32>(exp(p_0.x), 0.0f);
    }
    if(_S55 == 0.0f)
    {
        var _S57 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return vec2<f32>(0.0f);
    }
    var _S58 : f32 = 1.0f / _S55;
    var _S59 : f32 = _S56 * _S58;
    var _S60 : f32 = p_0.y;
    var _S61 : f32 = _S60 * (1.0f - _S59);
    if(_S61 > 80.0f)
    {
        return vec2<f32>(0.0f);
    }
    var _S62 : f32 = exp(_S61);
    var _S63 : f32 = p_0.x;
    var _S64 : f32 = exp(_S63 * (1.0f - _S62));
    if(_S64 == 0.0f)
    {
        return vec2<f32>(0.0f);
    }
    return vec2<f32>(_S64, - _S63 * _S60 * _S62 * _S64 * _S59 * _S58);
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_d4_weights_main( _S65 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S66 : vec4<u32>;
    var _S67 : u32;
    var _S68 : bool;
    var _S69 : bool = layout_ok_0();
    if(!_S69)
    {
        var _S70 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S71 : u32 = gid_0.x + gid_0.y * _S65.grid_0.x * u32(64);
    var _S72 : u32 = params_0.counts_0.y;
    var _S73 : u32 = params_0.counts_0.z;
    var _S74 : u32 = coupling_count_0();
    var _S75 : u32 = params_0.counts_0.x * _S74;
    if(_S71 >= _S75)
    {
        return;
    }
    var _S76 : u32 = _S71 / _S74;
    var _S77 : u32 = _S71 % _S74;
    var _S78 : u32 = atom_species_0[_S76];
    var _S79 : u32 = _S75 * _S73;
    var r_0 : u32 = u32(0);
    for(;;)
    {
        if(r_0 < _S73)
        {
        }
        else
        {
            break;
        }
        var _S80 : u32 = _S71 * _S73;
        var _S81 : vec2<f32> = vec2<f32>(0.0f);
        weights_0[_S80 + r_0] = _S81;
        if((model_kind_0()) != u32(0))
        {
            weights_0[_S79 + _S80 + r_0] = _S81;
            if((coefficient_planes_0()) == u32(2))
            {
                weights_0[u32(2) * _S79 + _S80 + r_0] = _S81;
            }
        }
        r_0 = r_0 + u32(1);
    }
    if(_S78 >= _S72)
    {
        var _S82 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S83 : Species_std430_0 = species_0[_S78];
    var _S84 : bool = valid_species_0(&(_S83));
    if(!_S84)
    {
        var _S85 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S86 : f32 = atoms_0[_S76].descriptor_0.x;
    var _S87 : f32 = tables_0[params_0.bases_0.y + _S78 * _S72 + _S77];
    var _S88 : bool;
    if(!finite_0(_S86))
    {
        _S88 = true;
    }
    else
    {
        _S88 = !finite_0(_S87);
    }
    if(_S88)
    {
        _S88 = true;
    }
    else
    {
        _S88 = _S87 <= 0.0f;
    }
    if(_S88)
    {
        var _S89 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var maximum_cn_0 : f32 = 0.0f;
    var maximum_log_0 : f32 = -3.40282306073709653e+38f;
    r_0 = u32(0);
    for(;;)
    {
        var _S90 : vec4<u32> = _S83.ref_info_0;
        _S66 = _S83.ref_info_0;
        var _S91 : u32 = _S83.ref_info_0.y;
        _S67 = _S91;
        if(r_0 < _S91)
        {
        }
        else
        {
            break;
        }
        var _S92 : vec4<f32> = reference_0(_S90.x + r_0);
        if(!finite4_0(_S92))
        {
            _S88 = true;
        }
        else
        {
            _S88 = (_S92.z) < 1.0f;
        }
        if(_S88)
        {
            _S68 = true;
        }
        else
        {
            _S68 = (_S92.z) > 64.0f;
        }
        var _S93 : bool;
        if(_S68)
        {
            _S93 = true;
        }
        else
        {
            var _S94 : f32 = _S92.z;
            _S93 = (floor(_S94)) != _S94;
        }
        if(_S93)
        {
            var _S95 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        var _S96 : f32 = _S92.x;
        var _S97 : f32 = max(maximum_cn_0, _S96);
        var _S98 : f32 = _S86 - _S96;
        var _S99 : f32 = max(maximum_log_0, - _S87 * _S98 * _S98);
        var r_1 : u32 = r_0 + u32(1);
        maximum_cn_0 = _S97;
        maximum_log_0 = _S99;
        r_0 = r_1;
    }
    var _S100 : bool = maximum_log_0 < -745.0f;
    if(!_S100)
    {
        _S88 = _S67 > u32(1);
    }
    else
    {
        _S88 = false;
    }
    var inv_norm_0 : f32;
    var dnorm_0 : f32;
    var w_0 : f32;
    var dw_0 : f32;
    if(_S88)
    {
        var _S101 : f32 = 2.0f * _S87;
        r_0 = u32(0);
        inv_norm_0 = 0.0f;
        dnorm_0 = 0.0f;
        for(;;)
        {
            if(r_0 < _S67)
            {
            }
            else
            {
                break;
            }
            var _S102 : vec4<f32> = reference_0(_S66.x + r_0);
            var _S103 : f32 = _S102.x - _S86;
            var _S104 : u32 = u32(_S102.z);
            var _S105 : f32 = - (_S87 * _S103 * _S103);
            var val_0 : f32 = exp(_S105 - maximum_log_0);
            var sum_kw_0 : f32;
            if(_S104 > u32(1))
            {
                var _S106 : f32 = exp(_S105);
                var k_0 : u32 = u32(2);
                w_0 = val_0;
                dw_0 = val_0;
                sum_kw_0 = val_0;
                for(;;)
                {
                    if(k_0 <= _S104)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var val_1 : f32 = w_0 * _S106;
                    var sum_w_0 : f32 = dw_0 + val_1;
                    var sum_kw_1 : f32 = sum_kw_0 + f32(k_0) * val_1;
                    k_0 = k_0 + u32(1);
                    w_0 = val_1;
                    dw_0 = sum_w_0;
                    sum_kw_0 = sum_kw_1;
                }
            }
            else
            {
                sum_kw_0 = val_0;
                dw_0 = val_0;
            }
            var _S107 : f32 = _S101 * _S103 * sum_kw_0;
            var norm_0 : f32 = inv_norm_0 + dw_0;
            var dnorm_1 : f32 = dnorm_0 + _S107;
            weights_0[_S71 * _S73 + r_0] = vec2<f32>(dw_0, _S107);
            r_0 = r_0 + u32(1);
            inv_norm_0 = norm_0;
            dnorm_0 = dnorm_1;
        }
        inv_norm_0 = 1.0f / inv_norm_0;
    }
    else
    {
        inv_norm_0 = 0.0f;
        dnorm_0 = 0.0f;
    }
    r_0 = u32(0);
    for(;;)
    {
        if(r_0 < _S67)
        {
        }
        else
        {
            break;
        }
        var _S108 : vec4<f32> = reference_0(_S66.x + r_0);
        if(_S67 > u32(1))
        {
            if(_S100)
            {
                w_0 = select(0.0f, 1.0f, (abs(maximum_cn_0 - _S108.x)) < 9.999999960041972e-13f);
                dw_0 = 0.0f;
            }
            else
            {
                var w_1 : f32 = weights_0[_S71 * _S73 + r_0].x * inv_norm_0;
                var _S109 : f32 = (weights_0[_S71 * _S73 + r_0].y - w_1 * dnorm_0) * inv_norm_0;
                w_0 = w_1;
                dw_0 = _S109;
            }
        }
        else
        {
            w_0 = 1.0f;
            dw_0 = 0.0f;
        }
        if((model_kind_0()) == u32(0))
        {
            var _S110 : f32 = _S83.charge_0.x + _S83.charge_0.y * tanh(_S83.charge_0.z * _S108.y + _S83.charge_0.w);
            if(!finite_0(_S110))
            {
                _S88 = true;
            }
            else
            {
                _S88 = _S110 == 0.0f;
            }
            if(_S88)
            {
                var _S111 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                return;
            }
            var _S112 : vec2<f32> = vec2<f32>(w_0, dw_0) * vec2<f32>((1.0f / _S110));
            if(!finite_0(_S112.x))
            {
                _S68 = true;
            }
            else
            {
                _S68 = !finite_0(_S112.y);
            }
            if(_S68)
            {
                var _S113 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                return;
            }
            weights_0[_S71 * _S73 + r_0] = _S112;
        }
        else
        {
            var _S114 : vec4<f32> = _S83.charge_0;
            var _S115 : f32 = _S108.y;
            var _S116 : vec2<f32> = reference_charge_scale_0(_S83.charge_0, _S115, atoms_0[_S76].descriptor_0.y);
            var _S117 : f32 = _S116.x;
            var _S118 : f32 = w_0 * _S117;
            var _S119 : f32 = dw_0 * _S117;
            var _S120 : f32 = w_0 * _S116.y;
            if(!finite4_0(vec4<f32>(_S118, _S119, _S120, 0.0f)))
            {
                var _S121 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                return;
            }
            var _S122 : u32 = _S71 * _S73;
            weights_0[_S122 + r_0] = vec2<f32>(_S118, _S119);
            weights_0[_S79 + _S122 + r_0] = vec2<f32>(_S120, 0.0f);
            if((coefficient_planes_0()) == u32(2))
            {
                var _S123 : vec2<f32> = reference_charge_scale_0(_S114, _S115, 0.0f);
                var _S124 : vec2<f32> = vec2<f32>(w_0, dw_0) * vec2<f32>(_S123.x);
                if(!finite_0(_S124.x))
                {
                    _S88 = true;
                }
                else
                {
                    _S88 = !finite_0(_S124.y);
                }
                if(_S88)
                {
                    var _S125 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                    return;
                }
                weights_0[u32(2) * _S79 + _S122 + r_0] = _S124;
            }
        }
        r_0 = r_0 + u32(1);
    }
    return;
}

fn d4_round4_0( value_0 : vec4<f32>,  zero_0 : u32) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_0))) ^ (vec4<u32>(zero_0))))));
}

struct D4Sum4_0
{
     hi_0 : vec4<f32>,
     lo_0 : vec4<f32>,
};

fn D4Sum4_x24init_0( hi_1 : vec4<f32>,  lo_1 : vec4<f32>) -> D4Sum4_0
{
    var _S126 : D4Sum4_0;
    _S126.hi_0 = hi_1;
    _S126.lo_0 = lo_1;
    return _S126;
}

fn d4_accumulate4_0( a_1 : D4Sum4_0,  value_1 : vec4<f32>,  zero_1 : u32) -> D4Sum4_0
{
    var _S127 : vec4<f32> = d4_round4_0(value_1, zero_1);
    var _S128 : vec4<f32> = d4_round4_0(a_1.hi_0 + _S127, zero_1);
    var _S129 : vec4<bool> = (abs(a_1.hi_0)) >= (abs(_S127));
    return D4Sum4_x24init_0(_S128, d4_round4_0(a_1.lo_0 + d4_round4_0(d4_round4_0(select(_S127, a_1.hi_0, _S129) - _S128, zero_1) + select(a_1.hi_0, _S127, _S129), zero_1), zero_1));
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_d4_c6_main( _S130 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S131 : bool;
    var _S132 : bool = layout_ok_0();
    if(!_S132)
    {
        var _S133 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S134 : u32 = gid_1.x + gid_1.y * _S130.grid_1.x * u32(64);
    var _S135 : u32 = params_0.counts_0.x;
    var _S136 : u32 = params_0.counts_0.y;
    var _S137 : u32 = params_0.counts_0.z;
    var _S138 : bool = (((params_0.bases_0.w) & (u32(1024)))) != u32(0);
    if(_S134 >= select(_S135 * _S135, _S135 * (_S135 + u32(1)) / u32(2), _S138))
    {
        return;
    }
    var _S139 : u32 = _S134 / _S135;
    var _S140 : u32 = _S134 % _S135;
    var j_0 : u32;
    var i_0 : u32;
    if(_S138)
    {
        var i_1 : u32 = u32((sqrt(f32(u32(8) * _S134 + u32(1))) - 1.0f) * 0.5f);
        if((i_1 * (i_1 + u32(1)) / u32(2)) > _S134)
        {
            j_0 = i_1 - u32(1);
        }
        else
        {
            j_0 = i_1;
        }
        var _S141 : u32 = j_0 + u32(1);
        if((_S141 * (j_0 + u32(2)) / u32(2)) <= _S134)
        {
            j_0 = _S141;
        }
        var _S142 : u32 = j_0;
        j_0 = _S134 - j_0 * (j_0 + u32(1)) / u32(2);
        i_0 = _S142;
    }
    else
    {
        j_0 = _S140;
        i_0 = _S139;
    }
    var _S143 : u32 = i_0 * _S135 + j_0;
    var _S144 : vec4<f32> = vec4<f32>(0.0f);
    factors_0[_S143] = _S144;
    var _S145 : bool;
    if(_S138)
    {
        _S145 = i_0 != j_0;
    }
    else
    {
        _S145 = false;
    }
    if(_S145)
    {
        factors_0[j_0 * _S135 + i_0] = _S144;
    }
    var _S146 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S146 != u32(0))
    {
        return;
    }
    var _S147 : u32 = atom_species_0[i_0];
    var _S148 : u32 = atom_species_0[j_0];
    if(_S147 >= _S136)
    {
        _S145 = true;
    }
    else
    {
        _S145 = _S148 >= _S136;
    }
    if(_S145)
    {
        var _S149 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S150 : Species_std430_0 = species_0[_S147];
    var _S151 : Species_std430_0 = species_0[_S148];
    var _S152 : bool = valid_species_0(&(_S150));
    if(!_S152)
    {
        _S145 = true;
    }
    else
    {
        var _S153 : bool = valid_species_0(&(_S151));
        _S145 = !_S153;
    }
    if(_S145)
    {
        var _S154 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S155 : bool = (model_kind_0()) != u32(0);
    var _S156 : u32 = coupling_count_0();
    var _S157 : u32 = _S135 * _S156 * _S137;
    var _S158 : bool = _S156 == u32(1);
    var _S159 : u32 = (i_0 * _S156 + select(_S148, u32(0), _S158)) * _S137;
    var _S160 : u32 = (j_0 * _S156 + select(_S147, u32(0), _S158)) * _S137;
    var _S161 : u32 = coefficient_planes_0();
    var plane_0 : u32 = u32(0);
    for(;;)
    {
        if(plane_0 < _S161)
        {
        }
        else
        {
            break;
        }
        var _S162 : u32 = u32(2) * plane_0 * _S157;
        var _S163 : vec4<u32> = _S150.ref_info_0;
        var _S164 : u32 = _S150.ref_info_0.z;
        if(_S138)
        {
            _S145 = _S155;
        }
        else
        {
            _S145 = false;
        }
        var _S165 : bool;
        if(_S145)
        {
            _S165 = plane_0 == u32(0);
        }
        else
        {
            _S165 = false;
        }
        var _S166 : bool;
        if(_S165)
        {
            _S166 = i_0 != j_0;
        }
        else
        {
            _S166 = false;
        }
        var _S167 : u32 = params_0.counts_0.w;
        var _S168 : vec4<u32> = _S151.ref_info_0;
        var _S169 : u32 = params_0.bases_0.z + _S151.ref_info_0.x;
        var sum_0 : D4Sum4_0;
        sum_0.hi_0 = _S144;
        sum_0.lo_0 = _S144;
        var reverse_charge_0 : D4Sum4_0;
        reverse_charge_0.hi_0 = _S144;
        reverse_charge_0.lo_0 = _S144;
        var r_2 : u32 = u32(0);
        for(;;)
        {
            if(r_2 < (_S163.y))
            {
            }
            else
            {
                break;
            }
            var _S170 : vec2<f32> = weights_0[_S162 + _S159 + r_2];
            if(_S155)
            {
                _S131 = plane_0 == u32(0);
            }
            else
            {
                _S131 = false;
            }
            var dqi_0 : f32;
            if(_S131)
            {
                dqi_0 = weights_0[_S157 + _S159 + r_2].x;
            }
            else
            {
                dqi_0 = 0.0f;
            }
            var _S171 : u32 = _S169 + (_S163.x + r_2) * _S167;
            var t_0 : u32 = u32(0);
            var sw_0 : f32 = 0.0f;
            var sd_0 : f32 = 0.0f;
            var sq_0 : f32 = 0.0f;
            for(;;)
            {
                if(t_0 < (_S168.y))
                {
                }
                else
                {
                    break;
                }
                var _S172 : f32 = tables_0[_S171 + t_0];
                var sw_1 : f32 = sw_0 + _S172 * weights_0[_S162 + _S160 + t_0].x;
                var sd_1 : f32 = sd_0 + _S172 * weights_0[_S162 + _S160 + t_0].y;
                if(_S166)
                {
                    sq_0 = sq_0 + _S172 * weights_0[_S157 + _S160 + t_0].x;
                }
                t_0 = t_0 + u32(1);
                sw_0 = sw_1;
                sd_0 = sd_1;
            }
            var _S173 : f32 = _S170.x;
            var _S174 : D4Sum4_0 = d4_accumulate4_0(sum_0, vec4<f32>(_S173 * sw_0, _S170.y * sw_0, _S173 * sd_0, dqi_0 * sw_0), _S164);
            if(_S166)
            {
                reverse_charge_0 = d4_accumulate4_0(reverse_charge_0, vec4<f32>(_S173 * sq_0, 0.0f, 0.0f, 0.0f), _S164);
            }
            var r_3 : u32 = r_2 + u32(1);
            sum_0 = _S174;
            r_2 = r_3;
        }
        var _S175 : vec4<f32> = d4_round4_0(sum_0.hi_0 + sum_0.lo_0, _S164);
        var _S176 : f32 = d4_round4_0(reverse_charge_0.hi_0 + reverse_charge_0.lo_0, _S164).x;
        if(!finite4_0(_S175))
        {
            _S131 = true;
        }
        else
        {
            _S131 = !finite_0(_S176);
        }
        if(_S131)
        {
            var _S177 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        var _S178 : u32 = plane_0 * _S135 * _S135;
        factors_0[_S178 + _S143] = _S175;
        var _S179 : bool;
        if(_S138)
        {
            _S179 = i_0 != j_0;
        }
        else
        {
            _S179 = false;
        }
        if(_S179)
        {
            factors_0[_S178 + j_0 * _S135 + i_0] = vec4<f32>(_S175.x, _S175.z, _S175.y, _S176);
        }
        plane_0 = plane_0 + u32(1);
    }
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_d4_compact_main( _S180 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    var _S181 : bool = layout_ok_0();
    var _S182 : bool;
    if(!_S181)
    {
        _S182 = true;
    }
    else
    {
        _S182 = !compact_mode_0();
    }
    if(_S182)
    {
        _S182 = true;
    }
    else
    {
        _S182 = (model_kind_0()) != u32(1);
    }
    if(_S182)
    {
        _S182 = true;
    }
    else
    {
        _S182 = (coupling_count_0()) != u32(1);
    }
    if(_S182)
    {
        var _S183 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S184 : u32 = params_0.counts_0.x;
    var _S185 : u32 = gid_2.x + gid_2.y * _S180.grid_2.x * u32(64);
    if(_S185 >= _S184)
    {
        return;
    }
    var _S186 : u32 = params_0.counts_0.z;
    var _S187 : u32 = atom_species_0[_S185];
    if(_S187 >= (params_0.counts_0.y))
    {
        var _S188 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S189 : Species_std430_0 = species_0[_S187];
    var _S190 : bool = valid_species_0(&(_S189));
    if(!_S190)
    {
        var _S191 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S192 : u32 = _S184 * _S186;
    var _S193 : u32 = _S185 * (u32(2) * _S186 + u32(1));
    factors_0[_S193] = (bitcast<vec4<f32>>((vec4<u32>(_S189.ref_info_0.x, _S189.ref_info_0.y, params_0.bases_0.z, params_0.counts_0.w))));
    var r_4 : u32 = u32(0);
    for(;;)
    {
        if(r_4 < _S186)
        {
        }
        else
        {
            break;
        }
        var _S194 : u32 = _S185 * _S186;
        var _S195 : vec2<f32> = weights_0[_S194 + r_4];
        var _S196 : f32 = weights_0[_S192 + _S194 + r_4].x;
        var neutral_w_0 : vec2<f32>;
        if((coefficient_planes_0()) == u32(2))
        {
            neutral_w_0 = weights_0[u32(2) * _S192 + _S194 + r_4];
        }
        else
        {
            neutral_w_0 = _S195;
        }
        var _S197 : u32 = u32(2) * r_4;
        factors_0[_S193 + u32(1) + _S197] = vec4<f32>(_S195.x, _S195.y, _S196, neutral_w_0.x);
        factors_0[_S193 + u32(2) + _S197] = vec4<f32>(neutral_w_0.y, 0.0f, 0.0f, 0.0f);
        r_4 = r_4 + u32(1);
    }
    return;
}
