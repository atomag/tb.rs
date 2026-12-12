// Generated from Slang source `gxtb_periodic_aes_static_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) meta0_0 : vec4<u32>,
    @align(16) meta1_0 : vec4<u32>,
    @align(16) meta2_0 : vec4<u32>,
    @align(16) value0_0 : vec4<u32>,
    @align(16) value1_0 : vec4<u32>,
    @align(16) value2_0 : vec4<u32>,
    @align(16) higher0_0 : vec4<u32>,
    @align(16) higher1_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(2) @group(0) var<storage, read> idata_0 : array<u32>;

@binding(1) @group(0) var<storage, read> fdata_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read_write> output_0 : array<f32>;

fn scalar_data_0( offset_0 : u32,  index_0 : u32) -> f32
{
    var _S1 : vec4<f32> = fdata_0[offset_0 + index_0 / u32(4)];
    var _S2 : u32 = (index_0 & (u32(3)));
    if(_S2 == u32(0))
    {
        return _S1.x;
    }
    if(_S2 == u32(1))
    {
        return _S1.y;
    }
    if(_S2 == u32(2))
    {
        return _S1.z;
    }
    return _S1.w;
}

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S3 : f32 = abs(value_0);
    if(_S3 == 0.0f)
    {
        return 0.0f;
    }
    var _S4 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S3);
    var _S5 : f32 = 1.0f - _S4 * (0.25482958555221558f + _S4 * (-0.2844967246055603f + _S4 * (1.42141377925872803f + _S4 * (-1.45315206050872803f + _S4 * 1.06140542030334473f)))) * exp(- _S3 * _S3);
    return select(_S5, - _S5, value_0 < 0.0f);
}

fn damping_0( amplitude_0 : f32,  slope_0 : f32,  distance_0 : f32,  reference_0 : f32) -> f32
{
    return 0.5f * amplitude_0 * (1.0f - portable_erf_0(- slope_0 * (distance_0 - reference_0)));
}

fn add_kahan_0( sum_0 : ptr<function, array<f32, i32(18)>>,  correction_0 : ptr<function, array<f32, i32(18)>>,  index_1 : u32,  value_1 : f32)
{
    var _S6 : f32 = value_1 - (*correction_0)[index_1];
    var _S7 : f32 = (*sum_0)[index_1] + _S6;
    (*correction_0)[index_1] = _S7 - (*sum_0)[index_1] - _S6;
    (*sum_0)[index_1] = _S7;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_aes_static_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var itr_0 : u32;
    var itr_1 : u32;
    var a_0 : u32;
    var b_0 : u32;
    var scaled_0 : f32;
    var _S8 : u32 = params_0.meta0_0.x;
    var _S9 : u32 = gid_0.x;
    if(_S9 >= (_S8 * _S8))
    {
        return;
    }
    var _S10 : u32 = _S9 / _S8;
    var _S11 : u32 = _S9 - _S10 * _S8;
    var _S12 : u32 = (_S11 * _S8 + _S10) * params_0.meta2_0.z + u32(1);
    var _S13 : u32 = _S12 + idata_0[_S12 - u32(1)];
    if(_S13 <= _S12)
    {
        return;
    }
    var _S14 : f32 = 1.0f / f32(_S13 - _S12);
    var _S15 : f32 = (bitcast<f32>((params_0.value0_0.x)));
    var _S16 : f32 = (bitcast<f32>((params_0.value0_0.y)));
    var _S17 : f32 = (bitcast<f32>((params_0.value0_0.z)));
    var _S18 : f32 = (bitcast<f32>((params_0.value0_0.w)));
    var _S19 : f32 = (bitcast<f32>((params_0.value1_0.x)));
    var _S20 : f32 = (bitcast<f32>((params_0.value1_0.y)));
    var _S21 : f32 = (bitcast<f32>((params_0.value1_0.z)));
    var _S22 : f32 = (bitcast<f32>((params_0.value1_0.w)));
    var _S23 : f32 = (bitcast<f32>((params_0.value2_0.x)));
    var _S24 : f32 = scalar_data_0(params_0.meta0_0.w, _S10);
    var _S25 : f32 = scalar_data_0(params_0.meta0_0.w, _S11);
    var _S26 : f32 = scalar_data_0(params_0.meta0_0.z, _S9);
    var _S27 : vec3<f32> = select(fdata_0[params_0.meta0_0.y + _S11].xyz - fdata_0[params_0.meta0_0.y + _S10].xyz, vec3<f32>(0.0f), _S11 == _S10);
    var _S28 : f32 = 12.56637096405029297f / _S16;
    var _S29 : f32 = _S15 * _S15;
    var sums_0 : array<f32, i32(18)>;
    sums_0[i32(0)] = 0.0f;
    sums_0[i32(1)] = 0.0f;
    sums_0[i32(2)] = 0.0f;
    sums_0[i32(3)] = 0.0f;
    sums_0[i32(4)] = 0.0f;
    sums_0[i32(5)] = 0.0f;
    sums_0[i32(6)] = 0.0f;
    sums_0[i32(7)] = 0.0f;
    sums_0[i32(8)] = 0.0f;
    sums_0[i32(9)] = 0.0f;
    sums_0[i32(10)] = 0.0f;
    sums_0[i32(11)] = 0.0f;
    sums_0[i32(12)] = 0.0f;
    sums_0[i32(13)] = 0.0f;
    sums_0[i32(14)] = 0.0f;
    sums_0[i32(15)] = 0.0f;
    sums_0[i32(16)] = 0.0f;
    sums_0[i32(17)] = 0.0f;
    var corrections_0 : array<f32, i32(18)>;
    corrections_0[i32(0)] = 0.0f;
    corrections_0[i32(1)] = 0.0f;
    corrections_0[i32(2)] = 0.0f;
    corrections_0[i32(3)] = 0.0f;
    corrections_0[i32(4)] = 0.0f;
    corrections_0[i32(5)] = 0.0f;
    corrections_0[i32(6)] = 0.0f;
    corrections_0[i32(7)] = 0.0f;
    corrections_0[i32(8)] = 0.0f;
    corrections_0[i32(9)] = 0.0f;
    corrections_0[i32(10)] = 0.0f;
    corrections_0[i32(11)] = 0.0f;
    corrections_0[i32(12)] = 0.0f;
    corrections_0[i32(13)] = 0.0f;
    corrections_0[i32(14)] = 0.0f;
    corrections_0[i32(15)] = 0.0f;
    corrections_0[i32(16)] = 0.0f;
    corrections_0[i32(17)] = 0.0f;
    var image_record_0 : u32 = _S12;
    for(;;)
    {
        if(image_record_0 < _S13)
        {
        }
        else
        {
            break;
        }
        var _S30 : vec3<f32> = _S27 - fdata_0[params_0.meta2_0.x + idata_0[image_record_0]].xyz;
        var local_0 : array<f32, i32(18)>;
        local_0[i32(0)] = 0.0f;
        local_0[i32(1)] = 0.0f;
        local_0[i32(2)] = 0.0f;
        local_0[i32(3)] = 0.0f;
        local_0[i32(4)] = 0.0f;
        local_0[i32(5)] = 0.0f;
        local_0[i32(6)] = 0.0f;
        local_0[i32(7)] = 0.0f;
        local_0[i32(8)] = 0.0f;
        local_0[i32(9)] = 0.0f;
        local_0[i32(10)] = 0.0f;
        local_0[i32(11)] = 0.0f;
        local_0[i32(12)] = 0.0f;
        local_0[i32(13)] = 0.0f;
        local_0[i32(14)] = 0.0f;
        local_0[i32(15)] = 0.0f;
        local_0[i32(16)] = 0.0f;
        local_0[i32(17)] = 0.0f;
        var _S31 : f32 = _S18 * _S28;
        local_0[u32(3)] = _S31 / 6.0f;
        local_0[u32(7)] = _S31 / 6.0f;
        local_0[u32(11)] = _S31 / 6.0f;
        var _S32 : f32 = - _S18 * _S28;
        local_0[u32(12)] = _S32 / 9.0f;
        local_0[u32(14)] = _S32 / 9.0f;
        local_0[u32(17)] = _S32 / 9.0f;
        itr_0 = u32(0);
        for(;;)
        {
            if(itr_0 < (params_0.meta1_0.w))
            {
            }
            else
            {
                break;
            }
            var _S33 : vec3<f32> = fdata_0[params_0.meta1_0.z + itr_0].xyz;
            var _S34 : f32 = dot(_S33, _S33);
            if(_S34 < 1.49011611938476562e-08f)
            {
                itr_0 = itr_0 + u32(1);
                continue;
            }
            var _S35 : f32 = dot(_S30, _S33);
            var _S36 : f32 = _S28 * exp(-0.25f * _S34 / _S29) / _S34;
            var _S37 : f32 = sin(_S35) * _S36;
            var _S38 : f32 = cos(_S35) * _S36;
            var _S39 : f32 = _S33.x;
            local_0[u32(0)] = local_0[u32(0)] + _S17 * _S39 * _S37;
            var _S40 : f32 = _S33.y;
            local_0[u32(1)] = local_0[u32(1)] + _S17 * _S40 * _S37;
            var _S41 : f32 = _S33.z;
            local_0[u32(2)] = local_0[u32(2)] + _S17 * _S41 * _S37;
            a_0 = u32(0);
            for(;;)
            {
                if(a_0 < u32(3))
                {
                }
                else
                {
                    break;
                }
                b_0 = u32(0);
                for(;;)
                {
                    if(b_0 < u32(3))
                    {
                    }
                    else
                    {
                        break;
                    }
                    local_0[u32(3) + a_0 * u32(3) + b_0] = local_0[u32(3) + a_0 * u32(3) + b_0] + _S18 * _S33[a_0] * _S33[b_0] * _S38;
                    b_0 = b_0 + u32(1);
                }
                a_0 = a_0 + u32(1);
            }
            local_0[u32(12)] = local_0[u32(12)] - _S18 * _S39 * _S39 * _S38 / 3.0f;
            var _S42 : f32 = _S18 * 2.0f;
            var _S43 : f32 = _S42 * _S39;
            local_0[u32(13)] = local_0[u32(13)] - _S43 * _S40 * _S38 / 3.0f;
            local_0[u32(14)] = local_0[u32(14)] - _S18 * _S40 * _S40 * _S38 / 3.0f;
            local_0[u32(15)] = local_0[u32(15)] - _S43 * _S41 * _S38 / 3.0f;
            local_0[u32(16)] = local_0[u32(16)] - _S42 * _S40 * _S41 * _S38 / 3.0f;
            local_0[u32(17)] = local_0[u32(17)] - _S18 * _S41 * _S41 * _S38 / 3.0f;
            itr_0 = itr_0 + u32(1);
        }
        itr_1 = u32(0);
        for(;;)
        {
            if(itr_1 < (params_0.meta1_0.y))
            {
            }
            else
            {
                break;
            }
            var _S44 : vec3<f32> = _S30 + fdata_0[params_0.meta1_0.x + itr_1].xyz;
            var _S45 : f32 = dot(_S44, _S44);
            if(_S45 < 2.22044604925031308e-16f)
            {
                itr_1 = itr_1 + u32(1);
                continue;
            }
            var _S46 : f32 = sqrt(_S45);
            var _S47 : f32 = 1.0f / _S46;
            var _S48 : f32 = _S47 * _S47;
            var _S49 : f32 = _S48 * _S47;
            var _S50 : f32 = damping_0(_S18, _S20, _S46, _S26);
            var _S51 : f32 = _S46 * _S15;
            var _S52 : f32 = exp(- (_S51 * _S51)) / 1.7724539041519165f;
            var _S53 : f32 = _S48 * (- portable_erf_0(_S51) * _S47 + 2.0f * _S52 * _S15);
            var _S54 : f32 = damping_0(_S17, _S19, _S46, _S26) * _S49 + _S17 * _S53;
            var _S55 : f32 = _S50 * _S49 + _S18 * _S53;
            var _S56 : f32 = _S50 * (_S49 * _S47 * _S47) + _S18 * (_S48 * (_S53 + 4.0f * _S52 * _S29 * _S15 / 3.0f));
            var _S57 : f32 = _S44.x;
            local_0[u32(0)] = local_0[u32(0)] + _S57 * _S54;
            var _S58 : f32 = _S44.y;
            local_0[u32(1)] = local_0[u32(1)] + _S58 * _S54;
            var _S59 : f32 = _S44.z;
            local_0[u32(2)] = local_0[u32(2)] + _S59 * _S54;
            a_0 = u32(0);
            for(;;)
            {
                if(a_0 < u32(3))
                {
                }
                else
                {
                    break;
                }
                b_0 = u32(0);
                for(;;)
                {
                    if(b_0 < u32(3))
                    {
                    }
                    else
                    {
                        break;
                    }
                    local_0[u32(3) + a_0 * u32(3) + b_0] = local_0[u32(3) + a_0 * u32(3) + b_0] + (select(0.0f, 1.0f, a_0 == b_0) * _S55 - 3.0f * _S44[a_0] * _S44[b_0] * _S56);
                    b_0 = b_0 + u32(1);
                }
                a_0 = a_0 + u32(1);
            }
            var _S60 : f32 = _S55 / 3.0f;
            local_0[u32(12)] = local_0[u32(12)] + (_S57 * _S57 * _S56 - _S60);
            var _S61 : f32 = 2.0f * _S57;
            local_0[u32(13)] = local_0[u32(13)] + _S61 * _S58 * _S56;
            local_0[u32(14)] = local_0[u32(14)] + (_S58 * _S58 * _S56 - _S60);
            local_0[u32(15)] = local_0[u32(15)] + _S61 * _S59 * _S56;
            local_0[u32(16)] = local_0[u32(16)] + 2.0f * _S58 * _S59 * _S56;
            local_0[u32(17)] = local_0[u32(17)] + (_S59 * _S59 * _S56 - _S60);
            itr_1 = itr_1 + u32(1);
        }
        a_0 = u32(0);
        for(;;)
        {
            if(a_0 < u32(18))
            {
            }
            else
            {
                break;
            }
            var scaled_1 : f32 = local_0[a_0] * _S14;
            if(a_0 < u32(3))
            {
                scaled_0 = scaled_1 * _S24;
            }
            else
            {
                if(a_0 < u32(12))
                {
                    scaled_0 = scaled_1 * (_S24 * _S25);
                }
                else
                {
                    scaled_0 = scaled_1;
                }
            }
            add_kahan_0(&(sums_0), &(corrections_0), a_0, scaled_0);
            a_0 = a_0 + u32(1);
        }
        image_record_0 = image_record_0 + u32(1);
    }
    if(_S10 == _S11)
    {
        var _S62 : f32 = _S29 * _S15;
        var _S63 : f32 = 4.0f * _S62 / 15.95208549499511719f;
        var _S64 : f32 = 2.0f * _S18 * (-2.0f * _S62 / 5.31736183166503906f) * (_S24 * _S24);
        sums_0[u32(3)] = sums_0[u32(3)] + _S64;
        sums_0[u32(7)] = sums_0[u32(7)] + _S64;
        sums_0[u32(11)] = sums_0[u32(11)] + _S64;
        var _S65 : f32 = _S18 * _S63;
        sums_0[u32(12)] = sums_0[u32(12)] + _S65;
        sums_0[u32(14)] = sums_0[u32(14)] + _S65;
        sums_0[u32(17)] = sums_0[u32(17)] + _S65;
    }
    var _S66 : f32 = _S18 * (12.56637096405029297f / (3.0f * _S16)) * _S24 * _S25;
    sums_0[u32(3)] = sums_0[u32(3)] + _S66;
    sums_0[u32(7)] = sums_0[u32(7)] + _S66;
    sums_0[u32(11)] = sums_0[u32(11)] + _S66;
    var _S67 : u32 = _S9 * u32(72);
    itr_0 = u32(0);
    for(;;)
    {
        if(itr_0 < u32(18))
        {
        }
        else
        {
            break;
        }
        var value_2 : f32 = sums_0[itr_0] - corrections_0[itr_0];
        if(itr_0 < u32(3))
        {
            scaled_0 = value_2 * _S21;
        }
        else
        {
            if(itr_0 < u32(12))
            {
                scaled_0 = value_2 * _S22;
            }
            else
            {
                scaled_0 = value_2 * _S23;
            }
        }
        output_0[_S67 + itr_0] = scaled_0;
        itr_0 = itr_0 + u32(1);
    }
    var high_0 : array<f32, i32(54)>;
    high_0[i32(0)] = 0.0f;
    high_0[i32(1)] = 0.0f;
    high_0[i32(2)] = 0.0f;
    high_0[i32(3)] = 0.0f;
    high_0[i32(4)] = 0.0f;
    high_0[i32(5)] = 0.0f;
    high_0[i32(6)] = 0.0f;
    high_0[i32(7)] = 0.0f;
    high_0[i32(8)] = 0.0f;
    high_0[i32(9)] = 0.0f;
    high_0[i32(10)] = 0.0f;
    high_0[i32(11)] = 0.0f;
    high_0[i32(12)] = 0.0f;
    high_0[i32(13)] = 0.0f;
    high_0[i32(14)] = 0.0f;
    high_0[i32(15)] = 0.0f;
    high_0[i32(16)] = 0.0f;
    high_0[i32(17)] = 0.0f;
    high_0[i32(18)] = 0.0f;
    high_0[i32(19)] = 0.0f;
    high_0[i32(20)] = 0.0f;
    high_0[i32(21)] = 0.0f;
    high_0[i32(22)] = 0.0f;
    high_0[i32(23)] = 0.0f;
    high_0[i32(24)] = 0.0f;
    high_0[i32(25)] = 0.0f;
    high_0[i32(26)] = 0.0f;
    high_0[i32(27)] = 0.0f;
    high_0[i32(28)] = 0.0f;
    high_0[i32(29)] = 0.0f;
    high_0[i32(30)] = 0.0f;
    high_0[i32(31)] = 0.0f;
    high_0[i32(32)] = 0.0f;
    high_0[i32(33)] = 0.0f;
    high_0[i32(34)] = 0.0f;
    high_0[i32(35)] = 0.0f;
    high_0[i32(36)] = 0.0f;
    high_0[i32(37)] = 0.0f;
    high_0[i32(38)] = 0.0f;
    high_0[i32(39)] = 0.0f;
    high_0[i32(40)] = 0.0f;
    high_0[i32(41)] = 0.0f;
    high_0[i32(42)] = 0.0f;
    high_0[i32(43)] = 0.0f;
    high_0[i32(44)] = 0.0f;
    high_0[i32(45)] = 0.0f;
    high_0[i32(46)] = 0.0f;
    high_0[i32(47)] = 0.0f;
    high_0[i32(48)] = 0.0f;
    high_0[i32(49)] = 0.0f;
    high_0[i32(50)] = 0.0f;
    high_0[i32(51)] = 0.0f;
    high_0[i32(52)] = 0.0f;
    high_0[i32(53)] = 0.0f;
    var errors_0 : array<f32, i32(54)>;
    errors_0[i32(0)] = 0.0f;
    errors_0[i32(1)] = 0.0f;
    errors_0[i32(2)] = 0.0f;
    errors_0[i32(3)] = 0.0f;
    errors_0[i32(4)] = 0.0f;
    errors_0[i32(5)] = 0.0f;
    errors_0[i32(6)] = 0.0f;
    errors_0[i32(7)] = 0.0f;
    errors_0[i32(8)] = 0.0f;
    errors_0[i32(9)] = 0.0f;
    errors_0[i32(10)] = 0.0f;
    errors_0[i32(11)] = 0.0f;
    errors_0[i32(12)] = 0.0f;
    errors_0[i32(13)] = 0.0f;
    errors_0[i32(14)] = 0.0f;
    errors_0[i32(15)] = 0.0f;
    errors_0[i32(16)] = 0.0f;
    errors_0[i32(17)] = 0.0f;
    errors_0[i32(18)] = 0.0f;
    errors_0[i32(19)] = 0.0f;
    errors_0[i32(20)] = 0.0f;
    errors_0[i32(21)] = 0.0f;
    errors_0[i32(22)] = 0.0f;
    errors_0[i32(23)] = 0.0f;
    errors_0[i32(24)] = 0.0f;
    errors_0[i32(25)] = 0.0f;
    errors_0[i32(26)] = 0.0f;
    errors_0[i32(27)] = 0.0f;
    errors_0[i32(28)] = 0.0f;
    errors_0[i32(29)] = 0.0f;
    errors_0[i32(30)] = 0.0f;
    errors_0[i32(31)] = 0.0f;
    errors_0[i32(32)] = 0.0f;
    errors_0[i32(33)] = 0.0f;
    errors_0[i32(34)] = 0.0f;
    errors_0[i32(35)] = 0.0f;
    errors_0[i32(36)] = 0.0f;
    errors_0[i32(37)] = 0.0f;
    errors_0[i32(38)] = 0.0f;
    errors_0[i32(39)] = 0.0f;
    errors_0[i32(40)] = 0.0f;
    errors_0[i32(41)] = 0.0f;
    errors_0[i32(42)] = 0.0f;
    errors_0[i32(43)] = 0.0f;
    errors_0[i32(44)] = 0.0f;
    errors_0[i32(45)] = 0.0f;
    errors_0[i32(46)] = 0.0f;
    errors_0[i32(47)] = 0.0f;
    errors_0[i32(48)] = 0.0f;
    errors_0[i32(49)] = 0.0f;
    errors_0[i32(50)] = 0.0f;
    errors_0[i32(51)] = 0.0f;
    errors_0[i32(52)] = 0.0f;
    errors_0[i32(53)] = 0.0f;
    itr_1 = u32(0);
    for(;;)
    {
        if(itr_1 < (params_0.higher0_0.y))
        {
        }
        else
        {
            break;
        }
        var _S68 : vec3<f32> = _S27 + fdata_0[params_0.higher0_0.x + itr_1].xyz;
        var _S69 : f32 = dot(_S68, _S68);
        if(_S69 < 9.99999968265522539e-21f)
        {
            itr_1 = itr_1 + u32(1);
            continue;
        }
        var _S70 : f32 = sqrt(_S69);
        if(_S70 >= 80.0f)
        {
            itr_1 = itr_1 + u32(1);
            continue;
        }
        if(_S70 > 70.0f)
        {
            var _S71 : f32 = (80.0f - _S70) / 10.0f;
            scaled_0 = _S71 * _S71 * _S71 * (10.0f + _S71 * (-15.0f + 6.0f * _S71));
        }
        else
        {
            scaled_0 = 1.0f;
        }
        var _S72 : f32 = scaled_0 * damping_0((bitcast<f32>((params_0.higher0_0.z))), (bitcast<f32>((params_0.higher1_0.x))), _S70, _S26);
        var _S73 : f32 = scaled_0 * damping_0((bitcast<f32>((params_0.higher0_0.w))), (bitcast<f32>((params_0.higher1_0.y))), _S70, _S26);
        var _S74 : f32 = 1.0f / _S70;
        var _S75 : f32 = _S74 * _S74;
        var _S76 : f32 = _S74 * _S75 * _S75 * _S75;
        var _S77 : f32 = _S76 * _S75;
        var _S78 : f32 = _S68.x;
        var _S79 : f32 = _S68.y;
        var _S80 : f32 = _S68.z;
        var _S81 : array<vec3<f32>, i32(6)> = array<vec3<f32>, i32(6)>( vec3<f32>(_S78, 0.0f, 0.0f), vec3<f32>(_S79, _S78, 0.0f), vec3<f32>(0.0f, _S79, 0.0f), vec3<f32>(_S80, 0.0f, _S78), vec3<f32>(0.0f, _S80, _S79), vec3<f32>(0.0f, 0.0f, _S80) );
        var _S82 : f32 = 2.0f * _S78;
        var _S83 : array<f32, i32(6)> = array<f32, i32(6)>( _S78 * _S78, _S82 * _S79, _S79 * _S79, _S82 * _S80, 2.0f * _S79 * _S80, _S80 * _S80 );
        a_0 = u32(0);
        for(;;)
        {
            if(a_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            b_0 = u32(0);
            for(;;)
            {
                if(b_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                var _S84 : u32 = a_0 * u32(6) + b_0;
                var _S85 : f32 = _S24 * (bitcast<f32>((params_0.higher1_0.z))) * _S72 * _S76 * (5.0f * _S68[a_0] * _S83[b_0] - 2.0f * _S69 * _S81[b_0][a_0]) - errors_0[_S84];
                var _S86 : f32 = high_0[_S84] + _S85;
                errors_0[_S84] = _S86 - high_0[_S84] - _S85;
                high_0[_S84] = _S86;
                b_0 = b_0 + u32(1);
            }
            a_0 = a_0 + u32(1);
        }
        var a_1 : u32 = u32(0);
        for(;;)
        {
            if(a_1 < u32(6))
            {
            }
            else
            {
                break;
            }
            b_0 = u32(0);
            for(;;)
            {
                if(b_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                var trace_0 : f32;
                if(a_1 == b_0)
                {
                    var _S87 : bool;
                    if(a_1 == u32(1))
                    {
                        _S87 = true;
                    }
                    else
                    {
                        _S87 = a_1 == u32(3);
                    }
                    var _S88 : bool;
                    if(_S87)
                    {
                        _S88 = true;
                    }
                    else
                    {
                        _S88 = a_1 == u32(4);
                    }
                    trace_0 = select(1.0f, 2.0f, _S88);
                }
                else
                {
                    trace_0 = 0.0f;
                }
                var _S89 : u32 = u32(18) + a_1 * u32(6) + b_0;
                var _S90 : f32 = (bitcast<f32>((params_0.higher1_0.w))) * _S73 * _S77 / 3.0f * (35.0f * _S83[a_1] * _S83[b_0] - 20.0f * _S69 * dot(_S81[a_1], _S81[b_0]) + 3.0f * _S69 * _S69 * trace_0) - errors_0[_S89];
                var _S91 : f32 = high_0[_S89] + _S90;
                errors_0[_S89] = _S91 - high_0[_S89] - _S90;
                high_0[_S89] = _S91;
                b_0 = b_0 + u32(1);
            }
            a_1 = a_1 + u32(1);
        }
        itr_1 = itr_1 + u32(1);
    }
    a_0 = u32(0);
    for(;;)
    {
        if(a_0 < u32(54))
        {
        }
        else
        {
            break;
        }
        output_0[_S67 + u32(18) + a_0] = high_0[a_0] - errors_0[a_0];
        a_0 = a_0 + u32(1);
    }
    return;
}
