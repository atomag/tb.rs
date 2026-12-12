// Generated from Slang source `gxtb_kfock_sparse_matmul.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct OverlapCounts_std140_0
{
    @align(16) values_0 : array<vec4<u32>, i32(1024)>,
};

@binding(5) @group(0) var<uniform> counts_0 : OverlapCounts_std140_0;
struct MatrixParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) m_0 : u32,
    @align(8) inner_0 : u32,
    @align(4) cols_0 : u32,
    @align(16) diagonal_floor_0 : f32,
    @align(4) reserved0_0 : f32,
    @align(8) reserved1_0 : f32,
    @align(4) reserved2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : MatrixParams_std140_0;
@binding(6) @group(0) var<storage, read> support_0 : array<u32>;

@binding(1) @group(0) var<storage, read> left_0 : array<f32>;

@binding(2) @group(0) var<storage, read> right_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> output_0 : array<f32>;

@binding(3) @group(0) var<storage, read> overlap_density_terms_0 : array<f32>;

@binding(4) @group(0) var<storage, read> onsite_0 : array<vec4<f32>>;

var<workgroup> left_tile_0 : array<vec2<f32>, i32(144)>;

var<workgroup> right_tile_0 : array<vec2<f32>, i32(128)>;

@compute
@workgroup_size(8, 8, 1)
fn gxtb_kfock_sparse_right_main(@builtin(workgroup_id) group_id_0 : vec3<u32>, @builtin(local_invocation_id) local_id_0 : vec3<u32>)
{
    var current_tile_0 : u32;
    var slot_0 : u32;
    var _S1 : u32 = local_id_0.y;
    var _S2 : u32 = local_id_0.x;
    var _S3 : u32 = _S1 * u32(8) + _S2;
    var _S4 : u32 = group_id_0.x;
    var _S5 : u32 = ((counts_0.values_0[_S4 / u32(4)][_S4 % u32(4)]) & (u32(65535)));
    var _S6 : u32 = (_S5 & (u32(8191)));
    var _S7 : u32 = select(u32(0), params_0.n_0 % u32(16), ((_S5 & (u32(8192)))) != u32(0));
    var _S8 : bool = _S6 > u32(0);
    var run_cursor_0 : u32;
    if(_S8)
    {
        run_cursor_0 = support_0[u32(2) * _S4];
    }
    else
    {
        run_cursor_0 = u32(0);
    }
    var _S9 : vec4<f32> = vec4<f32>(0.0f);
    var _S10 : u32 = group_id_0.y * u32(16);
    var _S11 : u32 = _S10 + _S1 * u32(2);
    var _S12 : bool;
    if(_S11 < (params_0.n_0))
    {
        _S12 = (_S4 * u32(16) + _S2 * u32(2)) < (params_0.n_0);
    }
    else
    {
        _S12 = false;
    }
    var step_0 : u32 = u32(0);
    var current_tile_1 : u32 = u32(0);
    var run_end_0 : u32 = u32(0);
    var value_0 : vec4<f32> = _S9;
    for(;;)
    {
        if(step_0 < _S6)
        {
        }
        else
        {
            break;
        }
        if(step_0 > u32(0))
        {
            workgroupBarrier();
        }
        if(current_tile_1 == run_end_0)
        {
            var _S13 : u32 = support_0[run_cursor_0];
            var _S14 : u32 = (_S13 >> (u32(12)));
            var _S15 : u32 = run_cursor_0 + u32(1);
            current_tile_0 = (_S13 & (u32(4095)));
            run_end_0 = _S14;
            run_cursor_0 = _S15;
        }
        else
        {
            current_tile_0 = current_tile_1;
        }
        slot_0 = u32(0);
        for(;;)
        {
            if(slot_0 < u32(2))
            {
            }
            else
            {
                break;
            }
            var _S16 : u32 = _S3 % u32(16);
            var _S17 : u32 = _S3 / u32(16) + slot_0 * u32(4);
            var _S18 : u32 = _S10 + _S17 * u32(2);
            var _S19 : u32 = current_tile_0 * u32(16);
            var _S20 : u32 = _S19 + _S16;
            var _S21 : vec2<f32> = vec2<f32>(0.0f);
            var left_value_0 : vec2<f32> = _S21;
            if(_S18 < (params_0.n_0))
            {
                left_value_0[i32(0)] = left_0[_S18 * params_0.n_0 + _S20];
            }
            var _S22 : u32 = _S18 + u32(1);
            if(_S22 < (params_0.n_0))
            {
                left_value_0[i32(1)] = left_0[_S22 * params_0.n_0 + _S20];
            }
            left_tile_0[_S16 * u32(9) + _S17] = left_value_0;
            var _S23 : u32 = _S3 / u32(8) + slot_0 * u32(8);
            var _S24 : u32 = _S3 % u32(8);
            var _S25 : u32 = _S19 + _S23;
            var _S26 : u32 = _S4 * u32(16) + _S24 * u32(2);
            var right_value_0 : vec2<f32> = _S21;
            if(_S26 < (params_0.n_0))
            {
                right_value_0[i32(0)] = right_0[_S25 * params_0.n_0 + _S26];
            }
            if((_S26 + u32(1)) < (params_0.n_0))
            {
                right_value_0[i32(1)] = right_0[_S25 * params_0.n_0 + _S26 + u32(1)];
            }
            right_tile_0[_S23 * u32(8) + _S24] = right_value_0;
            slot_0 = slot_0 + u32(1);
        }
        workgroupBarrier();
        if(_S12)
        {
            var k_0 : u32 = u32(0);
            var value_1 : vec4<f32> = value_0;
            for(;;)
            {
                if(k_0 < u32(16))
                {
                }
                else
                {
                    break;
                }
                var _S27 : vec4<f32> = fma(left_tile_0[k_0 * u32(9) + _S1].xxyy, right_tile_0[k_0 * u32(8) + _S2].xyxy, value_1);
                k_0 = k_0 + u32(1);
                value_1 = _S27;
            }
            value_0 = value_1;
        }
        var _S28 : u32 = current_tile_0 + u32(1);
        step_0 = step_0 + u32(1);
        current_tile_1 = _S28;
    }
    if(_S7 != u32(0))
    {
        if(_S8)
        {
            workgroupBarrier();
        }
        var _S29 : u32 = params_0.n_0 / u32(16);
        current_tile_0 = u32(0);
        for(;;)
        {
            if(current_tile_0 < u32(2))
            {
            }
            else
            {
                break;
            }
            var _S30 : u32 = _S3 % u32(16);
            if(_S30 < _S7)
            {
                var _S31 : u32 = _S3 / u32(16) + current_tile_0 * u32(4);
                var _S32 : u32 = _S10 + _S31 * u32(2);
                var _S33 : u32 = _S29 * u32(16) + _S30;
                var left_value_1 : vec2<f32> = vec2<f32>(0.0f);
                if(_S32 < (params_0.n_0))
                {
                    left_value_1[i32(0)] = left_0[_S32 * params_0.n_0 + _S33];
                }
                var _S34 : u32 = _S32 + u32(1);
                if(_S34 < (params_0.n_0))
                {
                    left_value_1[i32(1)] = left_0[_S34 * params_0.n_0 + _S33];
                }
                left_tile_0[_S30 * u32(9) + _S31] = left_value_1;
            }
            var _S35 : u32 = _S3 / u32(8) + current_tile_0 * u32(8);
            if(_S35 < _S7)
            {
                var _S36 : u32 = _S3 % u32(8);
                var _S37 : u32 = _S29 * u32(16) + _S35;
                var _S38 : u32 = _S4 * u32(16) + _S36 * u32(2);
                var right_value_1 : vec2<f32> = vec2<f32>(0.0f);
                if(_S38 < (params_0.n_0))
                {
                    right_value_1[i32(0)] = right_0[_S37 * params_0.n_0 + _S38];
                }
                if((_S38 + u32(1)) < (params_0.n_0))
                {
                    right_value_1[i32(1)] = right_0[_S37 * params_0.n_0 + _S38 + u32(1)];
                }
                right_tile_0[_S35 * u32(8) + _S36] = right_value_1;
            }
            current_tile_0 = current_tile_0 + u32(1);
        }
        workgroupBarrier();
        if(_S12)
        {
            slot_0 = u32(0);
            for(;;)
            {
                if(slot_0 < _S7)
                {
                }
                else
                {
                    break;
                }
                var _S39 : vec4<f32> = fma(left_tile_0[slot_0 * u32(9) + _S1].xxyy, right_tile_0[slot_0 * u32(8) + _S2].xyxy, value_0);
                slot_0 = slot_0 + u32(1);
                value_0 = _S39;
            }
        }
    }
    var _S40 : u32 = _S4 * u32(16) + _S2 * u32(2);
    if(_S11 < (params_0.n_0))
    {
        _S12 = _S40 < (params_0.n_0);
    }
    else
    {
        _S12 = false;
    }
    if(_S12)
    {
        output_0[_S11 * params_0.n_0 + _S40] = value_0.x;
    }
    if(_S11 < (params_0.n_0))
    {
        _S12 = (_S40 + u32(1)) < (params_0.n_0);
    }
    else
    {
        _S12 = false;
    }
    if(_S12)
    {
        output_0[_S11 * params_0.n_0 + _S40 + u32(1)] = value_0.y;
    }
    var _S41 : u32 = _S11 + u32(1);
    if(_S41 < (params_0.n_0))
    {
        _S12 = _S40 < (params_0.n_0);
    }
    else
    {
        _S12 = false;
    }
    if(_S12)
    {
        output_0[_S41 * params_0.n_0 + _S40] = value_0.z;
    }
    if(_S41 < (params_0.n_0))
    {
        _S12 = (_S40 + u32(1)) < (params_0.n_0);
    }
    else
    {
        _S12 = false;
    }
    if(_S12)
    {
        output_0[_S41 * params_0.n_0 + _S40 + u32(1)] = value_0.w;
    }
    return;
}

@compute
@workgroup_size(8, 8, 1)
fn gxtb_kfock_sparse_transpose_right_main(@builtin(workgroup_id) group_id_1 : vec3<u32>, @builtin(local_invocation_id) local_id_1 : vec3<u32>)
{
    var current_tile_2 : u32;
    var slot_1 : u32;
    var _S42 : u32 = local_id_1.y;
    var _S43 : u32 = local_id_1.x;
    var _S44 : u32 = _S42 * u32(8) + _S43;
    var _S45 : u32 = group_id_1.x;
    var _S46 : u32 = ((counts_0.values_0[_S45 / u32(4)][_S45 % u32(4)]) & (u32(65535)));
    var _S47 : u32 = (_S46 & (u32(8191)));
    var _S48 : u32 = select(u32(0), params_0.n_0 % u32(16), ((_S46 & (u32(8192)))) != u32(0));
    var _S49 : bool = _S47 > u32(0);
    var run_cursor_1 : u32;
    if(_S49)
    {
        run_cursor_1 = support_0[u32(2) * _S45];
    }
    else
    {
        run_cursor_1 = u32(0);
    }
    var _S50 : vec4<f32> = vec4<f32>(0.0f);
    var _S51 : u32 = group_id_1.y * u32(16);
    var _S52 : u32 = _S51 + _S42 * u32(2);
    var _S53 : bool;
    if(_S52 < (params_0.n_0))
    {
        _S53 = (_S45 * u32(16) + _S43 * u32(2)) < (params_0.n_0);
    }
    else
    {
        _S53 = false;
    }
    var step_1 : u32 = u32(0);
    var current_tile_3 : u32 = u32(0);
    var run_end_1 : u32 = u32(0);
    var value_2 : vec4<f32> = _S50;
    for(;;)
    {
        if(step_1 < _S47)
        {
        }
        else
        {
            break;
        }
        if(step_1 > u32(0))
        {
            workgroupBarrier();
        }
        if(current_tile_3 == run_end_1)
        {
            var _S54 : u32 = support_0[run_cursor_1];
            var _S55 : u32 = (_S54 >> (u32(12)));
            var _S56 : u32 = run_cursor_1 + u32(1);
            current_tile_2 = (_S54 & (u32(4095)));
            run_end_1 = _S55;
            run_cursor_1 = _S56;
        }
        else
        {
            current_tile_2 = current_tile_3;
        }
        slot_1 = u32(0);
        for(;;)
        {
            if(slot_1 < u32(2))
            {
            }
            else
            {
                break;
            }
            var _S57 : u32 = _S44 / u32(8) + slot_1 * u32(8);
            var _S58 : u32 = _S44 % u32(8);
            var _S59 : u32 = current_tile_2 * u32(16) + _S57;
            var _S60 : u32 = _S58 * u32(2);
            var _S61 : u32 = _S51 + _S60;
            var _S62 : vec2<f32> = vec2<f32>(0.0f);
            var left_value_2 : vec2<f32> = _S62;
            if(_S61 < (params_0.n_0))
            {
                left_value_2[i32(0)] = left_0[_S59 * params_0.n_0 + _S61];
            }
            if((_S61 + u32(1)) < (params_0.n_0))
            {
                left_value_2[i32(1)] = left_0[_S59 * params_0.n_0 + _S61 + u32(1)];
            }
            left_tile_0[_S57 * u32(9) + _S58] = left_value_2;
            var _S63 : u32 = _S45 * u32(16) + _S60;
            var right_value_2 : vec2<f32> = _S62;
            if(_S63 < (params_0.n_0))
            {
                right_value_2[i32(0)] = right_0[_S59 * params_0.n_0 + _S63];
            }
            if((_S63 + u32(1)) < (params_0.n_0))
            {
                right_value_2[i32(1)] = right_0[_S59 * params_0.n_0 + _S63 + u32(1)];
            }
            right_tile_0[_S57 * u32(8) + _S58] = right_value_2;
            slot_1 = slot_1 + u32(1);
        }
        workgroupBarrier();
        if(_S53)
        {
            var k_1 : u32 = u32(0);
            var value_3 : vec4<f32> = value_2;
            for(;;)
            {
                if(k_1 < u32(16))
                {
                }
                else
                {
                    break;
                }
                var _S64 : vec4<f32> = fma(left_tile_0[k_1 * u32(9) + _S42].xxyy, right_tile_0[k_1 * u32(8) + _S43].xyxy, value_3);
                k_1 = k_1 + u32(1);
                value_3 = _S64;
            }
            value_2 = value_3;
        }
        var _S65 : u32 = current_tile_2 + u32(1);
        step_1 = step_1 + u32(1);
        current_tile_3 = _S65;
    }
    if(_S48 != u32(0))
    {
        if(_S49)
        {
            workgroupBarrier();
        }
        var _S66 : u32 = params_0.n_0 / u32(16);
        current_tile_2 = u32(0);
        for(;;)
        {
            if(current_tile_2 < u32(2))
            {
            }
            else
            {
                break;
            }
            var _S67 : u32 = _S44 / u32(8) + current_tile_2 * u32(8);
            if(_S67 < _S48)
            {
                var _S68 : u32 = _S44 % u32(8);
                var _S69 : u32 = _S66 * u32(16) + _S67;
                var _S70 : u32 = _S68 * u32(2);
                var _S71 : u32 = _S51 + _S70;
                var _S72 : vec2<f32> = vec2<f32>(0.0f);
                var left_value_3 : vec2<f32> = _S72;
                if(_S71 < (params_0.n_0))
                {
                    left_value_3[i32(0)] = left_0[_S69 * params_0.n_0 + _S71];
                }
                if((_S71 + u32(1)) < (params_0.n_0))
                {
                    left_value_3[i32(1)] = left_0[_S69 * params_0.n_0 + _S71 + u32(1)];
                }
                left_tile_0[_S67 * u32(9) + _S68] = left_value_3;
                var _S73 : u32 = _S45 * u32(16) + _S70;
                var right_value_3 : vec2<f32> = _S72;
                if(_S73 < (params_0.n_0))
                {
                    right_value_3[i32(0)] = right_0[_S69 * params_0.n_0 + _S73];
                }
                if((_S73 + u32(1)) < (params_0.n_0))
                {
                    right_value_3[i32(1)] = right_0[_S69 * params_0.n_0 + _S73 + u32(1)];
                }
                right_tile_0[_S67 * u32(8) + _S68] = right_value_3;
            }
            current_tile_2 = current_tile_2 + u32(1);
        }
        workgroupBarrier();
        if(_S53)
        {
            slot_1 = u32(0);
            for(;;)
            {
                if(slot_1 < _S48)
                {
                }
                else
                {
                    break;
                }
                var _S74 : vec4<f32> = fma(left_tile_0[slot_1 * u32(9) + _S42].xxyy, right_tile_0[slot_1 * u32(8) + _S43].xyxy, value_2);
                slot_1 = slot_1 + u32(1);
                value_2 = _S74;
            }
        }
    }
    var _S75 : u32 = _S45 * u32(16) + _S43 * u32(2);
    if(_S52 < (params_0.n_0))
    {
        _S53 = _S75 < (params_0.n_0);
    }
    else
    {
        _S53 = false;
    }
    if(_S53)
    {
        output_0[_S52 * params_0.n_0 + _S75] = value_2.x;
    }
    if(_S52 < (params_0.n_0))
    {
        _S53 = (_S75 + u32(1)) < (params_0.n_0);
    }
    else
    {
        _S53 = false;
    }
    if(_S53)
    {
        output_0[_S52 * params_0.n_0 + _S75 + u32(1)] = value_2.y;
    }
    var _S76 : u32 = _S52 + u32(1);
    if(_S76 < (params_0.n_0))
    {
        _S53 = _S75 < (params_0.n_0);
    }
    else
    {
        _S53 = false;
    }
    if(_S53)
    {
        output_0[_S76 * params_0.n_0 + _S75] = value_2.z;
    }
    if(_S76 < (params_0.n_0))
    {
        _S53 = (_S75 + u32(1)) < (params_0.n_0);
    }
    else
    {
        _S53 = false;
    }
    if(_S53)
    {
        output_0[_S76 * params_0.n_0 + _S75 + u32(1)] = value_2.w;
    }
    return;
}

fn source_epilogue_0( value_4 : f32,  row_0 : u32,  col_0 : u32) -> f32
{
    var _S77 : u32 = row_0 * params_0.n_0 + col_0;
    return overlap_density_terms_0[_S77] + 0.5f * (bitcast<f32>((((bitcast<u32>((value_4))) ^ ((bitcast<u32>((params_0.reserved0_0)))))))) + 0.25f * onsite_0[col_0].x * left_0[_S77];
}

@compute
@workgroup_size(8, 8, 1)
fn gxtb_kfock_sparse_source_main(@builtin(workgroup_id) group_id_2 : vec3<u32>, @builtin(local_invocation_id) local_id_2 : vec3<u32>)
{
    var current_tile_4 : u32;
    var slot_2 : u32;
    var _S78 : u32 = local_id_2.y;
    var _S79 : u32 = local_id_2.x;
    var _S80 : u32 = _S78 * u32(8) + _S79;
    var _S81 : u32 = group_id_2.y;
    var _S82 : u32 = ((counts_0.values_0[_S81 / u32(4)][_S81 % u32(4)]) >> (u32(16)));
    var _S83 : u32 = (_S82 & (u32(8191)));
    var _S84 : u32 = select(u32(0), params_0.n_0 % u32(16), ((_S82 & (u32(8192)))) != u32(0));
    var _S85 : bool = _S83 > u32(0);
    var run_cursor_2 : u32;
    if(_S85)
    {
        run_cursor_2 = support_0[u32(2) * ((params_0.n_0 + u32(15)) / u32(16)) + u32(2) * _S81];
    }
    else
    {
        run_cursor_2 = u32(0);
    }
    var _S86 : vec4<f32> = vec4<f32>(0.0f);
    var _S87 : u32 = _S81 * u32(16);
    var _S88 : u32 = _S87 + _S78 * u32(2);
    var _S89 : bool;
    if(_S88 < (params_0.n_0))
    {
        _S89 = (group_id_2.x * u32(16) + _S79 * u32(2)) < (params_0.n_0);
    }
    else
    {
        _S89 = false;
    }
    var step_2 : u32 = u32(0);
    var current_tile_5 : u32 = u32(0);
    var run_end_2 : u32 = u32(0);
    var value_5 : vec4<f32> = _S86;
    for(;;)
    {
        if(step_2 < _S83)
        {
        }
        else
        {
            break;
        }
        if(step_2 > u32(0))
        {
            workgroupBarrier();
        }
        if(current_tile_5 == run_end_2)
        {
            var _S90 : u32 = support_0[run_cursor_2];
            var _S91 : u32 = (_S90 >> (u32(12)));
            var _S92 : u32 = run_cursor_2 + u32(1);
            current_tile_4 = (_S90 & (u32(4095)));
            run_end_2 = _S91;
            run_cursor_2 = _S92;
        }
        else
        {
            current_tile_4 = current_tile_5;
        }
        slot_2 = u32(0);
        for(;;)
        {
            if(slot_2 < u32(2))
            {
            }
            else
            {
                break;
            }
            var _S93 : u32 = _S80 % u32(16);
            var _S94 : u32 = _S80 / u32(16) + slot_2 * u32(4);
            var _S95 : u32 = _S87 + _S94 * u32(2);
            var _S96 : u32 = current_tile_4 * u32(16);
            var _S97 : u32 = _S96 + _S93;
            var _S98 : vec2<f32> = vec2<f32>(0.0f);
            var left_value_4 : vec2<f32> = _S98;
            if(_S95 < (params_0.n_0))
            {
                left_value_4[i32(0)] = left_0[_S95 * params_0.n_0 + _S97];
            }
            var _S99 : u32 = _S95 + u32(1);
            if(_S99 < (params_0.n_0))
            {
                left_value_4[i32(1)] = left_0[_S99 * params_0.n_0 + _S97];
            }
            left_tile_0[_S93 * u32(9) + _S94] = left_value_4;
            var _S100 : u32 = _S80 / u32(8) + slot_2 * u32(8);
            var _S101 : u32 = _S80 % u32(8);
            var _S102 : u32 = _S96 + _S100;
            var _S103 : u32 = group_id_2.x * u32(16) + _S101 * u32(2);
            var right_value_4 : vec2<f32> = _S98;
            if(_S103 < (params_0.n_0))
            {
                right_value_4[i32(0)] = right_0[_S102 * params_0.n_0 + _S103];
            }
            if((_S103 + u32(1)) < (params_0.n_0))
            {
                right_value_4[i32(1)] = right_0[_S102 * params_0.n_0 + _S103 + u32(1)];
            }
            right_tile_0[_S100 * u32(8) + _S101] = right_value_4;
            slot_2 = slot_2 + u32(1);
        }
        workgroupBarrier();
        if(_S89)
        {
            var k_2 : u32 = u32(0);
            var value_6 : vec4<f32> = value_5;
            for(;;)
            {
                if(k_2 < u32(16))
                {
                }
                else
                {
                    break;
                }
                var _S104 : vec4<f32> = fma(left_tile_0[k_2 * u32(9) + _S78].xxyy, right_tile_0[k_2 * u32(8) + _S79].xyxy, value_6);
                k_2 = k_2 + u32(1);
                value_6 = _S104;
            }
            value_5 = value_6;
        }
        var _S105 : u32 = current_tile_4 + u32(1);
        step_2 = step_2 + u32(1);
        current_tile_5 = _S105;
    }
    if(_S84 != u32(0))
    {
        if(_S85)
        {
            workgroupBarrier();
        }
        var _S106 : u32 = params_0.n_0 / u32(16);
        current_tile_4 = u32(0);
        for(;;)
        {
            if(current_tile_4 < u32(2))
            {
            }
            else
            {
                break;
            }
            var _S107 : u32 = _S80 % u32(16);
            if(_S107 < _S84)
            {
                var _S108 : u32 = _S80 / u32(16) + current_tile_4 * u32(4);
                var _S109 : u32 = _S87 + _S108 * u32(2);
                var _S110 : u32 = _S106 * u32(16) + _S107;
                var left_value_5 : vec2<f32> = vec2<f32>(0.0f);
                if(_S109 < (params_0.n_0))
                {
                    left_value_5[i32(0)] = left_0[_S109 * params_0.n_0 + _S110];
                }
                var _S111 : u32 = _S109 + u32(1);
                if(_S111 < (params_0.n_0))
                {
                    left_value_5[i32(1)] = left_0[_S111 * params_0.n_0 + _S110];
                }
                left_tile_0[_S107 * u32(9) + _S108] = left_value_5;
            }
            var _S112 : u32 = _S80 / u32(8) + current_tile_4 * u32(8);
            if(_S112 < _S84)
            {
                var _S113 : u32 = _S80 % u32(8);
                var _S114 : u32 = _S106 * u32(16) + _S112;
                var _S115 : u32 = group_id_2.x * u32(16) + _S113 * u32(2);
                var right_value_5 : vec2<f32> = vec2<f32>(0.0f);
                if(_S115 < (params_0.n_0))
                {
                    right_value_5[i32(0)] = right_0[_S114 * params_0.n_0 + _S115];
                }
                if((_S115 + u32(1)) < (params_0.n_0))
                {
                    right_value_5[i32(1)] = right_0[_S114 * params_0.n_0 + _S115 + u32(1)];
                }
                right_tile_0[_S112 * u32(8) + _S113] = right_value_5;
            }
            current_tile_4 = current_tile_4 + u32(1);
        }
        workgroupBarrier();
        if(_S89)
        {
            slot_2 = u32(0);
            for(;;)
            {
                if(slot_2 < _S84)
                {
                }
                else
                {
                    break;
                }
                var _S116 : vec4<f32> = fma(left_tile_0[slot_2 * u32(9) + _S78].xxyy, right_tile_0[slot_2 * u32(8) + _S79].xyxy, value_5);
                slot_2 = slot_2 + u32(1);
                value_5 = _S116;
            }
        }
    }
    var _S117 : u32 = group_id_2.x * u32(16) + _S79 * u32(2);
    if(_S88 < (params_0.n_0))
    {
        _S89 = _S117 < (params_0.n_0);
    }
    else
    {
        _S89 = false;
    }
    if(_S89)
    {
        output_0[_S88 * params_0.n_0 + _S117] = source_epilogue_0(value_5.x, _S88, _S117);
    }
    if(_S88 < (params_0.n_0))
    {
        _S89 = (_S117 + u32(1)) < (params_0.n_0);
    }
    else
    {
        _S89 = false;
    }
    if(_S89)
    {
        output_0[_S88 * params_0.n_0 + _S117 + u32(1)] = source_epilogue_0(value_5.y, _S88, _S117 + u32(1));
    }
    var _S118 : u32 = _S88 + u32(1);
    if(_S118 < (params_0.n_0))
    {
        _S89 = _S117 < (params_0.n_0);
    }
    else
    {
        _S89 = false;
    }
    if(_S89)
    {
        output_0[_S118 * params_0.n_0 + _S117] = source_epilogue_0(value_5.z, _S118, _S117);
    }
    if(_S118 < (params_0.n_0))
    {
        _S89 = (_S117 + u32(1)) < (params_0.n_0);
    }
    else
    {
        _S89 = false;
    }
    if(_S89)
    {
        output_0[_S118 * params_0.n_0 + _S117 + u32(1)] = source_epilogue_0(value_5.w, _S118, _S117 + u32(1));
    }
    return;
}
