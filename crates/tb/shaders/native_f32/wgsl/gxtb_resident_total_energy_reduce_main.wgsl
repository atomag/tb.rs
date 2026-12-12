// Generated from Slang source `gxtb_resident_total_energy_reduce_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ScfControl_std430_0
{
    @align(16) flags_0 : vec4<u32>,
    @align(16) latch_0 : vec4<u32>,
    @align(16) energy_0 : vec4<f32>,
    @align(16) diagnostics_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> control_0 : array<ScfControl_std430_0>;

struct EnergyParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) extra_count_0 : u32,
    @align(4) reserved0_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : EnergyParams_std140_0;
@binding(3) @group(0) var<storage, read> h0_0 : array<f32>;

@binding(2) @group(0) var<storage, read> density_0 : array<f32>;

@binding(8) @group(0) var<storage, read> density_beta_0 : array<f32>;

@binding(9) @group(0) var<storage, read_write> partials_0 : array<vec2<f32>>;

@binding(10) @group(0) var<storage, read> metadata_0 : array<u32>;

@binding(11) @group(0) var<storage, read> exchange_alpha_0 : array<f32>;

@binding(12) @group(0) var<storage, read> exchange_beta_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> total_energy_0 : array<vec2<f32>>;

@binding(13) @group(0) var<storage, read> classical_atom_0 : array<vec2<f32>>;

@binding(14) @group(0) var<storage, read> repulsion_d4_0 : array<vec2<f32>>;

@binding(4) @group(0) var<storage, read> potential_energy_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read> exchange_energy_0 : array<f32>;

@binding(6) @group(0) var<storage, read> extra_energy_0 : array<vec2<f32>>;

struct CompensatedF32_0
{
     hi_0 : f32,
     lo_0 : f32,
};

fn make_ds_0( hi_1 : f32,  lo_1 : f32) -> CompensatedF32_0
{
    var result_0 : CompensatedF32_0;
    result_0.hi_0 = 0.0f;
    result_0.lo_0 = 0.0f;
    result_0.hi_0 = hi_1;
    result_0.lo_0 = lo_1;
    return result_0;
}

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.reserved0_0))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> CompensatedF32_0
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return make_ds_0(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn add_ds_0( lhs_0 : CompensatedF32_0,  rhs_0 : CompensatedF32_0) -> CompensatedF32_0
{
    var _S3 : CompensatedF32_0 = two_sum_0(lhs_0.hi_0, rhs_0.hi_0);
    return two_sum_0(_S3.hi_0, rounded_0(rounded_0(_S3.lo_0 + lhs_0.lo_0) + rhs_0.lo_0));
}

fn add_product_0( value_1 : CompensatedF32_0,  lhs_1 : f32,  rhs_1 : f32) -> CompensatedF32_0
{
    var _S4 : f32 = rounded_0(lhs_1 * rhs_1);
    return add_ds_0(value_1, make_ds_0(_S4, fma(lhs_1, rhs_1, - _S4)));
}

var<workgroup> partial_hi_0 : array<f32, i32(256)>;

var<workgroup> partial_lo_0 : array<f32, i32(256)>;

fn partials_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&partials_0), 8);
    return _S5.x;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_total_energy_partial_main( _S6 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_id) local_0 : vec3<u32>)
{
    if((control_0[i32(0)].flags_0.x) == u32(0))
    {
        return;
    }
    var _S7 : u32 = local_0.x;
    var _S8 : u32 = group_0.y * _S6.grid_0.x + group_0.x;
    var _S9 : u32 = params_0.n_0 * params_0.n_0;
    var _S10 : bool = (((params_0.extra_count_0) >> (u32(8)))) != u32(0);
    var _S11 : u32 = _S8 * u32(4096);
    var local_sum_0 : CompensatedF32_0 = make_ds_0(0.0f, 0.0f);
    var offset_0 : u32 = _S7;
    for(;;)
    {
        if(offset_0 < u32(4096))
        {
        }
        else
        {
            break;
        }
        var _S12 : u32 = _S11 + offset_0;
        if(_S12 >= _S9)
        {
            break;
        }
        var _S13 : f32 = h0_0[_S12];
        var local_sum_1 : CompensatedF32_0 = add_product_0(local_sum_0, density_0[_S12], _S13);
        if(_S10)
        {
            local_sum_0 = add_product_0(local_sum_1, density_beta_0[_S12], _S13);
        }
        else
        {
            local_sum_0 = local_sum_1;
        }
        offset_0 = offset_0 + u32(256);
    }
    partial_hi_0[_S7] = local_sum_0.hi_0;
    partial_lo_0[_S7] = local_sum_0.lo_0;
    workgroupBarrier();
    var stride_0 : u32 = u32(128);
    for(;;)
    {
        if(stride_0 == u32(0))
        {
            break;
        }
        if(_S7 < stride_0)
        {
            var _S14 : u32 = _S7 + stride_0;
            var _S15 : CompensatedF32_0 = add_ds_0(make_ds_0(partial_hi_0[_S7], partial_lo_0[_S7]), make_ds_0(partial_hi_0[_S14], partial_lo_0[_S14]));
            partial_hi_0[_S7] = _S15.hi_0;
            partial_lo_0[_S7] = _S15.lo_0;
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    var _S16 : bool;
    if(_S7 == u32(0))
    {
        var _S17 : u32 = partials_length_0();
        _S16 = _S8 < _S17;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        partials_0[_S8] = vec2<f32>(partial_hi_0[i32(0)], partial_lo_0[i32(0)]);
    }
    return;
}

fn add_scalar_0( value_2 : CompensatedF32_0,  scalar_0 : f32) -> CompensatedF32_0
{
    return add_ds_0(value_2, make_ds_0(scalar_0, 0.0f));
}

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_atom_total_energy_main(@builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_id) local_1 : vec3<u32>)
{
    var offset_1 : u32;
    var _S18 : u32 = group_1.x;
    var _S19 : u32 = local_1.x;
    var _S20 : u32 = metadata_0[i32(1)];
    var _S21 : u32 = _S20 + _S18;
    var _S22 : u32 = metadata_0[_S21];
    var _S23 : u32 = metadata_0[_S21 + u32(1)];
    var _S24 : bool = (((params_0.extra_count_0) >> (u32(8)))) != u32(0);
    var value_3 : CompensatedF32_0 = make_ds_0(0.0f, 0.0f);
    var slot_0 : u32 = _S22;
    for(;;)
    {
        if(slot_0 < _S23)
        {
        }
        else
        {
            break;
        }
        var _S25 : u32 = metadata_0[i32(0)] + u32(8) * metadata_0[_S20 + slot_0];
        var _S26 : u32 = metadata_0[_S25 + u32(2)];
        var _S27 : u32 = metadata_0[_S25 + u32(3)];
        offset_1 = _S19;
        for(;;)
        {
            if(offset_1 < (params_0.n_0 * _S27))
            {
            }
            else
            {
                break;
            }
            var _S28 : u32 = offset_1 / _S27;
            var _S29 : u32 = _S28 * params_0.n_0 + _S26;
            var _S30 : u32 = offset_1 % _S27;
            var _S31 : u32 = _S29 + _S30;
            var _S32 : f32 = h0_0[_S31];
            var _S33 : f32 = density_0[_S31];
            var value_4 : CompensatedF32_0 = add_product_0(add_product_0(value_3, _S33, _S32), _S33, 0.5f * exchange_alpha_0[_S31]);
            var value_5 : CompensatedF32_0;
            if(_S24)
            {
                var _S34 : f32 = density_beta_0[_S31];
                value_5 = add_product_0(add_product_0(value_4, _S34, _S32), _S34, 0.5f * exchange_beta_0[_S31]);
            }
            else
            {
                value_5 = value_4;
            }
            var offset_2 : u32 = offset_1 + u32(256);
            value_3 = value_5;
            offset_1 = offset_2;
        }
        slot_0 = slot_0 + u32(1);
    }
    partial_hi_0[_S19] = value_3.hi_0;
    partial_lo_0[_S19] = value_3.lo_0;
    workgroupBarrier();
    offset_1 = u32(128);
    for(;;)
    {
        if(offset_1 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S19 < offset_1)
        {
            var _S35 : u32 = _S19 + offset_1;
            var _S36 : CompensatedF32_0 = add_ds_0(make_ds_0(partial_hi_0[_S19], partial_lo_0[_S19]), make_ds_0(partial_hi_0[_S35], partial_lo_0[_S35]));
            partial_hi_0[_S19] = _S36.hi_0;
            partial_lo_0[_S19] = _S36.lo_0;
        }
        workgroupBarrier();
        offset_1 = offset_1 / u32(2);
    }
    if(_S19 == u32(0))
    {
        var _S37 : vec2<f32> = classical_atom_0[_S18];
        var result_1 : CompensatedF32_0 = add_scalar_0(add_ds_0(add_ds_0(make_ds_0(partial_hi_0[i32(0)], partial_lo_0[i32(0)]), make_ds_0(total_energy_0[_S18].x, total_energy_0[_S18].y)), make_ds_0(_S37.x, _S37.y)), repulsion_d4_0[_S18].x);
        total_energy_0[_S18] = vec2<f32>(result_1.hi_0, result_1.lo_0);
    }
    return;
}

fn exchange_energy_length_0() -> u32
{
    var _S38 : vec2<u32> = vec2<u32>(arrayLength(&exchange_energy_0), 4);
    return _S38.x;
}

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_total_energy_reduce_main(@builtin(local_invocation_id) local_2 : vec3<u32>)
{
    if((control_0[i32(0)].flags_0.x) == u32(0))
    {
        return;
    }
    var _S39 : u32 = local_2.x;
    var _S40 : u32 = ((params_0.extra_count_0) & (u32(255)));
    var _S41 : u32 = (params_0.n_0 * params_0.n_0 + u32(4096) - u32(1)) / u32(4096);
    var local_sum_2 : CompensatedF32_0 = make_ds_0(0.0f, 0.0f);
    var group_2 : u32 = _S39;
    for(;;)
    {
        if(group_2 < _S41)
        {
        }
        else
        {
            break;
        }
        var _S42 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(partials_0[group_2].x, partials_0[group_2].y));
        var group_3 : u32 = group_2 + u32(256);
        local_sum_2 = _S42;
        group_2 = group_3;
    }
    var _S43 : u32 = (params_0.shell_count_0 + u32(255)) / u32(256);
    var _S44 : u32 = max(_S43 * _S43, u32(1));
    var block_0 : u32 = _S39;
    for(;;)
    {
        if(block_0 < _S44)
        {
        }
        else
        {
            break;
        }
        var _S45 : vec2<f32> = potential_energy_0[block_0];
        var _S46 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(_S45.x, _S45.y));
        var block_1 : u32 = block_0 + u32(256);
        local_sum_2 = _S46;
        block_0 = block_1;
    }
    var _S47 : bool = _S39 == u32(0);
    var stride_1 : u32;
    if(_S47)
    {
        var exchange_low_0 : f32;
        if((exchange_energy_length_0()) > u32(1))
        {
            exchange_low_0 = exchange_energy_0[i32(1)];
        }
        else
        {
            exchange_low_0 = 0.0f;
        }
        var _S48 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(exchange_energy_0[i32(0)], exchange_low_0));
        stride_1 = u32(0);
        local_sum_2 = _S48;
        for(;;)
        {
            if(stride_1 >= _S40)
            {
                break;
            }
            var _S49 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(extra_energy_0[stride_1].x, extra_energy_0[stride_1].y));
            stride_1 = stride_1 + u32(1);
            local_sum_2 = _S49;
        }
    }
    partial_hi_0[_S39] = local_sum_2.hi_0;
    partial_lo_0[_S39] = local_sum_2.lo_0;
    workgroupBarrier();
    stride_1 = u32(128);
    for(;;)
    {
        if(stride_1 == u32(0))
        {
            break;
        }
        if(_S39 < stride_1)
        {
            var _S50 : u32 = _S39 + stride_1;
            var _S51 : CompensatedF32_0 = add_ds_0(make_ds_0(partial_hi_0[_S39], partial_lo_0[_S39]), make_ds_0(partial_hi_0[_S50], partial_lo_0[_S50]));
            partial_hi_0[_S39] = _S51.hi_0;
            partial_lo_0[_S39] = _S51.lo_0;
        }
        workgroupBarrier();
        stride_1 = stride_1 / u32(2);
    }
    if(_S47)
    {
        total_energy_0[i32(0)] = vec2<f32>(partial_hi_0[i32(0)], partial_lo_0[i32(0)]);
    }
    return;
}
