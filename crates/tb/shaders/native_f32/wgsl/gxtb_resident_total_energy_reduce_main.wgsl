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

@binding(4) @group(0) var<storage, read> potential_energy_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read> exchange_energy_0 : array<f32>;

@binding(6) @group(0) var<storage, read> extra_energy_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read_write> total_energy_0 : array<vec2<f32>>;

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

fn exchange_energy_length_0() -> u32
{
    var _S18 : vec2<u32> = vec2<u32>(arrayLength(&exchange_energy_0), 4);
    return _S18.x;
}

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_total_energy_reduce_main(@builtin(local_invocation_id) local_1 : vec3<u32>)
{
    if((control_0[i32(0)].flags_0.x) == u32(0))
    {
        return;
    }
    var _S19 : u32 = local_1.x;
    var _S20 : u32 = ((params_0.extra_count_0) & (u32(255)));
    var _S21 : u32 = (params_0.n_0 * params_0.n_0 + u32(4096) - u32(1)) / u32(4096);
    var local_sum_2 : CompensatedF32_0 = make_ds_0(0.0f, 0.0f);
    var group_1 : u32 = _S19;
    for(;;)
    {
        if(group_1 < _S21)
        {
        }
        else
        {
            break;
        }
        var _S22 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(partials_0[group_1].x, partials_0[group_1].y));
        var group_2 : u32 = group_1 + u32(256);
        local_sum_2 = _S22;
        group_1 = group_2;
    }
    var _S23 : u32 = (params_0.shell_count_0 + u32(255)) / u32(256);
    var _S24 : u32 = max(_S23 * _S23, u32(1));
    var block_0 : u32 = _S19;
    for(;;)
    {
        if(block_0 < _S24)
        {
        }
        else
        {
            break;
        }
        var _S25 : vec2<f32> = potential_energy_0[block_0];
        var _S26 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(_S25.x, _S25.y));
        var block_1 : u32 = block_0 + u32(256);
        local_sum_2 = _S26;
        block_0 = block_1;
    }
    var _S27 : bool = _S19 == u32(0);
    var stride_1 : u32;
    if(_S27)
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
        var _S28 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(exchange_energy_0[i32(0)], exchange_low_0));
        stride_1 = u32(0);
        local_sum_2 = _S28;
        for(;;)
        {
            if(stride_1 >= _S20)
            {
                break;
            }
            var _S29 : CompensatedF32_0 = add_ds_0(local_sum_2, make_ds_0(extra_energy_0[stride_1].x, extra_energy_0[stride_1].y));
            stride_1 = stride_1 + u32(1);
            local_sum_2 = _S29;
        }
    }
    partial_hi_0[_S19] = local_sum_2.hi_0;
    partial_lo_0[_S19] = local_sum_2.lo_0;
    workgroupBarrier();
    stride_1 = u32(128);
    for(;;)
    {
        if(stride_1 == u32(0))
        {
            break;
        }
        if(_S19 < stride_1)
        {
            var _S30 : u32 = _S19 + stride_1;
            var _S31 : CompensatedF32_0 = add_ds_0(make_ds_0(partial_hi_0[_S19], partial_lo_0[_S19]), make_ds_0(partial_hi_0[_S30], partial_lo_0[_S30]));
            partial_hi_0[_S19] = _S31.hi_0;
            partial_lo_0[_S19] = _S31.lo_0;
        }
        workgroupBarrier();
        stride_1 = stride_1 / u32(2);
    }
    if(_S27)
    {
        total_energy_0[i32(0)] = vec2<f32>(partial_hi_0[i32(0)], partial_lo_0[i32(0)]);
    }
    return;
}
