// Generated from Slang source `gxtb_response_exchange_finish_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) rounding_mask_0 : u32,
    @align(8) scale_0 : f32,
    @align(4) shell_count_0 : u32,
    @align(16) response_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> density_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read> product_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> adjoint_0 : array<vec2<f32>>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(4) @group(0) var<storage, read> onsite_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read> atoms_0 : array<vec4<u32>>;

@binding(8) @group(0) var<storage, read> shells_0 : array<vec4<u32>>;

@binding(9) @group(0) var<storage, read> pairs_0 : array<vec2<f32>>;

@binding(10) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(11) @group(0) var<storage, read_write> rows_0 : array<vec2<f32>>;

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.rounding_mask_0))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn mul_scalar_0( a_1 : vec2<f32>,  b_1 : f32) -> vec2<f32>
{
    var _S3 : f32 = a_1.x;
    var _S4 : f32 = rounded_0(_S3 * b_1);
    return two_sum_0(_S4, rounded_0(fma(_S3, b_1, - _S4) + rounded_0(a_1.y * b_1)));
}

fn add_ds_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S5 : vec2<f32> = two_sum_0(a_2.x, b_2.x);
    return two_sum_0(_S5.x, rounded_0(rounded_0(_S5.y + a_2.y) + b_2.y));
}

fn mul_ds_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    return add_ds_0(mul_scalar_0(a_3, b_3.x), mul_scalar_0(a_3, b_3.y));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_exchange_gamma_main( _S6 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S7 : u32 = gid_0.x + gid_0.y * _S6.grid_0.x * u32(64);
    if(_S7 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S8 : u32 = _S7 % params_0.n_0;
    var _S9 : u32 = _S8 * params_0.n_0;
    var _S10 : u32 = _S7 / params_0.n_0;
    var _S11 : vec2<f32> = mul_scalar_0(add_ds_0(mul_ds_0(density_0[_S7], product_0[_S7]), mul_ds_0(density_overlap_0[_S7], density_overlap_0[_S9 + _S10])), - params_0.scale_0);
    adjoint_0[_S7] = _S11;
    var _S12 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((_S11))) & (_S12))) == _S12))))
    {
        var _S13 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    return;
}

fn destination_0( row_0 : u32,  col_0 : u32) -> vec2<f32>
{
    var _S14 : u32 = row_0 * params_0.n_0 + col_0;
    return add_ds_0(product_0[_S14], mul_scalar_0(add_ds_0(mul_ds_0(density_0[_S14], onsite_0[col_0].zw), mul_ds_0(density_overlap_0[_S14], onsite_0[col_0].xy)), 0.5f));
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_exchange_finish_main( _S15 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S16 : u32 = gid_1.x + gid_1.y * _S15.grid_1.x * u32(64);
    if(_S16 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S17 : u32 = _S16 / params_0.n_0;
    var _S18 : u32 = _S16 % params_0.n_0;
    if(_S17 > _S18)
    {
        return;
    }
    var value_1 : vec2<f32> = mul_scalar_0(add_ds_0(destination_0(_S17, _S18), destination_0(_S18, _S17)), params_0.scale_0);
    var value_2 : vec2<f32>;
    if((params_0.response_0.x) != u32(0))
    {
        value_2 = add_ds_0(adjoint_0[_S16], value_1);
    }
    else
    {
        value_2 = value_1;
    }
    adjoint_0[_S16] = value_2;
    if(_S17 != _S18)
    {
        adjoint_0[_S18 * params_0.n_0 + _S17] = value_2;
    }
    var _S19 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((value_2))) & (_S19))) == _S19))))
    {
        var _S20 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    return;
}

fn pair_index_0( high_0 : u32,  low_0 : u32) -> u32
{
    return high_0 * (high_0 - u32(1)) / u32(2) + low_0;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_molecular_exchange_radial_main( _S21 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    var direct_0 : vec2<f32>;
    var _S22 : u32 = params_0.response_0.y;
    var _S23 : u32 = gid_2.x + gid_2.y * _S21.grid_2.x * u32(64);
    var _S24 : u32 = _S23 / _S22;
    var _S25 : u32 = _S23 % _S22;
    var _S26 : bool;
    if(_S24 >= _S22)
    {
        _S26 = true;
    }
    else
    {
        _S26 = _S25 >= _S24;
    }
    if(_S26)
    {
        return;
    }
    var _S27 : vec4<u32> = atoms_0[_S24];
    var _S28 : vec4<u32> = atoms_0[_S25];
    var _S29 : vec2<f32> = vec2<f32>(0.0f);
    var _S30 : u32 = _S27.x;
    var total_0 : vec2<f32> = _S29;
    var a_4 : u32 = _S30;
    for(;;)
    {
        if(a_4 < (_S30 + _S27.y))
        {
        }
        else
        {
            break;
        }
        var _S31 : vec2<u32> = shells_0[a_4].zw;
        var _S32 : u32 = _S28.x;
        var b_4 : u32 = _S32;
        for(;;)
        {
            if(b_4 < (_S32 + _S28.y))
            {
            }
            else
            {
                break;
            }
            var _S33 : vec2<u32> = shells_0[b_4].zw;
            var _S34 : vec2<f32> = pairs_0[a_4 * params_0.shell_count_0 + b_4];
            var _S35 : u32 = _S31.x;
            direct_0 = _S29;
            var crossed_0 : vec2<f32> = _S29;
            var mu_0 : u32 = _S35;
            for(;;)
            {
                if(mu_0 < (_S35 + _S31.y))
                {
                }
                else
                {
                    break;
                }
                var _S36 : u32 = _S33.x;
                var nu_0 : u32 = _S36;
                for(;;)
                {
                    if(nu_0 < (_S36 + _S33.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S37 : u32 = mu_0 * params_0.n_0 + nu_0;
                    var _S38 : u32 = nu_0 * params_0.n_0 + mu_0;
                    var _S39 : vec2<f32> = add_ds_0(direct_0, add_ds_0(mul_ds_0(density_0[_S37], product_0[_S37]), mul_ds_0(density_0[_S38], product_0[_S38])));
                    var _S40 : vec2<f32> = add_ds_0(crossed_0, mul_ds_0(density_overlap_0[_S37], density_overlap_0[_S38]));
                    var _S41 : u32 = nu_0 + u32(1);
                    direct_0 = _S39;
                    crossed_0 = _S40;
                    nu_0 = _S41;
                }
                mu_0 = mu_0 + u32(1);
            }
            var _S42 : vec2<f32> = add_ds_0(total_0, add_ds_0(mul_scalar_0(add_ds_0(direct_0, vec2<f32>(2.0f) * crossed_0), _S34.x), mul_scalar_0(crossed_0, -8.0f * _S34.y)));
            var _S43 : u32 = b_4 + u32(1);
            total_0 = _S42;
            b_4 = _S43;
        }
        a_4 = a_4 + u32(1);
    }
    var _S44 : u32 = pair_index_0(_S24, _S25);
    var value_3 : vec2<f32> = mul_scalar_0(total_0, - params_0.scale_0);
    if((params_0.response_0.x) != u32(0))
    {
        direct_0 = add_ds_0(adjoint_0[_S44], value_3);
    }
    else
    {
        direct_0 = value_3;
    }
    adjoint_0[_S44] = direct_0;
    var _S45 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((direct_0))) & (_S45))) == _S45))))
    {
        var _S46 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    return;
}

fn delta_0( i_0 : u32,  j_0 : u32,  axis_0 : u32) -> vec2<f32>
{
    var _S47 : u32 = u32(1) + params_0.response_0.y;
    var _S48 : u32 = _S47 + u32(2) * i_0;
    var _S49 : u32 = _S47 + u32(2) * j_0;
    return add_ds_0(vec2<f32>(positions_0[_S48][axis_0], positions_0[_S48 + u32(1)][axis_0]), (vec2<f32>(0) - vec2<f32>(positions_0[_S49][axis_0], positions_0[_S49 + u32(1)][axis_0])));
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_molecular_exchange_rows_main( _S50 : computeInput_3, @builtin(global_invocation_id) gid_3 : vec3<u32>)
{
    var _S51 : u32 = params_0.response_0.y;
    var _S52 : u32 = gid_3.x + gid_3.y * _S50.grid_3.x * u32(64);
    var _S53 : u32 = u32(3) * _S51;
    if(_S52 >= (_S53 + u32(9)))
    {
        return;
    }
    var _S54 : vec2<f32> = vec2<f32>(0.0f);
    var value_4 : vec2<f32>;
    var j_1 : u32;
    if(_S52 < _S53)
    {
        var _S55 : u32 = _S52 / u32(3);
        value_4 = _S54;
        j_1 = u32(0);
        for(;;)
        {
            if(j_1 < _S51)
            {
            }
            else
            {
                break;
            }
            if(_S55 != j_1)
            {
                value_4 = add_ds_0(value_4, mul_ds_0(adjoint_0[pair_index_0(max(_S55, j_1), min(_S55, j_1))], delta_0(_S55, j_1, _S52 % u32(3))));
            }
            j_1 = j_1 + u32(1);
        }
        rows_0[params_0.response_0.z + _S52] = value_4;
    }
    else
    {
        var _S56 : u32 = _S52 - _S53;
        value_4 = _S54;
        var i_1 : u32 = u32(1);
        for(;;)
        {
            if(i_1 < _S51)
            {
            }
            else
            {
                break;
            }
            j_1 = u32(0);
            for(;;)
            {
                if(j_1 < i_1)
                {
                }
                else
                {
                    break;
                }
                var _S57 : vec2<f32> = add_ds_0(value_4, mul_ds_0(mul_ds_0(adjoint_0[pair_index_0(i_1, j_1)], delta_0(i_1, j_1, _S56 / u32(3))), delta_0(i_1, j_1, _S56 % u32(3))));
                var _S58 : u32 = j_1 + u32(1);
                value_4 = _S57;
                j_1 = _S58;
            }
            i_1 = i_1 + u32(1);
        }
        rows_0[params_0.response_0.w + _S56] = value_4;
    }
    var _S59 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((value_4))) & (_S59))) == _S59))))
    {
        var _S60 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    return;
}
