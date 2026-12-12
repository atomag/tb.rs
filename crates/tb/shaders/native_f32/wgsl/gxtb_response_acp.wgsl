// Generated from Slang source `gxtb_response_acp.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(10) @group(0) var<uniform> window_0 : vec4<u32>;
struct Shell_std430_0
{
    @align(16) indices_0 : vec4<u32>,
};

@binding(7) @group(0) var<storage, read> shells_0 : array<Shell_std430_0>;

@binding(12) @group(0) var<storage, read> periodic_data_0 : array<vec4<f32>>;

struct Pair_std430_0
{
    @align(16) info_0 : vec4<u32>,
    @align(16) image_scale_0 : vec4<i32>,
};

@binding(11) @group(0) var<storage, read_write> window_pairs_0 : array<Pair_std430_0>;

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets_0 : vec4<u32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> density_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> overlap_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> projected_0 : array<f32>;

@binding(6) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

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

@binding(9) @group(0) var<storage, read_write> output_0 : array<Response_std430_0>;

@binding(8) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> weights_0 : array<vec4<f32>>;

struct Jet_std430_0
{
    @align(16) g_0 : vec4<f32>,
    @align(16) q_1 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read> jets_0 : array<Jet_std430_0>;

fn periodic_round_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_0))) ^ (vec3<u32>((bitcast<u32>((periodic_data_0[i32(0)].z)))))))));
}

fn periodic_difference_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  _S1 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S2 : vec3<f32> = periodic_round_0(a_0 - b_0);
    var _S3 : vec3<f32> = periodic_round_0(a_0 - _S2);
    var _S4 : vec3<f32> = periodic_round_0(periodic_round_0(a_0 - periodic_round_0(_S2 + _S3)) + periodic_round_0(_S3 - b_0));
    (*_S1)[i32(0)] = _S2;
    (*_S1)[i32(1)] = _S4;
    return;
}

fn periodic_displacement_0( row_atom_0 : u32,  col_atom_0 : u32,  image_0 : u32,  _S5 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S6 : u32 = u32(periodic_data_0[i32(0)].x);
    var _S7 : u32 = u32(1) + _S6;
    var _S8 : u32 = _S7 + u32(2) * row_atom_0;
    var _S9 : u32 = _S7 + u32(2) * col_atom_0;
    var _S10 : u32 = u32(1) + u32(3) * _S6 + u32(2) * image_0;
    var _S11 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(periodic_data_0[_S9].xyz, periodic_data_0[_S8].xyz, &(_S11));
    var _S12 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(_S11[i32(0)], periodic_data_0[_S10].xyz, &(_S12));
    var _S13 : vec3<f32> = _S11[i32(1)] + _S12[i32(1)] + periodic_data_0[_S9 + u32(1)].xyz - periodic_data_0[_S8 + u32(1)].xyz - periodic_data_0[_S10 + u32(1)].xyz;
    (*_S5)[i32(0)] = _S12[i32(0)];
    (*_S5)[i32(1)] = _S13;
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

struct Pair_0
{
     info_0 : vec4<u32>,
     image_scale_0 : vec4<i32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_acp_window_main( _S14 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S15 : u32 = id_0.x + id_0.y * _S14.grid_0.x * u32(64);
    var _S16 : vec4<u32> = window_0;
    if(_S15 >= (window_0.y))
    {
        return;
    }
    var _S17 : u32 = _S16.x + _S15;
    var _S18 : vec4<i32> = vec4<i32>(i32(0));
    var pair_0 : Pair_0;
    pair_0.info_0 = vec4<u32>(u32(0));
    pair_0.image_scale_0 = _S18;
    var _S19 : u32 = _S16.z;
    var _S20 : u32 = _S17 % _S19;
    var _S21 : u32 = _S17 / _S19;
    var _S22 : vec2<u32> = vec2<u32>(_S20, _S19 + _S21);
    pair_0.info_0.x = _S22.x;
    pair_0.info_0.y = _S22.y;
    pair_0.info_0[i32(2)] = u32(32);
    var _S23 : array<vec3<f32>, i32(2)>;
    periodic_displacement_0(shells_0[pair_0.info_0.x].indices_0.x, shells_0[pair_0.info_0.y].indices_0.x, u32(0), &(_S23));
    var _S24 : vec3<i32> = (bitcast<vec3<i32>>((_S23[i32(0)] + _S23[i32(1)])));
    pair_0.image_scale_0.x = _S24.x;
    pair_0.image_scale_0.y = _S24.y;
    pair_0.image_scale_0.z = _S24.z;
    window_pairs_0[_S15].info_0 = pair_0.info_0;
    window_pairs_0[_S15].image_scale_0 = pair_0.image_scale_0;
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_acp_project_main( _S25 : computeInput_1, @builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S26 : u32 = id_1.x + id_1.y * _S25.grid_1.x * u32(64);
    if(_S26 >= (params_0.counts_0.x * params_0.counts_0.y))
    {
        return;
    }
    var _S27 : u32 = _S26 / params_0.counts_0.y;
    var _S28 : u32 = _S26 % params_0.counts_0.y;
    var error_0 : f32 = 0.0f;
    var sum_0 : f32 = 0.0f;
    var col_0 : u32 = u32(0);
    for(;;)
    {
        if(col_0 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S29 : vec2<f32> = density_0[params_0.offsets_0.x + _S27 * params_0.counts_0.x + col_0];
        var _S30 : f32 = (_S29.x + _S29.y) * overlap_0[col_0 * params_0.counts_0.y + _S28] - error_0;
        var _S31 : f32 = sum_0 + _S30;
        var _S32 : f32 = _S31 - sum_0 - _S30;
        var col_1 : u32 = col_0 + u32(1);
        error_0 = _S32;
        sum_0 = _S31;
        col_0 = col_1;
    }
    projected_0[_S26] = sum_0 - error_0;
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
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
fn gxtb_response_acp_contract_main( _S33 : computeInput_2, @builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var _S34 : u32 = id_2.x + id_2.y * _S33.grid_2.x * u32(64);
    if(_S34 >= (params_0.counts_0.z))
    {
        return;
    }
    var _S35 : Pair_std430_0 = pairs_0[_S34];
    var _S36 : u32 = _S35.info_0.z;
    if(_S36 == u32(4294967295))
    {
        var _S37 : vec4<f32> = vec4<f32>(0.0f);
        output_0[_S34].gi_0 = _S37;
        output_0[_S34].gj_0 = _S37;
        output_0[_S34].gk_0 = _S37;
        output_0[_S34].sigma0_0 = _S37;
        output_0[_S34].sigma1_0 = _S37;
        output_0[_S34].sigma2_0 = _S37;
        output_0[_S34].cn_0 = _S37;
        output_0[_S34].q_0 = _S37;
        return;
    }
    var _S38 : Shell_std430_0 = shells_0[_S35.info_0.x];
    var _S39 : Shell_std430_0 = shells_0[_S35.info_0.y];
    var _S40 : vec3<i32> = _S35.image_scale_0.xyz;
    var _S41 : vec3<f32> = (bitcast<vec3<f32>>((_S40)));
    var r_0 : vec3<f32>;
    if(((_S36 & (u32(32)))) == u32(0))
    {
        var _S42 : vec3<f32> = vec3<f32>(_S40);
        r_0 = positions_0[_S39.indices_0.x].xyz - positions_0[_S38.indices_0.x].xyz - params_0.cell0_0.xyz * vec3<f32>(_S42.x) - params_0.cell1_0.xyz * vec3<f32>(_S42.y) - params_0.cell2_0.xyz * vec3<f32>(_S42.z);
    }
    else
    {
        r_0 = _S41;
    }
    var _S43 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S43;
    result_0.gj_0 = _S43;
    result_0.gk_0 = _S43;
    result_0.sigma0_0 = _S43;
    result_0.sigma1_0 = _S43;
    result_0.sigma2_0 = _S43;
    result_0.cn_0 = _S43;
    result_0.q_0 = _S43;
    var _S44 : vec3<f32> = vec3<f32>(0.0f);
    var ge_0 : vec3<f32> = _S44;
    var be_0 : f32 = 0.0f;
    var ce_0 : f32 = 0.0f;
    var i_0 : u32 = u32(0);
    var g_1 : vec3<f32> = _S44;
    var basis_0 : f32 = 0.0f;
    var cn_1 : f32 = 0.0f;
    for(;;)
    {
        if(i_0 < (_S38.indices_0.z))
        {
        }
        else
        {
            break;
        }
        var a_1 : u32 = u32(0);
        for(;;)
        {
            var _S45 : u32 = _S39.indices_0.z;
            if(a_1 < _S45)
            {
            }
            else
            {
                break;
            }
            var _S46 : u32 = _S39.indices_0.y + a_1;
            var _S47 : vec4<f32> = weights_0[_S46];
            var _S48 : Jet_std430_0 = jets_0[_S34 * params_0.counts_0.w + i_0 * _S45 + a_1];
            var _S49 : f32 = 2.0f * projected_0[(_S38.indices_0.y + i_0) * params_0.counts_0.y + _S46] * _S47.x;
            var _S50 : vec3<f32> = vec3<f32>(_S49) * _S48.g_0.yzw - ge_0;
            var _S51 : vec3<f32> = g_1 + _S50;
            var _S52 : vec3<f32> = _S51 - g_1 - _S50;
            var _S53 : f32 = _S49 * _S48.q_1.y - be_0;
            var _S54 : f32 = basis_0 + _S53;
            var _S55 : f32 = _S54 - basis_0 - _S53;
            var _S56 : f32 = projected_0[(_S38.indices_0.y + i_0) * params_0.counts_0.y + _S46] * _S47.y * _S48.g_0.x - ce_0;
            var _S57 : f32 = cn_1 + _S56;
            var _S58 : f32 = _S57 - cn_1 - _S56;
            var a_2 : u32 = a_1 + u32(1);
            ge_0 = _S52;
            be_0 = _S55;
            ce_0 = _S58;
            a_1 = a_2;
            g_1 = _S51;
            basis_0 = _S54;
            cn_1 = _S57;
        }
        i_0 = i_0 + u32(1);
    }
    var g_2 : vec3<f32> = g_1 - ge_0;
    var basis_1 : f32 = basis_0 - be_0;
    var cn_2 : f32 = cn_1 - ce_0;
    result_0.gi_0 = vec4<f32>((vec3<f32>(0) - g_2), 0.0f);
    result_0.gj_0 = vec4<f32>(g_2, 0.0f);
    result_0.sigma0_0 = vec4<f32>(vec3<f32>(g_2.x) * r_0, 0.0f);
    result_0.sigma1_0 = vec4<f32>(vec3<f32>(g_2.y) * r_0, 0.0f);
    result_0.sigma2_0 = vec4<f32>(vec3<f32>(g_2.z) * r_0, 0.0f);
    result_0.cn_0 = vec4<f32>(0.0f, cn_2, 0.0f, 0.0f);
    result_0.q_0 = vec4<f32>(basis_1, 0.0f, 0.0f, 0.0f);
    output_0[_S34].gi_0 = result_0.gi_0;
    output_0[_S34].gj_0 = result_0.gj_0;
    output_0[_S34].gk_0 = result_0.gk_0;
    output_0[_S34].sigma0_0 = result_0.sigma0_0;
    output_0[_S34].sigma1_0 = result_0.sigma1_0;
    output_0[_S34].sigma2_0 = result_0.sigma2_0;
    output_0[_S34].cn_0 = result_0.cn_0;
    output_0[_S34].q_0 = result_0.q_0;
    return;
}
