// Generated from Slang source `gxtb_response_acp.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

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

struct Pair_std430_0
{
    @align(16) info_0 : vec4<u32>,
    @align(16) image_scale_0 : vec4<i32>,
};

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

struct Shell_std430_0
{
    @align(16) indices_0 : vec4<u32>,
};

@binding(7) @group(0) var<storage, read> shells_0 : array<Shell_std430_0>;

@binding(8) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> weights_0 : array<vec4<f32>>;

struct Jet_std430_0
{
    @align(16) g_0 : vec4<f32>,
    @align(16) q_1 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read> jets_0 : array<Jet_std430_0>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_acp_project_main( _S1 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S2 : u32 = id_0.x + id_0.y * _S1.grid_0.x * u32(64);
    if(_S2 >= (params_0.counts_0.x * params_0.counts_0.y))
    {
        return;
    }
    var _S3 : u32 = _S2 / params_0.counts_0.y;
    var _S4 : u32 = _S2 % params_0.counts_0.y;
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
        var _S5 : vec2<f32> = density_0[params_0.offsets_0.x + _S3 * params_0.counts_0.x + col_0];
        var _S6 : f32 = (_S5.x + _S5.y) * overlap_0[col_0 * params_0.counts_0.y + _S4] - error_0;
        var _S7 : f32 = sum_0 + _S6;
        var _S8 : f32 = _S7 - sum_0 - _S6;
        var col_1 : u32 = col_0 + u32(1);
        error_0 = _S8;
        sum_0 = _S7;
        col_0 = col_1;
    }
    projected_0[_S2] = sum_0 - error_0;
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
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
fn gxtb_response_acp_contract_main( _S9 : computeInput_1, @builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S10 : u32 = id_1.x + id_1.y * _S9.grid_1.x * u32(64);
    if(_S10 >= (params_0.counts_0.z))
    {
        return;
    }
    var _S11 : Pair_std430_0 = pairs_0[_S10];
    if((_S11.info_0.z) == u32(4294967295))
    {
        var _S12 : vec4<f32> = vec4<f32>(0.0f);
        output_0[_S10].gi_0 = _S12;
        output_0[_S10].gj_0 = _S12;
        output_0[_S10].gk_0 = _S12;
        output_0[_S10].sigma0_0 = _S12;
        output_0[_S10].sigma1_0 = _S12;
        output_0[_S10].sigma2_0 = _S12;
        output_0[_S10].cn_0 = _S12;
        output_0[_S10].q_0 = _S12;
        return;
    }
    var _S13 : Shell_std430_0 = shells_0[_S11.info_0.x];
    var _S14 : Shell_std430_0 = shells_0[_S11.info_0.y];
    var _S15 : vec3<f32> = vec3<f32>(_S11.image_scale_0.xyz);
    var _S16 : vec3<f32> = positions_0[_S14.indices_0.x].xyz - positions_0[_S13.indices_0.x].xyz - params_0.cell0_0.xyz * vec3<f32>(_S15.x) - params_0.cell1_0.xyz * vec3<f32>(_S15.y) - params_0.cell2_0.xyz * vec3<f32>(_S15.z);
    var _S17 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S17;
    result_0.gj_0 = _S17;
    result_0.gk_0 = _S17;
    result_0.sigma0_0 = _S17;
    result_0.sigma1_0 = _S17;
    result_0.sigma2_0 = _S17;
    result_0.cn_0 = _S17;
    result_0.q_0 = _S17;
    var _S18 : vec3<f32> = vec3<f32>(0.0f);
    var ge_0 : vec3<f32> = _S18;
    var be_0 : f32 = 0.0f;
    var ce_0 : f32 = 0.0f;
    var i_0 : u32 = u32(0);
    var g_1 : vec3<f32> = _S18;
    var basis_0 : f32 = 0.0f;
    var cn_1 : f32 = 0.0f;
    for(;;)
    {
        if(i_0 < (_S13.indices_0.z))
        {
        }
        else
        {
            break;
        }
        var a_0 : u32 = u32(0);
        for(;;)
        {
            var _S19 : u32 = _S14.indices_0.z;
            if(a_0 < _S19)
            {
            }
            else
            {
                break;
            }
            var _S20 : u32 = _S14.indices_0.y + a_0;
            var _S21 : vec4<f32> = weights_0[_S20];
            var _S22 : Jet_std430_0 = jets_0[_S10 * params_0.counts_0.w + u32(19) * (i_0 * _S19 + a_0)];
            var _S23 : f32 = 2.0f * projected_0[(_S13.indices_0.y + i_0) * params_0.counts_0.y + _S20] * _S21.x;
            var _S24 : vec3<f32> = vec3<f32>(_S23) * _S22.g_0.yzw - ge_0;
            var _S25 : vec3<f32> = g_1 + _S24;
            var _S26 : vec3<f32> = _S25 - g_1 - _S24;
            var _S27 : f32 = _S23 * _S22.q_1.y - be_0;
            var _S28 : f32 = basis_0 + _S27;
            var _S29 : f32 = _S28 - basis_0 - _S27;
            var _S30 : f32 = projected_0[(_S13.indices_0.y + i_0) * params_0.counts_0.y + _S20] * _S21.y * _S22.g_0.x - ce_0;
            var _S31 : f32 = cn_1 + _S30;
            var _S32 : f32 = _S31 - cn_1 - _S30;
            var a_1 : u32 = a_0 + u32(1);
            ge_0 = _S26;
            be_0 = _S29;
            ce_0 = _S32;
            a_0 = a_1;
            g_1 = _S25;
            basis_0 = _S28;
            cn_1 = _S31;
        }
        i_0 = i_0 + u32(1);
    }
    var g_2 : vec3<f32> = g_1 - ge_0;
    var basis_1 : f32 = basis_0 - be_0;
    var cn_2 : f32 = cn_1 - ce_0;
    result_0.gi_0 = vec4<f32>((vec3<f32>(0) - g_2), 0.0f);
    result_0.gj_0 = vec4<f32>(g_2, 0.0f);
    result_0.sigma0_0 = vec4<f32>(vec3<f32>(g_2.x) * _S16, 0.0f);
    result_0.sigma1_0 = vec4<f32>(vec3<f32>(g_2.y) * _S16, 0.0f);
    result_0.sigma2_0 = vec4<f32>(vec3<f32>(g_2.z) * _S16, 0.0f);
    result_0.cn_0 = vec4<f32>(0.0f, cn_2, 0.0f, 0.0f);
    result_0.q_0 = vec4<f32>(basis_1, 0.0f, 0.0f, 0.0f);
    output_0[_S10].gi_0 = result_0.gi_0;
    output_0[_S10].gj_0 = result_0.gj_0;
    output_0[_S10].gk_0 = result_0.gk_0;
    output_0[_S10].sigma0_0 = result_0.sigma0_0;
    output_0[_S10].sigma1_0 = result_0.sigma1_0;
    output_0[_S10].sigma2_0 = result_0.sigma2_0;
    output_0[_S10].cn_0 = result_0.cn_0;
    output_0[_S10].q_0 = result_0.q_0;
    return;
}
