// Generated from Slang source `gxtb_acp_hamiltonian_from_weight_output_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct AcpHamiltonianParams_std140_0
{
    @align(16) nao_0 : u32,
    @align(4) naux_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : AcpHamiltonianParams_std140_0;
@binding(1) @group(0) var<storage, read> overlap_0 : array<f32>;

struct AcpWeightOutput_std430_0
{
    @align(16) values_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> weight_output_0 : array<AcpWeightOutput_std430_0>;

@binding(3) @group(0) var<storage, read_write> hamiltonian_0 : array<f32>;

var<workgroup> sh_row_0 : array<f32, i32(64)>;

var<workgroup> sh_col_0 : array<f32, i32(64)>;

var<workgroup> sh_weight_0 : array<f32, i32(8)>;

@compute
@workgroup_size(8, 8, 1)
fn gxtb_acp_hamiltonian_from_weight_output_main(@builtin(global_invocation_id) invocation_0 : vec3<u32>, @builtin(local_invocation_id) local_id_0 : vec3<u32>)
{
    var _S1 : u32 = invocation_0.x;
    var _S2 : u32 = invocation_0.y;
    var _S3 : u32 = local_id_0.x;
    var _S4 : u32 = local_id_0.y;
    var _S5 : bool = _S2 < (params_0.nao_0);
    var _S6 : bool = _S1 < (params_0.nao_0);
    var _S7 : vec4<f32> = vec4<f32>(0.0f);
    var partial0_0 : vec4<f32> = _S7;
    var partial1_0 : vec4<f32> = _S7;
    var aux_0 : u32 = u32(0);
    for(;;)
    {
        if((aux_0 + u32(7)) < (params_0.naux_0))
        {
        }
        else
        {
            break;
        }
        var _S8 : u32 = _S4 * u32(8);
        var _S9 : u32 = _S8 + _S3;
        sh_row_0[_S9] = select(0.0f, overlap_0[_S2 * params_0.naux_0 + aux_0 + _S3], _S5);
        sh_col_0[_S9] = select(0.0f, overlap_0[_S1 * params_0.naux_0 + aux_0 + _S4], _S6);
        if(_S4 == u32(0))
        {
            sh_weight_0[_S3] = weight_output_0[aux_0 + _S3].values_0.x;
        }
        workgroupBarrier();
        var _S10 : vec4<f32> = fma(vec4<f32>(sh_row_0[_S8], sh_row_0[_S8 + u32(1)], sh_row_0[_S8 + u32(2)], sh_row_0[_S8 + u32(3)]) * vec4<f32>(sh_weight_0[u32(0)], sh_weight_0[u32(1)], sh_weight_0[u32(2)], sh_weight_0[u32(3)]), vec4<f32>(sh_col_0[_S3], sh_col_0[u32(8) + _S3], sh_col_0[u32(16) + _S3], sh_col_0[u32(24) + _S3]), partial0_0);
        var _S11 : vec4<f32> = fma(vec4<f32>(sh_row_0[_S8 + u32(4)], sh_row_0[_S8 + u32(5)], sh_row_0[_S8 + u32(6)], sh_row_0[_S8 + u32(7)]) * vec4<f32>(sh_weight_0[u32(4)], sh_weight_0[u32(5)], sh_weight_0[u32(6)], sh_weight_0[u32(7)]), vec4<f32>(sh_col_0[u32(32) + _S3], sh_col_0[u32(40) + _S3], sh_col_0[u32(48) + _S3], sh_col_0[u32(56) + _S3]), partial1_0);
        workgroupBarrier();
        var aux_1 : u32 = aux_0 + u32(8);
        partial0_0 = _S10;
        partial1_0 = _S11;
        aux_0 = aux_1;
    }
    var _S12 : bool;
    if(!_S5)
    {
        _S12 = true;
    }
    else
    {
        _S12 = !_S6;
    }
    if(_S12)
    {
        return;
    }
    var sum_0 : f32 = partial0_0.x + partial0_0.y + (partial0_0.z + partial0_0.w) + (partial1_0.x + partial1_0.y + (partial1_0.z + partial1_0.w));
    for(;;)
    {
        if(aux_0 < (params_0.naux_0))
        {
        }
        else
        {
            break;
        }
        var aux_2 : u32 = aux_0 + u32(1);
        sum_0 = fma(overlap_0[_S2 * params_0.naux_0 + aux_0] * weight_output_0[aux_0].values_0.x, overlap_0[_S1 * params_0.naux_0 + aux_0], sum_0);
        aux_0 = aux_2;
    }
    var _S13 : u32 = _S2 * params_0.nao_0 + _S1;
    if((params_0.reserved0_0) != u32(0))
    {
        hamiltonian_0[_S13] = hamiltonian_0[_S13] + sum_0;
    }
    else
    {
        hamiltonian_0[_S13] = sum_0;
    }
    return;
}
