// Canonical direct WGSL source: gxtb_acp_hamiltonian_from_weight_output_main.wgsl
// Resident finite g-xTB ACP boundary for SI Sec. 1.8 Eqs. 78c and 80:
// H_ACP = S_ACP diag(c_ACP(CN)) S_ACP^T.
// The signed levels are read directly from gxtb_acp_weights_main output.

struct AcpHamiltonianParams {
    nao: u32,
    naux: u32,
    reserved0: u32,
    reserved1: u32,
};

struct AcpWeightOutput {
    // scaled weight, dweight/dCN, reserved, reserved
    values: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: AcpHamiltonianParams;
@group(0) @binding(1) var<storage, read> overlap: array<f32>;
@group(0) @binding(2) var<storage, read> weight_output: array<AcpWeightOutput>;
@group(0) @binding(3) var<storage, read_write> hamiltonian: array<f32>;

var<workgroup> sh_row: array<f32, 64>;
var<workgroup> sh_col: array<f32, 64>;
var<workgroup> sh_weight: array<f32, 8>;

@compute @workgroup_size(8, 8, 1)
fn gxtb_acp_hamiltonian_from_weight_output_main(
    @builtin(global_invocation_id) invocation: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let col = invocation.x;
    let row = invocation.y;
    let lx = local_id.x;
    let ly = local_id.y;
    let valid_row = row < params.nao;
    let valid_col = col < params.nao;

    // Eight independent lanes shorten the cancellation-sensitive reduction
    // chain while preserving native f32 products. This is substantially
    // cheaper than emulated higher precision and maps directly to vector ALU operations.
    var partial0 = vec4<f32>(0.0);
    var partial1 = vec4<f32>(0.0);
    var aux = 0u;
    while aux + 7u < params.naux {
        sh_row[ly * 8u + lx] = select(0.0, overlap[row * params.naux + aux + lx], valid_row);
        sh_col[ly * 8u + lx] = select(0.0, overlap[col * params.naux + aux + ly], valid_col);
        if ly == 0u {
            sh_weight[lx] = weight_output[aux + lx].values.x;
        }
        workgroupBarrier();

        let row_values0 = vec4<f32>(
            sh_row[ly * 8u + 0u],
            sh_row[ly * 8u + 1u],
            sh_row[ly * 8u + 2u],
            sh_row[ly * 8u + 3u],
        );
        let row_values1 = vec4<f32>(
            sh_row[ly * 8u + 4u],
            sh_row[ly * 8u + 5u],
            sh_row[ly * 8u + 6u],
            sh_row[ly * 8u + 7u],
        );
        let col_values0 = vec4<f32>(
            sh_col[0u * 8u + lx],
            sh_col[1u * 8u + lx],
            sh_col[2u * 8u + lx],
            sh_col[3u * 8u + lx],
        );
        let col_values1 = vec4<f32>(
            sh_col[4u * 8u + lx],
            sh_col[5u * 8u + lx],
            sh_col[6u * 8u + lx],
            sh_col[7u * 8u + lx],
        );
        let weight_values0 = vec4<f32>(
            sh_weight[0u],
            sh_weight[1u],
            sh_weight[2u],
            sh_weight[3u],
        );
        let weight_values1 = vec4<f32>(
            sh_weight[4u],
            sh_weight[5u],
            sh_weight[6u],
            sh_weight[7u],
        );
        partial0 = fma(row_values0 * weight_values0, col_values0, partial0);
        partial1 = fma(row_values1 * weight_values1, col_values1, partial1);
        workgroupBarrier();
        aux += 8u;
    }
    if !valid_row || !valid_col {
        return;
    }
    let sum0 = (partial0.x + partial0.y) + (partial0.z + partial0.w);
    let sum1 = (partial1.x + partial1.y) + (partial1.z + partial1.w);
    var sum = sum0 + sum1;
    while aux < params.naux {
        let weighted = overlap[row * params.naux + aux] * weight_output[aux].values.x;
        sum = fma(weighted, overlap[col * params.naux + aux], sum);
        aux += 1u;
    }
    let out_index = row * params.nao + col;
    if params.reserved0 != 0u {
        hamiltonian[out_index] = hamiltonian[out_index] + sum;
    } else {
        hamiltonian[out_index] = sum;
    }
}
