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

@compute @workgroup_size(8, 8, 1)
fn gxtb_acp_hamiltonian_from_weight_output_main(
    @builtin(global_invocation_id) invocation: vec3<u32>,
) {
    let col = invocation.x;
    let row = invocation.y;
    if row >= params.nao || col >= params.nao {
        return;
    }

    // Eight independent lanes shorten the cancellation-sensitive reduction
    // chain while preserving native f32 products. This is substantially
    // cheaper than emulated higher precision and maps directly to vector ALU operations.
    var partial0 = vec4<f32>(0.0);
    var partial1 = vec4<f32>(0.0);
    var aux = 0u;
    while aux + 7u < params.naux {
        let row_values0 = vec4<f32>(
            overlap[row * params.naux + aux],
            overlap[row * params.naux + aux + 1u],
            overlap[row * params.naux + aux + 2u],
            overlap[row * params.naux + aux + 3u],
        );
        let row_values1 = vec4<f32>(
            overlap[row * params.naux + aux + 4u],
            overlap[row * params.naux + aux + 5u],
            overlap[row * params.naux + aux + 6u],
            overlap[row * params.naux + aux + 7u],
        );
        let col_values0 = vec4<f32>(
            overlap[col * params.naux + aux],
            overlap[col * params.naux + aux + 1u],
            overlap[col * params.naux + aux + 2u],
            overlap[col * params.naux + aux + 3u],
        );
        let col_values1 = vec4<f32>(
            overlap[col * params.naux + aux + 4u],
            overlap[col * params.naux + aux + 5u],
            overlap[col * params.naux + aux + 6u],
            overlap[col * params.naux + aux + 7u],
        );
        let weight_values0 = vec4<f32>(
            weight_output[aux].values.x,
            weight_output[aux + 1u].values.x,
            weight_output[aux + 2u].values.x,
            weight_output[aux + 3u].values.x,
        );
        let weight_values1 = vec4<f32>(
            weight_output[aux + 4u].values.x,
            weight_output[aux + 5u].values.x,
            weight_output[aux + 6u].values.x,
            weight_output[aux + 7u].values.x,
        );
        partial0 = fma(row_values0 * weight_values0, col_values0, partial0);
        partial1 = fma(row_values1 * weight_values1, col_values1, partial1);
        aux += 8u;
    }
    let sum0 = (partial0.x + partial0.y) + (partial0.z + partial0.w);
    let sum1 = (partial1.x + partial1.y) + (partial1.z + partial1.w);
    var sum = sum0 + sum1;
    while aux < params.naux {
        let weighted = overlap[row * params.naux + aux] * weight_output[aux].values.x;
        sum = fma(weighted, overlap[col * params.naux + aux], sum);
        aux += 1u;
    }
    hamiltonian[row * params.nao + col] = sum;
}
