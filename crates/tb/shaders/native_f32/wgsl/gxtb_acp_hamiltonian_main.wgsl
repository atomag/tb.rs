// Canonical direct WGSL source: gxtb_acp_hamiltonian_main.wgsl
// Maintained finite g-xTB ACP boundary for SI Sec. 1.8 Eq. 78c:
// H_ACP = S_ACP diag(c_ACP) S_ACP^T.

struct AcpHamiltonianParams {
    nao: u32,
    naux: u32,
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var<uniform> params: AcpHamiltonianParams;
@group(0) @binding(1) var<storage, read> overlap: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> hamiltonian: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn gxtb_acp_hamiltonian_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let col = invocation.x;
    let row = invocation.y;
    if row >= params.nao || col >= params.nao {
        return;
    }

    var sum = 0.0;
    var aux = 0u;
    while aux < params.naux {
        let weighted = overlap[row * params.naux + aux] * weights[aux];
        sum = fma(weighted, overlap[col * params.naux + aux], sum);
        aux += 1u;
    }
    hamiltonian[row * params.nao + col] = sum;
}
