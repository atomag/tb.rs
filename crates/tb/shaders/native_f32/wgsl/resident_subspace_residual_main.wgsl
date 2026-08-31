struct MatrixParams {
    n: u32,
    m: u32,
    inner: u32,
    cols: u32,
    diagonal_floor: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

@group(0) @binding(0) var<uniform> params: MatrixParams;
@group(0) @binding(1) var<storage, read> fock_q: array<f32>;
@group(0) @binding(2) var<storage, read> metric_q: array<f32>;
@group(0) @binding(3) var<storage, read> projected_fock: array<f32>;
@group(0) @binding(4) var<storage, read_write> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> projected_eigenvalues: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn resident_subspace_residual_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let orbital = gid.x;
    let row = gid.y;
    if (row >= params.n || orbital >= params.m) {
        return;
    }

    var metric_projection = 0.0;
    for (var projected = 0u; projected < params.m; projected += 1u) {
        let symmetric = 0.5 * (
            projected_fock[projected * params.m + orbital]
            + projected_fock[orbital * params.m + projected]
        );
        metric_projection = fma(
            metric_q[row * params.m + projected],
            symmetric,
            metric_projection,
        );
    }
    residual[row * params.m + orbital] =
        fock_q[row * params.m + orbital] - metric_projection;
    if (row == 0u) {
        projected_eigenvalues[orbital] =
            projected_fock[orbital * params.m + orbital];
    }
}
