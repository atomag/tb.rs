// Canonical source: crates/tb/shaders/native_f32/wgsl/transpose_left_matmul_main.wgsl
// Computes C = A^T B for row-major square matrices.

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
@group(0) @binding(1) var<storage, read> left: array<f32>;
@group(0) @binding(2) var<storage, read> right: array<f32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn transpose_left_matmul_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if row >= params.n || col >= params.n {
        return;
    }
    var value = 0.0;
    for (var depth = 0u; depth < params.n; depth = depth + 1u) {
        value = fma(left[depth * params.n + row], right[depth * params.n + col], value);
    }
    output[row * params.n + col] = value;
}
