// Canonical direct WGSL source: gxtb_response_matmul_main.wgsl
// Row-major double-single matrix product. Tail lanes participate in every barrier.
// @include matmul_bindings.inc
@compute @workgroup_size(8, 8, 1)
fn gxtb_response_matmul_main(@builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = gid.y; let col = gid.x; let lane = lid.y * 8u + lid.x;
    var sum = vec2<f32>(0.0);
    for (var base = 0u; base < params.n; base += 8u) {
        var a = vec2<f32>(0.0); var b = vec2<f32>(0.0);
        if row < params.n && base + lid.x < params.n { a = left[row * params.n + base + lid.x]; }
        if col < params.n && base + lid.y < params.n { b = right[(base + lid.y) * params.n + col]; }
        tile_left[lane] = a; tile_right[lane] = b;
        workgroupBarrier();
        for (var k = 0u; k < 8u; k += 1u) {
            sum = add_ds(sum, mul_ds(tile_left[lid.y * 8u + k], tile_right[k * 8u + lid.x]));
        }
        workgroupBarrier();
    }
    if row < params.n && col < params.n { output[row * params.n + col] = sum; }
}
