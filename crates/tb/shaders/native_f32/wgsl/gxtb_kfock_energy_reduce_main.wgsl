// Deterministic one-workgroup reduction of 0.5 * Tr(K o P).
struct KfockParams {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    spin_scale: f32,
    r0: f32,
    r1: f32,
    r2: f32,
};
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> fock: array<f32>;
@group(0) @binding(2) var<storage, read> density: array<f32>;
@group(0) @binding(3) var<storage, read_write> energy: array<f32>;
var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn gxtb_kfock_energy_reduce_main(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lane = local_id.x;
    let square = params.n * params.n;
    var value = 0.0;
    var index = lane;
    while (index < square) {
        value = fma(0.5 * fock[index], density[index], value);
        index = index + 256u;
    }
    partial[lane] = value;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lane < stride) {
            partial[lane] = partial[lane] + partial[lane + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        energy[0] = partial[0];
    }
}
