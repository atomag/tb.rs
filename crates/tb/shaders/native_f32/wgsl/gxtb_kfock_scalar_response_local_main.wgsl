// Shell-charge derivative response from prepared P, P*S, and S*P*S products.
struct ScalarParams {
    n: u32,
    shell_count: u32,
    max_local_shells: u32,
    nspin: u32,
    spin_scale: f32,
    r0: f32,
    r1: f32,
    r2: f32,
};
struct ShellMeta {
    owner_local: vec2<u32>,
    ao_range: vec2<u32>,
    angular_pad: vec2<u32>,
    reserved: vec2<u32>,
};
@group(0) @binding(0) var<uniform> params: ScalarParams;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> density_overlap: array<f32>;
@group(0) @binding(3) var<storage, read> overlap_density_overlap: array<f32>;
@group(0) @binding(4) var<storage, read> charge_derivative: array<f32>;
@group(0) @binding(5) var<storage, read> rotational_derivative: array<f32>;
@group(0) @binding(6) var<storage, read> shell_meta: array<ShellMeta>;
@group(0) @binding(7) var<storage, read_write> response: array<f32>;

// Packed CSR: atom offsets followed by globally ordered shell indices.
@group(0) @binding(8) var<storage, read> atom_shells: array<u32>;

fn sp(row: u32, col: u32) -> f32 {
    return density_overlap[col * params.n + row];
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_scalar_response_local_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let differentiated = gid.x;
    if (differentiated >= params.shell_count) {
        return;
    }
    let atom = shell_meta[differentiated].owner_local.x;
    let first = atom_shells[atom];
    let end = atom_shells[atom + 1u];
    var total = 0.0;
    for (var target_index = first; target_index < end; target_index = target_index + 1u) {
        let target_meta = shell_meta[atom_shells[target_index]];
        let target_start = target_meta.ao_range.x;
        let target_end = target_start + target_meta.ao_range.y;
        for (var source = first; source < end; source = source + 1u) {
            let source_meta = shell_meta[atom_shells[source]];
            let derivative_index = (
                target_meta.owner_local.y * params.max_local_shells
                + source_meta.owner_local.y
            ) * params.shell_count + differentiated;
            let derivative = charge_derivative[derivative_index];
            // A physical shell-pair derivative has at most two nonzero endpoints.
            if derivative == 0.0 { continue; }
            let source_start = source_meta.ao_range.x;
            let source_end = source_start + source_meta.ao_range.y;
            var sp_block_square = 0.0;
            var density_half_sps = 0.0;
            for (var mu = target_start; mu < target_end; mu = mu + 1u) {
                for (var nu = source_start; nu < source_end; nu = nu + 1u) {
                    let sp_value = sp(mu, nu);
                    sp_block_square = fma(sp_value, sp_value, sp_block_square);
                    let index = mu * params.n + nu;
                    density_half_sps = fma(
                        density[index],
                        0.5 * overlap_density_overlap[index],
                        density_half_sps,
                    );
                }
            }
            var trace_density_target = 0.0;
            var trace_density_source = 0.0;
            var trace_sp_target = 0.0;
            var trace_sp_source = 0.0;
            var trace_sps_target = 0.0;
            var trace_sps_source = 0.0;
            for (var mu = target_start; mu < target_end; mu = mu + 1u) {
                trace_density_target = trace_density_target + density[mu * params.n + mu];
                trace_sp_target = trace_sp_target + sp(mu, mu);
                trace_sps_target = trace_sps_target + overlap_density_overlap[mu * params.n + mu];
            }
            for (var nu = source_start; nu < source_end; nu = nu + 1u) {
                trace_density_source = trace_density_source + density[nu * params.n + nu];
                trace_sp_source = trace_sp_source + sp(nu, nu);
                trace_sps_source = trace_sps_source + overlap_density_overlap[nu * params.n + nu];
            }
            let coefficient = -params.spin_scale * 0.125 * sp_block_square
                - params.spin_scale * 0.0625 * (
                    trace_density_target * trace_sps_source
                    + trace_sps_target * trace_density_source
                )
                - params.spin_scale * 0.125 * trace_sp_target * trace_sp_source
                - params.spin_scale * 0.25 * density_half_sps;
            total = fma(coefficient, derivative, total);
        }

        let rotational_index = target_meta.owner_local.y * params.shell_count + differentiated;
        let rotational = rotational_derivative[rotational_index];
        if rotational == 0.0 { continue; }
        var sp_same_shell_square = 0.0;
        var density_half_sps_same_shell = 0.0;
        for (var mu = target_start; mu < target_end; mu = mu + 1u) {
            for (var nu = target_start; nu < target_end; nu = nu + 1u) {
                sp_same_shell_square = fma(sp(mu, nu), sp(nu, mu), sp_same_shell_square);
                let index = mu * params.n + nu;
                density_half_sps_same_shell = fma(
                    density[index],
                    0.5 * overlap_density_overlap[index],
                    density_half_sps_same_shell,
                );
            }
        }
        let rotational_coefficient = params.spin_scale * 0.5 * sp_same_shell_square
            + params.spin_scale * density_half_sps_same_shell;
        total = fma(
            rotational_coefficient,
            rotational,
            total,
        );
    }
    if (params.r0 != 0.0) {
        total = total + response[differentiated];
    }
    response[differentiated] = total;
}
