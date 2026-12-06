// Independent scalar-response and onsite shell jobs share one dispatch.
// Packed immutable metadata retains the original CSR and shell order.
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
// Header words identify the shell records, atom CSR, and source-shell CSR.
@group(0) @binding(6) var<storage, read> metadata: array<u32>;
@group(0) @binding(7) var<storage, read_write> response: array<f32>;
@group(0) @binding(8) var<storage, read> shell_scales: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> onsite_vectors: array<vec4<f32>>;

fn shell_meta(shell: u32) -> ShellMeta {
    let base = metadata[0] + 8u * shell;
    return ShellMeta(
        vec2<u32>(metadata[base], metadata[base + 1u]),
        vec2<u32>(metadata[base + 2u], metadata[base + 3u]),
        vec2<u32>(metadata[base + 4u], metadata[base + 5u]),
        vec2<u32>(metadata[base + 6u], metadata[base + 7u]),
    );
}

fn atom_shell(index: u32) -> u32 {
    return metadata[metadata[1] + index];
}

fn source_shell(index: u32) -> u32 {
    return metadata[metadata[2] + index];
}

fn sp(row: u32, col: u32) -> f32 {
    return density_overlap[col * params.n + row];
}

fn scalar_response_job(differentiated: u32) {
    if (differentiated >= params.shell_count) {
        return;
    }
    let atom = shell_meta(differentiated).owner_local.x;
    let first = atom_shell(atom);
    let end = atom_shell(atom + 1u);
    var total = 0.0;
    for (var target_index = first; target_index < end; target_index = target_index + 1u) {
        let target_meta = shell_meta(atom_shell(target_index));
        let target_start = target_meta.ao_range.x;
        let target_end = target_start + target_meta.ao_range.y;
        for (var source = first; source < end; source = source + 1u) {
            let source_meta = shell_meta(atom_shell(source));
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

fn onsite_job(shell: u32) {
    if shell >= params.shell_count { return; }
    var value = vec3<f32>(0.0);
    for (var k = source_shell(shell); k < source_shell(shell + 1u); k++) {
        let source = source_shell(k);
        let lambda = shell_scales[shell * params.shell_count + source].y;
        if lambda == 0.0 { continue; }
        let range = shell_meta(source).ao_range;
        for (var ao = range.x; ao < range.x + range.y; ao++) {
            let ii = ao * (params.n + 1u);
            // The diagonal of (PS)^T S contains the overlap-weighted column sums.
            let terms = vec3<f32>(density[ii], density_overlap[ii], overlap_density_overlap[ii]);
            value = fma(vec3<f32>(lambda), terms, value);
        }
    }
    let range = shell_meta(shell).ao_range;
    for (var ao = range.x; ao < range.x + range.y; ao++) {
        onsite_vectors[ao] = vec4<f32>(value, 0.0);
    }
}


@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_scalar_onsite_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let job_group = group.x + group.y * 65535u;
    let shell_groups = (params.shell_count + 63u) / 64u;
    // The job family is uniform within each workgroup; no shared state is used.
    if job_group < shell_groups {
        scalar_response_job(job_group * 64u + lane);
    } else {
        onsite_job((job_group - shell_groups) * 64u + lane);
    }
}
