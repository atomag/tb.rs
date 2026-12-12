// Shell-charge derivative response from prepared P, P*S, and S*P*S products.
struct ScalarParams
{
    uint n;
    uint shell_count;
    uint max_local_shells;
    uint nspin;
    float spin_scale;
    float r0;
    float r1;
    float r2;
};

struct ShellMeta
{
    uint2 owner_local;
    uint2 ao_range;
    uint2 angular_pad;
    uint2 reserved;
};

[[vk::binding(0, 0)]] ConstantBuffer<ScalarParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> density;
[[vk::binding(2, 0)]] StructuredBuffer<float> density_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float> overlap_density_overlap;
[[vk::binding(4, 0)]] StructuredBuffer<float> charge_derivative;
[[vk::binding(5, 0)]] StructuredBuffer<float> rotational_derivative;
[[vk::binding(6, 0)]] StructuredBuffer<ShellMeta> shell_meta;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> response;

// Packed CSR: atom offsets followed by globally ordered shell indices.
[[vk::binding(8, 0)]] StructuredBuffer<uint> atom_shells;

float sp(uint row, uint col)
{
    return density_overlap[col * params.n + row];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_scalar_response_local_main(uint3 gid : SV_DispatchThreadID)
{
    let differentiated = gid.x;
    if (differentiated >= params.shell_count)
    {
        return;
    }
    let atom = shell_meta[differentiated].owner_local.x;
    let first = atom_shells[atom];
    let end = atom_shells[atom + 1u];
    var total = 0.0;
    for (var target_index = first; target_index < end; target_index = target_index + 1u)
    {
        let target_meta = shell_meta[atom_shells[target_index]];
        let target_start = target_meta.ao_range.x;
        let target_end = target_start + target_meta.ao_range.y;
        for (var source = first; source < end; source = source + 1u)
        {
            let source_meta = shell_meta[atom_shells[source]];
            let derivative_index =
                (target_meta.owner_local.y * params.max_local_shells + source_meta.owner_local.y) *
                    params.shell_count +
                differentiated;
            let derivative = charge_derivative[derivative_index];
            // A physical shell-pair derivative has at most two nonzero endpoints.
            if (derivative == 0.0)
            {
                continue;
            }
            let source_start = source_meta.ao_range.x;
            let source_end = source_start + source_meta.ao_range.y;
            var sp_block_square = 0.0;
            var density_half_sps = 0.0;
            for (var mu = target_start; mu < target_end; mu = mu + 1u)
            {
                for (var nu = source_start; nu < source_end; nu = nu + 1u)
                {
                    let sp_value = sp(mu, nu);
                    sp_block_square = fma(sp_value, sp_value, sp_block_square);
                    let index = mu * params.n + nu;
                    density_half_sps =
                        fma(density[index], 0.5 * overlap_density_overlap[index], density_half_sps);
                }
            }
            var trace_density_target = 0.0;
            var trace_density_source = 0.0;
            var trace_sp_target = 0.0;
            var trace_sp_source = 0.0;
            var trace_sps_target = 0.0;
            var trace_sps_source = 0.0;
            for (var mu = target_start; mu < target_end; mu = mu + 1u)
            {
                trace_density_target = trace_density_target + density[mu * params.n + mu];
                trace_sp_target = trace_sp_target + sp(mu, mu);
                trace_sps_target = trace_sps_target + overlap_density_overlap[mu * params.n + mu];
            }
            for (var nu = source_start; nu < source_end; nu = nu + 1u)
            {
                trace_density_source = trace_density_source + density[nu * params.n + nu];
                trace_sp_source = trace_sp_source + sp(nu, nu);
                trace_sps_source = trace_sps_source + overlap_density_overlap[nu * params.n + nu];
            }
            let coefficient =
                -params.spin_scale * 0.125 * sp_block_square -
                params.spin_scale * 0.0625 *
                    (trace_density_target * trace_sps_source + trace_sps_target * trace_density_source) -
                params.spin_scale * 0.125 * trace_sp_target * trace_sp_source -
                params.spin_scale * 0.25 * density_half_sps;
            total = fma(coefficient, derivative, total);
        }

        let rotational_index = target_meta.owner_local.y * params.shell_count + differentiated;
        let rotational = rotational_derivative[rotational_index];
        if (rotational == 0.0)
        {
            continue;
        }
        var sp_same_shell_square = 0.0;
        var density_half_sps_same_shell = 0.0;
        for (var mu = target_start; mu < target_end; mu = mu + 1u)
        {
            for (var nu = target_start; nu < target_end; nu = nu + 1u)
            {
                sp_same_shell_square = fma(sp(mu, nu), sp(nu, mu), sp_same_shell_square);
                let index = mu * params.n + nu;
                density_half_sps_same_shell = fma(density[index], 0.5 * overlap_density_overlap[index],
                                                  density_half_sps_same_shell);
            }
        }
        let rotational_coefficient = params.spin_scale * 0.5 * sp_same_shell_square +
                                     params.spin_scale * density_half_sps_same_shell;
        total = fma(rotational_coefficient, rotational, total);
    }
    if (params.r0 != 0.0)
    {
        total = total + response[differentiated];
    }
    response[differentiated] = total;
}
