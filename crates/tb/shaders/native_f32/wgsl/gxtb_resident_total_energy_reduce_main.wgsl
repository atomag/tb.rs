// Device-resident electronic-energy reduction for the canonical g-xTB SCF
// graph.  Tr(P H0) is accumulated with an error-free product residual and
// combined with shell, exchange, and externally produced compensated f32 terms.

struct EnergyParams {
    n: u32,
    shell_count: u32,
    extra_count: u32,
    reserved0: u32,
};

struct ScfControl {
    flags: vec4<u32>,
    latch: vec4<u32>,
    energy: vec4<f32>,
    diagnostics: vec4<f32>,
};

struct CompensatedF32 {
    hi: f32,
    lo: f32,
};

@group(0) @binding(0) var<uniform> params: EnergyParams;
@group(0) @binding(1) var<storage, read> control: ScfControl;
@group(0) @binding(2) var<storage, read> density: array<f32>;
@group(0) @binding(3) var<storage, read> h0: array<f32>;
@group(0) @binding(4) var<storage, read> potential_energy: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> exchange_energy: array<f32>;
@group(0) @binding(6) var<storage, read> extra_energy: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> total_energy: array<vec2<f32>>;

var<workgroup> partial_hi: array<f32, 256>;
var<workgroup> partial_lo: array<f32, 256>;

fn make_ds(hi: f32, lo: f32) -> CompensatedF32 {
    var result: CompensatedF32;
    result.hi = hi;
    result.lo = lo;
    return result;
}

fn add_ds(lhs: CompensatedF32, rhs: CompensatedF32) -> CompensatedF32 {
    let sum = lhs.hi + rhs.hi;
    let virtual_rhs = sum - lhs.hi;
    let error = (lhs.hi - (sum - virtual_rhs))
        + (rhs.hi - virtual_rhs)
        + lhs.lo
        + rhs.lo;
    let hi = sum + error;
    return make_ds(hi, error - (hi - sum));
}

fn add_scalar(value: CompensatedF32, scalar: f32) -> CompensatedF32 {
    return add_ds(value, make_ds(scalar, 0.0));
}

fn add_product(value: CompensatedF32, lhs: f32, rhs: f32) -> CompensatedF32 {
    let product = lhs * rhs;
    let product_error = fma(lhs, rhs, -product);
    return add_ds(value, make_ds(product, product_error));
}

@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_total_energy_reduce_main(
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if (control.flags.x == 0u) {
        return;
    }
    let lane = local.x;
    let square = params.n * params.n;
    var local_sum = make_ds(0.0, 0.0);
    var index = lane;
    loop {
        if (index >= square) {
            break;
        }
        local_sum = add_product(local_sum, density[index], h0[index]);
        index = index + 256u;
    }
    if (lane == 0u) {
        local_sum = add_ds(
            local_sum,
            make_ds(potential_energy[0].x, potential_energy[0].y),
        );
        local_sum = add_scalar(local_sum, exchange_energy[0]);
        var extra = 0u;
        loop {
            if (extra >= params.extra_count) {
                break;
            }
            local_sum = add_ds(
                local_sum,
                make_ds(extra_energy[extra].x, extra_energy[extra].y),
            );
            extra = extra + 1u;
        }
    }
    partial_hi[lane] = local_sum.hi;
    partial_lo[lane] = local_sum.lo;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let combined = add_ds(
                make_ds(partial_hi[lane], partial_lo[lane]),
                make_ds(partial_hi[lane + stride], partial_lo[lane + stride]),
            );
            partial_hi[lane] = combined.hi;
            partial_lo[lane] = combined.lo;
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        total_energy[0] = vec2<f32>(partial_hi[0], partial_lo[0]);
    }
}
