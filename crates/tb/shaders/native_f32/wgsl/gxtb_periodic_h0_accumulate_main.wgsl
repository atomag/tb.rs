// Canonical direct WGSL source: gxtb_periodic_h0_accumulate_main.wgsl
// Image-complete Gamma-point g-xTB H0 producer. One workgroup owns one
// canonical atom pair, loops its lattice images on device, forms the H0-adapted
// Gaussian overlap, applies the released diatomic scaling, contracts EHT shell
// factors, and writes the resident dense H0 rectangle exactly once.

const SQRT_PI3_HI: f32 = 5.568327903747559;
const SQRT_PI3_LO: f32 = 9.308414661290954e-8;
const MAX_CARTESIAN_VALUES: u32 = 100u;
const MAX_DIATOMIC_DIMENSION: u32 = 16u;
const MAX_DIATOMIC_VALUES: u32 = 256u;

const D_TRAFO: array<f32, 30> = array<f32, 30>(
    0.0, 0.0, 0.0, 1.7320508, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 1.7320508,
    -0.5, -0.5, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.7320508, 0.0,
    0.8660254, -0.8660254, 0.0, 0.0, 0.0, 0.0,
);

const F_TRAFO: array<f32, 70> = array<f32, 70>(
    0.0, -0.7905694, 0.0, 2.3717082, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.8729835,
    0.0, -0.61237246, 0.0, -0.61237246, 0.0, 0.0, 0.0, 0.0, 2.4494898, 0.0,
    0.0, 0.0, 1.0, 0.0, -1.5, 0.0, -1.5, 0.0, 0.0, 0.0,
    -0.61237246, 0.0, 0.0, 0.0, 0.0, -0.61237246, 0.0, 2.4494898, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.9364917, 0.0, -1.9364917, 0.0, 0.0, 0.0,
    0.7905694, 0.0, 0.0, 0.0, 0.0, -2.3717082, 0.0, 0.0, 0.0, 0.0,
);

const P_INV_FACTORIAL: array<vec2<f32>,11> = array<vec2<f32>,11>(
    vec2<f32>(1.0,0.0), vec2<f32>(1.0,0.0), vec2<f32>(0.5,0.0),
    vec2<f32>(0.1666666716337204,-4.967053879312289e-9),
    vec2<f32>(0.0416666679084301,-1.2417634698280722e-9),
    vec2<f32>(0.008333333767950535,-4.34617203337595e-10),
    vec2<f32>(0.0013888889225199819,-3.3631094437103215e-11),
    vec2<f32>(0.00019841270113829523,-2.725596874933456e-12),
    vec2<f32>(2.4801587642286904e-5,-3.40699609366682e-13),
    vec2<f32>(2.7557318844628753e-6,3.793571224297229e-14),
    vec2<f32>(2.755731998149713e-7,-7.575112209051195e-15),
);

struct PeriodicH0Params {
    shell_count: u32,
    owner_count: u32,
    intcut: f32,
    nao: u32,
};

struct GaussianShell {
    // primitive offset, primitive count, angular momentum, atom index
    offset_count_angular_atom: vec4<u32>,
};

struct GaussianPrimitive {
    // exponent high, coefficient high, exponent low, coefficient low
    exponent_coefficient: vec4<f32>,
};

struct EhtShell {
    // Base level high, CN coefficient high, base level low, radius.
    level_cn: vec4<f32>,
    // Square root, linear, quadratic coefficients and CN coefficient low.
    polynomial: vec4<f32>,
};

struct PeriodicH0Group {
    // row shell start/count, column shell start/count
    shell_meta: vec4<u32>,
    // row AO start, column AO start, row AO dimension, column AO dimension
    ao_meta: vec4<u32>,
    // row atom, column atom, mirror flag, reserved
    atom_meta: vec4<u32>,
    // sigma, pi, delta, reserved
    scales: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PeriodicH0Params;
@group(0) @binding(1) var<storage, read> shells: array<GaussianShell>;
@group(0) @binding(2) var<storage, read> primitives: array<GaussianPrimitive>;
@group(0) @binding(3) var<storage, read> eht_shells: array<EhtShell>;
@group(0) @binding(4) var<storage, read> groups: array<PeriodicH0Group>;
// Four vec4 rows per owner; row r stores hscale(r, s/p/d/f).
@group(0) @binding(5) var<storage, read> hscale_rows: array<vec4<f32>>;
// Shared periodic geometry packing used by the multipole/H1 producer.
@group(0) @binding(6) var<storage, read> periodic_data: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> periodic_ranges: array<u32>;
@group(0) @binding(8) var<storage, read_write> dense_h_eht: array<f32>;
struct MembershipParams { counts: vec4<u32>, bounds: vec4<f32> };
@group(0) @binding(9) var<uniform> membership: MembershipParams;
@group(0) @binding(10) var<storage, read_write> membership_words: array<u32>;

var<workgroup> precise_overlap: array<vec2<f32>, 100>;
var<workgroup> h0_transform: array<f32, 256>;
var<workgroup> h0_raw: array<f32, 256>;
var<workgroup> h0_stage0: array<f32, 256>;
var<workgroup> h0_stage1: array<f32, 256>;
var<workgroup> h0_accum: array<f32, 256>;

fn cartesian_count(angular: u32) -> u32 {
    return (angular + 1u) * (angular + 2u) / 2u;
}

fn spherical_count(angular: u32) -> u32 {
    return 2u * angular + 1u;
}

fn cartesian_exponents(angular: u32, index: u32) -> vec3<u32> {
    if angular == 0u { return vec3<u32>(0u, 0u, 0u); }
    if angular == 1u {
        if index == 0u { return vec3<u32>(0u, 1u, 0u); }
        if index == 1u { return vec3<u32>(0u, 0u, 1u); }
        return vec3<u32>(1u, 0u, 0u);
    }
    if angular == 2u {
        if index == 0u { return vec3<u32>(2u, 0u, 0u); }
        if index == 1u { return vec3<u32>(0u, 2u, 0u); }
        if index == 2u { return vec3<u32>(0u, 0u, 2u); }
        if index == 3u { return vec3<u32>(1u, 1u, 0u); }
        if index == 4u { return vec3<u32>(1u, 0u, 1u); }
        return vec3<u32>(0u, 1u, 1u);
    }
    if index == 0u { return vec3<u32>(3u, 0u, 0u); }
    if index == 1u { return vec3<u32>(0u, 3u, 0u); }
    if index == 2u { return vec3<u32>(0u, 0u, 3u); }
    if index == 3u { return vec3<u32>(2u, 1u, 0u); }
    if index == 4u { return vec3<u32>(2u, 0u, 1u); }
    if index == 5u { return vec3<u32>(1u, 2u, 0u); }
    if index == 6u { return vec3<u32>(0u, 2u, 1u); }
    if index == 7u { return vec3<u32>(1u, 0u, 2u); }
    if index == 8u { return vec3<u32>(0u, 1u, 2u); }
    return vec3<u32>(1u, 1u, 1u);
}

fn transform_coefficient(angular: u32, spherical: u32, cart_index: u32) -> f32 {
    if angular <= 1u { return select(0.0, 1.0, spherical == cart_index); }
    if angular == 2u { return D_TRAFO[spherical * 6u + cart_index]; }
    return F_TRAFO[spherical * 10u + cart_index];
}

fn binomial(degree: u32, index: u32) -> f32 {
    if degree == 0u { return select(0.0, 1.0, index == 0u); }
    if degree == 1u { return select(0.0, 1.0, index <= 1u); }
    if degree == 2u {
        if index == 1u { return 2.0; }
        return select(0.0, 1.0, index == 0u || index == 2u);
    }
    if index == 1u || index == 2u { return 3.0; }
    return select(0.0, 1.0, index == 0u || index == 3u);
}

fn pround(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ bitcast<u32>(periodic_data[0].z));
}

// @include common/periodic_twofold.wgslinc

fn pexp_negative(a: vec2<f32>) -> vec2<f32> {
    let k = i32(round(-a.x * 1.4426950408889634));
    if k < -126 { return vec2<f32>(0.0); }
    let r = padd(-a, -pmul(vec2<f32>(f32(k), 0.0),
        vec2<f32>(0.6931471824645996, -1.9046542121259336e-9)));
    var value = P_INV_FACTORIAL[10];
    for (var j = 9i; j >= 0i; j -= 1i) {
        value = padd(pmul(value, r), P_INV_FACTORIAL[u32(j)]);
    }
    let scale = bitcast<f32>(u32(k + 127i) << 23u);
    return pmul(value, vec2<f32>(scale, 0.0));
}

fn poverlap_1d(li: u32, lj: u32, rpi: vec2<f32>, rpj: vec2<f32>, inv: vec2<f32>) -> vec2<f32> {
    var value = vec2<f32>(0.0);
    for (var i = 0u; i <= li; i += 1u) {
        for (var j = 0u; j <= lj; j += 1u) {
            let degree = i + j;
            if (degree & 1u) != 0u { continue; }
            var moment = vec2<f32>(1.0, 0.0);
            for (var m = 1u; m < degree; m += 2u) {
                moment = pmul(moment, pmul(inv, vec2<f32>(0.5 * f32(m), 0.0)));
            }
            let coefficient = pmul(ppow(rpi, li - i), ppow(rpj, lj - j));
            value = padd(value, pmul(pmul(coefficient, moment),
                vec2<f32>(binomial(li, i) * binomial(lj, j), 0.0)));
        }
    }
    return value;
}

// @include common/periodic_geometry.wgslinc

fn less_than(left: vec2<f32>, right: vec2<f32>) -> bool {
    return left.x < right.x || (left.x == right.x && left.y < right.y);
}

@compute @workgroup_size(64)
fn gxtb_periodic_image_membership_main(
    @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let nat = membership.counts.x;
    let index = group.x + grid.x * group.y;
    let first = index / nat;
    let second = index % nat;
    if first >= nat || second > first { return; }
    let owner = first * (first + 1u) / 2u + second;
    let start = membership.counts.w + owner * membership.counts.z;
    if lane == 0u {
        membership_words[2u * owner] = start;
        membership_words[2u * owner + 1u] = start + membership.counts.z;
    }
    for (var word = lane; word < membership.counts.z; word += 64u) {
        var bits = 0u;
        let first_image = 32u * word;
        let remaining = min(32u, membership.counts.y - first_image);
        for (var bit = 0u; bit < remaining; bit++) {
            let image = first_image + bit;
            let delta = periodic_displacement(second, first, image);
            let dx = psum(delta[0].x, delta[1].x);
            let dy = psum(delta[0].y, delta[1].y);
            let dz = psum(delta[0].z, delta[1].z);
            let distance = padd(padd(pmul(dx, dx), pmul(dy, dy)), pmul(dz, dz));
            if (first == second && image == 0u) ||
                (!less_than(distance, membership.bounds.zw) && !less_than(membership.bounds.xy, distance)) {
                bits |= 1u << bit;
            }
        }
        membership_words[start + word] = bits;
    }
}

fn evaluate_precise_overlap(
    row_shell: vec4<u32>,
    col_shell: vec4<u32>,
    dr: array<vec3<f32>, 2>,
    lane: u32,
) {
    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let dx = psum(dr[0].x, dr[1].x);
    let dy = psum(dr[0].y, dr[1].y);
    let dz = psum(dr[0].z, dr[1].z);
    let r2 = padd(padd(pmul(dx, dx), pmul(dy, dy)), pmul(dz, dz));
    for (var element = lane; element < cart_rows * cart_cols; element += 64u) {
        let lj = cartesian_exponents(row_shell.z, element / cart_cols);
        let li = cartesian_exponents(col_shell.z, element % cart_cols);
        var sum = vec2<f32>(0.0);
        for (var i = 0u; i < col_shell.y; i += 1u) {
            let pi = primitives[col_shell.x + i].exponent_coefficient;
            let ai = pi.xz;
            for (var j = 0u; j < row_shell.y; j += 1u) {
                let pj = primitives[row_shell.x + j].exponent_coefficient;
                let aj = pj.xz;
                let inv = pinv(padd(ai, aj));
                let estimate = pmul(pmul(pmul(ai, aj), r2), inv);
                if estimate.x > params.intcut || (estimate.x == params.intcut && estimate.y > 0.0) {
                    continue;
                }
                let wi = -pmul(aj, inv);
                let wj = pmul(ai, inv);
                let mx = poverlap_1d(li.x, lj.x, pmul(dx, wi), pmul(dx, wj), inv);
                let my = poverlap_1d(li.y, lj.y, pmul(dy, wi), pmul(dy, wj), inv);
                let mz = poverlap_1d(li.z, lj.z, pmul(dz, wi), pmul(dz, wj), inv);
                let prefactor = pmul(pexp_negative(estimate), pmul(inv, psqrt(inv)));
                let scale = pmul(pmul(pi.yw, pj.yw),
                    pmul(prefactor, vec2<f32>(SQRT_PI3_HI, SQRT_PI3_LO)));
                sum = padd(sum, pmul(scale, pmul(pmul(mx, my), mz)));
            }
        }
        precise_overlap[element] = sum;
    }
    workgroupBarrier();
}

fn ptransform(angular: u32, row: u32, col: u32) -> vec2<f32> {
    let value = transform_coefficient(angular, row, col);
    var low = 0.0;
    if angular == 2u {
        if abs(value) == 1.7320508 { low = sign(value) * 3.1087250107475484e-8; }
        if abs(value) == 0.8660254 { low = sign(value) * 1.5543625053737742e-8; }
    }
    return vec2<f32>(value, low);
}

fn spherical_precise_overlap(row_shell: vec4<u32>, col_shell: vec4<u32>, element: u32) -> vec2<f32> {
    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let spherical_cols = spherical_count(col_shell.z);
    var sum = vec2<f32>(0.0);
    for (var row = 0u; row < cart_rows; row += 1u) {
        for (var col = 0u; col < cart_cols; col += 1u) {
            let weight = pmul(ptransform(row_shell.z, element / spherical_cols, row),
                ptransform(col_shell.z, element % spherical_cols, col));
            sum = padd(sum, pmul(weight, precise_overlap[row * cart_cols + col]));
        }
    }
    return sum;
}

fn transform_index(row: u32, col: u32) -> u32 {
    return row * MAX_DIATOMIC_DIMENSION + col;
}

fn set_h0_transform(row: u32, col: u32, value: f32) {
    h0_transform[transform_index(row, col)] = value;
}

fn build_gxtb_ordered_transform(shell_count: u32, displacement: vec3<f32>) {
    set_h0_transform(0u, 0u, 1.0);
    if shell_count == 1u { return; }
    let length = sqrt(dot(displacement, displacement));
    let normalized = displacement / length;
    var cost = normalized.z;
    var sint = 0.0;
    var cosp = 1.0;
    var sinp = 0.0;
    if displacement.x == 0.0 && displacement.y == 0.0 {
        cost = sign(displacement.z);
    } else if abs(cost) == 1.0 {
        sint = 0.0;
        cosp = 1.0;
        sinp = 0.0;
    } else if abs(cost) == 0.0 {
        sint = 1.0;
        cosp = normalized.x;
        sinp = normalized.y;
    } else {
        sint = sqrt(fma(normalized.x, normalized.x, normalized.y * normalized.y));
        cosp = normalized.x / sint;
        sinp = normalized.y / sint;
    }

    set_h0_transform(3u, 2u, sint * cosp);
    set_h0_transform(1u, 2u, sint * sinp);
    set_h0_transform(2u, 2u, cost);
    set_h0_transform(3u, 3u, cost * cosp);
    set_h0_transform(1u, 3u, cost * sinp);
    set_h0_transform(2u, 3u, -sint);
    set_h0_transform(3u, 1u, -sinp);
    set_h0_transform(1u, 1u, cosp);

    if shell_count >= 3u {
        let cos2t = cost * cost - sint * sint;
        let sin2t = 2.0 * sint * cost;
        let cos2p = cosp * cosp - sinp * sinp;
        let sin2p = 2.0 * sinp * cosp;
        let sqrt3 = sqrt(3.0);
        let dxy = 4u;
        let dyz = 5u;
        let dz2 = 6u;
        let dxz = 7u;
        let dx2y2 = 8u;
        set_h0_transform(dz2, dz2, 0.5 * (3.0 * cost * cost - 1.0));
        set_h0_transform(dxz, dz2, 0.5 * sqrt3 * sin2t * cosp);
        set_h0_transform(dyz, dz2, 0.5 * sqrt3 * sin2t * sinp);
        set_h0_transform(dx2y2, dz2, 0.5 * sqrt3 * sint * sint * cos2p);
        set_h0_transform(dxy, dz2, 0.5 * sqrt3 * sint * sint * sin2p);
        set_h0_transform(dz2, dxz, -0.5 * sqrt3 * sin2t);
        set_h0_transform(dxz, dxz, cos2t * cosp);
        set_h0_transform(dyz, dxz, cos2t * sinp);
        set_h0_transform(dx2y2, dxz, 0.5 * sin2t * cos2p);
        set_h0_transform(dxy, dxz, 0.5 * sin2t * sin2p);
        set_h0_transform(dxz, dyz, -cost * sinp);
        set_h0_transform(dyz, dyz, cost * cosp);
        set_h0_transform(dx2y2, dyz, -sint * sin2p);
        set_h0_transform(dxy, dyz, sint * cos2p);
        set_h0_transform(dz2, dx2y2, 0.5 * sqrt3 * sint * sint);
        set_h0_transform(dxz, dx2y2, -0.5 * sin2t * cosp);
        set_h0_transform(dyz, dx2y2, -0.5 * sin2t * sinp);
        set_h0_transform(dx2y2, dx2y2, 0.5 * (1.0 + cost * cost) * cos2p);
        set_h0_transform(dxy, dx2y2, 0.5 * (1.0 + cost * cost) * sin2p);
        set_h0_transform(dxz, dxy, sint * sinp);
        set_h0_transform(dyz, dxy, -sint * cosp);
        set_h0_transform(dx2y2, dxy, -cost * sin2p);
        set_h0_transform(dxy, dxy, cost * cos2p);
    }
    if shell_count >= 4u {
        for (var harmonic = 9u; harmonic < 16u; harmonic += 1u) {
            set_h0_transform(harmonic, harmonic, 1.0);
        }
    }
    if shell_count >= 3u {
        let dimension = shell_count * shell_count;
        for (var row = 0u; row < dimension; row += 1u) {
            let lhs = transform_index(row, 4u);
            let rhs = transform_index(row, 8u);
            let temporary = h0_transform[lhs];
            h0_transform[lhs] = h0_transform[rhs];
            h0_transform[rhs] = temporary;
        }
    }
}

fn diatomic_element_scale(
    row: u32,
    col: u32,
    row_shell_count: u32,
    col_shell_count: u32,
    scales: vec3<f32>,
) -> f32 {
    let sigma = (row == 0u && col == 0u)
        || (row_shell_count > 1u && row == 2u && col == 0u)
        || (col_shell_count > 1u && row == 0u && col == 2u)
        || (row_shell_count > 1u && col_shell_count > 1u && row == 2u && col == 2u)
        || (row_shell_count > 2u && col_shell_count > 1u && row == 6u && col == 2u)
        || (row_shell_count > 1u && col_shell_count > 2u && row == 2u && col == 6u)
        || (row_shell_count > 2u && row == 6u && col == 0u)
        || (col_shell_count > 2u && col == 6u && row == 0u)
        || (row_shell_count > 2u && col_shell_count > 2u && row == 6u && col == 6u);
    if sigma { return scales.x; }
    let pi = (row_shell_count > 1u && col_shell_count > 1u
        && ((row == 3u && col == 3u) || (row == 1u && col == 1u)))
        || (row_shell_count > 2u && col_shell_count > 1u
            && ((row == 7u && col == 3u) || (row == 5u && col == 1u)))
        || (row_shell_count > 1u && col_shell_count > 2u
            && ((row == 3u && col == 7u) || (row == 1u && col == 5u)))
        || (row_shell_count > 2u && col_shell_count > 2u
            && ((row == 7u && col == 7u) || (row == 5u && col == 5u)));
    if pi { return scales.y; }
    let delta = row_shell_count > 2u && col_shell_count > 2u
        && ((row == 8u && col == 8u) || (row == 4u && col == 4u));
    return select(1.0, scales.z, delta);
}

fn local_shell_from_ao(index: u32) -> u32 {
    if index == 0u { return 0u; }
    if index < 4u { return 1u; }
    if index < 9u { return 2u; }
    return 3u;
}

fn shell_polynomial(shell: EhtShell, distance: f32, radius_sum: f32) -> f32 {
    let scaled_distance = max(distance / max(radius_sum, 1.0e-12), 0.0);
    return 1.0
        + shell.polynomial.x * sqrt(scaled_distance)
        + shell.polynomial.y * scaled_distance
        + shell.polynomial.z * distance * scaled_distance;
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_periodic_h0_accumulate_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let owner = workgroup_id.x + workgroup_id.y * 65535u;
    if owner >= params.owner_count { return; }
    let group = groups[owner];
    let row_shell_start = group.shell_meta.x;
    let row_shell_count = group.shell_meta.y;
    let col_shell_start = group.shell_meta.z;
    let col_shell_count = group.shell_meta.w;
    let row_dimension = group.ao_meta.z;
    let col_dimension = group.ao_meta.w;
    let element_count = row_dimension * col_dimension;
    let position_start = 1u + u32(periodic_data[0].x);
    let row_position = position_start + 2u * group.atom_meta.x;
    let col_position = position_start + 2u * group.atom_meta.y;
    let row_cn = periodic_data[row_position].w;
    let col_cn = periodic_data[col_position].w;
    let range = vec2<u32>(periodic_ranges[2u * owner], periodic_ranges[2u * owner + 1u]);
    for (var element = lane; element < element_count; element += 64u) {
        h0_accum[element] = 0.0;
    }
    workgroupBarrier();

    var word = range.x;var bits = 0u;
    loop {
        if bits == 0u {
            if word >= range.y { break; }
            bits = periodic_ranges[word];word += 1u;continue;
        }
        let image = 32u*(word-1u-range.x)+firstTrailingBit(bits);
        bits &= bits-1u;
        let parts = periodic_displacement(group.atom_meta.x, group.atom_meta.y,image);
        let displacement = parts[0] + parts[1];
        if dot(displacement, displacement) == 0.0 { continue; }

        for (var clear = lane; clear < MAX_DIATOMIC_VALUES; clear += 64u) {
            h0_transform[clear] = 0.0;
            h0_raw[clear] = 0.0;
            h0_stage0[clear] = 0.0;
            h0_stage1[clear] = 0.0;
        }
        workgroupBarrier();

        for (var local_row = 0u; local_row < row_shell_count; local_row += 1u) {
            let row_shell = shells[row_shell_start + local_row].offset_count_angular_atom;
            for (var local_col = 0u; local_col < col_shell_count; local_col += 1u) {
                let col_shell = shells[col_shell_start + local_col].offset_count_angular_atom;
                evaluate_precise_overlap(row_shell, col_shell, parts, lane);
                let spherical_cols = spherical_count(col_shell.z);
                let shell_values = spherical_count(row_shell.z) * spherical_cols;
                if lane < shell_values {
                    let row = local_row * local_row + lane / spherical_cols;
                    let col = local_col * local_col + lane % spherical_cols;
                    let value = spherical_precise_overlap(row_shell, col_shell, lane);
                    h0_raw[row * col_dimension + col] = value.x + value.y;
                }
                workgroupBarrier();
            }
        }

        if lane == 0u {
            build_gxtb_ordered_transform(max(row_shell_count, col_shell_count), displacement);
        }
        workgroupBarrier();

        for (var element = lane; element < element_count; element += 64u) {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var sum = 0.0;
            for (var depth = 0u; depth < row_dimension; depth += 1u) {
                sum = fma(h0_transform[transform_index(depth, row)],
                    h0_raw[depth * col_dimension + col], sum);
            }
            h0_stage0[element] = sum;
        }
        workgroupBarrier();

        for (var element = lane; element < element_count; element += 64u) {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var sum = 0.0;
            for (var depth = 0u; depth < col_dimension; depth += 1u) {
                sum = fma(h0_stage0[row * col_dimension + depth],
                    h0_transform[transform_index(depth, col)], sum);
            }
            h0_stage1[element] = sum * diatomic_element_scale(
                row, col, row_shell_count, col_shell_count, group.scales.xyz);
        }
        workgroupBarrier();

        for (var element = lane; element < element_count; element += 64u) {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var sum = 0.0;
            for (var depth = 0u; depth < row_dimension; depth += 1u) {
                sum = fma(h0_transform[transform_index(row, depth)],
                    h0_stage1[depth * col_dimension + col], sum);
            }
            h0_stage0[element] = sum;
        }
        workgroupBarrier();

        let distance = sqrt(dot(displacement, displacement));
        for (var element = lane; element < element_count; element += 64u) {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var scaled_overlap = 0.0;
            for (var depth = 0u; depth < col_dimension; depth += 1u) {
                scaled_overlap = fma(h0_stage0[row * col_dimension + depth],
                    h0_transform[transform_index(col, depth)], scaled_overlap);
            }
            let local_row = local_shell_from_ao(row);
            let local_col = local_shell_from_ao(col);
            let shell_row = eht_shells[row_shell_start + local_row];
            let shell_col = eht_shells[col_shell_start + local_col];
            let radius_sum = shell_row.level_cn.w + shell_col.level_cn.w;
            let polynomial = shell_polynomial(shell_row, distance, radius_sum)
                * shell_polynomial(shell_col, distance, radius_sum);
            let level_row = shell_row.level_cn.x - shell_row.level_cn.y * row_cn;
            let level_col = shell_col.level_cn.x - shell_col.level_cn.y * col_cn;
            let hscale = hscale_rows[owner * 4u + local_row][local_col];
            h0_accum[element] += scaled_overlap
                * (0.5 * (level_row + level_col) * hscale * polynomial);
        }
        workgroupBarrier();
    }

    for (var element = lane; element < element_count; element += 64u) {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        let global_row = group.ao_meta.x + row;
        let global_col = group.ao_meta.y + col;
        var value = h0_accum[element];
        if global_row == global_col {
            let shell = eht_shells[row_shell_start + local_shell_from_ao(row)];
            let coefficient = vec2<f32>(shell.level_cn.y, shell.polynomial.w);
            let cn = vec2<f32>(row_cn, periodic_data[row_position + 1u].w);
            let level = padd(shell.level_cn.xz, -pmul(coefficient, cn));
            value += pround(level.x + level.y);
        }
        dense_h_eht[global_row * params.nao + global_col] = value;
        if group.atom_meta.z != 0u {
            dense_h_eht[global_col * params.nao + global_row] = value;
        }
    }
}
