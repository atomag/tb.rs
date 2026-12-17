struct Params {
    vector_len: u32,
    max_vectors: u32,
    first_history_cycle: u32,
    start_cycle: u32,
    simple_damping: f32,
    reserved0: f32,
    matrix_n: u32,
    history_vector_len: u32,
};

struct State {
    cycle: u32,
    history_len: u32,
    head: u32,
    flags: u32,
    error_rmsd: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

struct CompensatedF32 {
    hi: f32,
    lo: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> state: State;
@group(0) @binding(2) var<storage, read_write> current_fock: array<f32>;
@group(0) @binding(3) var<storage, read_write> previous_mixed_fock: array<f32>;
@group(0) @binding(4) var<storage, read_write> latest_error: array<f32>;
@group(0) @binding(5) var<storage, read_write> raw_history: array<f32>;
@group(0) @binding(6) var<storage, read_write> error_history: array<f32>;
@group(0) @binding(7) var<storage, read_write> coefficients: array<f32>;
@group(0) @binding(8) var<storage, read_write> gram_history: array<CompensatedF32>;

var<workgroup> reduction: array<vec2<f32>, 256>;
var<workgroup> augmented: array<vec2<f32>, 64>;
var<workgroup> rhs: array<vec2<f32>, 8>;
var<workgroup> one_based_cycle_shared: u32;

fn previous_low_index(element: u32) -> u32 {
    return params.vector_len + element;
}

fn latest_low_index(element: u32) -> u32 {
    return params.vector_len + element;
}

fn history_low_index(history_index: u32) -> u32 {
    return params.history_vector_len * params.max_vectors + history_index;
}

// General vector replay keeps matrix_n=0. Production symmetric Focks retain
// one triangle, while logical dense traversal preserves all rounding boundaries.
fn history_element(element: u32) -> u32 {
    if params.matrix_n == 0u { return element; }
    let row = element / params.matrix_n;
    let col = element % params.matrix_n;
    let first = min(row, col);
    let second = max(row, col);
    return first * (2u * params.matrix_n + 1u - first) / 2u + second - first;
}

fn owns_history_element(element: u32) -> bool {
    if params.matrix_n == 0u { return true; }
    return element / params.matrix_n <= element % params.matrix_n;
}

fn make_ds(hi: f32, lo: f32) -> CompensatedF32 {
    var result: CompensatedF32;
    result.hi = hi;
    result.lo = lo;
    return result;
}

fn pack_wg(value: CompensatedF32) -> vec2<f32> {
    return vec2<f32>(value.hi, value.lo);
}

fn unpack_wg(value: vec2<f32>) -> CompensatedF32 {
    return make_ds(value.x, value.y);
}

// reserved0 is initialized to zero. The data-dependent bit operation preserves
// the error-free-transform rounding boundaries under Metal fast-math.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(params.reserved0));
}

fn two_sum(a: f32, b: f32) -> CompensatedF32 {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return make_ds(sum, rounded(a_error + b_error));
}

fn add_ds(lhs: CompensatedF32, rhs_value: CompensatedF32) -> CompensatedF32 {
    let sum = two_sum(lhs.hi, rhs_value.hi);
    return two_sum(sum.hi, rounded(rounded(sum.lo + lhs.lo) + rhs_value.lo));
}

fn neg_ds(value: CompensatedF32) -> CompensatedF32 {
    return make_ds(-value.hi, -value.lo);
}

fn sub_ds(lhs: CompensatedF32, rhs_value: CompensatedF32) -> CompensatedF32 {
    return add_ds(lhs, neg_ds(rhs_value));
}

fn add_product(value: CompensatedF32, lhs: f32, rhs_value: f32) -> CompensatedF32 {
    let product = rounded(lhs * rhs_value);
    return add_ds(value, make_ds(product, fma(lhs, rhs_value, -product)));
}

fn mul_scalar(value: CompensatedF32, scalar: f32) -> CompensatedF32 {
    var result = make_ds(0.0, 0.0);
    let high = rounded(value.hi * scalar);
    result = add_ds(result, make_ds(high, fma(value.hi, scalar, -high)));
    let low = rounded(value.lo * scalar);
    return add_ds(result, make_ds(low, fma(value.lo, scalar, -low)));
}

fn mul_ds(lhs: CompensatedF32, rhs_value: CompensatedF32) -> CompensatedF32 {
    var result = mul_scalar(lhs, rhs_value.hi);
    return add_ds(result, mul_scalar(lhs, rhs_value.lo));
}

fn div_ds(lhs: CompensatedF32, rhs_value: CompensatedF32) -> CompensatedF32 {
    let first = rounded(lhs.hi / rhs_value.hi);
    var quotient = make_ds(first, 0.0);
    var remainder = sub_ds(lhs, mul_scalar(rhs_value, first));
    let second = rounded(rounded(remainder.hi + remainder.lo) / rhs_value.hi);
    quotient = add_ds(quotient, make_ds(second, 0.0));
    remainder = sub_ds(lhs, mul_ds(rhs_value, quotient));
    let third = rounded(rounded(remainder.hi + remainder.lo) / rhs_value.hi);
    return add_ds(quotient, make_ds(third, 0.0));
}

fn value_ds(value: CompensatedF32) -> f32 {
    return rounded(value.hi + value.lo);
}

const ELEMENTS_PER_GROUP: u32 = 2048u;
const PARTIAL_SLOTS: u32 = 8u;

@group(0) @binding(9) var<storage, read_write> partials: array<CompensatedF32>;

// Ring bookkeeping of this cycle, derived from the state of the previous one.
// [one-based cycle, commit, destination, history length, history head]
fn history_plan() -> array<u32, 5> {
    let cycle = state.cycle + 1u;
    var len = state.history_len;
    var head = state.head;
    var destination = 0u;
    let commit = cycle >= params.first_history_cycle;
    if commit {
        if len < params.max_vectors {
            destination = (head + len) % params.max_vectors;
            len = len + 1u;
        } else {
            destination = head;
            head = (head + 1u) % params.max_vectors;
        }
    }
    return array<u32, 5>(cycle, select(0u, 1u, commit), destination, len, head);
}

// Stage 1: every group owns a contiguous element range. It writes the new
// error and history entries and its compensated partials of |e|^2 and of the
// new Gram row (slot p holds e_new . e_p; p == destination holds |e|^2).
@compute @workgroup_size(256)
fn resident_fock_diis_error_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if lane == 0u { one_based_cycle_shared = state.cycle + 1u; }
    if workgroupUniformLoad(&one_based_cycle_shared) == 1u { return; }
    let plan = history_plan();
    let commit = plan[1] != 0u;
    let destination = plan[2];
    let history_len = plan[3];
    let linear = group.y * groups.x + group.x;
    let first = linear * ELEMENTS_PER_GROUP;
    var sums: array<CompensatedF32, 8>;
    for (var slot = 0u; slot < PARTIAL_SLOTS; slot += 1u) { sums[slot] = make_ds(0.0, 0.0); }
    for (var offset = lane; offset < ELEMENTS_PER_GROUP; offset += 256u) {
        let element = first + offset;
        if element >= params.vector_len { break; }
        let error = sub_ds(
            make_ds(current_fock[element], 0.0),
            make_ds(previous_mixed_fock[element], previous_mixed_fock[previous_low_index(element)]),
        );
        latest_error[element] = error.hi;
        latest_error[latest_low_index(element)] = error.lo;
        sums[destination] = add_ds(sums[destination], mul_ds(error, error));
        if commit {
            let packed = history_element(element);
            for (var slot = 0u; slot < history_len; slot += 1u) {
                if slot == destination { continue; }
                let index = slot * params.history_vector_len + packed;
                sums[slot] = add_ds(sums[slot], mul_ds(
                    error, make_ds(error_history[index], error_history[history_low_index(index)])));
            }
            if owns_history_element(element) {
                let index = destination * params.history_vector_len + packed;
                raw_history[index] = current_fock[element];
                error_history[index] = error.hi;
                error_history[history_low_index(index)] = error.lo;
            }
        }
    }
    for (var slot = 0u; slot < PARTIAL_SLOTS; slot += 1u) {
        reduction[lane] = pack_wg(sums[slot]);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride /= 2u) {
            if lane < stride {
                reduction[lane] = pack_wg(add_ds(unpack_wg(reduction[lane]), unpack_wg(reduction[lane + stride])));
            }
            workgroupBarrier();
        }
        if lane == 0u && linear * PARTIAL_SLOTS + slot < arrayLength(&partials) {
            partials[linear * PARTIAL_SLOTS + slot] = unpack_wg(reduction[0]);
        }
        workgroupBarrier();
    }
}

// Stage 2: one group commits the ring state, reduces the partials into the
// residual and new Gram row, and solves the augmented DIIS system.
@compute @workgroup_size(256)
fn resident_fock_diis_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    // Lane 0 alone reads the previous state; it commits only after the barrier.
    var plan: array<u32, 5>;
    if lane == 0u {
        plan = history_plan();
        one_based_cycle_shared = plan[0];
    }
    let cycle = workgroupUniformLoad(&one_based_cycle_shared);
    let commit = plan[1] != 0u;
    let destination = plan[2];
    let history_len = plan[3];
    let history_head = plan[4];
    if lane == 0u {
        state.flags = 0u;
        for (var i = 0u; i < 7u; i = i + 1u) {
            coefficients[i] = 0.0;
        }
        if commit {
            state.history_len = history_len;
            state.head = history_head;
        }
    }
    if cycle == 1u {
        if lane == 0u {
            state.error_rmsd = 0.0;
            state.cycle = cycle;
        }
        return;
    }
    let group_count = (params.vector_len + ELEMENTS_PER_GROUP - 1u) / ELEMENTS_PER_GROUP;
    for (var slot = 0u; slot < PARTIAL_SLOTS; slot += 1u) {
        var sum = make_ds(0.0, 0.0);
        for (var g = lane; g < group_count; g += 256u) {
            sum = add_ds(sum, partials[g * PARTIAL_SLOTS + slot]);
        }
        reduction[lane] = pack_wg(sum);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride /= 2u) {
            if lane < stride {
                reduction[lane] = pack_wg(add_ds(unpack_wg(reduction[lane]), unpack_wg(reduction[lane + stride])));
            }
            workgroupBarrier();
        }
        if lane == 0u { rhs[slot] = reduction[0]; }
        workgroupBarrier();
    }
    if lane != 0u { return; }
    state.error_rmsd = sqrt(max(0.0, value_ds(unpack_wg(rhs[destination]))) / f32(params.vector_len));
    if commit {
        for (var slot = 0u; slot < history_len; slot += 1u) {
            let entry = unpack_wg(rhs[slot]);
            gram_history[destination * params.max_vectors + slot] = entry;
            gram_history[slot * params.max_vectors + destination] = entry;
        }
    }
    state.cycle = cycle;
    if cycle < params.start_cycle { return; }
    // Near convergence f32 error vectors can be exactly collinear. Drop the
    // oldest vectors until the window solves; a one-vector window is the
    // newest Fock. Only non-finite data leaves no solvable window.
    var first = 0u;
    loop {
        if first >= history_len {
            state.flags = 1u;
            return;
        }
        if solve_window(first, history_len, history_head) { break; }
        first += 1u;
    }
    for (var i = 0u; i < history_len; i = i + 1u) {
        var coefficient = make_ds(0.0, 0.0);
        if i >= first { coefficient = unpack_wg(rhs[i - first]); }
        gram_history[params.max_vectors * params.max_vectors + i] = coefficient;
        coefficients[i] = value_ds(coefficient);
    }
}

// Solves the augmented DIIS system over logical vectors [first, len) into rhs.
fn solve_window(first: u32, len: u32, head: u32) -> bool {
    let size = len - first;
    let dimension = size + 1u;
    for (var row = 0u; row < 8u; row = row + 1u) {
        rhs[row] = vec2<f32>(0.0, 0.0);
        for (var col = 0u; col < 8u; col = col + 1u) {
            augmented[row * 8u + col] = vec2<f32>(0.0, 0.0);
        }
    }
    for (var i = 0u; i < size; i = i + 1u) {
        let physical_i = (head + first + i) % params.max_vectors;
        for (var j = 0u; j < size; j = j + 1u) {
            let physical_j = (head + first + j) % params.max_vectors;
            augmented[i * 8u + j] = pack_wg(gram_history[physical_i * params.max_vectors + physical_j]);
        }
        augmented[i * 8u + size] = vec2<f32>(1.0, 0.0);
        augmented[size * 8u + i] = vec2<f32>(1.0, 0.0);
    }
    rhs[size] = vec2<f32>(1.0, 0.0);
    for (var pivot_col = 0u; pivot_col < dimension; pivot_col = pivot_col + 1u) {
        var pivot_row = pivot_col;
        var pivot_abs = abs(value_ds(unpack_wg(augmented[pivot_col * 8u + pivot_col])));
        for (var candidate = pivot_col + 1u; candidate < dimension; candidate = candidate + 1u) {
            let candidate_abs = abs(value_ds(unpack_wg(augmented[candidate * 8u + pivot_col])));
            if (candidate_abs > pivot_abs) {
                pivot_abs = candidate_abs;
                pivot_row = candidate;
            }
        }
        if (!(pivot_abs > 1.0e-30)) {
            return false;
        }
        if (pivot_row != pivot_col) {
            for (var col = 0u; col < dimension; col = col + 1u) {
                let a = pivot_col * 8u + col;
                let b = pivot_row * 8u + col;
                let temporary = augmented[a];
                augmented[a] = augmented[b];
                augmented[b] = temporary;
            }
            let rhs_temporary = rhs[pivot_col];
            rhs[pivot_col] = rhs[pivot_row];
            rhs[pivot_row] = rhs_temporary;
        }
        let diagonal = unpack_wg(augmented[pivot_col * 8u + pivot_col]);
        for (var row = pivot_col + 1u; row < dimension; row = row + 1u) {
            let factor = div_ds(unpack_wg(augmented[row * 8u + pivot_col]), diagonal);
            augmented[row * 8u + pivot_col] = vec2<f32>(0.0, 0.0);
            for (var col = pivot_col + 1u; col < dimension; col = col + 1u) {
                augmented[row * 8u + col] = pack_wg(sub_ds(
                    unpack_wg(augmented[row * 8u + col]),
                    mul_ds(factor, unpack_wg(augmented[pivot_col * 8u + col])),
                ));
            }
            rhs[row] = pack_wg(sub_ds(unpack_wg(rhs[row]), mul_ds(factor, unpack_wg(rhs[pivot_col]))));
        }
    }
    var reverse = dimension;
    loop {
        if (reverse == 0u) {
            break;
        }
        let row = reverse - 1u;
        var value = unpack_wg(rhs[row]);
        for (var col = row + 1u; col < dimension; col = col + 1u) {
            value = sub_ds(value, mul_ds(unpack_wg(augmented[row * 8u + col]), unpack_wg(rhs[col])));
        }
        rhs[row] = pack_wg(div_ds(value, unpack_wg(augmented[row * 8u + row])));
        reverse = row;
    }
    return true;
}

fn mix_history_element(element: u32, head: u32, count: u32, success: u32) {
    var mixed = make_ds(previous_mixed_fock[element], rounded(params.simple_damping * latest_error[element]));
    if success != 0u {
        let packed = history_element(element);
        let last = (head + count - 1u) % params.max_vectors;
        let anchor = raw_history[last * params.history_vector_len + packed];
        mixed = make_ds(anchor, 0.0);
        for (var logical = 0u; logical + 1u < count; logical++) {
            let physical = (head + logical) % params.max_vectors;
            let value = raw_history[physical * params.history_vector_len + packed];
            let delta = sub_ds(make_ds(value, 0.0), make_ds(anchor, 0.0));
            let coefficient = gram_history[params.max_vectors * params.max_vectors + logical];
            mixed = add_ds(mixed, mul_ds(coefficient, delta));
        }
    }
    let value = value_ds(mixed);
    previous_mixed_fock[element] = value;
    previous_mixed_fock[previous_low_index(element)] = value_ds(sub_ds(mixed, make_ds(value, 0.0)));
    current_fock[element] = value;
}

// All AO elements use the same solved coefficients. Each group owns a disjoint range.
@compute @workgroup_size(256)
fn resident_fock_diis_mix_main(@builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
    let i = (group.x + group.y * 65535u) * 256u + lane;
    if i >= params.vector_len { return; }
    if state.cycle == 1u {
        previous_mixed_fock[i] = current_fock[i];
        previous_mixed_fock[previous_low_index(i)] = 0.0;
        latest_error[i] = 0.0;
        latest_error[latest_low_index(i)] = 0.0;
    } else if state.cycle < params.start_cycle {
        let mixed = add_ds(make_ds(previous_mixed_fock[i], previous_mixed_fock[previous_low_index(i)]),
            mul_scalar(make_ds(latest_error[i], latest_error[latest_low_index(i)]), params.simple_damping));
        let value = value_ds(mixed);
        previous_mixed_fock[i] = value;
        previous_mixed_fock[previous_low_index(i)] = value_ds(sub_ds(mixed, make_ds(value, 0.0)));
        current_fock[i] = value;
    } else {
        mix_history_element(i, state.head, state.history_len, select(0u, 1u, state.flags == 0u));
    }
}
