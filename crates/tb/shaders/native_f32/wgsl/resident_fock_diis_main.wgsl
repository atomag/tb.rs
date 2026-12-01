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

var<workgroup> reduction: array<CompensatedF32, 256>;
var<workgroup> augmented: array<CompensatedF32, 64>;
var<workgroup> rhs: array<CompensatedF32, 8>;
var<workgroup> one_based_cycle_shared: u32;
var<workgroup> history_len_shared: u32;
var<workgroup> history_head_shared: u32;
var<workgroup> history_destination_shared: u32;
var<workgroup> commit_history_shared: u32;
var<workgroup> solve_ok_shared: u32;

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

@compute @workgroup_size(256)
fn resident_fock_diis_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    if (lane == 0u) {
        one_based_cycle_shared = state.cycle + 1u;
        history_len_shared = state.history_len;
        history_head_shared = state.head;
        history_destination_shared = 0u;
        commit_history_shared = 0u;
        solve_ok_shared = 1u;
        state.flags = 0u;
        for (var i = 0u; i < 7u; i = i + 1u) {
            coefficients[i] = 0.0;
        }
        if (one_based_cycle_shared >= params.first_history_cycle) {
            commit_history_shared = 1u;
            if (history_len_shared < params.max_vectors) {
                history_destination_shared =
                    (history_head_shared + history_len_shared) % params.max_vectors;
                history_len_shared = history_len_shared + 1u;
            } else {
                history_destination_shared = history_head_shared;
                history_head_shared = (history_head_shared + 1u) % params.max_vectors;
            }
            state.history_len = history_len_shared;
            state.head = history_head_shared;
        }
    }
    workgroupBarrier();

    let cycle = workgroupUniformLoad(&one_based_cycle_shared);
    let history_len = workgroupUniformLoad(&history_len_shared);
    let history_head = workgroupUniformLoad(&history_head_shared);
    let history_destination = workgroupUniformLoad(&history_destination_shared);
    if (cycle == 1u) {
        var index = lane;
        loop {
            if (index >= params.vector_len || params.vector_len > 256u) {
                break;
            }
            let value = current_fock[index];
            previous_mixed_fock[index] = value;
            previous_mixed_fock[previous_low_index(index)] = 0.0;
            latest_error[index] = 0.0;
            latest_error[latest_low_index(index)] = 0.0;
            index = index + 256u;
        }
        reduction[lane] = make_ds(0.0, 0.0);
        workgroupBarrier();
        if (lane == 0u) {
            state.error_rmsd = 0.0;
            state.cycle = one_based_cycle_shared;
        }
        return;
    }

    var local_error_square = make_ds(0.0, 0.0);
    var element = lane;
    loop {
        if (element >= params.vector_len) {
            break;
        }
        let error = sub_ds(
            make_ds(current_fock[element], 0.0),
            make_ds(
                previous_mixed_fock[element],
                previous_mixed_fock[previous_low_index(element)],
            ),
        );
        latest_error[element] = error.hi;
        latest_error[latest_low_index(element)] = error.lo;
        local_error_square = add_ds(local_error_square, mul_ds(error, error));
        if (commit_history_shared != 0u && owns_history_element(element)) {
            let history_offset = history_destination_shared * params.history_vector_len + history_element(element);
            raw_history[history_offset] = current_fock[element];
            error_history[history_offset] = error.hi;
            error_history[history_low_index(history_offset)] = error.lo;
        }
        element = element + 256u;
    }
    reduction[lane] = local_error_square;
    storageBarrier();
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            reduction[lane] = add_ds(reduction[lane], reduction[lane + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        state.error_rmsd = sqrt(max(0.0, value_ds(reduction[0])) / f32(params.vector_len));
        if commit_history_shared != 0u {
            // The norm and Gram diagonal use the same compensated reduction.
            gram_history[history_destination * params.max_vectors + history_destination] = reduction[0];
        }
    }
    workgroupBarrier();

    if (cycle < params.start_cycle) {
        element = lane;
        loop {
            if (element >= params.vector_len || params.vector_len > 256u) {
                break;
            }
            let mixed = add_ds(
                make_ds(
                    previous_mixed_fock[element],
                    previous_mixed_fock[previous_low_index(element)],
                ),
                mul_scalar(
                    make_ds(latest_error[element], latest_error[latest_low_index(element)]),
                    params.simple_damping,
                ),
            );
            let mixed_value = value_ds(mixed);
            let mixed_low = value_ds(sub_ds(mixed, make_ds(mixed_value, 0.0)));
            previous_mixed_fock[element] = mixed_value;
            previous_mixed_fock[previous_low_index(element)] = mixed_low;
            current_fock[element] = mixed_value;
            element = element + 256u;
        }
        if (lane == 0u) {
            state.cycle = one_based_cycle_shared;
        }
        return;
    }

    // One compensated dot uses all lanes instead of serializing an AO-square
    // scan in one lane. The Gram matrix is symmetric; retain each pair once.
    for (var logical_i = 0u; logical_i < history_len; logical_i += 1u) {
        let physical_i = (history_head + logical_i) % params.max_vectors;
        for (var logical_j = logical_i; logical_j < history_len; logical_j += 1u) {
            let physical_j = (history_head + logical_j) % params.max_vectors;
            let gram_index = physical_i * params.max_vectors + physical_j;
            // A cycle-one history slot has no residual write. Read its stored
            // error during startup, including after a history reset.
            let startup_slot = params.first_history_cycle == 1u && physical_i == 0u;
            if ((physical_i != physical_j || startup_slot) && (cycle <= max(params.start_cycle, 2u)
                || physical_i == history_destination
                || physical_j == history_destination)) {
                var sum = make_ds(0.0, 0.0);
                for (var k = lane; k < params.vector_len; k += 256u) {
                    let packed_k = history_element(k);
                    let i_index = physical_i * params.history_vector_len + packed_k;
                    let j_index = physical_j * params.history_vector_len + packed_k;
                    sum = add_ds(sum, mul_ds(
                        make_ds(error_history[i_index], error_history[history_low_index(i_index)]),
                        make_ds(error_history[j_index], error_history[history_low_index(j_index)]),
                    ));
                }
                reduction[lane] = sum;
                workgroupBarrier();
                for (var step = 128u; step > 0u; step /= 2u) {
                    if lane < step {
                        reduction[lane] = add_ds(reduction[lane], reduction[lane + step]);
                    }
                    workgroupBarrier();
                }
                if lane == 0u {
                    gram_history[gram_index] = reduction[0];
                    gram_history[physical_j * params.max_vectors + physical_i] = reduction[0];
                    augmented[logical_i * 8u + logical_j] = reduction[0];
                    augmented[logical_j * 8u + logical_i] = reduction[0];
                }
                workgroupBarrier();
            } else if lane == 0u {
                let sum = gram_history[gram_index];
                augmented[logical_i * 8u + logical_j] = sum;
                augmented[logical_j * 8u + logical_i] = sum;
            }
        }
    }
    workgroupBarrier();

    if (lane == 0u) {
        let dimension = history_len_shared + 1u;
        for (var row = 0u; row < 8u; row = row + 1u) {
            rhs[row] = make_ds(0.0, 0.0);
            for (var col = 0u; col < 8u; col = col + 1u) {
                if (row >= history_len_shared || col >= history_len_shared) {
                    augmented[row * 8u + col] = make_ds(0.0, 0.0);
                }
            }
        }
        for (var i = 0u; i < history_len_shared; i = i + 1u) {
            augmented[i * 8u + history_len_shared] = make_ds(1.0, 0.0);
            augmented[history_len_shared * 8u + i] = make_ds(1.0, 0.0);
        }
        rhs[history_len_shared] = make_ds(1.0, 0.0);

        for (var pivot_col = 0u; pivot_col < dimension; pivot_col = pivot_col + 1u) {
            var pivot_row = pivot_col;
            var pivot_abs = abs(value_ds(augmented[pivot_col * 8u + pivot_col]));
            for (var candidate = pivot_col + 1u; candidate < dimension; candidate = candidate + 1u) {
                let candidate_abs = abs(value_ds(augmented[candidate * 8u + pivot_col]));
                if (candidate_abs > pivot_abs) {
                    pivot_abs = candidate_abs;
                    pivot_row = candidate;
                }
            }
            if (!(pivot_abs > 1.0e-30)) {
                solve_ok_shared = 0u;
                state.flags = 1u;
                break;
            }
            if (pivot_row != pivot_col) {
                for (var col = 0u; col < dimension; col = col + 1u) {
                    let first = pivot_col * 8u + col;
                    let second = pivot_row * 8u + col;
                    let temporary = augmented[first];
                    augmented[first] = augmented[second];
                    augmented[second] = temporary;
                }
                let rhs_temporary = rhs[pivot_col];
                rhs[pivot_col] = rhs[pivot_row];
                rhs[pivot_row] = rhs_temporary;
            }
            let diagonal = augmented[pivot_col * 8u + pivot_col];
            for (var row = pivot_col + 1u; row < dimension; row = row + 1u) {
                let factor = div_ds(augmented[row * 8u + pivot_col], diagonal);
                augmented[row * 8u + pivot_col] = make_ds(0.0, 0.0);
                for (var col = pivot_col + 1u; col < dimension; col = col + 1u) {
                    augmented[row * 8u + col] = sub_ds(
                        augmented[row * 8u + col],
                        mul_ds(factor, augmented[pivot_col * 8u + col]),
                    );
                }
                rhs[row] = sub_ds(rhs[row], mul_ds(factor, rhs[pivot_col]));
            }
        }

        if (solve_ok_shared != 0u) {
            var reverse = dimension;
            loop {
                if (reverse == 0u) {
                    break;
                }
                let row = reverse - 1u;
                var value = rhs[row];
                for (var col = row + 1u; col < dimension; col = col + 1u) {
                    value = sub_ds(value, mul_ds(augmented[row * 8u + col], rhs[col]));
                }
                rhs[row] = div_ds(value, augmented[row * 8u + row]);
                reverse = row;
            }
            for (var i = 0u; i < history_len_shared; i = i + 1u) {
                gram_history[params.max_vectors * params.max_vectors + i] = rhs[i];
                coefficients[i] = value_ds(rhs[i]);
            }
        }
    }
    workgroupBarrier();

    storageBarrier();
    if params.vector_len <= 256u && lane < params.vector_len {
        mix_history_element(lane, history_head_shared, history_len_shared, solve_ok_shared);
    }
    if lane == 0u { state.cycle = cycle; }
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
