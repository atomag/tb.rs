// SPDX-License-Identifier: LGPL-3.0-or-later
// Protected high/low f32 accumulation. A caller-owned runtime-zero
// word forms an integer observation boundary after each arithmetic operation.
// This prevents legal WGSL reassociation from erasing the low component.
// Keep the zero word in a uniform/table; a literal zero would fold away.
struct D4Sum4
{
    float4 hi;
    float4 lo;
};

float4 d4_round4(float4 value, uint zero)
{
    return asfloat(asuint(value) ^ uint4(zero));
}

D4Sum4 d4_accumulate4(D4Sum4 a, float4 value, uint zero)
{
    // Neumaier accumulation: magnitude-ordered FastTwoSum plus a low sum.
    // This avoids normalizing all eight response vectors at every pair/triple.
    let b = d4_round4(value, zero);
    let s = d4_round4(a.hi + b, zero);
    let order = abs(a.hi) >= abs(b);
    let large = select(order, a.hi, b);
    let small = select(order, b, a.hi);
    let residual = d4_round4(d4_round4(large - s, zero) + small, zero);
    return D4Sum4(s, d4_round4(a.lo + residual, zero));
}
