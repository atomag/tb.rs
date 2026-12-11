// SPDX-License-Identifier: LGPL-3.0-or-later
// Protected high/low f32 accumulation. A caller-owned runtime-zero
// word forms an integer observation boundary after each arithmetic operation.
// This prevents legal WGSL reassociation from erasing the low component.
// Keep the zero word in a uniform/table; a literal zero would fold away.
struct D4Sum4 { hi:vec4<f32>, lo:vec4<f32>, };
fn d4_round4(value:vec4<f32>,zero:u32)->vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(value)^vec4<u32>(zero));
}
fn d4_accumulate4(a:D4Sum4,value:vec4<f32>,zero:u32)->D4Sum4 {
    // Neumaier accumulation: magnitude-ordered FastTwoSum plus a low sum.
    // This avoids normalizing all eight response vectors at every pair/triple.
    let b=d4_round4(value,zero);
    let s=d4_round4(a.hi+b,zero);
    let order=abs(a.hi)>=abs(b);
    let large=select(b,a.hi,order);let small=select(a.hi,b,order);
    let residual=d4_round4(d4_round4(large-s,zero)+small,zero);
    return D4Sum4(s,d4_round4(a.lo+residual,zero));
}
