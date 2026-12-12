// WGSL permits unfused multiply-add. Split both significands into 12-bit
// parts as in gxtb_eeqbc_sparse. Each caller supplies its opaque rounding mask.
float field_product_error(float2 a, float2 b, float high)
{
    let ah = asfloat((asuint(a.x) + 0x800u) & 0xfffff000u);
    let bh = asfloat((asuint(b.x) + 0x800u) & 0xfffff000u);
    let al = rounded(a.x - ah);
    let bl = rounded(b.x - bh);
    let e = rounded(rounded(rounded(ah * bh) - high) + rounded(ah * bl));
    let low = rounded(rounded(e + rounded(al * bh)) + rounded(al * bl));
    return rounded(rounded(low + rounded(a.x * b.y)) + rounded(a.y * b.x));
}
