float2 psum(float a, float b)
{
    let high = pround(a + b);
    let back = pround(high - a);
    return float2(high, pround(pround(a - pround(high - back)) + pround(b - back)));
}

float2 padd(float2 a, float2 b)
{
    let s = psum(a.x, b.x);
    return psum(s.x, pround(pround(s.y + a.y) + b.y));
}

float2 pmul(float2 a, float2 b)
{
    let high = pround(a.x * b.x);
    let low = pround(pround(fma(a.x, b.x, -high) + a.x * b.y) + a.y * b.x);
    return psum(high, low);
}

float2 pinv(float2 a)
{
    let high = pround(1.0 / a.x);
    let error = padd(float2(1.0, 0.0), -pmul(a, float2(high, 0.0)));
    return psum(high, pround((error.x + error.y) * high));
}

float2 psqrt(float2 a)
{
    let high = pround(sqrt(a.x));
    return psum(high, pround((fma(-high, high, a.x) + a.y) / (2.0 * high)));
}

float2 ppow(float2 a, uint n)
{
    var value = float2(1.0, 0.0);
    for (var k = 0u; k < n; k += 1u)
    {
        value = pmul(value, a);
    }
    return value;
}
