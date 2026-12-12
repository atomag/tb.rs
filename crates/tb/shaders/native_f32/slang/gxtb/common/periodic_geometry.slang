typedef float3 Displacement[2];

float3 periodic_round(float3 v)
{
    return asfloat(asuint(v) ^ uint3(asuint(periodic_data[0].z)));
}

Displacement periodic_difference(float3 a, float3 b)
{
    let high = periodic_round(a - b);
    let back = periodic_round(a - high);
    let low = periodic_round(periodic_round(a - periodic_round(high + back)) + periodic_round(back - b));
    return Displacement(high, low);
}

Displacement periodic_displacement(uint row_atom, uint col_atom, uint image)
{
    let nat = uint(periodic_data[0].x);
    let row = 1u + nat + 2u * row_atom;
    let col = 1u + nat + 2u * col_atom;
    let translation = 1u + 3u * nat + 2u * image;
    let delta = periodic_difference(periodic_data[col].xyz, periodic_data[row].xyz);
    let shifted = periodic_difference(delta[0], periodic_data[translation].xyz);
    let low = delta[1] + shifted[1] + periodic_data[col + 1u].xyz - periodic_data[row + 1u].xyz -
              periodic_data[translation + 1u].xyz;
    return Displacement(shifted[0], low);
}
