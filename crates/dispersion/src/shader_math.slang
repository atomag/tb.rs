// SPDX-License-Identifier: LGPL-3.0-or-later
// Slang 2026.13 expands rsqrt into a division and a square root for WGSL.
// Keep the original inverseSqrt operation to preserve its rounding behavior.
float inverse_sqrt(float x)
{
    __target_switch
    {
    case wgsl:
        __intrinsic_asm "inverseSqrt";
    default:
        return rsqrt(x);
    }
}
