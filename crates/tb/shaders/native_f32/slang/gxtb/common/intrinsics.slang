// SPDX-License-Identifier: LGPL-3.0-or-later
// WGSL synchronizes on both sides of the read. Other targets need the first
// barrier before argument evaluation. Slang copies array elements passed by reference.
void before_uniform_load()
{
    __target_switch
    {
    case wgsl:
        return;
    default:
        GroupMemoryBarrierWithGroupSync();
    }
}

// Call after a workgroup barrier or before_uniform_load().
T uniform_load<T>(T value)
{
    __target_switch
    {
    case wgsl:
        __intrinsic_asm "workgroupUniformLoad(&$0)";
    default:
        GroupMemoryBarrierWithGroupSync();
        return value;
    }
}

// Only the storage buffer needs synchronization. Slang also emits a
// texture barrier for DeviceMemoryBarrierWithGroupSync on WGSL.
void storage_barrier()
{
    __target_switch
    {
    case wgsl:
        __intrinsic_asm "storageBarrier()";
    default:
        DeviceMemoryBarrierWithGroupSync();
    }
}

// Slang 2026.13 expands rsqrt to a division and a square root.
float inverse_sqrt(float value)
{
    __target_switch
    {
    case wgsl:
        __intrinsic_asm "inverseSqrt";
    default:
        return rsqrt(value);
    }
}
