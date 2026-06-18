#!/usr/bin/env python3
"""Tests for the g-xTB get_kfock call-slice extractor."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "extract_gxtb_get_kfock_slices.py"


def load_module():
    spec = importlib.util.spec_from_file_location("extract_gxtb_get_kfock_slices", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GET_KFOCK_FIXTURE = """
sym.tblite_exchange_fock_mp_onsite_fx_symv(a, b, c, d, e, f);

*(int64_t **)((int64_t)piVar31 + -0x10) = &iStack_920;
sym.tblite_exchange_fock_mp_shell_hadamard_add
          (iVar47 + 0x4c, iVar47 + 0xa0, iVar47 + 0x130, iStack_d0 + 0x140, (int64_t)&var_760h, 0x805c788);
*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x350;
*(int64_t **)((int64_t)piVar31 + -0x28) = &var_760h;
*(code **)((int64_t)piVar31 + -0x20) = obj.__NLITPACK_2.0.3.a;
*(int64_t **)((int64_t)piVar31 + -0x18) = &iStack_920;
sym.tblite_exchange_fock_mp_atom_hadamard_add(iVar53, iVar36, iVar47 + 0x58, iVar47 + 0xa0, iVar47 + 0xe8, iVar47 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x1a0;
*(code **)((int64_t)piVar31 + -0x20) = obj.__NLITPACK_0.0.3.a;
*(code **)((int64_t)piVar31 + -0x10) = obj.__NLITPACK_3.0.3.a;
sym.tblite_exchange_fock_mp_onsite_fx_hadamard_add(iVar53, iVar36, iVar47 + 0x58, iVar47 + 0xa0, iVar47 + 0xe8, iVar47 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x20) = iStack_d0 + 0x290;
*(code **)((int64_t)piVar31 + -0x10) = obj.__NLITPACK_4.0.3.a;
sym.tblite_exchange_fock_mp_onsite_ri_hadamard_add(iVar53, iVar36, iVar47 + 0x58, iVar47 + 0xa0, iVar47 + 0xe8, iVar47 + 0x130);









































*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x1a0;
*(int64_t **)((int64_t)piVar31 + -0x28) = &iStack_bc0;
sym.tblite_exchange_fock_mp_onsite_fx_hadamard_add
          (iVar47, iVar36, iVar23 + 0x58, iVar23 + 0xa0, iVar23 + 0xe8, iVar23 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x20) = iVar55 + 0x290;
*(int64_t **)((int64_t)piVar31 + -0x18) = &iStack_b60;
sym.tblite_exchange_fock_mp_onsite_ri_hadamard_add(iVar28, iVar43, iVar46, iVar49, iVar42, iVar27);
sym.tblite_exchange_fock_mp_shell_hadamard_add
          (iVar23 + 0x4c, iVar23 + 0xa0, iVar23 + 0x130, iVar55 + 0x140, (int64_t)&iStack_b00, 0x805c788);
uStack_e8 = *(uint64_t *)(iVar55 + 0x3f8);
iVar49 = *(int64_t *)(iVar55 + 0x420) * *(int64_t *)(iVar55 + 0x418);
iVar47 = *(int64_t *)(iVar55 + 0x418) * iVar52 + *(int64_t *)(iVar55 + 0x3b0);
iVar53 = iVar47 - iVar49;
auVar84._0_8_ = _intel_fast_memcpy(iVar47, iStack_920, iStack_118);
auVar85._0_8_ = _intel_fast_memset(iStack_920, 0, iStack_100);









































sym.tblite_exchange_fock_mp_shell_hadamard_add
          (iVar53 + 0x4c, iVar53 + 0xa0, iVar53 + 0x130, iStack_d0 + 0x140, (int64_t)&iStack_aa0, 0x805c788);
*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x1a0;
sym.tblite_exchange_fock_mp_onsite_fx_hadamard_add
          (iVar23, iVar36, iVar53 + 0x58, iVar53 + 0xa0, iVar53 + 0xe8, iVar53 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x20) = iStack_d0 + 0x290;
sym.tblite_exchange_fock_mp_onsite_ri_hadamard_add(iVar47, iVar36, iVar49, iVar42, iVar23, iVar43);
"""


GET_GONS_FIXTURE = """
sym.tblite_exchange_fock_mp_get_gons_.a(..., int64_t arg_10h, int64_t arg_18h, int64_t arg_20h, int64_t arg_28h)
{
    *(undefined8 *)(arg_10h + uVar12 * 8) = 0;
    *(undefined8 *)(arg_18h + uVar12 * 8) = 0;
    *(undefined8 *)(arg_20h + uVar12 * 8) = 0;
    *(undefined8 *)(arg_28h + uVar12 * 8) = 0;
    fcn.0804d862(&uStack_3d0, &arg_10h, &arg_18h, &arg_20h, &arg_28h,
                 &var_3e8h, &var_400h, &var_3e0h, &var_3d8h);
}
"""

GET_GONS_WORKER_FIXTURE = """
void fcn.0804d862(int64_t arg1, int64_t arg3, int64_t arg4, int64_t arg5, int64_t arg6,
                  int64_t arg_10h, int64_t arg_18h, int64_t arg_20h, int64_t arg_28h)
{
    piVar52 = *(int64_t **)arg_28h;
    piVar4 = *(int32_t **)arg_10h;
    puVar51 = *(uint64_t **)arg_18h;
    piVar11 = *(int64_t **)arg_20h;
    auVar43 = vmulsd_avx(auVar40, ZEXT816(0x3fe0000000000000));
    auVar20 = vmulsd_avx(auVar40, ZEXT816(0xbfe0000000000000));
    auVar45._0_8_ = *(uint64_t *)(var_100h + var_c8h * (int32_t)uVar27);
    if (var_98h != 0) {
        auVar45._8_8_ = 0;
    }
    vmulsd_avx(auVar45, auVar43);
    auVar49._0_8_ = *(uint64_t *)(var_f8h + var_d0h * (int32_t)uVar27);
    vmulsd_avx(auVar45, auVar49);
}
"""

GET_GONS_WORKER_ASM_FIXTURE = """
│ ╎╎╎╎╎╎╎   0x0804e24e      vmovsd xmm13, qword [rdx + rsi]
│ ╎╎╎╎╎╎╎   0x0804e253      vmulsd xmm19, xmm13, qword [rdi + r8]
│ ╎╎╎╎╎╎╎   0x0804e25a      vmulsd xmm15, xmm2, xmm13
│ ╎╎╎╎╎╎╎   0x0804e298      vmovsd xmm16, qword [r11 + r12]
│ ╎╎╎╎╎╎╎   0x0804e2a7      vmulsd xmm17, xmm15, xmm16
│ ╎╎╎╎╎╎╎   0x0804e2ad      vmulsd xmm14, xmm12, xmm16
│ ╎╎╎╎╎╎╎   0x0804e2b3      vxorpd xmm18, xmm17, xmmword [0x0805cf80]
│ ╎╎╎╎╎╎╎   0x0804e2bd      vfnmadd213sd xmm19, xmm14, xmm14
│ ╎╎╎╎╎╎╎   0x0804e2c3      vaddsd xmm15, xmm18, xmm18
│ ╎╎╎╎╎╎╎   0x0804e2d1      vmovsd qword [r15 + rdx], xmm19
│ ╎╎╎╎╎╎╎   0x0804e2d8      vmovsd qword [r8 + r9], xmm15
│ ╎╎╎╎╎╎╎   0x0804e2de      test  ebx, ebx
│ ────────< 0x0804e2e0      jle   0x804e343
│ ╎╎╎╎╎╎╎   0x0804e2e2      vxorpd xmm13, xmm13, xmm13
│ ╎╎╎╎╎╎╎   0x0804e2e7      lea   edx, [rbx*4 + 2]
│ ╎╎╎╎╎╎╎   0x0804e2ee      vcvtsi2sd xmm13, xmm13, edx
│ ╎╎╎╎╎╎╎   0x0804e2f2      vdivsd xmm14, xmm11, xmm13
│ ╎╎╎╎╎╎╎   0x0804e31b      vmulsd xmm16, xmm19, xmm14
│ ╎╎╎╎╎╎╎   0x0804e321      vmulsd xmm15, xmm14, xmm15
│ ╎╎╎╎╎╎╎   0x0804e326      vmovsd qword [rsi + rdi], xmm16
│ ╎╎╎╎╎╎╎   0x0804e33d      vmovsd qword [rax + r10], xmm15
"""

GET_KFOCK_OUTLINED_WORKER_ASM_FIXTURE = """
 1bc5638: 62 f2 e5 00 b9 f7             vfmadd231sd %xmm7, %xmm19, %xmm6 # xmm6 = (xmm19 * xmm7) + xmm6
 1bc563e: 62 d2 fd 00 bd ec             vfnmadd231sd %xmm12, %xmm16, %xmm5 # xmm5 = -(xmm16 * xmm12) + xmm5
 1bc5a10: 62 c1 f7 08 59 04 f3          vmulsd (%r11,%rsi,8), %xmm1, %xmm16
 1bc5a17: 62 c1 ff 08 59 0c f4          vmulsd (%r12,%rsi,8), %xmm0, %xmm17
 1bc5a3f: 62 a2 bd 08 a9 c8             vfmadd213sd %xmm16, %xmm8, %xmm17 # xmm17 = (xmm8 * xmm17) + xmm16
 1bc5a4b: 62 d2 f5 00 bd ec             vfnmadd231sd %xmm12, %xmm17, %xmm5 # xmm5 = -(xmm17 * xmm12) + xmm5
 1bc64c2: 4c 8b b5 b0 f5 ff ff          movq -0xa50(%rbp), %r14
 1bc64d7: 4c 8b 8d c8 f5 ff ff          movq -0xa38(%rbp), %r9
 1bc64de: 48 8b bd f8 f5 ff ff          movq -0xa08(%rbp), %rdi
 1bc64e5: 4c 8b 85 d0 f5 ff ff          movq -0xa30(%rbp), %r8
 1bc64ec: 48 8b 8d 00 f6 ff ff          movq -0xa00(%rbp), %rcx
 1bc64f3: c4 c1 53 59 01                vmulsd (%r9), %xmm5, %xmm0
 1bc64f8: 48 3b cf                      cmpq   %rdi, %rcx
 1bc64fb: 75 1e                         jne    0x1bc651b
 1bc64fd: 48 8b b5 a0 f5 ff ff          movq -0xa60(%rbp), %rsi
 1bc6504: c4 c1 7b 58 44 c8 08          vaddsd 0x8(%r8,%rcx,8), %xmm0, %xmm0
 1bc650b: c4 e2 c9 b9 44 ce 08          vfmadd231sd 0x8(%rsi,%rcx,8), %xmm6, %xmm0
 1bc6512: c4 c1 7b 11 44 c8 08          vmovsd %xmm0, 0x8(%r8,%rcx,8)
 1bc651b: 48 8b b5 a8 f5 ff ff          movq   -0xa58(%rbp), %rsi
 1bc6526: c4 c1 7b 58 44 c8 08          vaddsd 0x8(%r8,%rcx,8), %xmm0, %xmm0
 1bc652d: c4 c1 7b 11 44 c8 08          vmovsd %xmm0, 0x8(%r8,%rcx,8)
 1bc6534: c4 a1 7b 10 4c 16 08          vmovsd 0x8(%rsi,%r10), %xmm1
 1bc653b: c4 c2 f1 a9 2e                vfmadd213sd (%r14), %xmm1, %xmm5
 1bc6540: c4 c1 7b 11 2e                vmovsd %xmm5, (%r14)
"""

GET_KFOCK_OUTLINED_WORKER_SOURCE_BASE_ASM_FIXTURE = """
 1bc54b9: 48 8b 85 98 f6 ff ff          movq -0x968(%rbp), %rax
 1bc5543: 4c 8b 85 f8 f6 ff ff          movq -0x908(%rbp), %r8
 1bc5551: 48 8b bd 00 f7 ff ff          movq -0x900(%rbp), %rdi
 1bc5558: c4 81 7b 10 14 e8             vmovsd (%r8,%r13,8), %xmm2
 1bc5564: 4c 8b bd e0 f6 ff ff          movq -0x920(%rbp), %r15
 1bc556f: 4c 8b 8d d8 f6 ff ff          movq -0x928(%rbp), %r9
 1bc5579: 48 8b b5 f0 f6 ff ff          movq -0x910(%rbp), %rsi
 1bc5583: c4 21 13 59 3c e8             vmulsd (%rax,%r13,8), %xmm13, %xmm15
 1bc5589: 4e 8d 34 ef                   leaq (%rdi,%r13,8), %r14
 1bc558d: c4 a1 13 59 1c ee             vmulsd (%rsi,%r13,8), %xmm13, %xmm3
 1bc5595: 4b 8d 3c 1f                   leaq (%r15,%r11), %rdi
 1bc5599: 4f 8d 3c 11                   leaq (%r9,%r10), %r15
 1bc559d: 4c 8b 8d d0 f6 ff ff          movq -0x930(%rbp), %r9
 1bc55a4: 4d 03 cc                      addq %r12, %r9
 1bc55cc: 4c 89 f2                      movq %r14, %rdx
 1bc55cf: 4c 8b 95 50 f6 ff ff          movq -0x9b0(%rbp), %r10
 1bc55d6: 4c 8b 9d 38 f6 ff ff          movq -0x9c8(%rbp), %r11
 1bc55dd: 4c 8b a5 30 f6 ff ff          movq -0x9d0(%rbp), %r12
 1bc55f0: c4 c1 7b 10 04 f1             vmovsd (%r9,%rsi,8), %xmm0
 1bc55f6: 62 e1 ff 08 59 54 f7 01       vmulsd 0x8(%rdi,%rsi,8), %xmm0, %xmm18
 1bc55fe: 62 c1 ef 08 59 04 f4          vmulsd (%r12,%rsi,8), %xmm2, %xmm16
 1bc5605: c4 c1 7b 10 0c f3             vmovsd (%r11,%rsi,8), %xmm1
 1bc5624: c4 c2 81 b9 0c f2             vfmadd231sd (%r10,%rsi,8), %xmm15, %xmm1
 1bc562a: 62 c2 ed 00 99 5c f7 01       vfmadd132sd 0x8(%r15,%rsi,8), %xmm18, %xmm19
 1bc5964: 4c 8b b5 f8 f6 ff ff          movq -0x908(%rbp), %r14
 1bc5972: 48 8b b5 f0 f6 ff ff          movq -0x910(%rbp), %rsi
 1bc5979: c4 81 7b 10 04 ee             vmovsd (%r14,%r13,8), %xmm0
 1bc5985: 4c 8b 8d 00 f7 ff ff          movq -0x900(%rbp), %r9
 1bc5990: 48 8b bd e0 f6 ff ff          movq -0x920(%rbp), %rdi
 1bc599a: 4c 8b bd d0 f6 ff ff          movq -0x930(%rbp), %r15
 1bc59a4: c4 a1 13 59 0c ee             vmulsd (%rsi,%r13,8), %xmm13, %xmm1
 1bc59aa: 4f 8d 04 e9                   leaq (%r9,%r13,8), %r8
 1bc59ae: c4 a1 13 59 14 e8             vmulsd (%rax,%r13,8), %xmm13, %xmm2
 1bc59b6: 4e 8d 0c 1f                   leaq (%rdi,%r11), %r9
 1bc59ba: 4b 8d 3c 27                   leaq (%r15,%r12), %rdi
 1bc59ce: 4d 89 c7                      movq %r8, %r15
 1bc59e6: 4c 8b 95 50 f6 ff ff          movq -0x9b0(%rbp), %r10
 1bc59ed: 4c 8b 9d 38 f6 ff ff          movq -0x9c8(%rbp), %r11
 1bc59f4: 4c 8b a5 30 f6 ff ff          movq -0x9d0(%rbp), %r12
 1bc5a10: 62 c1 f7 08 59 04 f3          vmulsd (%r11,%rsi,8), %xmm1, %xmm16
 1bc5a17: 62 c1 ff 08 59 0c f4          vmulsd (%r12,%rsi,8), %xmm0, %xmm17
 1bc5a1e: c4 41 7b 10 7c f1 08          vmovsd 0x8(%r9,%rsi,8), %xmm15
 1bc5a25: 62 e2 85 08 b9 04 f7          vfmadd231sd (%rdi,%rsi,8), %xmm15, %xmm16
 1bc5a2c: c4 c1 7b 10 5f 08             vmovsd 0x8(%r15), %xmm3
 1bc5a38: 62 c2 ed 08 b9 04 f2          vfmadd231sd (%r10,%rsi,8), %xmm2, %xmm16
"""

GET_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ASM_FIXTURE = """
 1bc4c13: 4c 8b 53 18                   movq 0x18(%rbx), %r10
 1bc4c17: 4c 89 9d b0 f4 ff ff          movq %r11, -0xb50(%rbp)
 1bc4c1e: 4c 89 95 b8 f4 ff ff          movq %r10, -0xb48(%rbp)
 1bc4c5a: 4c 8b 7b 28                   movq 0x28(%rbx), %r15
 1bc4c79: 4c 89 bd c0 f4 ff ff          movq %r15, -0xb40(%rbp)
 1bc4ecf: 48 8b 95 c0 f4 ff ff          movq -0xb40(%rbp), %rdx
 1bc4ed9: 48 8b bd b0 f4 ff ff          movq -0xb50(%rbp), %rdi
 1bc4ee0: 48 8b 8d b8 f4 ff ff          movq -0xb48(%rbp), %rcx
 1bc4ee7: 48 8b 02                      movq (%rdx), %rax
 1bc4f20: 48 8b 37                      movq (%rdi), %rsi
 1bc4f35: 4c 8b 39                      movq (%rcx), %r15
 1bc4f38: 48 89 b5 70 f4 ff ff          movq %rsi, -0xb90(%rbp)
 1bc4f5b: 48 89 85 60 f4 ff ff          movq %rax, -0xba0(%rbp)
 1bc4f7e: 4c 89 bd 68 f4 ff ff          movq %r15, -0xb98(%rbp)
 1bc52a4: 4c 8b 9d 68 f4 ff ff          movq -0xb98(%rbp), %r11
 1bc52c3: 4c 8b 95 60 f4 ff ff          movq -0xba0(%rbp), %r10
 1bc52d1: 4d 8d 2c f3                   leaq (%r11,%rsi,8), %r13
 1bc52e1: 4d 8d 24 f2                   leaq (%r10,%rsi,8), %r12
 1bc52e5: 4c 89 a5 38 f6 ff ff          movq %r12, -0x9c8(%rbp)
 1bc52ef: 4c 89 ad 50 f6 ff ff          movq %r13, -0x9b0(%rbp)
 1bc5337: 48 8b 95 70 f4 ff ff          movq -0xb90(%rbp), %rdx
 1bc534f: 4c 8d 3c f2                   leaq (%rdx,%rsi,8), %r15
 1bc5353: 4c 89 bd 30 f6 ff ff          movq %r15, -0x9d0(%rbp)
 1bc535a: 48 8d 14 c2                   leaq (%rdx,%rax,8), %rdx
 1bc535e: 48 89 95 f8 f6 ff ff          movq %rdx, -0x908(%rbp)
 1bc5365: 4d 8d 14 c2                   leaq (%r10,%rax,8), %r10
 1bc537b: 4c 89 95 98 f6 ff ff          movq %r10, -0x968(%rbp)
 1bc5382: 4d 8d 1c c3                   leaq (%r11,%rax,8), %r11
 1bc538d: 4c 89 9d f0 f6 ff ff          movq %r11, -0x910(%rbp)
"""

GET_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ASM_FIXTURE = """
 1bc4c3b: 4d 8b 00                      movq (%r8), %r8
 1bc4c6e: 4c 89 85 a0 f4 ff ff          movq %r8, -0xb60(%rbp)
 1bc4c80: 4c 89 b5 98 f4 ff ff          movq %r14, -0xb68(%rbp)
 1bc4c8e: 48 89 85 90 f4 ff ff          movq %rax, -0xb70(%rbp)
 1bc4ca0: 4d 8b 31                      movq (%r9), %r14
 1bc4cfc: 49 8b 4e 68                   movq 0x68(%r14), %rcx
 1bc4d48: 4d 03 16                      addq (%r14), %r10
 1bc4d56: 4c 2b d9                      subq %rcx, %r11
 1bc4d7d: 4d 8b 6e 50                   movq 0x50(%r14), %r13
 1bc4d92: 4c 89 95 d0 f3 ff ff          movq %r10, -0xc30(%rbp)
 1bc4d99: 4c 89 9d d8 f3 ff ff          movq %r11, -0xc28(%rbp)
 1bc4dae: 4c 89 ad 18 f7 ff ff          movq %r13, -0x8e8(%rbp)
 1bc4e1a: 4c 8b b5 a0 f4 ff ff          movq -0xb60(%rbp), %r14
 1bc4e21: 4c 8b 85 98 f4 ff ff          movq -0xb68(%rbp), %r8
 1bc4e56: 4c 8b 8d a8 f4 ff ff          movq -0xb58(%rbp), %r9
 1bc4e5d: 48 8b bd 90 f4 ff ff          movq -0xb70(%rbp), %rdi
 1bc4e98: 4d 8b 11                      movq (%r9), %r10
 1bc4e9b: 49 8b 70 18                   movq 0x18(%r8), %rsi
 1bc4e9f: 4c 8b 4f 50                   movq 0x50(%rdi), %r9
 1bc4ed6: 4c 2b d6                      subq %rsi, %r10
 1bc4f19: 4d 8b be 00 04 00 00          movq 0x400(%r14), %r15
 1bc4f2a: 4c 89 bd 10 f7 ff ff          movq %r15, -0x8f0(%rbp)
 1bc4fb1: 4d 8b 9e 18 04 00 00          movq 0x418(%r14), %r11
 1bc4fc3: 4c 0f af 9d 88 f4 ff ff       imulq -0xb78(%rbp), %r11
 1bc4feb: 4d 03 9e b0 03 00 00          addq 0x3b0(%r14), %r11
 1bc5026: 4d 8b 00                      movq (%r8), %r8
 1bc5030: 49 c1 e0 03                   shlq $0x3, %r8
 1bc504a: 4d 03 d1                      addq %r9, %r10
 1bc5050: 4d 2b d0                      subq %r8, %r10
 1bc505d: 4d 2b dc                      subq %r12, %r11
 1bc506d: 4d 2b dc                      subq %r12, %r11
 1bc5098: 4c 89 9d e8 f3 ff ff          movq %r11, -0xc18(%rbp)
 1bc50a6: 4c 89 95 48 f4 ff ff          movq %r10, -0xbb8(%rbp)
 1bc50c2: 4c 89 8d 20 f7 ff ff          movq %r9, -0x8e0(%rbp)
 1bc5369: 48 8b 95 20 f7 ff ff          movq -0x8e0(%rbp), %rdx
 1bc5373: 4c 0f af fe                   imulq %rsi, %r15
 1bc5377: 48 0f af d0                   imulq %rax, %rdx
 1bc5386: 4c 8b 95 50 f4 ff ff          movq -0xbb0(%rbp), %r10
 1bc5394: 4c 8b 9d 48 f4 ff ff          movq -0xbb8(%rbp), %r11
 1bc53b0: 4d 8d 2c c3                   leaq (%r11,%rax,8), %r13
 1bc53b4: 4d 03 ef                      addq %r15, %r13
 1bc53b7: 4c 89 ad 00 f7 ff ff          movq %r13, -0x900(%rbp)
 1bc53be: 4c 8b ad 18 f7 ff ff          movq -0x8e8(%rbp), %r13
 1bc53c5: 4c 0f af e8                   imulq %rax, %r13
 1bc53ff: 4c 03 ad d0 f3 ff ff          addq -0xc30(%rbp), %r13
 1bc5406: 4d 8d 7c f5 00                leaq (%r13,%rsi,8), %r15
 1bc5419: 49 89 c5                      movq %rax, %r13
 1bc541c: 4c 0f af ad 10 f7 ff ff       imulq -0x8f0(%rbp), %r13
 1bc5440: 4c 89 bd d0 f6 ff ff          movq %r15, -0x930(%rbp)
 1bc5452: 4c 03 ad e8 f3 ff ff          addq -0xc18(%rbp), %r13
 1bc546b: 4d 8d 6c f5 00                leaq (%r13,%rsi,8), %r13
 1bc5470: 4c 89 ad e0 f6 ff ff          movq %r13, -0x920(%rbp)
 1bc5477: 48 8d 34 f2                   leaq (%rdx,%rsi,8), %rsi
 1bc547b: 48 89 b5 d8 f6 ff ff          movq %rsi, -0x928(%rbp)
"""

GET_KFOCK_OUTLINED_WORKER_ENTRY_ASM_FIXTURE = """
 1bc4c0f: 4c 8b 5b 20                   movq 0x20(%rbx), %r11
 1bc4c13: 4c 8b 53 18                   movq 0x18(%rbx), %r10
 1bc4c17: 4c 89 9d b0 f4 ff ff          movq %r11, -0xb50(%rbp)
 1bc4c1e: 4c 89 95 b8 f4 ff ff          movq %r10, -0xb48(%rbp)
 1bc4c25: 4c 8b 5b 30                   movq 0x30(%rbx), %r11
 1bc4c29: 4c 8b 53 38                   movq 0x38(%rbx), %r10
 1bc4c34: 4c 8b 2a                      movq (%rdx), %r13
 1bc4c37: 48 8b 43 10                   movq 0x10(%rbx), %rax
 1bc4c3b: 4d 8b 00                      movq (%r8), %r8
 1bc4c53: 48 89 85 a8 f4 ff ff          movq %rax, -0xb58(%rbp)
 1bc4c5a: 4c 8b 7b 28                   movq 0x28(%rbx), %r15
 1bc4c5e: 4c 8b 73 40                   movq 0x40(%rbx), %r14
 1bc4c62: 4d 63 23                      movslq (%r11), %r12
 1bc4c65: 48 8b 43 48                   movq 0x48(%rbx), %rax
 1bc4c69: c4 c1 7b 10 02                vmovsd (%r10), %xmm0
 1bc4c79: 4c 89 bd c0 f4 ff ff          movq %r15, -0xb40(%rbp)
 1bc4c80: 4c 89 b5 98 f4 ff ff          movq %r14, -0xb68(%rbp)
 1bc4c87: 4c 89 a5 88 f4 ff ff          movq %r12, -0xb78(%rbp)
 1bc4c8e: 48 89 85 90 f4 ff ff          movq %rax, -0xb70(%rbp)
 1bc4c95: c5 fb 11 85 80 f4 ff ff       vmovsd %xmm0, -0xb80(%rbp)
 1bc4c9d: 44 8b 3f                      movl (%rdi), %r15d
 1bc4ca0: 4d 8b 31                      movq (%r9), %r14
 1bc4ca3: 4c 8b 21                      movq (%rcx), %r12
"""

GET_KFOCK_OUTLINED_WORKER_TAIL_SEED_ASM_FIXTURE = """
 1bc5017: 48 89 85 e8 f4 ff ff          movq %rax, -0xb18(%rbp)
 1bc5103: 48 8b 85 e0 f4 ff ff          movq -0xb20(%rbp), %rax
 1bc5121: 4a 8d 14 c8                   leaq (%rax,%r9,8), %rdx
 1bc513e: 48 89 95 d0 f5 ff ff          movq %rdx, -0xa30(%rbp)
 1bc5172: 48 03 b5 e8 f4 ff ff          addq -0xb18(%rbp), %rsi
 1bc5179: 4c 8b 85 d0 f5 ff ff          movq -0xa30(%rbp), %r8
 1bc51f5: 4f 8d 24 1f                   leaq (%r15,%r11), %r12
 1bc51fe: 33 ff                         xorl %edi, %edi
 1bc5207: 4d 8d 78 08                   leaq 0x8(%r8), %r15
 1bc521a: 4c 8d 4c 10 08                leaq 0x8(%rax,%rdx), %r9
 1bc521f: 4c 89 bd b0 f5 ff ff          movq %r15, -0xa50(%rbp)
 1bc5228: 48 89 b5 a0 f5 ff ff          movq %rsi, -0xa60(%rbp)
 1bc5231: 4c 89 a5 a8 f5 ff ff          movq %r12, -0xa58(%rbp)
 1bc53d7: 4c 89 8d c8 f5 ff ff          movq %r9, -0xa38(%rbp)
 1bc53de: 48 89 bd f8 f5 ff ff          movq %rdi, -0xa08(%rbp)
 1bc53e9: 48 89 8d 00 f6 ff ff          movq %rcx, -0xa00(%rbp)
"""

GET_KFOCK_POST_CLUSTER3_WORKER_ASM_FIXTURE = """
 1bc46f1:       movq    0x400(%r14), %rcx
 1bc4716:       movq    0x408(%r14), %rsi
 1bc46fc:       movq    0x418(%r14), %r11
 1bc4703:       movq    0x420(%r14), %rdx
 1bc4739:       movq    0x3f0(%r14), %r8
 1bc472f:       movq    0x3b0(%r14), %r12
 1bc4632:       vmulsd  0x31fd7fe(%rip), %xmm1, %xmm0 # 0x4dc1e38
 1bc463a:       vmulsd  0x31fd7fe(%rip), %xmm1, %xmm2 # 0x4dc1e40
 1bc4646:       vmulsd  0x31fd7fa(%rip), %xmm1, %xmm0 # 0x4dc1e48
 1bc4860:       vmulsd  (%r11,%rsi), %xmm1, %xmm3
 1bc4866:       vmovsd  %xmm3, (%r11,%rsi)
 1bc4910:       vmovsd  0x8(%r9,%r11,8), %xmm3
 1bc4917:       vaddsd  (%r15), %xmm3, %xmm4
 1bc491c:       vmulsd  %xmm4, %xmm0, %xmm5
 1bc4920:       vmovsd  %xmm5, 0x8(%r9,%r11,8)
 1bc492a:       vmovsd  %xmm5, (%r15)
 1bc49ba:       vaddpd  0x8(%r15,%r14,8), %xmm4, %xmm5
 1bc49c1:       vmulpd  %xmm5, %xmm2, %xmm6
 1bc49c5:       vxorpd  0x31fd3e3(%rip), %xmm6, %xmm7 # 0x4dc1db0
 1bc49cd:       vmovupd %xmm7, 0x8(%r15,%r14,8)
 1bc49d4:       vmovsd  %xmm7, (%r13)
 1bc49da:       vmovhpd %xmm7, (%rcx,%r13)
"""

GET_GONS_INDIRECT_ZERO_FIXTURE = """
uVar4 = *(uint64_t *)(arg_10h + 0x60);
uVar5 = *(uint64_t *)(arg_10h + 0x30);
if (0 < (int64_t)uVar4) {
    iVar24 = *(int64_t *)arg_10h;
    *(undefined8 *)(iVar24 + uVar12 * 8) = 0;
}
uVar4 = *(uint64_t *)(arg_18h + 0x48);
uVar5 = *(uint64_t *)(arg_18h + 0x30);
if (0 < (int64_t)uVar4) {
    uVar20 = *(uint64_t *)arg_18h;
    *(undefined8 *)(uVar20 + uVar21 * 8) = 0;
}
uVar4 = *(uint64_t *)(arg_20h + 0x60);
"""

GET_KFOCK_SOURCE_SETUP_FIXTURE = """
tblite_blas_level3_mp_wrap_dsymm_(iVar47, &var_c80h, &var_760h, 0, 0, 0);
*(int64_t *)((int64_t)piVar31 + -0x20) = iStack_d0 + 0x1a0;
*(int64_t **)((int64_t)piVar31 + -0x18) = &iStack_800;
*(int64_t **)((int64_t)piVar31 + -0x10) = &iStack_520;
sym.tblite_exchange_fock_mp_onsite_fx_symv
          (iVar49, iVar23, iVar36 + 0x58, iVar36 + 0xa0, iVar36 + 0xe8, iVar36 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x20) = iStack_d0 + 0x1a0;
*(int64_t **)((int64_t)piVar31 + -0x18) = &iStack_860;
*(int64_t **)((int64_t)piVar31 + -0x10) = &iStack_580;
sym.tblite_exchange_fock_mp_onsite_fx_symv(iVar49, iVar36, iVar23, iVar47, iVar53, iVar43);
*(int64_t *)(iStack_920 + iVar23 + uVar39 * 8) =
    *(uint64_t *)(var_760h + iVar53 + uVar39 * 8) * *(uint64_t *)(iVar42 /* var_4a0h */ + uVar39 * 8);
*(int64_t *)(var_450h + -0x20) = iStack_d0 + 0x1a0;
*(int64_t **)((int64_t)piVar31 + -0x18) = &iStack_8c0;
*(int64_t **)((int64_t)piVar31 + -0x10) = &iStack_5e0;
sym.tblite_exchange_fock_mp_onsite_fx_symv
          (iVar23, iVar36, iVar49 + 0x58, iVar49 + 0xa0, iVar49 + 0xe8, iVar49 + 0x130);
tblite_blas_level3_mp_wrap_dgemm_(&var_760h, iVar36, &iStack_c20, 0, 0, obj.__NLITPACK_0.0.3.a);
auVar10._0_8_ = *(uint64_t *)(iStack_520 + uVar44 * 8);
auVar56 = vmulsd_avx(ZEXT816(0x3fd0000000000000), auVar10);
uStack_c8 = auVar56._0_8_;
iStack_700 = iVar36;
uStack_688 = uStack_730;
*(undefined8 *)((int64_t)piVar31 + -8) = 0x8016255;
tblite_blas_level1_mp_wrap_daxpy_();
auVar11._0_8_ = *(uint64_t *)(iStack_580 + uVar44 * 8);
auVar56 = vmulsd_avx(ZEXT816(0x3fe0000000000000), auVar11);
uStack_c0 = auVar56._0_8_;
iStack_670 = iVar36;
uStack_638 = uVar13;
*(undefined8 *)((int64_t)piVar31 + -8) = 0x801646c;
tblite_blas_level1_mp_wrap_daxpy_(&iStack_670);
*(int64_t **)((int64_t)piVar31 + -0x50) = &var_760h;
*(int64_t **)((int64_t)piVar31 + -0x48) = &iStack_800;
*(int64_t **)((int64_t)piVar31 + -0x40) = &iStack_860;
*(int64_t **)((int64_t)piVar31 + -0x38) = &iStack_8c0;
*(int64_t *)((int64_t)piVar31 + -0x30) = (int64_t)&var_798h + 4;
*(int64_t **)((int64_t)piVar31 + -0x28) = &var_878h;
*(int64_t **)((int64_t)piVar31 + -0x20) = &var_720h;
*(int64_t **)((int64_t)piVar31 + -0x18) = &var_760h;
*(int64_t **)((int64_t)piVar31 + -0x10) = &var_728h;
fcn.08016cf2((int64_t)&var_798h, auVar69._0_8_, (int64_t)&var_4b0h, (int64_t)&var_4b8h,
             (int64_t)&iStack_d0, (int64_t)&var_4a8h);
fcn.0801667b((int64_t)&var_798h, auVar69._0_8_, (int64_t)&var_4b8h,
             (int64_t)&iStack_d0, auVar70._0_8_, (int64_t)&var_798h + 4);
*(int64_t *)((int64_t)piVar31 + -0x10) = (int64_t)&var_798h + 4;
*(undefined8 *)((int64_t)piVar31 + -0x18) = 0x8016542;
__kmpc_fork_call(obj..2.54_2_kmpc_loc_struct_pack.66, 4, fcn.0801667b,
                 &var_4b8h, &iStack_d0, &var_878h);
var_798h._4_4_ = var_798h._4_4_ + 1;
"""


class ExtractGxtbGetKfockSlicesTests(unittest.TestCase):
    def test_extracts_hadamard_clusters_and_gons_worker(self) -> None:
        module = load_module()

        report = module.build_report(GET_KFOCK_FIXTURE, GET_GONS_FIXTURE, GET_GONS_WORKER_FIXTURE)

        self.assertEqual(len(report.hadamard_clusters), 3)
        self.assertEqual(
            report.hadamard_clusters[0].helpers,
            (
                "shell_hadamard_add",
                "atom_hadamard_add",
                "onsite_fx_hadamard_add",
                "onsite_ri_hadamard_add",
            ),
        )
        self.assertIn("0x350", report.hadamard_clusters[0].object_slots)
        self.assertIn("0x1a0", report.hadamard_clusters[0].object_slots)
        self.assertIn("0x290", report.hadamard_clusters[0].object_slots)
        self.assertIn("iStack_920", report.hadamard_clusters[0].stack_descriptors)
        self.assertIn("var_760h", report.hadamard_clusters[0].stack_descriptors)
        self.assertEqual(
            report.hadamard_clusters[0].calls[0].explicit_descriptors,
            ("var_760h",),
        )
        self.assertEqual(
            report.hadamard_clusters[0].calls[0].hidden_stack_args,
            (("-0x10", "&iStack_920"),),
        )
        self.assertEqual(
            report.hadamard_clusters[0].calls[0].object_expression,
            "iVar47 + 0x4c",
        )
        self.assertEqual(
            [
                (role.cluster, role.source_expression, role.object_slot)
                for role in report.shell_scale_arg4_roles
            ],
            [
                ("cluster1", "iStack_d0 + 0x140", "ShellPairScaleDescriptor"),
                ("cluster2", "iVar55 + 0x140", "ShellPairScaleDescriptor"),
                ("cluster3", "iStack_d0 + 0x140", "ShellPairScaleDescriptor"),
            ],
        )
        self.assertIn(
            ("-0x30", "iStack_d0 + 0x350"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertEqual(
            report.hadamard_clusters[0].calls[1].object_expression,
            "iStack_d0 + 0x350",
        )
        self.assertIn(
            ("-0x28", "&var_760h"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertIn(
            ("-0x20", "obj.__NLITPACK_2.0.3.a"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertIn(
            ("-0x18", "&iStack_920"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertIn(
            ("-0x10", "obj.__NLITPACK_3.0.3.a"),
            report.hadamard_clusters[0].calls[2].hidden_stack_args,
        )
        self.assertEqual(
            report.hadamard_clusters[0].calls[2].object_expression,
            "iStack_d0 + 0x1a0",
        )
        self.assertIn(
            ("-0x20", "iStack_d0 + 0x290"),
            report.hadamard_clusters[0].calls[3].hidden_stack_args,
        )
        self.assertEqual(
            report.hadamard_clusters[0].calls[3].object_expression,
            "iStack_d0 + 0x290",
        )
        self.assertEqual(
            [
                call.object_expression
                for call in report.hadamard_clusters[1].calls
            ],
            ["iStack_d0 + 0x1a0", "iVar55 + 0x290", "iVar23 + 0x4c"],
        )
        self.assertEqual(
            [
                call.object_expression
                for call in report.hadamard_clusters[2].calls
            ],
            ["iVar53 + 0x4c", "iStack_d0 + 0x1a0", "iStack_d0 + 0x290"],
        )
        self.assertEqual(report.onsite_fx_symv_lines, (2,))
        self.assertEqual(report.get_gons.worker, "fcn.0804d862")
        self.assertEqual(
            report.get_gons.output_descriptors,
            ("arg_10h", "arg_18h", "arg_20h", "arg_28h"),
        )
        self.assertEqual(
            report.get_gons.zeroed_descriptors,
            ("arg_10h", "arg_18h", "arg_20h", "arg_28h"),
        )
        self.assertEqual(
            report.get_gons.worker_pointer_bindings,
            (
                ("arg_10h", "piVar4", "int32_t **"),
                ("arg_18h", "puVar51", "uint64_t **"),
                ("arg_20h", "piVar11", "int64_t **"),
                ("arg_28h", "piVar52", "int64_t **"),
            ),
        )
        self.assertEqual(
            report.get_gons.worker_constants,
            (
                ("0x3fe0000000000000", 0.5, "positive half"),
                ("0xbfe0000000000000", -0.5, "negative half"),
            ),
        )

    def test_extracts_post_hadamard_source_updates(self) -> None:
        module = load_module()

        report = module.build_report(GET_KFOCK_FIXTURE, GET_GONS_FIXTURE)
        updates = report.post_hadamard_source_updates

        self.assertEqual(tuple(update.kind for update in updates), ("copy", "zero"))
        self.assertEqual(updates[0].after_cluster, "cluster2")
        self.assertEqual(updates[0].source, "iStack_920")
        self.assertEqual(updates[0].target, "current iStack_d0")
        self.assertEqual(
            updates[0].pointer_expression,
            "(outer_index - lower_bound) * stride + base",
        )
        self.assertEqual(updates[1].after_cluster, "cluster2")
        self.assertEqual(updates[1].source, "iStack_920")
        self.assertEqual(updates[1].target, "zero")

    def test_extracts_get_gons_worker_arithmetic_fragments(self) -> None:
        module = load_module()

        report = module.build_report(
            GET_KFOCK_FIXTURE,
            GET_GONS_FIXTURE,
            GET_GONS_WORKER_FIXTURE,
        )
        fragments = report.get_gons.worker_arithmetic_fragments

        self.assertTrue(
            any(
                "var_100h" in fragment.text and "vmulsd_avx(auVar45, auVar43)" in fragment.text
                for fragment in fragments
            ),
            "get_gons arithmetic fragments should retain source-load times half-scale evidence",
        )
        self.assertTrue(
            any("var_f8h" in fragment.text and "auVar49" in fragment.text for fragment in fragments),
            "get_gons arithmetic fragments should retain second source-load product evidence",
        )
        self.assertTrue(
            any("0xbfe0000000000000" in fragment.text for fragment in fragments),
            "get_gons arithmetic fragments should retain negative-half setup evidence",
        )

    def test_reduces_get_gons_worker_to_rust_like_semantic_ops(self) -> None:
        module = load_module()

        report = module.build_report(
            GET_KFOCK_FIXTURE,
            GET_GONS_FIXTURE,
            GET_GONS_WORKER_FIXTURE,
        )
        ops = report.get_gons.worker_semantic_operations

        self.assertEqual(
            tuple(op.name for op in ops),
            (
                "positive_half_scale",
                "negative_half_scale",
                "lhs_times_positive_half",
                "lhs_times_rhs",
            ),
        )
        self.assertEqual(ops[0].rust_expression, "let positive_half_scale = 0.5 * scale;")
        self.assertEqual(ops[1].rust_expression, "let negative_half_scale = -0.5 * scale;")
        self.assertEqual(
            ops[2].rust_expression,
            "lhs_times_positive_half[(row, col)] = lhs[(row, col)] * positive_half_scale;",
        )
        self.assertEqual(
            ops[3].rust_expression,
            "lhs_times_rhs[(row, col)] = lhs[(row, col)] * rhs[(row, col)];",
        )
        self.assertEqual(ops[2].evidence_lines, (15,))
        self.assertEqual(ops[3].evidence_lines, (17,))

    def test_reduces_get_gons_worker_asm_to_angular_normalization_op(self) -> None:
        module = load_module()

        report = module.build_report(
            GET_KFOCK_FIXTURE,
            GET_GONS_FIXTURE,
            GET_GONS_WORKER_FIXTURE,
            GET_GONS_WORKER_ASM_FIXTURE,
        )
        angular_ops = [
            op
            for op in report.get_gons.worker_semantic_operations
            if op.name == "angular_normalization"
        ]
        asm_ops = {
            op.name: op
            for op in report.get_gons.worker_semantic_operations
            if op.name
            in {
                "scaled_auxiliary_complement",
                "negative_scaled_lhs_auxiliary",
                "angular_normalization",
                "normalized_scaled_auxiliary_complement",
                "normalized_negative_scaled_lhs_auxiliary",
            }
        }

        self.assertEqual(len(angular_ops), 1)
        self.assertEqual(
            tuple(asm_ops),
            (
                "scaled_auxiliary_complement",
                "negative_scaled_lhs_auxiliary",
                "angular_normalization",
                "normalized_scaled_auxiliary_complement",
                "normalized_negative_scaled_lhs_auxiliary",
            ),
        )
        self.assertEqual(
            asm_ops["scaled_auxiliary_complement"].rust_expression,
            "scaled_auxiliary_complement[(row, col)] = (-scaled_auxiliary).mul_add(lhs_times_rhs[(row, col)], scaled_auxiliary);",
        )
        self.assertEqual(
            asm_ops["negative_scaled_lhs_auxiliary"].rust_expression,
            "negative_scaled_lhs_auxiliary[(row, col)] = -2.0 * (lhs_times_positive_half[(row, col)] * auxiliary[(row, col)]);",
        )
        self.assertEqual(
            angular_ops[0].rust_expression,
            "let angular_normalization = 1.0 / (4.0 * angular_momentum as Real + 2.0);",
        )
        self.assertEqual(asm_ops["scaled_auxiliary_complement"].evidence_lines, (3, 5, 7, 9, 11))
        self.assertEqual(asm_ops["negative_scaled_lhs_auxiliary"].evidence_lines, (4, 5, 6, 8, 10, 12))
        self.assertEqual(angular_ops[0].evidence_lines, (16, 17, 18))
        self.assertEqual(asm_ops["normalized_scaled_auxiliary_complement"].evidence_lines, (19, 21))
        self.assertEqual(asm_ops["normalized_negative_scaled_lhs_auxiliary"].evidence_lines, (20, 22))
        self.assertIn("lea   edx, [rbx*4 + 2]", angular_ops[0].evidence)

    def test_extracts_get_gons_worker_store_destinations_from_asm(self) -> None:
        module = load_module()

        report = module.build_report(
            GET_KFOCK_FIXTURE,
            GET_GONS_FIXTURE,
            GET_GONS_WORKER_FIXTURE,
            GET_GONS_WORKER_ASM_FIXTURE,
        )

        destinations = report.get_gons.worker_store_destinations
        self.assertEqual(
            tuple(destination.name for destination in destinations),
            (
                "scaled_auxiliary_complement",
                "negative_scaled_lhs_auxiliary",
                "normalized_scaled_auxiliary_complement",
                "normalized_negative_scaled_lhs_auxiliary",
            ),
        )
        self.assertEqual(destinations[0].value_register, "xmm19")
        self.assertEqual(destinations[0].base_register, "r15")
        self.assertEqual(destinations[0].index_register, "rdx")
        self.assertEqual(destinations[0].evidence_lines, (11,))
        self.assertEqual(destinations[1].value_register, "xmm15")
        self.assertEqual(destinations[1].base_register, "r8")
        self.assertEqual(destinations[1].index_register, "r9")
        self.assertEqual(destinations[1].evidence_lines, (12,))
        self.assertEqual(destinations[2].value_register, "xmm16")
        self.assertEqual(destinations[2].base_register, "rsi")
        self.assertEqual(destinations[2].index_register, "rdi")
        self.assertEqual(destinations[2].evidence_lines, (21,))
        self.assertEqual(destinations[3].value_register, "xmm15")
        self.assertEqual(destinations[3].base_register, "rax")
        self.assertEqual(destinations[3].index_register, "r10")
        self.assertEqual(destinations[3].evidence_lines, (22,))

    def test_extracts_get_gons_source_load_register_origins_from_asm(self) -> None:
        module = load_module()
        asm = """
│ ╎╎╎╎╎╎╎   0x0804e203      movsxd rax, ebx
│ ╎╎╎╎╎╎╎   0x0804e206      mov   rsi, qword [var_90h]
│ ╎╎╎╎╎╎╎   0x0804e20e      imul  rsi, rax
│ ╎╎╎╎╎╎╎   0x0804e212      mov   r8, qword [var_98h]
│ ╎╎╎╎╎╎╎   0x0804e21a      imul  r8, rax
│ ╎╎╎╎╎╎╎   0x0804e21e      mov   r9, qword [var_128h]
│ ╎╎╎╎╎╎╎   0x0804e226      mov   r10, qword [var_88h]
│ ╎╎╎╎╎╎╎   0x0804e22e      mov   rdx, qword [var_38h]
│ ╎╎╎╎╎╎╎   0x0804e236      mov   rdi, qword [var_c0h]
│ ╎╎╎╎╎╎╎   0x0804e246      lea   r12, [r9 + r10]
│ ╎╎╎╎╎╎╎   0x0804e24a      imul  r12, rax
│ ╎╎╎╎╎╎╎   0x0804e24e      vmovsd xmm13, qword [rdx + rsi]
│ ╎╎╎╎╎╎╎   0x0804e253      vmulsd xmm19, xmm13, qword [rdi + r8]
│ ╎╎╎╎╎╎╎   0x0804e277      mov   r11, qword [var_b8h]
│ ╎╎╎╎╎╎╎   0x0804e298      vmovsd xmm16, qword [r11 + r12]
│ ╎╎╎╎╎╎╎   0x0804e2bd      vfnmadd213sd xmm19, xmm14, xmm14
"""

        source_loads = module.extract_gons_worker_asm_source_loads(asm)

        self.assertEqual(
            tuple(source.name for source in source_loads),
            ("lhs_source", "rhs_source", "auxiliary_source"),
        )
        self.assertEqual(source_loads[0].value_register, "xmm13")
        self.assertEqual(source_loads[0].base_origin, "var_38h")
        self.assertEqual(source_loads[0].index_origin, "var_90h * rax")
        self.assertEqual(source_loads[1].value_register, "xmm19")
        self.assertEqual(source_loads[1].base_origin, "var_c0h")
        self.assertEqual(source_loads[1].index_origin, "var_98h * rax")
        self.assertEqual(source_loads[2].value_register, "xmm16")
        self.assertEqual(source_loads[2].base_origin, "var_b8h")
        self.assertEqual(source_loads[2].index_origin, "(r9 + r10) * rax")

    def test_extracts_get_gons_store_register_origins_from_asm(self) -> None:
        module = load_module()
        asm = """
│ ╎╎╎╎╎╎╎   0x0804e23e      mov   r13, qword [var_f0h]
│ ╎╎╎╎╎╎╎   0x0804e25f      mov   rdi, qword [var_120h]
│ ╎╎╎╎╎╎╎   0x0804e267      mov   rsi, qword [var_78h]
│ ╎╎╎╎╎╎╎   0x0804e26f      mov   r14, qword [var_68h]
│ ╎╎╎╎╎╎╎   0x0804e27f      mov   r15, qword [var_a8h]
│ ╎╎╎╎╎╎╎   0x0804e287      lea   r9, [rsi + rdi]
│ ╎╎╎╎╎╎╎   0x0804e28b      add   r9, qword [var_70h]
│ ╎╎╎╎╎╎╎   0x0804e293      lea   rdx, [r13 + r14]
│ ╎╎╎╎╎╎╎   0x0804e29f      imul  rdx, rax
│ ╎╎╎╎╎╎╎   0x0804e2a3      imul  r9, rax
│ ╎╎╎╎╎╎╎   0x0804e2bd      vfnmadd213sd xmm19, xmm14, xmm14
│ ╎╎╎╎╎╎╎   0x0804e2c9      mov   r8, qword [var_f8h]
│ ╎╎╎╎╎╎╎   0x0804e2d1      vmovsd qword [r15 + rdx], xmm19
│ ╎╎╎╎╎╎╎   0x0804e2d8      vmovsd qword [r8 + r9], xmm15
│ ╎╎╎╎╎╎╎   0x0804e2e7      lea   edx, [rbx*4 + 2]
│ ╎╎╎╎╎╎╎   0x0804e2ee      vcvtsi2sd xmm13, xmm13, edx
│ ╎╎╎╎╎╎╎   0x0804e2f2      vdivsd xmm14, xmm11, xmm13
│ ╎╎╎╎╎╎╎   0x0804e2f7      mov   r9, qword [var_110h]
│ ╎╎╎╎╎╎╎   0x0804e2ff      mov   rdi, rax
│ ╎╎╎╎╎╎╎   0x0804e302      mov   r8, qword [var_100h]
│ ╎╎╎╎╎╎╎   0x0804e30a      mov   rsi, qword [var_a0h]
│ ╎╎╎╎╎╎╎   0x0804e312      imul  rdi, qword [var_108h]
│ ╎╎╎╎╎╎╎   0x0804e326      vmovsd qword [rsi + rdi], xmm16
│ ╎╎╎╎╎╎╎   0x0804e32d      lea   r10, [r8 + r9]
│ ╎╎╎╎╎╎╎   0x0804e331      imul  r10, rax
│ ╎╎╎╎╎╎╎   0x0804e335      mov   rax, qword [var_118h]
│ ╎╎╎╎╎╎╎   0x0804e33d      vmovsd qword [rax + r10], xmm15
"""

        destinations = module.extract_gons_worker_asm_store_destinations(asm)

        self.assertEqual(destinations[0].base_origin, "var_a8h")
        self.assertEqual(destinations[0].index_origin, "(r13 + r14) * rax")
        self.assertEqual(destinations[1].base_origin, "var_f8h")
        self.assertEqual(destinations[1].index_origin, "((rsi + rdi) + var_70h) * rax")
        self.assertEqual(destinations[2].base_origin, "var_a0h")
        self.assertEqual(destinations[2].index_origin, "rax * var_108h")
        self.assertEqual(destinations[3].base_origin, "var_118h")
        self.assertEqual(destinations[3].index_origin, "(r8 + r9) * rax")

    def test_tracks_indirect_descriptor_zeroing_from_real_wrapper_shape(self) -> None:
        module = load_module()

        self.assertEqual(
            module.extract_zeroed_descriptors(GET_GONS_INDIRECT_ZERO_FIXTURE),
            ("arg_10h", "arg_18h"),
        )

    def test_extracts_source_setup_events_before_hadamard_clusters(self) -> None:
        module = load_module()

        report = module.build_report(
            GET_KFOCK_SOURCE_SETUP_FIXTURE,
            GET_GONS_FIXTURE,
            GET_GONS_WORKER_FIXTURE,
        )

        events = report.source_setup_events
        self.assertEqual(
            tuple(event.kind for event in events),
            (
                "blas_dsymm",
                "onsite_fx_symv",
                "onsite_fx_symv",
                "elementwise_product",
                "onsite_fx_symv",
                "blas_dgemm",
                "blas_daxpy",
                "blas_daxpy",
                "outlined_worker",
            ),
        )
        self.assertEqual(events[0].descriptors, ("var_760h", "var_c80h"))
        self.assertEqual(
            events[1].hidden_stack_args,
            (
                ("-0x20", "iStack_d0 + 0x1a0"),
                ("-0x18", "&iStack_800"),
                ("-0x10", "&iStack_520"),
            ),
        )
        self.assertEqual(
            events[2].hidden_stack_args,
            (
                ("-0x20", "iStack_d0 + 0x1a0"),
                ("-0x18", "&iStack_860"),
                ("-0x10", "&iStack_580"),
            ),
        )
        self.assertEqual(events[3].descriptors, ("iStack_920", "var_760h"))
        self.assertEqual(events[3].source_factor_descriptor, "var_4a0h")
        self.assertEqual(events[5].descriptors, ("iStack_c20", "var_760h"))
        self.assertEqual(events[5].literal_selectors, ("obj.__NLITPACK_0.0.3.a",))
        self.assertEqual(events[6].descriptors, ("iStack_520", "iStack_700"))
        self.assertEqual(events[6].literal_selectors, ("0x3fd0000000000000",))
        self.assertIn("iStack_670", events[7].descriptors)
        self.assertIn("iStack_580", events[7].descriptors)
        self.assertEqual(events[7].literal_selectors, ("0x3fe0000000000000",))
        self.assertEqual(
            events[8].descriptors,
            (
                "iStack_800",
                "iStack_860",
                "iStack_8c0",
                "iStack_d0",
                "var_4a8h",
                "var_4b0h",
                "var_4b8h",
                "var_720h",
                "var_728h",
                "var_760h",
                "var_798h",
                "var_878h",
            ),
        )
        self.assertIn(("-0x50", "&var_760h"), events[8].hidden_stack_args)
        self.assertIn(("-0x48", "&iStack_800"), events[8].hidden_stack_args)
        self.assertIn(("-0x40", "&iStack_860"), events[8].hidden_stack_args)
        self.assertIn(("-0x38", "&iStack_8c0"), events[8].hidden_stack_args)
        self.assertIn(("-0x28", "&var_878h"), events[8].hidden_stack_args)
        self.assertIn(("-0x20", "&var_720h"), events[8].hidden_stack_args)
        self.assertIn(("-0x10", "&var_728h"), events[8].hidden_stack_args)

    def test_extracts_post_cluster3_worker_call_boundary(self) -> None:
        module = load_module()

        report = module.build_report(
            GET_KFOCK_SOURCE_SETUP_FIXTURE,
            GET_GONS_FIXTURE,
            GET_GONS_WORKER_FIXTURE,
        )

        call = report.post_cluster3_worker_call
        self.assertEqual(call.worker, "fcn.0801667b")
        self.assertEqual(call.serial_line, 45)
        self.assertEqual(call.fork_line, 49)
        self.assertEqual(call.fork_arg_count, 4)
        self.assertEqual(
            call.serial_descriptors,
            ("var_798h", "var_4b8h", "iStack_d0", "var_798h"),
        )
        self.assertEqual(
            call.fork_descriptors,
            ("var_4b8h", "iStack_d0", "var_878h"),
        )
        self.assertEqual(
            call.serial_scalar_args,
            ("auVar69._0_8_", "auVar70._0_8_"),
        )
        self.assertEqual(call.loop_index_slot, "(int64_t)&var_798h + 4")
        self.assertEqual(call.post_call_loop_increment, "var_798h._4_4_ = var_798h._4_4_ + 1")

    def test_extracts_kfock_outlined_worker_store_semantics_from_asm(self) -> None:
        module = load_module()

        operations = module.extract_kfock_outlined_worker_asm_semantic_operations(
            GET_KFOCK_OUTLINED_WORKER_ASM_FIXTURE
        )

        self.assertEqual(
            [operation.name for operation in operations],
            [
                "outlined_worker_same_index_accumulators",
                "outlined_worker_offdiagonal_main_accumulator",
                "outlined_worker_diagonal_store",
                "outlined_worker_offdiagonal_store",
            ],
        )
        self.assertEqual(
            operations[0].rust_expression,
            "secondary_accumulator = secondary_term.mul_add(secondary_weight, secondary_accumulator); main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
        )
        self.assertEqual(operations[0].evidence_lines, (2, 3))
        self.assertEqual(
            operations[1].rust_expression,
            "main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
        )
        self.assertEqual(operations[1].evidence_lines, (4, 5, 6, 7))
        self.assertEqual(
            operations[2].rust_expression,
            "primary = secondary_accumulator.mul_add(diagonal_secondary_weight, primary + primary_weight * main_accumulator);",
        )
        self.assertEqual(operations[2].evidence_lines, (13, 17, 18, 19))
        self.assertEqual(
            operations[3].rust_expression,
            "primary = primary + primary_weight * main_accumulator; mirror = main_accumulator.mul_add(mirror_weight, mirror);",
        )
        self.assertEqual(operations[3].evidence_lines, (13, 21, 22, 23, 24, 25))

    def test_extracts_kfock_outlined_worker_entry_load_roles_from_asm(self) -> None:
        module = load_module()

        roles = module.extract_kfock_outlined_worker_entry_load_roles(
            GET_KFOCK_OUTLINED_WORKER_ENTRY_ASM_FIXTURE
        )

        self.assertEqual(
            [
                (role.label, role.descriptor, role.source_expression, role.local_stack_slot)
                for role in roles
            ],
            [
                ("explicit_loop_var_798", "var_798h", "%rdi", "none"),
                ("explicit_var_4b0", "var_4b0h", "%rdx", "none"),
                ("explicit_var_4b8", "var_4b8h", "%rcx", "none"),
                ("explicit_i_stack_d0", "iStack_d0", "%r8", "none"),
                ("explicit_var_4a8", "var_4a8h", "%r9", "none"),
                ("hidden_fan_in_var_760", "var_760h", "0x10(%rbx)", "-0xb58"),
                ("hidden_fan_in_i_stack_800", "iStack_800", "0x18(%rbx)", "-0xb48"),
                ("hidden_fan_in_i_stack_860", "iStack_860", "0x20(%rbx)", "-0xb50"),
                ("hidden_fan_in_i_stack_8c0", "iStack_8c0", "0x28(%rbx)", "-0xb40"),
                ("hidden_loop_index_var_798", "var_798h", "0x30(%rbx)", "-0xb78"),
                ("hidden_scale_var_878", "var_878h", "0x38(%rbx)", "-0xb80"),
                ("hidden_output_var_720", "var_720h", "0x40(%rbx)", "-0xb68"),
                ("hidden_output_var_760", "var_760h", "0x48(%rbx)", "-0xb70"),
            ],
        )
        self.assertEqual(roles[5].evidence_lines, (9, 11))
        self.assertEqual(roles[10].evidence_lines, (7, 16, 21))
        self.assertNotIn("var_728h", [role.descriptor for role in roles])

    def test_extracts_post_cluster3_worker_body_semantics_from_asm(self) -> None:
        module = load_module()

        operations = module.extract_kfock_post_cluster3_worker_asm_semantic_operations(
            GET_KFOCK_POST_CLUSTER3_WORKER_ASM_FIXTURE
        )

        self.assertEqual(
            [operation.name for operation in operations],
            [
                "post_cluster3_worker_current_slice_descriptor_fields",
                "post_cluster3_worker_scale_setup",
                "post_cluster3_worker_diagonal_scale",
                "post_cluster3_worker_symmetric_scalar_pair",
                "post_cluster3_worker_symmetric_vector_pair",
            ],
        )
        self.assertEqual(
            operations[0].rust_expression,
            "col_stride = bytes_to_elements(descriptor[0x400]); col_lower_bound = descriptor[0x408]; fixed_stride = bytes_to_elements(descriptor[0x418]); fixed_lower_bound = descriptor[0x420]; diagonal_lower_bound = descriptor[0x3f0]; data slice base represents descriptor[0x3b0];",
        )
        self.assertEqual(operations[0].evidence_lines, (2, 3, 4, 5, 6, 7))
        self.assertEqual(
            operations[1].rust_expression,
            "let diagonal_scale = -0.5 * worker_scale; let symmetric_pair_scale = -0.25 * worker_scale; let vector_pair_pre_sign_scale = 0.25 * worker_scale;",
        )
        self.assertEqual(operations[1].evidence_lines, (8, 9, 10))
        self.assertEqual(
            operations[2].rust_expression,
            "diagonal = diagonal * diagonal_scale;",
        )
        self.assertEqual(operations[2].evidence_lines, (11, 12))
        self.assertEqual(
            operations[3].rust_expression,
            "pair_value = symmetric_pair_scale * (left + right); left = pair_value; right = pair_value;",
        )
        self.assertEqual(operations[3].evidence_lines, (13, 14, 15, 16, 17))
        self.assertEqual(
            operations[4].rust_expression,
            "pair_value = -vector_pair_pre_sign_scale * (left + right); left = pair_value; right = pair_value;",
        )
        self.assertEqual(operations[4].evidence_lines, (18, 19, 20, 21, 22, 23))

    def test_extracts_kfock_outlined_worker_tail_slot_roles_from_asm(self) -> None:
        module = load_module()

        roles = module.extract_kfock_outlined_worker_tail_slot_roles(
            GET_KFOCK_OUTLINED_WORKER_ASM_FIXTURE
        )

        self.assertEqual(
            [(role.role, role.local_stack_slot, role.register) for role in roles],
            [
                ("mirror_output_cursor", "-0xa50", "%r14"),
                ("primary_weight_cursor", "-0xa38", "%r9"),
                ("diagonal_compare_index", "-0xa08", "%rdi"),
                ("primary_output_base", "-0xa30", "%r8"),
                ("primary_index", "-0xa00", "%rcx"),
                ("diagonal_secondary_weight_base", "-0xa60", "%rsi"),
                ("mirror_weight_base", "-0xa58", "%rsi"),
            ],
        )
        self.assertEqual(roles[3].evidence_lines, (11, 17, 19, 21, 22))
        self.assertEqual(roles[5].evidence_lines, (16, 18))
        self.assertEqual(roles[6].evidence_lines, (20, 23))

    def test_extracts_kfock_outlined_worker_tail_slot_seed_roles_from_asm(self) -> None:
        module = load_module()

        roles = module.extract_kfock_outlined_worker_tail_slot_seed_roles(
            GET_KFOCK_OUTLINED_WORKER_TAIL_SEED_ASM_FIXTURE
        )

        self.assertEqual(
            [
                (role.role, role.local_stack_slot, role.source_descriptors)
                for role in roles
            ],
            [
                ("primary_output_base", "-0xa30", ("iStack_d0",)),
                ("mirror_output_cursor", "-0xa50", ("iStack_d0",)),
                ("diagonal_secondary_weight_base", "-0xa60", ("iStack_d0",)),
                ("primary_weight_cursor", "-0xa38", ("iStack_d0",)),
                ("diagonal_compare_index", "-0xa08", ()),
                ("primary_index", "-0xa00", ()),
                ("mirror_weight_base", "-0xa58", ("iStack_d0",)),
            ],
        )
        self.assertIn("-0xb20", roles[0].source_expression)
        self.assertIn("primary_output_base + 8", roles[1].source_expression)
        self.assertIn("iStack_d0 mixed weight base", roles[3].source_expression)
        self.assertIn("iStack_d0 mirror weight base", roles[6].source_expression)
        self.assertEqual(roles[0].evidence_lines, (3, 4, 5))
        self.assertEqual(roles[1].evidence_lines, (7, 10, 12))
        self.assertNotIn(
            "var_728h",
            [
                descriptor
                for role in roles
                for descriptor in role.source_descriptors
            ],
        )

    def test_extracts_kfock_outlined_worker_source_base_roles_from_asm(self) -> None:
        module = load_module()

        roles = module.extract_kfock_outlined_worker_source_base_roles(
            GET_KFOCK_OUTLINED_WORKER_SOURCE_BASE_ASM_FIXTURE
        )

        role_map = {(role.branch, role.field): role for role in roles}
        self.assertEqual(len(roles), 19)
        self.assertEqual(
            role_map[("same_index", "primary_source")].base_expression,
            "-0x930 + row offset",
        )
        self.assertEqual(
            role_map[("same_index", "primary_weight")].base_expression,
            "-0x920 + column offset",
        )
        self.assertEqual(
            role_map[("same_index", "secondary_source")].base_expression,
            "-0x928 + row offset",
        )
        self.assertEqual(
            role_map[("off_diagonal", "mixed_source")].base_expression,
            "-0x920 + row offset",
        )
        self.assertEqual(
            role_map[("off_diagonal", "left_column_scale")].base_expression,
            "-0x910 outer-source scale * var_878",
        )
        self.assertEqual(
            role_map[("off_diagonal", "right_column_scale")].base_expression,
            "-0x968 outer-source scale * var_878",
        )
        self.assertEqual(
            role_map[("off_diagonal", "mixed_weight")].base_expression,
            "-0x930 + column offset",
        )
        self.assertEqual(
            role_map[("off_diagonal", "diagonal_source")].base_expression,
            "-0x900 + outer-source offset",
        )
        self.assertIn(
            "0x1bc55a4",
            role_map[("same_index", "primary_source")].evidence_addresses,
        )
        self.assertIn(
            "0x1bc59b6",
            role_map[("off_diagonal", "mixed_source")].evidence_addresses,
        )

    def test_extracts_kfock_outlined_worker_source_base_seed_roles_from_asm(self) -> None:
        module = load_module()

        roles = module.extract_kfock_outlined_worker_source_base_seed_roles(
            GET_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ASM_FIXTURE
        )

        role_map = {role.local_stack_slot: role for role in roles}
        self.assertEqual(len(roles), 6)
        self.assertEqual(role_map["-0x9c8"].source_descriptors, ("iStack_8c0",))
        self.assertEqual(role_map["-0x9b0"].source_descriptors, ("iStack_800",))
        self.assertEqual(role_map["-0x9d0"].source_descriptors, ("iStack_860",))
        self.assertEqual(role_map["-0x908"].source_descriptors, ("iStack_860",))
        self.assertEqual(role_map["-0x968"].source_descriptors, ("iStack_8c0",))
        self.assertEqual(role_map["-0x910"].source_descriptors, ("iStack_800",))
        self.assertIn("outer-source offset", role_map["-0x968"].seed_expression)
        self.assertNotIn(
            "var_720h",
            [
                descriptor
                for role in roles
                for descriptor in role.source_descriptors
            ],
        )
        self.assertIn("0x1bc52e5", role_map["-0x9c8"].evidence_addresses)

    def test_extracts_kfock_outlined_worker_mixed_source_base_seed_roles_from_asm(
        self,
    ) -> None:
        module = load_module()

        roles = module.extract_kfock_outlined_worker_mixed_source_base_seed_roles(
            GET_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ASM_FIXTURE
        )

        role_map = {role.local_stack_slot: role for role in roles}
        self.assertEqual(len(roles), 4)
        self.assertEqual(role_map["-0x930"].source_descriptors, ("var_4a8h",))
        self.assertEqual(role_map["-0x920"].source_descriptors, ("iStack_d0",))
        self.assertEqual(
            role_map["-0x928"].source_descriptors,
            ("var_760h", "var_720h"),
        )
        self.assertEqual(
            role_map["-0x900"].source_descriptors,
            ("var_760h", "var_720h"),
        )
        self.assertIn("var_4a8", role_map["-0x930"].seed_expression)
        self.assertIn("iStack_d0", role_map["-0x920"].seed_expression)
        self.assertIn("var_720/var_760", role_map["-0x900"].seed_expression)
        self.assertIn("0x1bc5440", role_map["-0x930"].evidence_addresses)
        self.assertIn("0x1bc547b", role_map["-0x928"].evidence_addresses)
        self.assertNotIn(
            "var_728h",
            [
                descriptor
                for role in roles
                for descriptor in role.source_descriptors
            ],
        )

    def test_extracts_kfock_outlined_worker_source_view_descriptor_roles_from_asm(
        self,
    ) -> None:
        module = load_module()

        roles = module.extract_kfock_outlined_worker_source_view_descriptor_roles(
            GET_KFOCK_OUTLINED_WORKER_ASM_FIXTURE
            + "\n"
            + GET_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ASM_FIXTURE
            + "\n"
            + GET_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ASM_FIXTURE
        )

        role_map = {(role.branch, role.field): role for role in roles}
        self.assertEqual(len(roles), 19)
        self.assertEqual(
            role_map[("same_index", "primary_source")].local_stack_slot,
            "-0x930",
        )
        self.assertEqual(
            role_map[("same_index", "primary_source")].source_descriptors,
            ("var_4a8h",),
        )
        self.assertEqual(
            role_map[("same_index", "primary_weight")].value_offset_rule,
            "source_index + 1",
        )
        self.assertEqual(
            role_map[("same_index", "left_column_scale")].source_descriptors,
            ("iStack_800",),
        )
        self.assertEqual(
            role_map[("same_index", "left_column_scale")].value_offset_rule,
            "outer_source_index",
        )
        self.assertEqual(
            role_map[("off_diagonal", "mixed_source")].source_descriptors,
            ("iStack_d0",),
        )
        self.assertEqual(
            role_map[("off_diagonal", "mixed_source")].value_offset_rule,
            "source_index + 1",
        )
        self.assertEqual(
            role_map[("off_diagonal", "mixed_weight")].source_descriptors,
            ("var_4a8h",),
        )
        self.assertEqual(
            role_map[("off_diagonal", "diagonal_source")].source_descriptors,
            ("var_760h", "var_720h"),
        )
        self.assertNotIn(
            "var_728h",
            [
                descriptor
                for role in roles
                for descriptor in role.source_descriptors
            ],
        )

    def test_writes_reviewable_json_and_markdown(self) -> None:
        module = load_module()
        report = module.build_report(
            GET_KFOCK_FIXTURE + "\n" + GET_KFOCK_SOURCE_SETUP_FIXTURE,
            GET_GONS_FIXTURE,
            GET_GONS_WORKER_FIXTURE,
            None,
            GET_KFOCK_OUTLINED_WORKER_ENTRY_ASM_FIXTURE
            + "\n"
            + GET_KFOCK_OUTLINED_WORKER_TAIL_SEED_ASM_FIXTURE
            + "\n"
            + GET_KFOCK_OUTLINED_WORKER_SOURCE_BASE_ASM_FIXTURE
            + "\n"
            + GET_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ASM_FIXTURE
            + "\n"
            + GET_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ASM_FIXTURE
            + "\n"
            + GET_KFOCK_OUTLINED_WORKER_ASM_FIXTURE,
        )

        with tempfile.TemporaryDirectory() as tmp:
            json_path, markdown_path = module.write_report(report, Path(tmp))
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = markdown_path.read_text(encoding="utf-8")

        self.assertEqual(payload["name"], "gxtb_get_kfock")
        self.assertIn("hadamard_clusters", payload)
        self.assertIn("source_setup_events", payload)
        self.assertEqual(
            payload["shell_scale_arg4_roles"][1]["source_expression"],
            "iVar55 + 0x140",
        )
        self.assertEqual(
            payload["hadamard_clusters"][0]["calls"][0]["hidden_stack_args"][0]["offset"],
            "-0x10",
        )
        self.assertEqual(
            payload["hadamard_clusters"][0]["calls"][0]["object_expression"],
            "iVar47 + 0x4c",
        )
        self.assertIn("hidden stack args", markdown)
        self.assertIn("object expression", markdown)
        self.assertIn("Source Setup Events", markdown)
        self.assertEqual(payload["get_gons"]["worker_constants"][0]["value"], 0.5)
        self.assertEqual(
            payload["get_gons"]["worker_semantic_operations"][0]["name"],
            "positive_half_scale",
        )
        self.assertIn("Rust-like semantic operations", markdown)
        self.assertEqual(
            payload["outlined_worker_semantic_operations"][0]["name"],
            "outlined_worker_same_index_accumulators",
        )
        self.assertEqual(
            payload["outlined_worker_entry_load_roles"][0]["label"],
            "explicit_loop_var_798",
        )
        self.assertIn("Entry load roles", markdown)
        self.assertEqual(
            payload["outlined_worker_tail_slots"][0]["role"],
            "mirror_output_cursor",
        )
        self.assertEqual(
            payload["outlined_worker_tail_slot_seed_roles"][0]["role"],
            "primary_output_base",
        )
        self.assertEqual(
            payload["outlined_worker_source_base_roles"][0]["field"],
            "primary_source",
        )
        self.assertEqual(
            payload["outlined_worker_source_base_seed_roles"][0]["local_stack_slot"],
            "-0x9c8",
        )
        self.assertEqual(
            payload["outlined_worker_mixed_source_base_seed_roles"][0][
                "local_stack_slot"
            ],
            "-0x930",
        )
        self.assertEqual(
            payload["outlined_worker_source_view_descriptor_roles"][0]["field"],
            "primary_source",
        )
        self.assertIn("Tail slot roles", markdown)
        self.assertIn("Tail slot seed roles", markdown)
        self.assertIn("Source base roles", markdown)
        self.assertIn("Source base seed roles", markdown)
        self.assertIn("Mixed source base seed roles", markdown)
        self.assertIn("Source view descriptor roles", markdown)
        self.assertIn("Outlined Worker", markdown)
        self.assertEqual(payload["post_cluster3_worker_call"]["worker"], "fcn.0801667b")
        self.assertIn("Post-Cluster3 Worker Call", markdown)
        self.assertIn("Cluster 1", markdown)
        self.assertIn("positive half", markdown)
        self.assertIn("onsite_ri_hadamard_add", markdown)


if __name__ == "__main__":
    unittest.main()
