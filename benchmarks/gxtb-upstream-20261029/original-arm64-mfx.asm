
/Users/boyu/code/ctb.rs/ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb:	file format mach-o arm64

Disassembly of section __TEXT,__text:

00000001000cd3ec <___tblite_exchange_fock_MOD_get_mulliken_kmatrix>:
1000cd3ec: a95c1823    	ldp	x3, x6, [x1, #0x1c0]
1000cd3f0: eb06007f    	cmp	x3, x6
1000cd3f4: 540004ec    	b.gt	0x1000cd490 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0xa4>
1000cd3f8: a9591424    	ldp	x4, x5, [x1, #0x190]
1000cd3fc: 8b050885    	add	x5, x4, x5, lsl #2
1000cd400: 14000004    	b	0x1000cd410 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x24>
1000cd404: 91000463    	add	x3, x3, #0x1
1000cd408: eb0300df    	cmp	x6, x3
1000cd40c: 5400042b    	b.lt	0x1000cd490 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0xa4>
1000cd410: b86378a4    	ldr	w4, [x5, x3, lsl #2]
1000cd414: 34ffff84    	cbz	w4, 0x1000cd404 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x18>
1000cd418: f940a846    	ldr	x6, [x2, #0x150]
1000cd41c: a9571c40    	ldp	x0, x7, [x2, #0x170]
1000cd420: f10000df    	cmp	x6, #0x0
1000cd424: cb0603e4    	neg	x4, x6
1000cd428: 9a9f14c6    	csinc	x6, x6, xzr, ne
1000cd42c: da9f1084    	csinv	x4, x4, xzr, ne
1000cd430: eb0000e7    	subs	x7, x7, x0
1000cd434: 54000644    	b.mi	0x1000cd4fc <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x110>
1000cd438: a9558041    	ldp	x1, x0, [x2, #0x158]
1000cd43c: eb010000    	subs	x0, x0, x1
1000cd440: 54000604    	b.mi	0x1000cd500 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x114>
1000cd444: f9409441    	ldr	x1, [x2, #0x128]
1000cd448: d37df0c3    	lsl	x3, x6, #3
1000cd44c: d2800005    	mov	x5, #0x0                ; =0
1000cd450: f940b448    	ldr	x8, [x2, #0x168]
1000cd454: 91000402    	add	x2, x0, #0x1
1000cd458: 8b060c26    	add	x6, x1, x6, lsl #3
1000cd45c: d503201f    	nop
1000cd460: 8b040cc1    	add	x1, x6, x4, lsl #3
1000cd464: d2800000    	mov	x0, #0x0                ; =0
1000cd468: 91000400    	add	x0, x0, #0x1
1000cd46c: f900003f    	str	xzr, [x1]
1000cd470: 8b030021    	add	x1, x1, x3
1000cd474: eb00005f    	cmp	x2, x0
1000cd478: 54ffff81    	b.ne	0x1000cd468 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x7c>
1000cd47c: 8b080084    	add	x4, x4, x8
1000cd480: eb0500ff    	cmp	x7, x5
1000cd484: 540003a0    	b.eq	0x1000cd4f8 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x10c>
1000cd488: 910004a5    	add	x5, x5, #0x1
1000cd48c: 17fffff5    	b	0x1000cd460 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x74>
1000cd490: d10103ff    	sub	sp, sp, #0x40
1000cd494: aa0103e8    	mov	x8, x1
1000cd498: 9104a042    	add	x2, x2, #0x128
1000cd49c: a9037bfd    	stp	x29, x30, [sp, #0x30]
1000cd4a0: 9100c3fd    	add	x29, sp, #0x30
1000cd4a4: f9400001    	ldr	x1, [x0]
1000cd4a8: 91008020    	add	x0, x1, #0x20
1000cd4ac: 910b2027    	add	x7, x1, #0x2c8
1000cd4b0: 910b0026    	add	x6, x1, #0x2c0
1000cd4b4: 9108e025    	add	x5, x1, #0x238
1000cd4b8: a9020be0    	stp	x0, x2, [sp, #0x20]
1000cd4bc: 91006022    	add	x2, x1, #0x18
1000cd4c0: 91004020    	add	x0, x1, #0x10
1000cd4c4: 9108c024    	add	x4, x1, #0x230
1000cd4c8: 9104e023    	add	x3, x1, #0x138
1000cd4cc: a9010be0    	stp	x0, x2, [sp, #0x10]
1000cd4d0: 910b4022    	add	x2, x1, #0x2d0
1000cd4d4: 910b6020    	add	x0, x1, #0x2d8
1000cd4d8: a9000be0    	stp	x0, x2, [sp]
1000cd4dc: 9102e022    	add	x2, x1, #0xb8
1000cd4e0: aa0803e0    	mov	x0, x8
1000cd4e4: 9100e021    	add	x1, x1, #0x38
1000cd4e8: 97ffdfb1    	bl	0x1000c53ac <___tblite_exchange_fock_MOD_get_gmulliken_0d>
1000cd4ec: a9437bfd    	ldp	x29, x30, [sp, #0x30]
1000cd4f0: 910103ff    	add	sp, sp, #0x40
1000cd4f4: d65f03c0    	ret
1000cd4f8: d65f03c0    	ret
1000cd4fc: d65f03c0    	ret
1000cd500: 910004e1    	add	x1, x7, #0x1
1000cd504: d2800000    	mov	x0, #0x0                ; =0
1000cd508: eb0000ff    	cmp	x7, x0
1000cd50c: 54ffff60    	b.eq	0x1000cd4f8 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x10c>
1000cd510: 91000800    	add	x0, x0, #0x2
1000cd514: eb01001f    	cmp	x0, x1
1000cd518: 54ffff81    	b.ne	0x1000cd508 <___tblite_exchange_fock_MOD_get_mulliken_kmatrix+0x11c>
1000cd51c: d65f03c0    	ret
