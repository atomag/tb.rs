
/Users/boyu/code/ctb.rs/ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb:	file format mach-o arm64

Disassembly of section __TEXT,__text:

00000001000cd520 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix>:
1000cd520: a95c1823    	ldp	x3, x6, [x1, #0x1c0]
1000cd524: eb06007f    	cmp	x3, x6
1000cd528: 5400054c    	b.gt	0x1000cd5d0 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0xb0>
1000cd52c: a9591424    	ldp	x4, x5, [x1, #0x190]
1000cd530: 8b050885    	add	x5, x4, x5, lsl #2
1000cd534: 14000004    	b	0x1000cd544 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x24>
1000cd538: 91000463    	add	x3, x3, #0x1
1000cd53c: eb0300df    	cmp	x6, x3
1000cd540: 5400048b    	b.lt	0x1000cd5d0 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0xb0>
1000cd544: b86378a4    	ldr	w4, [x5, x3, lsl #2]
1000cd548: 34ffff84    	cbz	w4, 0x1000cd538 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x18>
1000cd54c: f9419c46    	ldr	x6, [x2, #0x338]
1000cd550: f941ac40    	ldr	x0, [x2, #0x358]
1000cd554: f941b047    	ldr	x7, [x2, #0x360]
1000cd558: f10000df    	cmp	x6, #0x0
1000cd55c: cb0603e4    	neg	x4, x6
1000cd560: 9a9f14c6    	csinc	x6, x6, xzr, ne
1000cd564: da9f1084    	csinv	x4, x4, xzr, ne
1000cd568: eb0000e7    	subs	x7, x7, x0
1000cd56c: 540012a4    	b.mi	0x1000cd7c0 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x2a0>
1000cd570: f941a041    	ldr	x1, [x2, #0x340]
1000cd574: f941a440    	ldr	x0, [x2, #0x348]
1000cd578: eb010000    	subs	x0, x0, x1
1000cd57c: 54001244    	b.mi	0x1000cd7c4 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x2a4>
1000cd580: f9418841    	ldr	x1, [x2, #0x310]
1000cd584: d37df0c3    	lsl	x3, x6, #3
1000cd588: d2800005    	mov	x5, #0x0                ; =0
1000cd58c: f941a848    	ldr	x8, [x2, #0x350]
1000cd590: 91000402    	add	x2, x0, #0x1
1000cd594: 8b060c26    	add	x6, x1, x6, lsl #3
1000cd598: d503201f    	nop
1000cd59c: d503201f    	nop
1000cd5a0: 8b040cc1    	add	x1, x6, x4, lsl #3
1000cd5a4: d2800000    	mov	x0, #0x0                ; =0
1000cd5a8: 91000400    	add	x0, x0, #0x1
1000cd5ac: f900003f    	str	xzr, [x1]
1000cd5b0: 8b030021    	add	x1, x1, x3
1000cd5b4: eb00005f    	cmp	x2, x0
1000cd5b8: 54ffff81    	b.ne	0x1000cd5a8 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x88>
1000cd5bc: 8b080084    	add	x4, x4, x8
1000cd5c0: eb0500ff    	cmp	x7, x5
1000cd5c4: 54000fc0    	b.eq	0x1000cd7bc <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x29c>
1000cd5c8: 910004a5    	add	x5, x5, #0x1
1000cd5cc: 17fffff5    	b	0x1000cd5a0 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x80>
1000cd5d0: a9af7bfd    	stp	x29, x30, [sp, #-0x110]!
1000cd5d4: 910c4044    	add	x4, x2, #0x310
1000cd5d8: 910003fd    	mov	x29, sp
1000cd5dc: a90153f3    	stp	x19, x20, [sp, #0x10]
1000cd5e0: a9025bf5    	stp	x21, x22, [sp, #0x20]
1000cd5e4: a90363f7    	stp	x23, x24, [sp, #0x30]
1000cd5e8: f9400000    	ldr	x0, [x0]
1000cd5ec: f9401489    	ldr	x9, [x4, #0x28]
1000cd5f0: f90023f9    	str	x25, [sp, #0x40]
1000cd5f4: 910f801e    	add	x30, x0, #0x3e0
1000cd5f8: cb0903e5    	neg	x5, x9
1000cd5fc: b5000069    	cbnz	x9, 0x1000cd608 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0xe8>
1000cd600: 92800005    	mov	x5, #-0x1               ; =-1
1000cd604: d2800029    	mov	x9, #0x1                ; =1
1000cd608: f9402887    	ldr	x7, [x4, #0x50]
1000cd60c: f9418851    	ldr	x17, [x2, #0x310]
1000cd610: a9440888    	ldp	x8, x2, [x4, #0x40]
1000cd614: f942080d    	ldr	x13, [x0, #0x410]
1000cd618: cb0200e7    	sub	x7, x7, x2
1000cd61c: cb0800b6    	sub	x22, x5, x8
1000cd620: 910004e3    	add	x3, x7, #0x1
1000cd624: 9b0820e6    	madd	x6, x7, x8, x8
1000cd628: cb0d03ee    	neg	x14, x13
1000cd62c: b500006d    	cbnz	x13, 0x1000cd638 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x118>
1000cd630: 9280000e    	mov	x14, #-0x1              ; =-1
1000cd634: d280002d    	mov	x13, #0x1               ; =1
1000cd638: f941f402    	ldr	x2, [x0, #0x3e8]
1000cd63c: f942180b    	ldr	x11, [x0, #0x430]
1000cd640: f942140a    	ldr	x10, [x0, #0x428]
1000cd644: aa0203f7    	mov	x23, x2
1000cd648: f9421c02    	ldr	x2, [x0, #0x438]
1000cd64c: f941d80f    	ldr	x15, [x0, #0x3b0]
1000cd650: cb0a01ce    	sub	x14, x14, x10
1000cd654: cb0b0042    	sub	x2, x2, x11
1000cd658: 9b0a2842    	madd	x2, x2, x10, x10
1000cd65c: cb0f03f0    	neg	x16, x15
1000cd660: 9e67005f    	fmov	d31, x2
1000cd664: 4e181cdf    	mov.d	v31[1], x6
1000cd668: b500006f    	cbnz	x15, 0x1000cd674 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x154>
1000cd66c: 92800010    	mov	x16, #-0x1              ; =-1
1000cd670: d280002f    	mov	x15, #0x1               ; =1
1000cd674: f941e802    	ldr	x2, [x0, #0x3d0]
1000cd678: f941ec06    	ldr	x6, [x0, #0x3d8]
1000cd67c: f9418013    	ldr	x19, [x0, #0x300]
1000cd680: f941e40b    	ldr	x11, [x0, #0x3c8]
1000cd684: cb0200c6    	sub	x6, x6, x2
1000cd688: f941c414    	ldr	x20, [x0, #0x388]
1000cd68c: cb1303f5    	neg	x21, x19
1000cd690: 9b0b2cc6    	madd	x6, x6, x11, x11
1000cd694: cb0b0210    	sub	x16, x16, x11
1000cd698: b5000073    	cbnz	x19, 0x1000cd6a4 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x184>
1000cd69c: 92800015    	mov	x21, #-0x1              ; =-1
1000cd6a0: d2800033    	mov	x19, #0x1               ; =1
1000cd6a4: f9416c02    	ldr	x2, [x0, #0x2d8]
1000cd6a8: 4f4357ff    	shl.2d	v31, v31, #0x3
1000cd6ac: f9418c0c    	ldr	x12, [x0, #0x318]
1000cd6b0: aa0203f8    	mov	x24, x2
1000cd6b4: f9419402    	ldr	x2, [x0, #0x328]
1000cd6b8: f9419000    	ldr	x0, [x0, #0x320]
1000cd6bc: cb0c02b9    	sub	x25, x21, x12
1000cd6c0: cb000040    	sub	x0, x2, x0
1000cd6c4: 9b0c3000    	madd	x0, x0, x12, x12
1000cd6c8: 9e67001e    	fmov	d30, x0
1000cd6cc: 4e181cde    	mov.d	v30[1], x6
1000cd6d0: 4f4357de    	shl.2d	v30, v30, #0x3
1000cd6d4: f100007f    	cmp	x3, #0x0
1000cd6d8: 540003ed    	b.le	0x1000cd754 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x234>
1000cd6dc: a9430082    	ldp	x2, x0, [x4, #0x30]
1000cd6e0: eb020000    	subs	x0, x0, x2
1000cd6e4: 54000264    	b.mi	0x1000cd730 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x210>
1000cd6e8: 8b090e35    	add	x21, x17, x9, lsl #3
1000cd6ec: d37df124    	lsl	x4, x9, #3
1000cd6f0: d2800006    	mov	x6, #0x0                ; =0
1000cd6f4: 91000403    	add	x3, x0, #0x1
1000cd6f8: d503201f    	nop
1000cd6fc: d503201f    	nop
1000cd700: 8b050ea2    	add	x2, x21, x5, lsl #3
1000cd704: d2800000    	mov	x0, #0x0                ; =0
1000cd708: 91000400    	add	x0, x0, #0x1
1000cd70c: f900005f    	str	xzr, [x2]
1000cd710: 8b040042    	add	x2, x2, x4
1000cd714: eb00007f    	cmp	x3, x0
1000cd718: 54ffff81    	b.ne	0x1000cd708 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x1e8>
1000cd71c: 8b0800a5    	add	x5, x5, x8
1000cd720: eb0600ff    	cmp	x7, x6
1000cd724: 54000180    	b.eq	0x1000cd754 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x234>
1000cd728: 910004c6    	add	x6, x6, #0x1
1000cd72c: 17fffff5    	b	0x1000cd700 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x1e0>
1000cd730: d2800000    	mov	x0, #0x0                ; =0
1000cd734: d503201f    	nop
1000cd738: d503201f    	nop
1000cd73c: d503201f    	nop
1000cd740: eb0000ff    	cmp	x7, x0
1000cd744: 54000080    	b.eq	0x1000cd754 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x234>
1000cd748: 91000800    	add	x0, x0, #0x2
1000cd74c: eb03001f    	cmp	x0, x3
1000cd750: 54ffff81    	b.ne	0x1000cd740 <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x220>
1000cd754: b9400020    	ldr	w0, [x1]
1000cd758: 52800003    	mov	w3, #0x0                ; =0
1000cd75c: 52800002    	mov	w2, #0x0                ; =0
1000cd760: a90f47a1    	stp	x1, x17, [x29, #0xf0]
1000cd764: 910143a1    	add	x1, x29, #0x50
1000cd768: a9052bad    	stp	x13, x10, [x29, #0x50]
1000cd76c: b90103a0    	str	w0, [x29, #0x100]
1000cd770: 90ffffc0    	adrp	x0, 0x1000c5000 <___tblite_exchange_fock_MOD_get_gbocorr_derivs_0d._omp_fn.0+0x3fc>
1000cd774: 911b3000    	add	x0, x0, #0x6cc
1000cd778: a9063fae    	stp	x14, x15, [x29, #0x60]
1000cd77c: a90743ab    	stp	x11, x16, [x29, #0x70]
1000cd780: a90823a9    	stp	x9, x8, [x29, #0x80]
1000cd784: f9004bb6    	str	x22, [x29, #0x90]
1000cd788: a909b3b3    	stp	x19, x12, [x29, #0x98]
1000cd78c: f90057b9    	str	x25, [x29, #0xa8]
1000cd790: ad05ffbe    	stp	q30, q31, [x29, #0xb0]
1000cd794: f9006bb8    	str	x24, [x29, #0xd0]
1000cd798: a90dfbb4    	stp	x20, x30, [x29, #0xd8]
1000cd79c: f90077b7    	str	x23, [x29, #0xe8]
1000cd7a0: 94104a82    	bl	0x1004e01a8 <_tanh+0x1004e01a8>
1000cd7a4: f94023f9    	ldr	x25, [sp, #0x40]
1000cd7a8: a94153f3    	ldp	x19, x20, [sp, #0x10]
1000cd7ac: a9425bf5    	ldp	x21, x22, [sp, #0x20]
1000cd7b0: a94363f7    	ldp	x23, x24, [sp, #0x30]
1000cd7b4: a8d17bfd    	ldp	x29, x30, [sp], #0x110
1000cd7b8: d65f03c0    	ret
1000cd7bc: d65f03c0    	ret
1000cd7c0: d65f03c0    	ret
1000cd7c4: 910004e1    	add	x1, x7, #0x1
1000cd7c8: d2800000    	mov	x0, #0x0                ; =0
1000cd7cc: eb0000ff    	cmp	x7, x0
1000cd7d0: 54ffff60    	b.eq	0x1000cd7bc <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x29c>
1000cd7d4: 91000800    	add	x0, x0, #0x2
1000cd7d8: eb00003f    	cmp	x1, x0
1000cd7dc: 54ffff81    	b.ne	0x1000cd7cc <___tblite_exchange_fock_MOD_get_bocorr_kmatrix+0x2ac>
1000cd7e0: d65f03c0    	ret
