#!/usr/bin/env python3
"""Generate crates/tb-gxtb-scalar/src/raman.rs: g-xTB Raman field-pair kernels.

usage: uv run --no-project --with sympy python scripts/gen_gxtb_raman_kernels.py

Each kernel differentiates one scalar energy E(m, g; p). With the three field
tangents t_a of the moments m, the six field pairs (xx, xy, xz, yy, yz, zz) are
Q_ab = sum_ij t_a[i] t_b[j] d2E/dm_i dm_j, and the kernel returns dQ_ab/dx for the
inputs x its callers need. The energies below restate the Rust energy terms; the
test in crates/tb-gxtb-scalar/src/lib.rs fails when the two disagree, which means
this script needs a matching edit and a rerun.
"""
import pathlib

import sympy as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'crates/tb-gxtb-scalar/src/raman.rs'
PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]


class Distance(sp.Function):
    """|r| of the pair vector; printed once as `r`."""
    nargs = 3

    def fdiff(self, argindex=1):
        return self.args[argindex - 1] / self


RINV = sp.Symbol('rinv', positive=True)


class Damping(sp.Function):
    """AES rank damping f_k(|r|), k = 0..3; the caller passes its value as p[k]."""
    nargs = 2

    def fdiff(self, argindex=2):
        return DampingSlope(*self.args)


class DampingSlope(sp.Function):
    """df_k/d|r|, passed as p[4 + k]."""
    nargs = 2


class Printer:
    """Rust printer that parenthesizes every sum and product explicitly."""

    def __init__(self, names):
        self.names = names

    def doprint(self, expr):
        return self.print(expr)

    def print(self, e):
        if isinstance(e, sp.Symbol):
            return self.names.get(e.name, e.name)
        if isinstance(e, sp.Integer):
            return f'({int(e)}.0)' if e < 0 else f'{int(e)}.0'
        if isinstance(e, sp.Rational):
            return f'({e.p}.0 / {e.q}.0)'
        if isinstance(e, sp.Float):
            return f'({float(e)!r})'
        if e == sp.pi:
            return 'PI'
        if isinstance(e, Distance):
            return 'r'
        if isinstance(e, (Damping, DampingSlope)):
            return f'p[{int(e.args[0]) + (4 if isinstance(e, DampingSlope) else 0)}]'
        if isinstance(e, sp.Add):
            return '(' + ' + '.join(self.print(a) for a in e.args) + ')'
        if isinstance(e, sp.Mul):
            return '(' + ' * '.join(self.print(a) for a in e.args) + ')'
        if isinstance(e, sp.Pow):
            base, exponent = e.args
            b = self.print(base)
            if exponent.is_Integer and exponent < 0:
                # One shared reciprocal per base; powi(-n) would divide once per power.
                inverse = f'(1.0 / {b})'
                return inverse if exponent == -1 else f'{inverse}.powi({-int(exponent)})'
            if exponent.is_Integer:
                return f'{b}.powi({int(exponent)})'
            if exponent.is_Rational and exponent.q == 2:
                root = f'{b}.sqrt()'
                return root if exponent.p == 1 else f'{root}.powi({exponent.p})'
        if isinstance(e, (sp.exp, sp.tanh, sp.erf)):
            return f'{self.print(e.args[0])}.{type(e).__name__}()'
        raise ValueError(f'cannot print {sp.srepr(e)}')


def function(signature, outputs, result, symbols):
    """Rust function computing `outputs` with CSE; unused inputs get a leading `_`.

    `symbols` maps each argument name to its (symbol, Rust expression) pairs.
    """
    # Expanded exponents let CSE see that exp(-(a - b)^2) and exp(-(b - a)^2) agree.
    outputs = [v.replace(lambda x: isinstance(x, sp.exp), lambda x: sp.exp(sp.expand(x.args[0])))
               for v in outputs]
    # Negative powers of |r| become powers of one reciprocal, so only one division remains.
    outputs = [v.replace(lambda x: x.is_Pow and isinstance(x.base, Distance) and x.exp.is_negative,
                         lambda x: RINV**(-x.exp)) for v in outputs]
    temporaries, reduced = sp.cse(outputs, optimizations='basic')
    names = dict(CONSTANTS)
    for values in symbols.values():
        names |= {symbol.name: rust for symbol, rust in values}
    printer = Printer(names)
    used = set().union(*(v.free_symbols for _, v in temporaries), *(v.free_symbols for v in reduced))
    distance = any(v.has(Distance) or v.has(RINV) for v in outputs)
    for prefix, values in symbols.items():
        touched = any(symbol in used for symbol, _ in values) or (prefix == 'g' and distance)
        if not touched:
            signature = signature.replace(f'{prefix}: &', f'_{prefix}: &', 1)
    body = []
    if distance:
        body.append('let r = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();')
    if any(v.has(RINV) for v in outputs):
        body.append('let rinv = 1.0 / r;')
    body += [f'let {s} = {printer.doprint(v)};' for s, v in temporaries]
    body += result(printer, reduced)
    ops = sum(sp.count_ops(v) for _, v in temporaries) + sum(sp.count_ops(v) for v in reduced)
    return ['#[rustfmt::skip]', signature + ' {'] + ['    ' + line for line in body] + ['}'], ops


def kernel(name, doc, nm, ng, np_, energy, wrt):
    m = sp.symbols(f'm_0:{nm}', real=True)
    g = sp.symbols(f'g_0:{ng}', real=True)
    p = sp.symbols(f'p_0:{np_}', real=True)
    t = [sp.symbols(f't{a}_0:{nm}', real=True) for a in range(3)]
    # Shift the moments along two tangents and differentiate once in each shift:
    # this keeps the energy's factored structure, unlike contracting a full Hessian.
    e, d = sp.symbols('shift_a shift_b', real=True)
    variables = {'m': m, 'g': g}
    outputs = []
    for a, b in PAIRS:
        shifted = energy([mi + e * t[a][i] + d * t[b][i] for i, mi in enumerate(m)], g, p)
        q = sp.diff(shifted, e, d).subs({e: 0, d: 0})
        outputs += [sp.diff(q, variables[kind][i]) for kind, i in wrt]
    k = len(wrt)
    p_arg = f'p: &[f64; {np_}], ' if np_ else ''

    def result(printer, reduced):
        lines = [f'let mut out = [[0.0; {k}]; 6];']
        lines += [f'out[{i // k}][{i % k}] = {printer.doprint(v)};' for i, v in enumerate(reduced) if v != 0]
        return lines + ['out']

    def indexed(prefix, values):
        return [(symbol, f'{prefix}[{i}]') for i, symbol in enumerate(values)]

    inputs = {'m': indexed('m', m), 'g': indexed('g', g), 'p': indexed('p', p)}
    tangents = [pair for a in range(3) for pair in indexed(f't[{a}]', t[a])]
    lines, ops = function(
        f'pub fn {name}(m: &[f64; {nm}], g: &[f64; {ng}], {p_arg}t: &[[f64; {nm}]; 3]) -> [[f64; {k}]; 6]',
        outputs, result, inputs | {'t': tangents})
    print(f'{name}: {ops} operations')
    p_param = f', p: &[f64; {np_}]' if np_ else ''
    energy_lines, _ = function(
        f'pub fn {name}(m: &[f64; {nm}], g: &[f64; {ng}]{p_param}) -> f64',
        [energy(m, g, p)], lambda printer, reduced: [printer.doprint(reduced[0])], inputs)
    return '\n'.join([f'/// {doc}'] + lines), '\n'.join(energy_lines)


OFFSET, DAMPING, SCALE = sp.symbols('OFFSET DAMPING SCALE', real=True)
CONSTANTS = {'OFFSET': 'GXTB_TB1_CHARGE_OFFSET', 'DAMPING': 'GXTB_TB1_DAMPING_STRENGTH',
             'SCALE': 'GXTB_TB1_ERF_SCALE'}
half = sp.Rational(1, 2)


def switch(q):
    return 1 + half * DAMPING * (sp.erf((q - OFFSET) * SCALE) + sp.erf((q + OFFSET) * SCALE))


def onsite(m, g, p):
    shell, atom = m
    return g[0] * switch(atom) * shell


def shell_pair(m, g, p):
    left, right = m
    screened, tau = g
    cubic = lambda squared, other, hubbard: tau * hubbard * squared * other / 3
    return screened * left * right + cubic(left**2, right, p[0]) + cubic(right**2, left, p[1])


def quartic(m, g, p):
    return m[0]**4 * g[0] / 24


def repulsion(m, g, p):
    zi, ai, bi, zj, aj, bj = p
    effective = lambda z, a, b, q: z * (1 - a * q + b * q * q)
    return g[0] * effective(zi, ai, bi, m[0]) * effective(zj, aj, bj, m[1])


def dispersion(m, g, p):
    ai, bi, ci, di, aj, bj, cj, dj = p
    return g[0] * (ai + bi * sp.tanh(ci * m[0] + di)) * (aj + bj * sp.tanh(cj * m[1] + dj))


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def quad_vec(q, v):
    return [q[0] * v[0] + q[1] * v[1] + q[3] * v[2],
            q[1] * v[0] + q[2] * v[1] + q[4] * v[2],
            q[3] * v[0] + q[4] * v[1] + q[5] * v[2]]


def quad_trace(a, b):
    return a[0] * b[0] + a[2] * b[2] + a[5] * b[5] + 2 * (a[1] * b[1] + a[3] * b[3] + a[4] * b[4])


def aes(m, g, p):
    """pair::aes_pair_rank_energy; the damping values come from the caller."""
    rx, ry, rz, si, sj = g
    v = [rx, ry, rz]
    r = Distance(rx, ry, rz)
    r2 = r**2
    f3, f5, f7, f9 = [Damping(sp.Integer(i), r) for i in range(4)]
    qi, mui, ti = m[0], m[1:4], m[4:10]
    qj, muj, tj = m[10], m[11:14], m[14:20]
    r3 = r * r2
    r5, r7, r9 = r3 * r2, r3 * r2**2, r3 * r2**3
    r_mui, r_muj = dot3(v, mui), dot3(v, muj)
    ti_r, tj_r = quad_vec(ti, v), quad_vec(tj, v)
    ti_rr, tj_rr = dot3(v, ti_r), dot3(v, tj_r)
    cd = f3 * (si * qj * r_mui - sj * qi * r_muj) / r3
    dd = f5 * si * sj * (r2 * dot3(mui, muj) - 3 * r_mui * r_muj) / r5
    cq = f5 * (qj * ti_rr + qi * tj_rr) / r5
    dq = -f7 * (sj * (5 * ti_rr * r_muj - 2 * dot3(ti_r, muj) * r2)
                - si * (5 * r_mui * tj_rr - 2 * dot3(tj_r, mui) * r2)) / r7
    qq = f9 * (35 * ti_rr * tj_rr - 20 * dot3(ti_r, tj_r) * r2 + 3 * quad_trace(ti, tj) * r2**2) / (3 * r9)
    return cd * p[8] + dd * p[9] + cq * p[10] + dq * p[11] + qq * p[12]


KERNELS = [
    ('tb1', 'First-order onsite term: `[d/dq_shell, d/dq_atom, d/dpotential]`.',
     2, 1, 0, onsite, [('m', 0), ('m', 1), ('g', 0)]),
    ('tb23', 'Screened shell pair plus directed cubic terms: `[d/dq_l, d/dq_r, d/dkernel, d/dtau]`.',
     2, 2, 2, shell_pair, [('m', 0), ('m', 1), ('g', 0), ('g', 1)]),
    ('tb4', 'Quartic shell term: `[d/dq]`.', 1, 1, 0, quartic, [('m', 0)]),
    ('rep', 'Charge-dependent repulsion: `[d/dradial]`.', 2, 1, 6, repulsion, [('g', 0)]),
    ('d4', 'Charge-scaled D4 pair: `[d/dq_i, d/dq_j, d/dcoefficient]`.',
     2, 1, 8, dispersion, [('m', 0), ('m', 1), ('g', 0)]),
    ('aes', 'Anisotropic electrostatics: `[d/drx, d/dry, d/drz, d/dsi, d/dsj]`. `p` holds the four\n'
            '/// rank dampings, their distance slopes and the five rank weights.',
     20, 5, 13, aes, [('g', i) for i in range(5)]),
]


def main():
    header = f'''// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB Raman field-pair kernels, generated by `scripts/gen_gxtb_raman_kernels.py`
//! with SymPy {sp.__version__}. Do not edit; rerun the script after changing an energy.
//!
//! Each kernel returns `[[f64; K]; 6]`: the six field pairs (xx, xy, xz, yy, yz, zz)
//! by the K inputs listed in its doc comment. `energies` restates the differentiated
//! energies; a test checks them against the Rust energy terms.
#![allow(clippy::all, unused_parens)]

use crate::energy::{{{', '.join(CONSTANTS.values())}}};
use std::f64::consts::PI;
'''
    kernels, energies = zip(*(kernel(*spec) for spec in KERNELS))
    energy_module = '#[cfg(test)]\npub(crate) mod energies {\n    use super::*;\n\n'
    energy_module += '\n\n'.join('\n'.join('    ' + line for line in e.split('\n')) for e in energies)
    energy_module += '\n}'
    text = header + '\n' + '\n\n'.join(kernels) + '\n\n' + energy_module + '\n'
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)} ({len(text)} bytes)')


if __name__ == '__main__':
    main()
