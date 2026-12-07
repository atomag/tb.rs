#!/usr/bin/env python3
from __future__ import annotations

import re
import struct
import subprocess
from pathlib import Path

from extract_gxtb_d4srev_tables import DEFAULT_ARCHIVE, read_raw_values, shape_values, table_specs

ROOT = Path(__file__).resolve().parents[1]
INC_PATH = ROOT / "ref/dftd4/src/dftd4/reference.inc"
OUT_PATH = ROOT / "crates/dftd4/src/reference_data.rs"
# Large f64 tables are written as raw little-endian f64 files next to the module.
BIN_DIR = OUT_PATH.with_suffix("")
BINS: dict[str, bytes] = {}

MAX_ELEM = 118
MAX_REF = 7
N_FREQ = 23
N_SEC = 17

refn = [0] * (MAX_ELEM + 1)
refq = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
refh = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
clsq = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
clsh = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
# The original reference specifies negative zero in these three slots.
# The current Fortran source omits the corresponding DATA statements.
for ir, z in ((3, 92), (5, 95), (6, 98)):
    clsh[ir][z] = -0.0
hcount = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
ascale = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
refcovcn = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
refcn = [[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
refsys = [[0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)]
alphaiw = [[[0.0] * (MAX_ELEM + 1) for _ in range(MAX_REF + 1)] for _ in range(N_FREQ)]
sscale = [0.0] * (N_SEC + 1)
secaiw = [[0.0] * (N_SEC + 1) for _ in range(N_FREQ)]


def parse_num(tok: str) -> float:
    tok = tok.strip()
    tok = tok.replace("_wp", "")
    tok = tok.replace("D", "E").replace("d", "e")
    return float(tok)


def parse_int(tok: str) -> int:
    tok = tok.strip()
    tok = tok.replace("_wp", "")
    return int(float(tok))


text = INC_PATH.read_text()

# Remove comments for easier scanning
lines = []
for line in text.splitlines():
    if "!" in line:
        line = line[: line.index("!")]
    lines.append(line)
text = "\n".join(lines)

# Parse vector data blocks first (alphaiw, secaiw)
vec_pat = re.compile(
    r"data\s+([A-Za-z0-9_]+)\s*\(\s*:\s*,\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*/(.*?)/",
    re.IGNORECASE | re.DOTALL,
)

for m in vec_pat.finditer(text):
    name = m.group(1).lower()
    i = int(m.group(2))
    j = int(m.group(3)) if m.group(3) else None
    payload = m.group(4)
    payload = payload.replace("&", " ")
    toks = [t for t in payload.replace("\n", " ").split(",") if t.strip()]
    vals = [parse_num(t) for t in toks]

    if name == "alphaiw":
        if j is None:
            continue
        if not (1 <= i <= MAX_REF and 1 <= j <= MAX_ELEM):
            continue
        if len(vals) != N_FREQ:
            raise ValueError(f"alphaiw({i},{j}) expected {N_FREQ} values, got {len(vals)}")
        for k, v in enumerate(vals):
            alphaiw[k][i][j] = v
    elif name == "secaiw":
        if j is not None:
            continue
        if not (1 <= i <= N_SEC):
            continue
        if len(vals) != N_FREQ:
            raise ValueError(f"secaiw({i}) expected {N_FREQ} values, got {len(vals)}")
        for k, v in enumerate(vals):
            secaiw[k][i] = v

# Remove vector blocks so scalar regex does not pick their internal commas/values
text_wo_vec = vec_pat.sub(" ", text)

# Parse scalar data statements
scalar_pat = re.compile(
    r"data\s+([A-Za-z0-9_]+)\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*/\s*([+-]?(?:\d+\.?\d*|\d*\.\d+)(?:[EeDd][+-]?\d+)?(?:_wp)?)\s*/",
    re.IGNORECASE,
)

for m in scalar_pat.finditer(text_wo_vec):
    name = m.group(1).lower()
    i = int(m.group(2))
    j = int(m.group(3)) if m.group(3) else None
    sval = m.group(4)

    if name == "refn":
        if 1 <= i <= MAX_ELEM:
            refn[i] = parse_int(sval)
        continue

    if j is None:
        if name == "sscale" and 1 <= i <= N_SEC:
            sscale[i] = parse_num(sval)
        continue

    if not (1 <= i <= MAX_REF and 1 <= j <= MAX_ELEM):
        continue

    if name == "refq":
        refq[i][j] = parse_num(sval)
    elif name == "refh":
        refh[i][j] = parse_num(sval)
    elif name == "clsq":
        clsq[i][j] = parse_num(sval)
    elif name == "clsh":
        clsh[i][j] = parse_num(sval)
    elif name == "hcount":
        hcount[i][j] = parse_num(sval)
    elif name == "ascale":
        ascale[i][j] = parse_num(sval)
    elif name == "refcovcn":
        refcovcn[i][j] = parse_num(sval)
    elif name == "refcn":
        refcn[i][j] = parse_num(sval)
    elif name == "refsys":
        refsys[i][j] = parse_int(sval)


def emit_1d_int(name: str, arr: list[int]) -> str:
    vals = ", ".join(str(v) for v in arr)
    return f"pub static {name}: [usize; {len(arr)}] = [{vals}];\n"


def emit_1d_f(name: str, arr: list[float]) -> str:
    vals = ", ".join(repr(v) for v in arr)
    return f"pub static {name}: [f64; {len(arr)}] = [{vals}];\n"


def emit_2d_f(name: str, arr: list[list[float]]) -> str:
    """Store a row-major f64 matrix in `reference_data/<name>.bin`."""
    file = f"{name.lower()}.bin"
    flat = [value for row in arr for value in row]
    BINS[file] = struct.pack(f"<{len(flat)}d", *flat)
    return (
        f"pub static {name}: [[f64; {len(arr[0])}]; {len(arr)}] =\n"
        f'    table::matrix(include_bytes!("{BIN_DIR.name}/{file}"));\n'
    )


def emit_2d_int(name: str, arr: list[list[int]]) -> str:
    rows = []
    for row in arr:
        rows.append("[" + ", ".join(str(v) for v in row) + "]")
    return f"pub static {name}: [[usize; {len(arr[0])}]; {len(arr)}] = [\n    " + ",\n    ".join(rows) + "\n];\n"


def rev_values(name: str) -> list:
    spec = next(spec for spec in table_specs() if spec.name == name)
    return shape_values(read_raw_values(DEFAULT_ARCHIVE, spec, {}), spec)


def emit_alpha() -> str:
    rows = []
    offsets = []
    rev_counts = rev_values("REFN")
    if rev_counts != refn[1:len(rev_counts) + 1]:
        raise ValueError("D4 and revD4 reference counts differ")
    rev = rev_values("ALPHAIW")
    for z, count in enumerate(refn):
        offsets.append(len(rows))
        for ir in range(MAX_REF + 1):
            row = [plane[ir][z] for plane in alphaiw]
            if 0 < z <= len(rev) and ir > 0:
                if struct.pack("<23d", *row) != struct.pack("<23d", *rev[z - 1][ir - 1]):
                    raise ValueError(f"revD4 polarizabilities differ at Z={z}, ref={ir}")
            if 1 <= ir <= count:
                rows.append(row)
            elif any(struct.pack("<d", value) != bytes(8) for value in row):
                raise ValueError(f"nonzero polarizability outside active references at Z={z}, ref={ir}")
    return (
        f"pub static REF_OFFSET: [u16; {len(offsets)}] = {offsets};\n\n"
        + emit_2d_f("ALPHAIW", rows)
        + """
pub fn alpha_row(atomic_number: usize, reference: usize) -> &'static [f64; 23] {
    &ALPHAIW[usize::from(REF_OFFSET[atomic_number]) + reference]
}
"""
    )

content = """// Auto-generated from ref/dftd4/src/dftd4/reference.inc
// Do not edit manually; regenerate with scripts/gen_d4_reference_data.py.
// The f64 matrices are stored as raw little-endian f64 files (row-major) in
// reference_data/ and decoded at compile time.

use mctc::table;

"""
content += emit_1d_int("REFN", refn)
content += "\n"
content += emit_2d_f("REFQ", refq)
content += "\n"
content += emit_2d_f("REFH", refh)
content += "\n"
content += emit_2d_f("CLSQ", clsq)
content += "\n"
content += emit_2d_f("CLSH", clsh)
content += "\n"
content += emit_2d_f("HCOUNT", hcount)
content += "\n"
content += emit_2d_f("ASCALE", ascale)
content += "\n"
content += emit_2d_f("REFCOVCN", refcovcn)
content += "\n"
content += emit_2d_f("REFCN", refcn)
content += "\n"
content += emit_2d_int("REFSYS", refsys)
content += "\n"
content += emit_alpha()
content += "\n"
content += emit_1d_f("SSCALE", sscale)
content += "\n"
content += emit_2d_f("SECAIW", secaiw)

def emit_pair_weights() -> str:
    source = INC_PATH.parent / "data/wfpair.f90"
    blocks = re.findall(r"data\s+weight_factors\(:,\s*(\d+)\)\s*/([^/]+)/", source.read_text(), re.I)
    columns = []
    for number, body in blocks:
        row = [parse_num(token) for token in body.replace("&", "").split(",")]
        if int(number) != len(columns) + 1 or len(row) != MAX_ELEM:
            raise ValueError(f"invalid pair weight column {number}")
        columns.append(row)
    if len(columns) != MAX_ELEM:
        raise ValueError("incomplete D4S pair weights")

    rev = rev_values("WEIGHT_FACTORS")
    indices = []
    palette = {}
    for i, row in enumerate(columns):
        for j, value in enumerate(row):
            key = struct.pack("<d", value)
            if key != struct.pack("<d", columns[j][i]):
                raise ValueError(f"asymmetric D4S pair weight at {i}, {j}")
            if i < len(rev) and j < len(rev) and key != struct.pack("<d", rev[i][j]):
                raise ValueError(f"revD4 pair weight differs at {i}, {j}")
            if j <= i:
                indices.append(palette.setdefault(key, len(palette)))
    values = [struct.unpack("<d", key)[0] for key in palette]
    value_lines = "\n".join(
        "    " + ", ".join(repr(value) for value in values[start : start + 6]) + ","
        for start in range(0, len(values), 6)
    )
    return f"""//! Pairwise CN weighting factors for D4S and revD4.
//! Generated by `scripts/gen_d4_reference_data.py` from `ref/dftd4/src/dftd4/data/wfpair.f90`.

use mctc::env::Real;

pub fn get_wfpair_val(numi: usize, numj: usize) -> Real {{
    let high = numi.max(numj) - 1;
    let low = numi.min(numj) - 1;
    VALUES[usize::from(PAIRS[high * (high + 1) / 2 + low])]
}}

#[rustfmt::skip]
static VALUES: [Real; {len(values)}] = [
{value_lines}
];
static PAIRS: [u8; {len(indices)}] = {indices};
"""


for path, module in ((OUT_PATH, content), (ROOT / "crates/dftd4/src/data/wfpair.rs", emit_pair_weights())):
    formatted = subprocess.run(
        ["rustfmt", "--edition", "2021"], input=module, text=True, capture_output=True, check=True
    )
    path.write_text(formatted.stdout)
    print(f"Wrote {path}")

BIN_DIR.mkdir(exist_ok=True)
for file, data in BINS.items():
    (BIN_DIR / file).write_bytes(data)
    print(f"Wrote {BIN_DIR / file}")
