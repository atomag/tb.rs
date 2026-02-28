#!/usr/bin/env python3
"""
Parse GFN2-xTB parameters from Fortran source and generate Rust code.
"""

import re
import urllib.request

# Constants
EV_TO_HARTREE = 1.0 / 27.21138505
MAX_ELEM = 86
MAX_SHELL = 3

def fetch_fortran_source():
    """Fetch the Fortran source from GitHub."""
    url = "https://raw.githubusercontent.com/tblite/tblite/main/src/tblite/xtb/gfn2.f90"
    with urllib.request.urlopen(url) as response:
        return response.read().decode('utf-8')

def parse_array_3x86(content, array_name):
    """Parse a 3x86 array from Fortran source."""
    # Pattern to find the array definition
    pattern = rf'{array_name}\(0:2, max_elem\) = reshape\(\[&(.*?)\],&\s*shape\({array_name}\)'

    match = re.search(pattern, content, re.DOTALL)
    if not match:
        # Try alternative pattern without shape
        pattern2 = rf'{array_name}\([^)]+\) = reshape\(\[(.*?)\]'
        match = re.search(pattern2, content, re.DOTALL)

    if not match:
        print(f"Warning: Could not find array {array_name}")
        return None

    # Extract values
    values_text = match.group(1)
    # Split by commas, handling newlines and whitespace
    values = []
    for val in re.findall(r'[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?', values_text):
        values.append(float(val))

    return values

def parse_selfenergy(content):
    """Parse p_selfenergy array which has different formatting."""
    # Look for the p_selfenergy definition
    pattern = r'p_selfenergy\(max_shell, max_elem\) = reshape\(\[(.*?)\],&\s*shape\(p_selfenergy\)\) \* evtoau'

    match = re.search(pattern, content, re.DOTALL)
    if not match:
        print("Warning: Could not find p_selfenergy with evtoau multiplier")
        # Try without evtoau
        pattern2 = r'p_selfenergy\([^)]+\) = reshape\(\[(.*?)\]'
        match = re.search(pattern2, content, re.DOTALL)

    if not match:
        return None

    values_text = match.group(1)
    values = []
    for val in re.findall(r'[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?', values_text):
        values.append(float(val))

    return values

def generate_rust_code(selfenergy, kcn, shpoly, refocc):
    """Generate Rust code for parameter initialization."""
    lines = []
    lines.append("// Generated GFN2-xTB parameters for Z=1-86")
    lines.append("")

    # Generate selfenergy assignments
    lines.append("        // Self-energy parameters (in Hartree)")
    for z in range(1, MAX_ELEM + 1):
        idx = (z - 1) * MAX_SHELL
        nshell = get_nshell(z)

        values = []
        has_nonzero = False
        for s in range(nshell):
            if idx + s < len(selfenergy):
                val = selfenergy[idx + s] * EV_TO_HARTREE
                values.append(f"{val:.8f}")
                if abs(val) > 1e-10:
                    has_nonzero = True
            else:
                values.append("0.0")

        if has_nonzero:
            lines.append(f"        // Z={z}")
            for s in range(nshell):
                val = float(values[s])
                if abs(val) > 1e-10:
                    lines.append(f"        selfenergy[{z}][{s}] = {val:.8f};")
    lines.append("")

    # Generate kcn assignments
    lines.append("        // kcn parameters (coordination number shift)")
    for z in range(1, MAX_ELEM + 1):
        idx = (z - 1) * 3  # kcn is indexed by (0:2, max_elem)
        nshell = get_nshell(z)

        has_nonzero = False
        values = []
        for s in range(min(nshell, 3)):
            if idx + s < len(kcn):
                val = kcn[idx + s]
                values.append(val)
                if abs(val) > 1e-10:
                    has_nonzero = True
            else:
                values.append(0.0)

        if has_nonzero:
            lines.append(f"        // Z={z}")
            for s in range(len(values)):
                val = values[s]
                if abs(val) > 1e-10:
                    lines.append(f"        kcn[{z}][{s}] = {val:.8e};")
    lines.append("")

    # Generate shpoly assignments
    lines.append("        // shpoly parameters (shell polynomial)")
    for z in range(1, MAX_ELEM + 1):
        idx = (z - 1) * 3
        nshell = get_nshell(z)

        has_nonzero = False
        values = []
        for s in range(min(nshell, 3)):
            if idx + s < len(shpoly):
                val = shpoly[idx + s]
                values.append(val)
                if abs(val) > 1e-10:
                    has_nonzero = True
            else:
                values.append(0.0)

        if has_nonzero:
            lines.append(f"        // Z={z}")
            for s in range(len(values)):
                val = values[s]
                if abs(val) > 1e-10:
                    lines.append(f"        shpoly[{z}][{s}] = {val:.8f};")
    lines.append("")

    # Generate refocc assignments
    lines.append("        // refocc parameters (reference occupation)")
    for z in range(1, MAX_ELEM + 1):
        idx = (z - 1) * 3
        nshell = get_nshell(z)

        has_nonzero = False
        values = []
        for s in range(min(nshell, 3)):
            if idx + s < len(refocc):
                val = refocc[idx + s]
                values.append(val)
                if abs(val) > 1e-10:
                    has_nonzero = True
            else:
                values.append(0.0)

        if has_nonzero:
            lines.append(f"        // Z={z}")
            for s in range(len(values)):
                val = values[s]
                if abs(val) > 1e-10:
                    lines.append(f"        refocc[{z}][{s}] = {val:.1f};")

    return '\n'.join(lines)


def get_nshell(z):
    """Get number of shells for element Z."""
    # From the Fortran NSHELL array in gfn2.rs
    nshells = [
        1, 2, 2, 2, 2, 2, 2, 2, 2, 3,  # H-Ne (1-10)
        2, 3, 3, 3, 3, 3, 3, 3, 2, 3,  # Na-Ca (11-20)
        3, 3, 3, 3, 3, 3, 3, 3, 3, 2,  # Sc-Zn (21-30)
        3, 3, 3, 3, 3, 3, 2, 3, 3, 3,  # Ga-Kr (31-40)
        3, 3, 3, 3, 3, 3, 3, 3, 2, 3,  # Rb-Cd (41-50)
        3, 3, 3, 3, 3, 3, 2, 3, 3, 3,  # In-Xe (51-60)
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3,  # Cs-Hf (61-70)
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3,  # Ta-Os (71-80)
        3, 3, 3, 2, 2, 2                # Ir-Rn (81-86)
    ]
    return nshells[z - 1] if 1 <= z <= 86 else 0


def main():
    print("Fetching Fortran source...")
    content = fetch_fortran_source()

    print("Parsing p_selfenergy...")
    selfenergy = parse_selfenergy(content)
    print(f"  Found {len(selfenergy)} values")

    print("Parsing p_kcn...")
    kcn = parse_array_3x86(content, 'p_kcn')
    print(f"  Found {len(kcn)} values")

    print("Parsing p_shpoly...")
    shpoly = parse_array_3x86(content, 'p_shpoly')
    print(f"  Found {len(shpoly)} values")

    print("Parsing reference_occ...")
    refocc = parse_array_3x86(content, 'reference_occ')
    print(f"  Found {len(refocc)} values")

    print("\nGenerating Rust code...")
    rust_code = generate_rust_code(selfenergy, kcn, shpoly, refocc)

    # Write output
    output_file = '/Users/boyu/code/ctb.rs/crates/tblite/src/xtb/gfn2_params.inc'
    with open(output_file, 'w') as f:
        f.write(rust_code)

    print(f"Rust code written to {output_file}")


if __name__ == '__main__':
    main()
