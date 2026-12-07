"""Compare two GXTB_BENCH_DUMP files: python3 compare_grad.py BASELINE CANDIDATE"""
import sys

def load(path):
    lines = open(path).read().split("\n")
    energy = float(lines[0])
    grad = [float(v) for line in lines[1:] if line.strip() for v in line.split()]
    return energy, grad

e0, g0 = load(sys.argv[1])
e1, g1 = load(sys.argv[2])
assert len(g0) == len(g1), "atom count differs"
print(f"dE={e1 - e0:.3e} Eh  max|dG|={max(abs(a - b) for a, b in zip(g0, g1)):.3e} Eh/bohr")
