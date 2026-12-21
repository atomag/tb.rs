"""Run with atomli_sym installed. Verify the blocks used in crates/mctc/src/sph.rs."""
from atomli_sym import S, Expression

x = S("x0", "x1", "x2")  # centered mobile point
y = S("y0", "y1", "y2")  # already aligned reference
w = S("w0", "w1", "w2")  # infinitesimal rotation
k, d = S("k", "d")


def cross(a, b):
    return [a[i-2]*b[i-1] - a[i-1]*b[i-2] for i in range(3)]


def at_zero(expr):
    for t in w:
        expr = expr.replace(t, 0)
    return expr.expand()


# Second-order Taylor expansion of exp([w]x) y suffices at w=0.
dy = cross(w, y)
ddy = cross(w, dy)
loss = sum((x[i]-y[i]-dy[i]-ddy[i]/2)**2 for i in range(3))/2
dot = sum(a*b for a, b in zip(x, y))
for i in range(3):
    g = loss.derivative(x[i])
    assert at_zero(g - (x[i]-y[i])) == 0
    for j in range(3):
        # Mixed block B = [y]x. Sum rotational blocks over all points.
        assert at_zero(g.derivative(w[j]) + dy[i].derivative(w[j])) == 0
        a = dot*int(i == j) - (x[i]*y[j]+x[j]*y[i])/2
        assert at_zero(loss.derivative(w[i]).derivative(w[j]) - a) == 0

# Eliminate w via stationarity: dw/dx = -A^+ B^T. Centering adds P.
# For d = 2*sum(loss)/N, d'' = 2/N (P - B A^+ B^T).
v = k * Expression.exp(-d)
assert (v.derivative(d)+v).expand() == 0
assert (v.derivative(d).derivative(d)-v).expand() == 0
print("Verified alignment and Gaussian derivatives through second order.")
