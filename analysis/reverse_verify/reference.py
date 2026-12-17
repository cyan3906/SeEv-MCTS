"""Reference solutions (key intermediate quantities) for the ten type-C problems, computed independently."""
import itertools, math
from fractions import Fraction
import sympy as sp
import numpy as np

print("== id 3: critical radius^2 / ratio")
crit2 = (200 - 42) ** 2 - 42 ** 2
print("   (200-42)^2-42^2 =", crit2, " ratio =", Fraction(crit2, 200 ** 2), " p+q =", sum(Fraction(crit2, 200 ** 2).as_integer_ratio()))

print("== id 5: cos(theta)")
th = sp.symbols("theta", positive=True)
Ap = sp.Matrix([sp.cos(th), sp.sin(th)])          # B=(0,0), A=(1,0); A rotated ccw about B
rot_cw = sp.Matrix([[sp.cos(th), sp.sin(th)], [-sp.sin(th), sp.cos(th)]])
Bp = Ap + rot_cw * (-Ap)                           # B rotated cw about A'
AB2 = sp.simplify((Bp - sp.Matrix([1, 0])).dot(Bp - sp.Matrix([1, 0])))
c = sp.symbols("c")
eq = sp.simplify(AB2.rewrite(sp.cos)).subs(sp.cos(th), c)
sol = sp.solve(sp.Eq(sp.expand_trig(AB2), sp.Rational(16, 9)), th)
vals = [sp.nsimplify(sp.cos(s)) for s in sol]
print("   |AB'|^2 =", sp.simplify(AB2), " cos(theta) candidates:", [sp.simplify(v) for v in vals])

print("== id 12: plane T, D, r")
x, y = sp.symbols("x y")
A, B, C = sp.Matrix([0, 0]), sp.Matrix([6, 0]), sp.Matrix([0, 4])
G = (A + B + C) / 3
n = (C - B); n = sp.Matrix([n[1], -n[0]]) / sp.sqrt(n.dot(n))   # unit normal of BC in plane
D = G - 2 * n.dot(G - B) * n
print("   centroid", list(G), " D =", [sp.nsimplify(v) for v in D])
nx, ny, nz, d, r = sp.symbols("nx ny nz d r", real=True)
centers = [(A, 1), (B, 2), (C, 3), (D, r)]
eqs = [nx * p[0] + ny * p[1] + nz * rad - d - rad for p, rad in centers] + [nx**2 + ny**2 + nz**2 - 1]
for s in sp.solve(eqs, [nx, ny, nz, d, r], dict=True):
    print("   solution:", {k: sp.nsimplify(v) for k, v in s.items()})

print("== id 14: equiangular pentagon, perimeter^2")
def closure(sides):
    ang = [0, 72, 144, 216, 288]
    return sum(s * math.cos(math.radians(a)) for s, a in zip(sides, ang)), sum(s * math.sin(math.radians(a)) for s, a in zip(sides, ang))
from scipy.optimize import fsolve
res = set()
for seed in range(40):
    rng = np.random.default_rng(seed)
    def F(v):
        a, b, c3 = v
        # remaining two sides from closure
        ang = [0, 72, 144, 216, 288]
        M = np.array([[math.cos(math.radians(ang[3])), math.cos(math.radians(ang[4]))], [math.sin(math.radians(ang[3])), math.sin(math.radians(ang[4]))]])
        rhs = -np.array(closure([a, b, c3, 0, 0]))
        d4, e5 = np.linalg.solve(M, rhs)
        s = [a, b, c3, d4, e5]
        # diagonals: skip-one vertices; in an equiangular pentagon diagonal_i^2 = s_i^2+s_{i+1}^2+2 s_i s_{i+1} cos72 -> with 108 interior angle
        diag2 = [s[i] ** 2 + s[(i + 1) % 5] ** 2 - 2 * s[i] * s[(i + 1) % 5] * math.cos(math.radians(108)) for i in range(5)]
        return [sum(t * t for t in s) - 308, sum(diag2) - 800, 0.0]
    try:
        v, info, ier, _ = fsolve(F, rng.uniform(2, 12, 3), full_output=True)
        if ier == 1 and np.allclose(F(v)[:2], 0, atol=1e-7):
            ang = [0, 72, 144, 216, 288]
            M = np.array([[math.cos(math.radians(ang[3])), math.cos(math.radians(ang[4]))], [math.sin(math.radians(ang[3])), math.sin(math.radians(ang[4]))]])
            d4, e5 = np.linalg.solve(M, -np.array(closure([v[0], v[1], v[2], 0, 0])))
            s = [v[0], v[1], v[2], d4, e5]
            if min(s) > 0:
                res.add(round(sum(s) ** 2, 4))
    except Exception:
        pass
print("   perimeter^2 values found:", sorted(res))
for p2 in sorted(res):
    for nn in range(2, 2000):
        m = p2 / math.sqrt(nn)
        if abs(m - round(m)) < 1e-3 and all(nn % (q * q) for q in range(2, int(nn ** .5) + 1)):
            print(f"   {p2} = {round(m)} sqrt({nn}) -> m+n = {round(m) + nn}"); break

print("== id 18: area as a function of AB, count")
count = 0
areas = {}
for xx in range(9, 2026):
    pts = [(0, 0), (xx, 0)]
    h = [0, 135, 45, 180, 270]
    L = [xx, 14 * math.sqrt(2), 6 * math.sqrt(2), xx - 8, 20]
    P = [(0.0, 0.0)]
    for l, a in zip(L[:4], h[:4]):
        P.append((P[-1][0] + l * math.cos(math.radians(a)), P[-1][1] + l * math.sin(math.radians(a))))
    area = 0.5 * abs(sum(P[i][0] * P[(i + 1) % 5][1] - P[(i + 1) % 5][0] * P[i][1] for i in range(5)))
    if abs(area / 16 - round(area / 16)) < 1e-6:
        count += 1
    areas[xx] = area
print("   AB range 9..2025, area multiple of 16 count =", count, " (area at AB=20:", round(areas[20], 3), ")")

print("== id 21: circle-parabola tangency radii")
u = sp.symbols("u", nonnegative=True)
f = u + (u / 2 - 41) ** 2
print("   critical u:", sp.solve(sp.diff(f, u), u), " f(80) =", f.subs(u, 80), " f(0) =", f.subs(u, 0), " -> r = 9 and 41, sum =", 9 + 41)

print("== id 23: AB=BC=b, AC=a")
sols = []
for b in range(1, 400):
    for a in range(1, 2 * b):
        s = (2 * b + a) / 2
        area = math.sqrt(max(s * (s - b) * (s - b) * (s - a), 0))
        if area == 0: continue
        rin = area / s
        # AI = sqrt(rin^2 + (s - BC)^2) with tangent length from A = s - BC = s - b
        AI = math.sqrt(rin ** 2 + (s - b) ** 2)
        if abs(AI - round(AI)) < 1e-9:
            if abs((2 * b + a) * 6 - 125 * (a + 2 * round(AI))) < 1e-9:
                sols.append((b, a, round(AI)))
print("   (AB, AC, AI) solutions:", sols[:5], " min AB =", min(s[0] for s in sols) if sols else None)

print("== id 25: BD, CD, AE, AF")
tot = 0
for k in range(1, 40):
    BD, CD = 8 * k, 9 * k
    AE, AF = 200 - Fraction(BD ** 2, 200), 225 - Fraction(CD ** 2, 225)
    if AE.denominator == 1 and AF.denominator == 1 and AE > 0 and AF > 0:
        print(f"   k={k}: BD={BD} CD={CD} BC={BD+CD} AE={AE} AF={AF}"); tot += BD + CD
print("   sum BC =", tot)

print("== id 27: tetrahedron AB=10, CD=18, other edges 5*sqrt(10)")
a = 5 * sp.sqrt(10)
Ax, Bx = sp.Matrix([-5, 0, 0]), sp.Matrix([5, 0, 0])
cy, cz = sp.symbols("cy cz", real=True)
# C and D lie in plane x=0: AC=BC=a -> |C|^2 = a^2 - 25
Cpt = sp.Matrix([0, sp.sqrt(a ** 2 - 25), 0]); Dpt = sp.Matrix([0, 0, sp.sqrt(a ** 2 - 25)])
# need CD = 18 -> place C, D at angle: |C|=|D|=w, CD=18
w = sp.sqrt(a ** 2 - 25)
Cpt = sp.Matrix([0, w, 0]); Dpt = sp.Matrix([0, w * sp.cos(sp.symbols('phi')), w * sp.sin(sp.symbols('phi'))])
phi = sp.symbols('phi')
phi_val = sp.solve(sp.Eq((Dpt - Cpt).dot(Dpt - Cpt), 324), phi)[0]
Dpt = Dpt.subs(phi, phi_val)
pts = [Ax, Bx, Cpt, Dpt]
S = sp.Matrix(sp.symbols("sx sy sz"))
Ssol = sp.solve([(S - p).dot(S - p) - (S - pts[0]).dot(S - pts[0]) for p in pts[1:]], list(S), dict=True)[0]
Spt = S.subs(Ssol)
def area(p, q, r_): return sp.sqrt(((q - p).cross(r_ - p)).dot((q - p).cross(r_ - p))) / 2
faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
areas = [sp.simplify(area(*[pts[i] for i in f_])) for f_ in faces]
vol = sp.Abs((pts[1] - pts[0]).dot((pts[2] - pts[0]).cross(pts[3] - pts[0]))) / 6
Rpt = sum((areas[i] * pts[j] for i, j in zip(range(4), [3, 2, 1, 0])), sp.zeros(3, 1)) / sum(areas)
RS = sp.nsimplify(sp.simplify(sp.sqrt((Rpt - Spt).dot(Rpt - Spt))))
print("   circumcenter S =", [sp.simplify(v) for v in Spt], " incenter R =", [sp.simplify(v) for v in Rpt])
print("   RS =", RS, "~", float(RS))
