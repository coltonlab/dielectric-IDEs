"""
check_A_parallel_plate.py -- Test A of Supplemental Section S10 (Table S2): a parallel-plate capacitor
with two dielectric layers, built from fem2d.py's own element matrices, mesh generator, assembly and
solution steps (a patch test).

The exact capacitance per unit length is  C/eps0 = W / (d1/eps1 + d2/eps2)  for plates of width W and
layers of thicknesses d1 and d2.  Bilinear elements represent the exact (piecewise linear) potential
exactly, so with the interface on a mesh line the finite-element result must agree to rounding error.
With the interface inside a row of elements, each element takes the dielectric constant at its center
(as in fem2d.py), the solver solves a slightly different problem, and the result need not be an upper
bound.

    py fem_checks/check_A_parallel_plate.py        (from the repository folder; under a second)

Expected output (Section S10): on a mesh line, FEM/exact - 1 at the level of rounding error (the paper
gives 2e-15 with 66 nodes and -3e-14 with 861 nodes; the last digits depend on the computer); off mesh
lines, +3.6e-02, -2.5e-02 and +1.9e-03 for 7, 29 and 127 rows of elements.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository folder
from fem2d import KX, KY, graded_axis


def plate(ys, xs, d1, eps1, eps2):
    """C/eps0 of the plate for 1 V, with the plates at y = 0 (V = 0) and y = ys[-1] (V = 1)."""
    d = ys[-1]
    nx, ny = len(xs), len(ys)
    I, J = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing='ij')
    I, J = I.ravel(), J.ravel()
    hx, hy = xs[I + 1] - xs[I], ys[J + 1] - ys[J]
    yc = 0.5 * (ys[J] + ys[J + 1])
    eps = np.where(yc < d1, eps1, eps2)                       # fem2d.py's element-center rule
    nodes = np.stack([J * nx + I, J * nx + I + 1, (J + 1) * nx + I + 1, (J + 1) * nx + I], 1)
    Ke = eps[:, None, None] * ((hy / hx)[:, None, None] * KX + (hx / hy)[:, None, None] * KY)
    n = nx * ny
    K = sp.csr_matrix((Ke.ravel(), (np.repeat(nodes, 4, 1).ravel(), np.tile(nodes, (1, 4)).ravel())),
                      shape=(n, n))
    Yg = np.tile(ys[:, None], (1, nx)).ravel()
    top = Yg > d - 1e-12
    fixed = (Yg < 1e-12) | top
    free = ~fixed
    V = np.where(top, 1.0, 0.0)
    V[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ V[fixed])
    return V @ (K @ V), n


d1, d2, e1, e2, W = 3.0, 7.0, 4.53, 47.0, 5.0                  # lengths in arbitrary units
exact = W / (d1 / e1 + d2 / e2)
print('Test A: two-layer parallel-plate capacitor (d1 = 3, d2 = 7, eps1 = 4.53, eps2 = 47, W = 5)')
for h in (1.0, 0.25):
    xs = graded_axis([0.0, W], [h, h], h, 0.0)
    ys = graded_axis([0.0, d1, d1 + d2], [h] * 3, h, 0.0)
    c, n = plate(ys, xs, d1, e1, e2)
    print(f'  interface on a mesh line, h = {h}: {n:4d} nodes, FEM/exact - 1 = {c / exact - 1:+.2e}')
xs = graded_axis([0.0, W], [1.0, 1.0], 1.0, 0.0)
for ne in (7, 29, 127):
    c, n = plate(np.linspace(0, d1 + d2, ne + 1), xs, d1, e1, e2)
    print(f'  interface OFF mesh lines, {ne:3d} rows of elements: FEM/exact - 1 = {c / exact - 1:+.2e}')
