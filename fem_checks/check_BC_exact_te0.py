"""
check_BC_exact_te0.py -- Tests B and C of Supplemental Section S10 (Table S2): electrodes of zero
thickness, for which the capacitance is known exactly from conformal mapping (Sec. 4.1):

    S_exact = (8/pi) (eps_above + eps_below)/2 K(k)/K(k'),   k = sin(pi w / (2a)),   k' = sqrt(1 - k^2).

Test B: substrate (eps 4.53) below and air above, for our electrodes and two other geometries.
Test C: the same with a film thicker than the region (t_p = 3a) in place of the air, eps 10 and 47.
Test B also gives our model's own result at t_e = 0 (ide_model.py), with the Fourier sums evaluated in
full (the default) and cut off after 20,000 modes, as discussed in Section S10.

fem2d.py itself requires t_e > 0.  This script builds, in memory, a version of it with two edits that
allow zero-thickness electrodes: the check t_e > 0 is dropped, and the default corner element size
becomes a/4000 when t_e = 0 (the meshes below set it explicitly).  fem2d.py is not changed.

    py fem_checks/check_BC_exact_te0.py            (from the repository folder; under a minute)
    py fem_checks/check_BC_exact_te0.py --quick    (skips the finest, slowest meshes)

Expected output (Section S10):
  Test B, our electrodes (s = 50.27 um, w = 29.78 um): FEM/exact - 1 = +0.072%, +0.019%, +0.0059%, +0.0027%
    on meshes of 18,690, 51,373, 138,908 and 310,650 nodes; s = w = 10 um: +0.0037% (208,954 nodes);
    s = 5 um, w = 45 um: +0.0042% (250,496 nodes).
  Our model at t_e = 0: 3 to 8 parts in 10^6 above the exact values with full sums; with the sums cut off
    after 20,000 modes, 0.045% below for s = 5 um, w = 45 um, 0.001% below with 80,000 modes, and 0.007%
    above with 20,000 modes and an edge spacing of 5 nm.
  Test C: +0.017% to +0.018% (61,755 nodes) and +0.0055% to +0.0056% (178,024 nodes) for eps 10 and 47.
"""
import os
import sys
import types

import numpy as np
from scipy.special import ellipk                  # NOTE: ellipk takes the parameter m = k**2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the repository folder
sys.path.insert(0, REPO)
from ide_model import IDEGeometry, IDEModel


def fem2d_allowing_zero_thickness():
    """fem2d.py with the two edits described at the top of this file, as a module built in memory."""
    path = os.path.join(REPO, 'fem2d.py')
    with open(path, encoding='utf-8') as fh:
        src = fh.read()
    old_check = ("        if te <= 0:\n"
                 "            raise ValueError('fem2d.py needs electrodes of finite thickness (te_um > 0)')\n")
    old_hc = "        hc = hc_um if hc_um is not None else te / 16.0\n"
    new_hc = "        hc = hc_um if hc_um is not None else (te / 16.0 if te > 0 else a / 4000.0)\n"
    for old in (old_check, old_hc):
        if old not in src:
            raise SystemExit('fem2d.py has changed, so the zero-thickness edits no longer apply. '
                             'Update fem2d_allowing_zero_thickness() in this script. Missing:\n' + old)
    module = types.ModuleType('fem2d_zero_thickness')
    module.__file__ = path
    exec(compile(src.replace(old_check, '').replace(old_hc, new_hc), path, 'exec'), module.__dict__)
    return module


FEM2D = fem2d_allowing_zero_thickness().FEM2D


def S_exact(eta, eps_above, eps_below):
    """Exact S for electrodes of zero thickness between two half-spaces; eta = w/a."""
    k = np.sin(np.pi * eta / 2)
    return 8 / np.pi * (eps_above + eps_below) / 2 * ellipk(k ** 2) / ellipk(1 - k ** 2)


meshes = [(0.05, 0.12), (0.01, 0.06), (0.002, 0.04), (0.0005, 0.03)]     # (corner element h_c in um, growth)
if '--quick' in sys.argv:
    meshes = meshes[:3]

print('Test B: electrodes of zero thickness, air above, eps_sub 4.53 below')
for s, w in [(50.27, 29.78), (10.0, 10.0), (5.0, 45.0)]:
    g = IDEGeometry(s_um=s, w_um=w, te_um=0.0)
    eta = w / (s + w)
    ex = S_exact(eta, 1.0, 4.53)
    print(f'  s = {s} um, w = {w} um (w/a = {eta:.3f}): exact S = {ex:.7f}')
    print(f'    our model, t_e = 0, full sums:            model/exact - 1 = '
          f'{IDEModel(g).S_blank(4.53) / ex - 1:+.1e}')
    print(f'    our model, sums cut off at 20,000 modes:  model/exact - 1 = '
          f'{IDEModel(g, n_terms=20000).S_blank(4.53) / ex - 1:+.1e}')
    if (s, w) == (5.0, 45.0):
        print(f'    our model, sums cut off at 80,000 modes:  model/exact - 1 = '
              f'{IDEModel(g, n_terms=80000).S_blank(4.53) / ex - 1:+.1e}')
        print(f'    our model, 20,000 modes, edge spacing 5 nm: model/exact - 1 = '
              f'{IDEModel(g, n_terms=20000, h_edge_um=0.005).S_blank(4.53) / ex - 1:+.1e}')
    for hc, gr in meshes:
        f = FEM2D(g, blank=True, hc_um=hc, growth=gr)
        print(f'    FEM, h_c {hc} um, growth {gr}: {f.n_nodes:7d} nodes, FEM/exact - 1 = '
              f'{100 * (f.S(1.0, 4.53) / ex - 1):+.4f}%', flush=True)

print('Test C: electrodes of zero thickness under a film filling the region (t_p = 3a), our electrodes')
g = IDEGeometry(te_um=0.0)
a = g.a_um
for ef in (10.0, 47.0):
    ex = S_exact(g.w_um / a, ef, 4.53)
    for hc, gr in meshes[1:3]:
        f = FEM2D(g, t_film_um=3 * a, hc_um=hc, growth=gr)
        print(f'  eps_film {ef}: h_c {hc} um, growth {gr}: {f.n_nodes:7d} nodes, FEM/exact - 1 = '
              f'{100 * (f.S(ef, 4.53) / ex - 1):+.4f}%', flush=True)
