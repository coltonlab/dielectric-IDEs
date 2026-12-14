"""
check_DE.py -- Tests D and E of Supplemental Section S10 (Table S2).

Test D (tall electrodes): when t_e is many times the gap s, each gap becomes a parallel-plate capacitor
whose height grows with t_e, so the capacitance per unit length must increase at the rate eps0 eps_gap / s,
that is  dS/dt_e -> 8 eps_gap / (pi s)  in the units of fem2d.py.  s = 10 um, w = 70 um, t_e = 20, 40, 60 um,
with air in the gaps and with eps_gap = 10 (a film that fills only the gaps, t_p = t_e).

Test E (outer boundary): fem2d.py sets V = 0 at y = +-Y.  The slowest Fourier component of the potential
decays as exp(-pi|y|/a), so moving the boundary from Y to a larger value should change the capacitance by
a fraction of order exp(-2 pi Y/a).  MAPbI3-like film (eps 47, t_p = 437.8 nm) on quartz (eps 4.53),
default mesh, Y = a, 2a, 3a and 5a.

    py fem_checks/check_DE.py        (from the repository folder; about 10 seconds)

Expected output (Section S10): Test D slopes within 3.5e-6 and 3.6e-7 of the prediction with air in the
gaps, within 1e-7 with eps_gap = 10.  Test E: S = 7.2111253, 7.1898272, 7.1897879, 7.1897881, i.e.
changes of -3.0e-3, -5.5e-6 and +2e-8, against estimates exp(-2 pi Y/a) of 1.9e-3, 3.5e-6 and 6.5e-9 for the
previous positions (the last change has the opposite sign because moving the boundary also moves mesh lines).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository folder
from ide_model import IDEGeometry
from fem2d import FEM2D

print('Test D: tall electrodes, s = 10 um, w = 70 um, t_e = 20, 40, 60 um')
for label, blank, ef in [('air in the gaps', True, 1.0), ('eps 10 in the gaps (t_p = t_e)', False, 10.0)]:
    tes = [20.0, 40.0, 60.0]
    Ss = []
    for te in tes:
        g = IDEGeometry(s_um=10.0, w_um=70.0, te_um=te)
        f = FEM2D(g, t_film_um=None if blank else te, blank=blank, hc_um=0.05, growth=0.06, hy_max_um=1.0)
        Ss.append(f.S(ef, 4.53))
    slopes = np.diff(Ss) / np.diff(tes)
    predicted = 8 * ef / (np.pi * 10)
    print(f'  {label}: slopes {", ".join(f"{x:.7f}" for x in slopes)} per um; predicted {predicted:.7f}; '
          f'slope/predicted - 1 = {", ".join(f"{x / predicted - 1:+.1e}" for x in slopes)}')

print('Test E: outer boundary at y = +-Y, MAPbI3-like film, default mesh')
g = IDEGeometry()
prev = None
for Yf in (1.0, 2.0, 3.0, 5.0):
    f = FEM2D(g, 0.4378, y_extent_in_a=Yf)
    S = f.S(47.0, 4.53)
    line = f'  Y = {Yf:.0f}a: S = {S:.7f} ({f.n_nodes} nodes)'
    if prev is not None:
        line += f'; change from Y = {prev[0]:.0f}a: {S / prev[1] - 1:+.1e} (estimate {np.exp(-2 * np.pi * prev[0]):.1e})'
    print(line)
    prev = (Yf, S)
