# fem_checks: tests of fem2d.py against exact results

The finite-element code `fem2d.py` is the reference for the accuracy of our model (Sec. 4.1 and
Supplemental Section S9 of the paper), so it must itself be right. These scripts are the tests of
Supplemental Section S10 and Table S2: five problems whose answers are known exactly, each exercising a
different part of the solver. Written with Claude (Anthropic), Nov 2026.

The mesh-convergence study of the same section (Fig. S9(b)) and the comparisons of Section S9 are made by
`fem2d.py --paper` in the repository folder.

## How to run

From the repository folder (the scripts import `fem2d.py` and `ide_model.py` from it); numpy and scipy
only. The commands use `py`, the Python launcher on Windows; elsewhere use `python3`.

    py fem_checks/check_A_parallel_plate.py
    py fem_checks/check_BC_exact_te0.py          (add --quick to skip the finest meshes)
    py fem_checks/check_DE.py

| Script | Test of Table S2 | Exact result | Run time |
|---|---|---|---|
| `check_A_parallel_plate.py` | A. Parallel-plate capacitor with two dielectric layers | c = eps0 W/(d1/eps1 + d2/eps2) | under a second |
| `check_BC_exact_te0.py` | B. Electrodes of zero thickness, substrate and air; C. the same under a thick film | conformal mapping (Sec. 4.1) | under a minute |
| `check_DE.py` | D. Tall electrodes; E. outer boundary moved | dc/dt_e -> eps0 eps_gap/s; change of order exp(-2 pi Y/a) | about 10 seconds |

## What each script should print (Section S10)

- **Test A.** With the interface between the layers on a mesh line, FEM/exact - 1 is at the level of
  rounding error (2e-15 with 66 nodes and -3e-14 with 861 nodes in the paper; the last digits depend on the
  computer). With the interface inside a row of elements: +3.6%, -2.5% and +0.19% for 7, 29 and 127 rows.
- **Test B.** Our electrodes (s = 50.27 um, w = 29.78 um): +0.072%, +0.019%, +0.0059% and +0.0027% on meshes
  of 18,690, 51,373, 138,908 and 310,650 nodes, always from above. s = w = 10 um: +0.0037% (208,954 nodes);
  s = 5 um, w = 45 um: +0.0042% (250,496 nodes). Our model at t_e = 0 lies 3 to 8 parts in 10^6 above the
  exact values with the Fourier sums evaluated in full; with the sums cut off after 20,000 modes it falls
  0.045% below for s = 5 um, w = 45 um (0.001% below with 80,000 modes, 0.007% above with 20,000 modes and
  an edge spacing of 5 nm).
- **Test C.** eps_film = 10 and 47: +0.017% to +0.018% with 61,755 nodes and +0.0055% to +0.0056% with
  178,024 nodes.
- **Test D.** The slopes dS/dt_e agree with the parallel-plate prediction to 3.5e-6 and 3.6e-7 with air in
  the gaps, and to about 1e-7 with eps_gap = 10.
- **Test E.** S = 7.2111253, 7.1898272, 7.1897879 and 7.1897881 for Y = a, 2a, 3a and 5a: changes of
  -3.0e-3, -5.5e-6 and +2e-8, against estimates of 1.9e-3, 3.5e-6 and 6.5e-9. The last change has the
  opposite sign because moving the boundary also moves some mesh lines.

## Note on Tests B and C

`fem2d.py` requires electrodes of finite thickness. `check_BC_exact_te0.py` therefore builds, in memory, a
version of it with two small edits: the check t_e > 0 is removed, and the default size of the corner
elements becomes a/4000 when t_e = 0 (the tests set it explicitly). With t_e = 0 the electrode is the row
of nodes at y = 0 from x = s/2 to the center of the electrode. `fem2d.py` itself is not changed; if it is
edited so that these two lines no longer match, the script stops and says so.
