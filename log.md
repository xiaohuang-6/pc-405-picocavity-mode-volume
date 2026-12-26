# Work Log — PC-000405 (Minimum Optical Mode Volume of a Plasmonic Picocavity)

Chronological record of real iterations, caught bugs, discarded wrong IDs, and numerical fixes encountered while developing this certified `partial result`.

1. **Preflight & duplicate check:** Read the official PC-000405 statement and queried all prior submissions by `xiaohuang-6` (`--state all` via core REST pagination after hitting the 30/min `search/issues` rate limit). Confirmed zero prior `xiaohuang-6` submissions for PC-405 / PC-000405. Title search identified accepted, closed issue `#5835` (`misterjac`, tunable-$\omega_p(r)$ hard-wall electron-fluid bound), which this work explicitly cites and extends.
2. **Primary-source retrieval & wrong-ID catch:** After `export.arxiv.org` returned HTTP 429, searched web citations and downloaded OA arXiv sources directly. Initial guessed IDs `1904.04145` (elastoplastic solids) and `2006.03890` (economic dispatch) were caught immediately by inspecting `\title{}` and deleted, replaced with the true papers `arXiv:1901.03988` (Yang et al., *Nature* 2019) and `arXiv:1904.09279` (Gonçalves et al., *Nat. Commun.* 2020). Extracted PDF text and rendered images via Ghostscript (`gs`) because `pdftotext` was absent; visually inspected Baumberg (`Nano Lett. 22, 5859 (2022)`) pages 2–3 to confirm `E7` and `E8` and `arXiv:2105.06328` Fig. 2 to confirm `E5`.
3. **SymPy derivations (`src/symbolic_proofs.py`) — bugs caught:**
   - Early exploratory HDM virial script wrote `U_K + U_P = U_E` instead of `U_K - U_P = U_E` (and weighted `U_P` by `s` instead of `1-s`); caught and fixed, giving exact virial balance `|U_K - U_P - U_E| < 1e-48 * U_K` in 110-dps Arb.
   - Fixed swapped `km`/`kd` in the planar SPP pole equation and added `sp.expand_complex` in the Feibelman passivity and Chao et al. (`2209.08668`) `Asym` checks.
   - Caught missing `* lv` factor in `alpha_from_mie` (and matched the corresponding `1/(l*df_hi*df_lo)` factor in `src/hdm_sphere_solver.cpp`).
   - Fixed unexpanded `.coeff()` on the spherical-void determinant and sign of `expected_void`; verified planar-limit consistency and exact `eps_m = -1/2 - 3 d_perp/(2a)`.
   - Corrected `V_tilde_baumberg` (missing `a^6` and extra `/2`) and verified exact `pi*a^3/3`.
   - Added exact solid-sphere hard-wall HDM sub-$\omega_p$ cutoff ratios $R_{\mathrm{crit}}^{(\ell)}/\ell_{\mathrm{TF}} = \sqrt{\ell(2\ell+1)(2\ell+3)/(\ell+1)}$ ($\ell=1\dots 4$) to explain the unbound C++ solver cases directly.
4. **110-dps `python-flint` Arb certification (`src/arb_certify.py`) — bugs caught:**
   - Fixed missing `/einf` in `a2` and `a_crit = sqrt(einf*(4*einf+2))*l_TF` (originally `einf*sqrt(6)*l_TF`).
   - Bumped `ctx.dps = 110`, used `.mid()` iterates in golden-section and bisection loops, and increased iteration counts to `360`/`260` to prevent ball-width blowup, certifying $\rho^*$ to `rad=2.035e-76` and $V_{\mathrm{eff}}^{\min}/\ell_{\mathrm{TF}}^3$ to `rad=8.238e-70`.
   - **MIM Newton fix:** Earlier finite-difference undamped Newton (`dq = 1e-25*q`) caused Arb ball blowup and emitted string `"nan"` for `Au_AlOx`, `Au_eff`, and `Na_like`. Replaced with exact analytic derivative `df/dq`, midpoint iterates, and step-halving damping: **25/25** MIM gap-plasmon roots now converge with residual $\le 5.603\times 10^{-110}$, and `Na_like` at $g=0.20\text{ nm}$ ($g_{\mathrm{eff}}=0$) is cleanly flagged `"forward_mode": false` with strict JSON `null` for `Re_over_Im_q` and `V_scale_g_over_Req2_nm3`.
   - Removed an unused stale rational tuple `(2, 1365, 94)` in `certify_raman_and_misc()` and aligned all 6 exact `V_eff/V_R4` rationals with `data/symbolic_results.json`.
   - Changed stdout `out=` path from absolute path to relative `data/arb_results.json` (and likewise in `symbolic_proofs.py` and `make_manifest.py`).
5. **ISO C++17 solver (`src/hdm_sphere_solver.cpp`) — bugs caught:**
   - Earlier output emitted non-RFC-8259 `inf` for Au `R=0.15 nm HW-HDM` and unconverged secant values at Na `R=0.5 nm l=3,4 HW-HDM` (`w_re = 5.8898 eV`, removable zero at $x_L=0$ where both numerator and denominator vanish!) and Na `R=0.5 nm l=4 Feibelman-SRF` (`w_re = -1.1e44`).
   - Added exact linearized complex seed for Feibelman-SRF (fixing `R=0.5 nm l=4` to `w = 2.5330 - 1.8761i eV`, residual `2.22e-16`), damped secant step clamping, removable $x_L=0$ bulk-threshold rejection, `"bound_lsp"` boolean flags, and strict RFC-8259 `null` output for unbound modes. Confirmed the 3 unbound cases match our exact SymPy solid-sphere cutoffs.
6. **Slurm & verification script hygiene:**
   - Moved compute >5 s strictly to Slurm (`-A m5446 -C cpu -q shared -c 2 -t 00:05:00`, no `--mem=4G` to avoid rounding to 3 CPUs).
   - Fixed `verify.sh` line 37 `set -euo pipefail` interaction with `grep` returning exit 1 on 0 leak hits (`|| true`).
   - Suppressed random temp filename stdout from the C++ replay invocation (`>/dev/null`) so double-run `verify.sh` produces byte-identical stdout across runs and clean clones.
   - Strengthened `src/tamper_test.py` with strict RFC-8259 `parse_constant` rejection and `newton_converged` check across all 25 MIM rows.
7. **Primary-source errata audit (`src/validate_errata.py`):** Verified `14/14` verbatim-checked errata (`E1`–`E14`, 5 major: `E1`–`E5`). Fixed missing `sp.expand_complex` on `E4`'s SymPy assertion during development.
