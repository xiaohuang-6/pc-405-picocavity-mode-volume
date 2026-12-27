# PC-000405 — Minimum Optical Mode Volume of a Plasmonic Picocavity

Certified **partial result** advancing the open problem [PC-000405](https://openrsi.foundation/openrsi-physics/#commons/p/PC-000405) (*Minimum optical mode volume of a plasmonic picocavity*, `optics_photonics`, `open`). This submission builds explicitly on accepted Physics Commons issue `#5835` (lossless hard-wall electron-fluid bound with tunable $\omega_p(r)$) and extends the analysis to fixed plasma frequency $\omega_p$, electron spill-out / Feibelman $d$-parameters, passivity and surface Landau damping, electromagnetic sum-rule / bandwidth-averaged bounds (with exact multiple-image midgap constant $8\pi d^3/\zeta(3)$), and exact multipolar comparison of resonant mode volume $V_{\mathrm{eff}}$ vs fourth-power Raman localization volume $V_{\mathrm{Raman}}^{(4)}$. Separate manual literature-reading notes on 14 primary-source errata are documented in [`errata_notes.md`](errata_notes.md).

## Key Contents

- [`proof.md`](proof.md) — Complete derivations, exact theorem statements and proofs, certified numerical tables, benchmark comparisons against published picocavity/picopatch simulations, and honest scope statement.
- [`errata_notes.md`](errata_notes.md) — Separate manual literature-reading notes on 14 primary-source errata (`E1`–`E14`; distinct from the certified bounds, with zero programmatic source-quote matching).
- [`src/symbolic_proofs.py`](src/symbolic_proofs.py) — Exact SymPy proofs of Theorems 1–4 and primary-source algebraic checks (`data/symbolic_results.json`).
- [`src/arb_certify.py`](src/arb_certify.py) — 110-dps outward-rounded `python-flint` (`arb`/`acb`) certification of all void cutoffs, centered $\ell=1$ spherical-void minima over radius ($d=a$), Feibelman passivity bounds, MIM gap-plasmon wavevector limits, electromagnetic sum-rule / power-bandwidth lower bounds, and published-paper benchmarks (`data/arb_results.json`).
- [`src/hdm_sphere_solver.cpp`](src/hdm_sphere_solver.cpp) — Zero-dependency ISO C++17 retarded/nonretarded multipolar ($\ell = 1\dots 40$) LRA, hard-wall HDM, and Feibelman-SRF spherical Mie, Purcell, QNM pole, and mode-volume solver (`data/solver_results.json`).
- [`src/validate_errata.py`](src/validate_errata.py) — Schema consistency check and 7 standalone algebraic/arithmetic calculations for the manual errata notes (`data/errata_ledger.json`; does not verify excerpts against third-party source files).
- [`src/tamper_test.py`](src/tamper_test.py) — 20 independent tamper-rejection tests (including regression checks against `8*pi*d**3` MIM sum-rule, fabricated `verified` flags, and overclaiming a general fixed-$\omega_p$ HDM floor).
- [`src/make_manifest.py`](src/make_manifest.py) — Deterministic SHA-256 `manifest.json` generator.
- [`verify.sh`](verify.sh) — End-to-end deterministic replay script (SymPy + Arb + C++17 double-replay + errata-notes schema check + 20/20 tamper tests + hygiene checks).
- [`check_output.txt`](check_output.txt) — Canonical byte-identical output captured from double-run `verify.sh` on a compute node and verified via fresh remote clean clone.
- [`log.md`](log.md) — Chronological research log recording caught bugs, unit/sign corrections, and design iterations.
- [`trace/events.jsonl`](trace/events.jsonl) — Redacted timestamped `pc-trace/1` session trajectory.

## Reproducing

Requirements: Python 3.11+ with `sympy` and `python-flint`, `g++` (ISO C++17), `bash`.

```bash
./verify.sh
```

## Licensing and Redistribution Notice

- Code (`src/`, `verify.sh`): Apache-2.0 ([`LICENSE`](LICENSE)).
- Prose, derivations, tables, and derived JSON data: CC BY 4.0 ([`LICENSE-PROSE`](LICENSE-PROSE)).
- No copyrighted third-party manuscripts, arXiv tarballs, full `.tex` sources, or PDFs are redistributed in this repository; `data/errata_ledger.json` stores only brief manual-reading locator excerpts (plain-text transcriptions for PDF equations `E7`–`E8`).

## Honest Scope

This work is strictly a **partial result**. The Theorem 1b minimum (`0.95512 nm^3` for Drude Au at $\hbar\omega^*\approx 8.44\text{ eV}$) is strictly the minimum over radius $a$ for the $\ell=1$ mode of a centered spherical void (emitter–metal distance $d=a$, $\eta=0$), **not** a general floor of the fixed-$\omega_p$ hard-wall HDM model over arbitrary geometries or emitter distances (our own C++17 solver gives `0.21534 nm^3` at $h=0$ and `0.54301 nm^3` at $h=0.05\text{ nm}$ for a Drude Au solid sphere of radius $R=0.30\text{ nm}$). It does not perform atomistic first-principles TDDFT simulations of gold/silver picocavities with $d$-band screening, crystallographic facets, molecular coordination bonds, or coupled electron-tunneling QED, and PC-000405 remains open (as restated in `arXiv:2503.00519v2`, Sec. 10).
