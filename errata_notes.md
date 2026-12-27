# PC-000405 — Separate Manual Literature-Reading Notes (Errata E1–E14)

> **Scope and verification disclosure:** This document is a **separate literature-reading note**, distinct from the certified mode-volume bounds and proofs in [`proof.md`](proof.md). Every entry below reflects the author's **manual reading** of the cited primary sources (no third-party manuscripts, tarballs, `.tex` sources, or PDFs are redistributed in this repository).
>
> `src/validate_errata.py` does **not** fetch third-party papers and does **not** compare any excerpt against a primary source programmatically (`source_quotes_programmatically_verified = 0`, `source_text_checked_by_script = false` on all 14 entries). It checks only ledger schema consistency (`data/errata_ledger.json`) and executes **7 standalone algebraic/arithmetic calculations** (`E1`, `E3`, `E4`, `E5`, `E6`, `E7`, `E8`). Entries `E7` and `E8` are plain-text transcriptions of printed PDF equations rather than raw LaTeX; `E14` combines two separate short excerpts.

| ID | Severity | Primary Source & Locator | Excerpt Kind | Defect Summary (manual reading) | Standalone Check in Script |
|---|---|---|---|---|---|
| **E1** | major | `arXiv:2503.00519v2` `Fernandez-Dominguez.tex` L87 | `tex_excerpt` | Inverted $\delta_{\mathrm{mL}} \simeq \omega_p/(\sqrt{\varepsilon_\infty}\beta)$ (units $\text{m}^{-1}$) | Yes: `0.08282 nm` vs `1.207e+10 m^-1` |
| **E2** | major | `arXiv:1901.03988` `main.tex` L453 | `tex_excerpt` | Noble/simple metal spill-out signs swapped vs L397 (`-0.5` to `-0.4 nm` Au) | No (manual reading) |
| **E3** | major | `arXiv:2503.00519v2` `Khurgin.tex` L66 | `tex_excerpt` | $k_0 = \omega/v_F \sim 0.34\text{ nm}^{-1}$ off by $2\pi$ | Yes: `2.1429 nm^-1` vs $k_0/(2\pi)=0.3410\text{ nm}^{-1}$ |
| **E4** | major | `arXiv:2209.08668` `Main_text.tex` L500–501 | `tex_excerpt` | Spurious outer `^{-1}` and unmatched `)` on $\mathrm{Asym}(e^{i\theta}\mathbb{U})$ | Yes: SymPy diff $=0$ without `^{-1}` |
| **E5** | major | `arXiv:2105.06328` `text-main-v9.tex` L339, Fig. 2(b,g,h) | `prose_excerpt` | Negative $\Im d_\perp$ for Au violates standalone surface passivity | Yes: at 2.40 eV margin `-0.12094 nm` (see also `arb_certify.py` DL check) |
| E6 | moderate | `arXiv:2503.00519v2` `Khurgin.tex` L82, L85, L89 | `tex_excerpt` | Planar SPP $\gamma_{\mathrm{LD}} = \frac{3}{4}\alpha v_F$ off by factor 2 | Yes: SymPy from Eq. (7) gives $\frac{3}{8}\alpha v_F$ |
| E7 | moderate | Baumberg `Nano Lett. 22, 5859` p. 2, inline & Eq. (4) | `plain_text_equation_transcription` | Missing `3` on $(\mathbf{p}\cdot\hat{\mathbf{r}})\hat{\mathbf{r}}$ (and Eq. 4 omits $\tilde{\alpha}_z$ on $-(0,1)^T$); excerpt is a plain-text rendering of the PDF formula | Yes: on-axis `3*1-1=2` vs `1*1-1=0` |
| E8 | moderate | Baumberg `Nano Lett. 22, 5859` p. 3, left col. | `plain_text_equation_transcription` | $\widetilde{V}\simeq\pi a^3 < 0.01\text{ nm}^3$ (factor of 3); excerpt is a plain-text rendering of the PDF formula | Yes: at $a=0.15\text{ nm}$, $\pi a^3/3=0.00353 < 0.01 < \pi a^3=0.01060$ |
| E9 | minor | `arXiv:2503.00519v2` `Christensen.tex` L162 | `tex_excerpt` | Spill-out parenthetical writes $\Re d_\perp < 0$ (contradicts L142) | No (manual reading) |
| E10 | minor | `arXiv:2503.00519v2` `Christensen.tex` L47 | `tex_excerpt` | Writes $\llbracket\mathbf{D}_\perp\rrbracket$ instead of $\llbracket\mathbf{D}_\parallel\rrbracket$ (cf. Eq. 2 L43) | No (manual reading) |
| E11 | minor | `arXiv:2503.00519v2` `Christensen.tex` L63 | `tex_excerpt` | Writes $r_p/r_p$ instead of $r_p/r_s$ | No (manual reading) |
| E12 | minor | `arXiv:2503.00519v2` `Christensen.tex` L102 | `tex_excerpt` | Stray capital `I` instead of imaginary unit `i` | No (manual reading) |
| E13 | minor | `arXiv:2503.00519v2` `Mortensen.tex` L20 | `tex_excerpt` | Convolution writes $\mathscr{F}(t,\mathbf{r}')$ vs $\mathscr{F}(t',\mathbf{r}')$ | No (manual reading) |
| E14 | minor | `arXiv:2009.04321` L331; `2503.00519v2` `Fernandez-Dominguez.tex` L90 | `combined_tex_excerpts` | $\delta_p$ vs $\delta_L$ (two separate excerpts); $\omega_p=8.81\text{ eV}$ missing $\hbar$ | No (manual reading) |

## Note on Machine-Readable Ledger

`data/errata_ledger.json` stores the short excerpts listed above alongside `"review_basis": "manual_reading"`, `"source_text_checked_by_script": false`, `"math_check_executed"`, and `"source_quotes_programmatically_verified": 0` so that downstream readers cannot mistake manual reading notes for automated source-quote verification.
