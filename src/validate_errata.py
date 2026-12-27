#!/usr/bin/env python3
"""Schema checker and standalone math checks for the manual errata notes (PC-000405).

IMPORTANT HONESTY NOTE:
  The 14 entries in data/errata_ledger.json (summarized separately from the bounds
  in errata_notes.md) represent the author's MANUAL reading of the cited primary
  sources. This script does NOT download third-party papers and does NOT compare
  any excerpt against primary .tex/.pdf files programmatically
  (source_quotes_programmatically_verified = 0; source_text_checked_by_script = False
  on every entry). It only validates ledger schema consistency (required keys, unique
  IDs E1-E14, severities, excerpt length cap, absence of fabricated verification flags)
  and executes 7 standalone algebraic/numerical calculations (E1, E3, E4, E5, E6, E7, E8).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sympy as sp


REQUIRED_KEYS = {
    "id",
    "severity",
    "source",
    "locator",
    "quote_kind",
    "excerpt",
    "defect",
    "corrected",
    "review_basis",
    "source_text_checked_by_script",
    "math_check_executed",
    "check_result",
}
ALLOWED_SEVERITIES = {"major", "moderate", "minor"}
ALLOWED_QUOTE_KINDS = {
    "tex_excerpt",
    "prose_excerpt",
    "plain_text_equation_transcription",
    "combined_tex_excerpts",
}


def build_errata_notes() -> list[dict]:
    entries = []

    # E1: Fernandez-Dominguez et al., arXiv:2503.00519v2 Eq. (6) — inverted delta_mL
    beta_au = math.sqrt(0.6) * 1.39e6  # m/s
    wp_au = 1.30e16  # rad/s
    exact_nm = (beta_au / wp_au) * 1e9
    pub_inv_m = wp_au / beta_au
    assert 0.05 < exact_nm < 0.15 and pub_inv_m > 1e10
    entries.append({
        "id": "E1",
        "severity": "major",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Fernandez-Dominguez/Fernandez-Dominguez.tex L87 (eq:Fernandez-Dominguez-Eq6)",
        "quote_kind": "tex_excerpt",
        "excerpt": r"\delta_{\mathrm{mL}}\sim\frac{1}{k_{\mathrm{mL}}}\simeq\frac{\omega_{p}}{\sqrt{\varepsilon_{\infty}}\beta}",
        "defect": "Expression is inverted: omega_p/(sqrt(eps_inf)*beta) equals |k_mL| (units m^-1), not 1/|k_mL| (units m).",
        "corrected": r"\delta_{\mathrm{mL}}\sim\frac{1}{|k_{\mathrm{mL}}|}\simeq\frac{\sqrt{\varepsilon_{\infty}}\beta}{\omega_{p}}",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": True,
        "check_result": f"standalone calculation: exact={exact_nm:.5f} nm vs published_formula={pub_inv_m:.3e} m^-1",
    })

    # E2: Yang et al., arXiv:1901.03988 (Nature 576, 248, 2019) L453 — both signs inverted
    entries.append({
        "id": "E2",
        "severity": "major",
        "source": "arXiv:1901.03988 (Nature 576, 248-252, 2019)",
        "locator": "main.tex L453 (contradicts main.tex L397 and arXiv:2503.00519v2 Christensen.tex L166-167)",
        "quote_kind": "tex_excerpt",
        "excerpt": r"While noble metals are known to spill outwards ($\Re\dperp>0$), simple metals, \eg Al, spill inwards ($\Re\dperp<0$)",
        "defect": "Both signs and spill-in/spill-out assignments are swapped; noble metals (Au) spill in (Re d_perp < 0, L397 reports -0.5 to -0.4 nm) while simple metals (Al, Na) spill out (Re d_perp > 0).",
        "corrected": "Noble metals (Au, Ag) spill inwards (Re d_perp < 0); simple metals (Al, Na) spill outwards (Re d_perp > 0).",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": False,
        "check_result": "manual reading: self-contradiction vs L397 (-0.5..-0.4 nm for Au-AlOx)",
    })

    # E3: Khurgin, arXiv:2503.00519v2 L66 — k_0 = omega/v_F off by 2*pi
    k0_exact = 3e15 / (1.4e6 * 1e9)
    k0_over_2pi = k0_exact / (2 * math.pi)
    assert abs(k0_over_2pi - 0.341046) < 1e-3 and abs(k0_exact - 2.142857) < 1e-3
    entries.append({
        "id": "E3",
        "severity": "major",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Khurgin/Khurgin.tex L66",
        "quote_kind": "tex_excerpt",
        "excerpt": r"($\omega\sim 3\times 10^{15}\,\mathrm{s}^{-1}$) in Au or Ag ($v_F\sim 1.4\times 10^6\,\mathrm{m/s}$) the value of LD offset wavevector $k_0\sim 0.34\,\mathrm{nm}^{-1}$",
        "defect": "Spurious factor of 1/(2*pi): k_0 = omega/v_F = 2.14 nm^-1, whereas 0.341 nm^-1 equals k_0/(2*pi) = f/v_F.",
        "corrected": r"k_0 = \omega/v_F \approx 2.14\,\mathrm{nm}^{-1}",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": True,
        "check_result": f"standalone calculation: k0={k0_exact:.4f} nm^-1, k0/(2pi)={k0_over_2pi:.4f} nm^-1 (ratio={2*math.pi:.4f})",
    })

    # E4: Chao, Kuate Defo, Molesky & Rodriguez, arXiv:2209.08668 L500-501 — spurious ^-1
    th, cr, ci, gr, gi = sp.symbols("th cr ci gr gi", real=True)
    lhs = sp.expand_complex(sp.im(sp.exp(sp.I * th) * (1 / (cr - sp.I * ci) - (gr - sp.I * gi))))
    rhs = sp.expand_complex(sp.im(sp.exp(sp.I * th) / (cr - sp.I * ci)) + sp.im(sp.exp(-sp.I * th) * (gr + sp.I * gi)))
    assert sp.simplify(lhs - rhs) == 0
    entries.append({
        "id": "E4",
        "severity": "major",
        "source": "arXiv:2209.08668 (Nanophotonics 12, 549-557, 2023)",
        "locator": "Main_text.tex L500-501",
        "quote_kind": "tex_excerpt",
        "excerpt": r"\Asym(e^{i\theta}\U)=\left[\Im{e^{i\theta}/\chi^*} + \Asym(e^{-i\theta}\G))\right]^{-1}",
        "defect": "Spurious outer exponent -1 (and unmatched ')') on the identity for Asym(e^{i theta} U); the inverse belongs only on Asym(e^{i theta} U)^{-1} in Eq. (theta_dual) and Eq. (Born). The sign of +Asym(e^{-i theta} G) checks out algebraically.",
        "corrected": r"\mathrm{Asym}(e^{i\theta}\mathbb{U}) = \Im(e^{i\theta}/\chi^*)\mathbb{I} + \mathrm{Asym}(e^{-i\theta}\mathbb{G})",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": True,
        "check_result": "standalone SymPy check: Asym identity holds without outer ^-1 (diff=0)",
    })

    # E5: Zhou, Zhang & Chen, arXiv:2105.06328 L339 & Fig. 2(b,g,h) — negative Im(d_perp) violates surface passivity
    eps_au = -1.86 + 4.38j
    jump_inv = 1.0 - 1.0 / eps_au
    d_pub = -0.08 - 0.09j
    margin = (d_pub * jump_inv).imag
    di_min = -d_pub.real * jump_inv.imag / jump_inv.real
    assert margin < 0 and di_min > 0
    entries.append({
        "id": "E5",
        "severity": "major",
        "source": "arXiv:2105.06328 (Phys. Rev. B 105, 125419, 2022)",
        "locator": "text-main-v9.tex L339 and FigMainSet2.pdf panels (b, g, h)",
        "quote_kind": "prose_excerpt",
        "excerpt": r"The positive $\mathrm{Im}\{d_\perp\}$ of Na causes more damping in the QNMs, yet the negative $\mathrm{Im}\{d_\perp\}$ of Au seems to mitigate some dissipation.",
        "defect": "Negative Im(d_perp) in the e^{-iwt} convention violates the standalone surface-passivity condition Im(omega d_perp [[eps^-1]]) >= 0 (Chen et al. 2024; arXiv:2503.00519v2 Christensen.tex L204) whenever Re(d_perp) <= 0 and Im(eps_m) > 0, explaining the spurious damping reduction of QSR relative to LRA in Fig. 2(g,h).",
        "corrected": "Standalone passive surface response requires Im(d_perp) >= -Re(d_perp) * Im([[eps^-1]]) / Re([[eps^-1]]) > 0 for Au (Re d_perp < 0).",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": True,
        "check_result": f"standalone calculation: at 2.40 eV, d=-0.08-0.09i nm gives Im(d*[[eps^-1]])={margin:.5f} nm < 0 (min passive Im d={di_min:.5f} nm)",
    })

    # E6: Khurgin, arXiv:2503.00519v2 L89 vs L82/L85 — planar SPP gamma_LD factor of 2
    alpha_dec, vF = sp.symbols("alpha_dec vF", positive=True)
    d_inv_pl = 1 / sp.integrate(2 * sp.exp(2 * alpha_dec * sp.symbols("z", negative=True)), (sp.symbols("z", negative=True), -sp.oo, 0))
    gam_pl = sp.simplify(sp.Rational(3, 8) * vF * d_inv_pl)
    assert sp.simplify(gam_pl - sp.Rational(3, 8) * alpha_dec * vF) == 0
    entries.append({
        "id": "E6",
        "severity": "moderate",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Khurgin/Khurgin.tex L82, L85, L89",
        "quote_kind": "tex_excerpt",
        "excerpt": r"For plasmon polaritons propagating along the metal-dielectric interface, the result $\gamma_\mathrm{LD}= \frac{3}{4}\alpha v_F$",
        "defect": "Factor-of-2 discrepancy with Eq. (7) (L82+L85): for a quasistatic SPP |E|^2 = 2|E_perp|^2 exp(2*alpha*z), d_eff^-1 = |E_perp|^2 / (|E_perp|^2/alpha) = alpha, yielding gamma_LD = (3/8)*alpha*v_F (whereas the sphere result (3/4)*v_F/a is exact for diameter a).",
        "corrected": r"\gamma_{\mathrm{LD}} = \frac{3}{8}\alpha v_F \quad\text{(if }E\propto e^{\alpha z}\text{, or state }E\propto e^{\alpha z/2}\text{)}",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": True,
        "check_result": f"standalone SymPy check from Eq. (7): {gam_pl} vs published (3/4)*alpha_dec*vF",
    })

    # E7: Baumberg, Nano Lett. 2022 p. 2 inline formula & Eq. (4) — missing factor of 3
    exact_on_axis = 3 * 1 - 1
    pub_on_axis = 1 * 1 - 1
    assert exact_on_axis == 2 and pub_on_axis == 0
    entries.append({
        "id": "E7",
        "severity": "moderate",
        "source": "Baumberg, Nano Lett. 22, 5859-5865 (2022), doi:10.1021/acs.nanolett.2c01695",
        "locator": "p. 2, inline dipole formula and Eq. (4) (PDF visual reading; plain-text transcription)",
        "quote_kind": "plain_text_equation_transcription",
        "excerpt": "E_pico(r_hat) = E_nano + [(p.r_hat)r_hat - p]/(4 pi eps_0 r^3)",
        "defect": "Plain-text transcription of printed inline PDF formula. Missing factor of 3 in front of (p.r_hat)r_hat (and Eq. 4 likewise misses 3 on cos(theta)(sin theta, cos theta)^T and omits alpha_z scaling on -(0,1)^T), making the dipole field vanish on axis (theta=0) instead of yielding 2p/(4 pi eps_0 r^3).",
        "corrected": "E_pico(r) = E_nano + [3(p.r_hat)r_hat - p]/(4 pi eps_0 r^3)",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": True,
        "check_result": f"standalone arithmetic check: on-axis (3*1-1)={exact_on_axis} vs transcribed formula (1-1)={pub_on_axis}",
    })

    # E8: Baumberg, Nano Lett. 2022 p. 3 — V_tilde ~ pi a^3 vs exact pi a^3 / 3
    a_au = 0.15
    vt_pub = math.pi * a_au**3
    vt_exact = math.pi * a_au**3 / 3.0
    assert vt_pub > 0.01 and vt_exact < 0.01
    entries.append({
        "id": "E8",
        "severity": "moderate",
        "source": "Baumberg, Nano Lett. 22, 5859-5865 (2022), doi:10.1021/acs.nanolett.2c01695",
        "locator": "p. 3, left column (PDF visual reading; plain-text transcription)",
        "quote_kind": "plain_text_equation_transcription",
        "excerpt": "which gives V_tilde ~= pi a^3 < 0.01 nm^3",
        "defect": "Plain-text transcription of printed PDF text. Factor-of-3 discrepancy: integrating the exterior dipolar excess |E_dip|^2 / |E_tip|^2 over the upper hemisphere r > a gives (pi/3) a^3 = 0.00353 nm^3 < 0.01 nm^3 at a = 0.15 nm, whereas pi a^3 = 0.01060 nm^3 > 0.01 nm^3 (the canonical dispersive Drude hemisphere mode volume including the metal interior is (pi/2) a^3 = 0.00530 nm^3, doubled to pi a^3 only upon anticrossing hybridization).",
        "corrected": r"\widetilde{V}_{\mathrm{out}} = \frac{\pi}{3}a^3 \approx 0.00353\,\mathrm{nm}^3;\quad V_{\mathrm{eff,Drude\,hemi}} = \frac{\pi}{2}a^3 \approx 0.00530\,\mathrm{nm}^3",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": True,
        "check_result": f"standalone calculation: a=0.15 nm: pi*a^3/3={vt_exact:.5f} nm^3 (<0.01), pi*a^3={vt_pub:.5f} nm^3 (>0.01)",
    })

    # E9: Christensen et al., arXiv:2503.00519v2 L162 — sign typo Re d_perp < 0 for spill-out
    entries.append({
        "id": "E9",
        "severity": "minor",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Christensen/Christensen.tex L162",
        "quote_kind": "tex_excerpt",
        "excerpt": r"while Au spills in at typical surface plasmon frequencies ($\Re d_\perp < 0$), it spills out above the plasma frequency ($\Re d_\perp < 0$).",
        "defect": "Sign typo in second parenthetical: spill-out corresponds to Re d_perp > 0, not Re d_perp < 0.",
        "corrected": r"($\Re d_\perp > 0$)",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": False,
        "check_result": "manual reading: contradicts L142 ('spill-out, Re d_eff > 0') in same section",
    })

    # E10: Christensen et al., arXiv:2503.00519v2 L47 — D_perp instead of D_parallel
    entries.append({
        "id": "E10",
        "severity": "minor",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Christensen/Christensen.tex L47 (cf. Eq. 2 L43)",
        "quote_kind": "tex_excerpt",
        "excerpt": r"sourced by the interface-\emph{discontinuities} $\llbracket E_\perp\rrbracket$ and $\llbracket \mathbf{D}_\perp\rrbracket$.",
        "defect": "Subscript typo: Eq. (2) (L43) shows surface polarization is sourced by [[D_parallel]], not [[D_perp]] (which vanishes in classical electrodynamics).",
        "corrected": r"$\llbracket \mathbf{D}_\parallel \rrbracket$",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": False,
        "check_result": "manual reading: mismatch with Eq. (2) L43",
    })

    # E11: Christensen et al., arXiv:2503.00519v2 L63 — r_p/r_p instead of r_p/r_s
    entries.append({
        "id": "E11",
        "severity": "minor",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Christensen/Christensen.tex L63 (Fig. 1 caption)",
        "quote_kind": "tex_excerpt",
        "excerpt": r"complex reflection ratio $r_{\textit{p}}/r_{\textit{p}} = e^{i\Delta}\tan \Psi$ between {\textit{p}}- and {\textit{s}}-polarized light",
        "defect": "Typo: r_p/r_p identically equals 1; ellipsometric ratio is r_p/r_s.",
        "corrected": r"$r_p / r_s = e^{i\Delta}\tan\Psi$",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": False,
        "check_result": "manual reading: r_p/r_p == 1 identically",
    })

    # E12: Christensen et al., arXiv:2503.00519v2 L102 — stray capital I
    entries.append({
        "id": "E12",
        "severity": "minor",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Christensen/Christensen.tex L102 (eq:Christensen-Eq3)",
        "quote_kind": "tex_excerpt",
        "excerpt": r"\llbracket \mathbf{H}_\parallel \rrbracket = I \omega d_\parallel \llbracket \mathbf{D}_\parallel \rrbracket\times \hat{\mathbf{n}}",
        "defect": "Typographic error: capital 'I' instead of imaginary unit 'i' (compare arXiv:2105.06328 L109).",
        "corrected": r"\llbracket \mathbf{H}_\parallel \rrbracket = i \omega d_\parallel \llbracket \mathbf{D}_\parallel \rrbracket\times \hat{\mathbf{n}}",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": False,
        "check_result": "manual reading: imaginary unit typo",
    })

    # E13: Mortensen & Monticone, arXiv:2503.00519v2 L20 — F(t, r') vs F(t', r')
    entries.append({
        "id": "E13",
        "severity": "minor",
        "source": "arXiv:2503.00519v2 (Optical Materials Express 15, 1544, 2025)",
        "locator": "Contributions/Mortensen/Mortensen.tex L20 (eq:Mortensen:Eq1)",
        "quote_kind": "tex_excerpt",
        "excerpt": r"\mathscr{Z}(t,\boldsymbol{r})= \int_{-\infty}^t dt'\,\int d\boldsymbol{r}'\, \chi(t-t'; \boldsymbol{r},\boldsymbol{r}') \mathscr{F}(t,\boldsymbol{r}')",
        "defect": "Integration variable typo: temporal convolution requires F(t', r'), not F(t, r').",
        "corrected": r"\mathscr{F}(t',\boldsymbol{r}')",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": False,
        "check_result": "manual reading: convolution argument mismatch with dt'",
    })

    # E14: Fernandez-Dominguez L90 (missing hbar) & Li et al. 2009.04321 L331 (delta_p vs delta_L)
    entries.append({
        "id": "E14",
        "severity": "minor",
        "source": "arXiv:2009.04321 (Phys. Rev. Lett. 126, 257401, 2021) & arXiv:2503.00519v2 L90",
        "locator": "QHDM_QNM_text_V5.tex L325/L331; Fernandez-Dominguez.tex L90",
        "quote_kind": "combined_tex_excerpts",
        "excerpt": r"[2009.04321 L331] $\delta_\mathrm{p}=3.74{\times}10^{14}$ rad/s  |  [2503.00519v2 L90] $\omega_p = 8.81$\,eV",
        "defect": "Symbol typos (two separate excerpts): arXiv:2009.04321 L331 labels the Lorentzian damping parameter delta_L (Eq. L325) as delta_p; arXiv:2503.00519v2 Fernandez-Dominguez.tex L90 writes omega_p = 8.81 eV without hbar (contrasting hbar gamma = 0.075 eV immediately beside it).",
        "corrected": r"\delta_{\mathrm{L}} = 3.74\times 10^{14}\,\mathrm{rad/s};\quad \hbar\omega_p = 8.81\,\mathrm{eV}",
        "review_basis": "manual_reading",
        "source_text_checked_by_script": False,
        "math_check_executed": False,
        "check_result": "manual reading: two separate symbol/unit inconsistencies",
    })

    return entries


def validate_schema(entries: list[dict]) -> None:
    expected_ids = [f"E{i}" for i in range(1, 15)]
    ids = [e.get("id") for e in entries]
    assert ids == expected_ids, f"Unexpected IDs: {ids}"
    for e in entries:
        assert "verified" not in e, f"{e['id']} must not carry fabricated 'verified' flag"
        missing = REQUIRED_KEYS - set(e.keys())
        assert not missing, f"{e['id']} missing keys: {missing}"
        assert e["severity"] in ALLOWED_SEVERITIES
        assert e["quote_kind"] in ALLOWED_QUOTE_KINDS
        assert e["review_basis"] == "manual_reading"
        assert e["source_text_checked_by_script"] is False
        assert isinstance(e["math_check_executed"], bool)
        assert 0 < len(e["excerpt"]) <= 260, f"{e['id']} excerpt length out of bounds"


def main() -> None:
    entries = build_errata_notes()
    validate_schema(entries)
    majors = [e["id"] for e in entries if e["severity"] == "major"]
    math_checked = sum(1 for e in entries if e["math_check_executed"])
    out_path = Path(__file__).resolve().parent.parent / "data" / "errata_ledger.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "problem": "PC-000405",
        "note": (
            "Author's manual literature-reading notes, separated from the certified bounds "
            "(see errata_notes.md). This script checks only ledger schema consistency and "
            "executes 7 standalone algebraic/numerical calculations; it does NOT compare "
            "excerpts against third-party source files."
        ),
        "total_errata": len(entries),
        "manual_reading_entries": len(entries),
        "math_checked_count": math_checked,
        "source_quotes_programmatically_verified": 0,
        "major_errata": majors,
        "errata": entries,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"ERRATA_NOTES_SCHEMA_CHECK={payload['manual_reading_entries']}/{payload['total_errata']} "
        f"math_checks={math_checked}/{payload['total_errata']} "
        f"source_quotes_programmatically_verified=0 majors={majors}"
    )


if __name__ == "__main__":
    main()
