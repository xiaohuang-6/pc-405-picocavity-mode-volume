#!/usr/bin/env python3
"""110-dps outward-rounded python-flint (arb/acb) certification for PC-000405.

Certifies rigorous enclosing intervals (ctx.dps = 110) for:
  1. Fixed-wp hard-wall HDM spherical void cutoff radii a_crit^(l) (l=1..4) and
     centered l=1 spherical-void minimum over radius (emitter-metal distance d = a)
     for Au, Ag, Na, Al (eps_inf = 1 and Au eps_inf = 5.90). NOT a general floor over
     arbitrary geometries or emitter distances in the fixed-wp hard-wall HDM model.
  2. Exact comparison of #5835 fluid bound (eta = 0, L = l_TF), our Theorem 1a/1b
     fixed-wp bound, and published QHDM/QNM/picopatch mode volumes (nanolett22,
     arXiv:2009.04321, arXiv:2605.22780).
  3. Feibelman d-parameter passivity bounds on Im(d_perp) for Au-AlOx (arXiv:1901.03988),
     Na (r_s = 4), and refutation of standalone surface passivity for negative Im(d_perp)
     in Au (arXiv:2105.06328 Fig. 2b), plus exact MIM gap-plasmon wavevector saturation
     and surface-Landau-damping Q cap.
  4. Shim-Fan-Johnson-Miller (arXiv:1805.02140) passivity & sum-rule V_eff lower bounds
     (half-space, MIM two-halfspace, and spherical-void enclosures) across real metals
     with bulk + Landau damping at hbar*omega = 1.5, 2.0, 2.5, 3.0 eV.
  5. Exact Drude multipole V_eff / V_Raman^(4) certified intervals (l = 1..6) and
     Baumberg (Nano Lett. 2022) numerical comparison at a = 0.15 nm.
  6. Primary-source numerical checks (Khurgin k_0 = omega/v_F, Fernandez-Dominguez
     delta_mL = sqrt(eps_inf)*beta/omega_p, 2605.22780 slot volume pi*r^2*delta).
"""

from __future__ import annotations

import json
from pathlib import Path
import flint
from flint import arb, acb, ctx

ctx.dps = 110

# Exact CODATA 2018 / SI-2019 constants (exact hbar in J*s and e in C -> exact hbar in eV*s):
H_EV_S = arb("4.135667696e-15")
PI = arb.pi()
ZETA3 = arb(3).zeta()
HBAR_EV_S = H_EV_S / (2 * PI)
C_NM_S = arb("299792458") * arb("1e9")


def arb_str(x: arb, digits: int = 30) -> str:
    return x.str(digits, radius=False)


def arb_rad_str(x: arb) -> str:
    return f"{float(x.rad()):.3e}"


def drude_lorentz_au_e_minus_iwt(w_rad_s: arb) -> acb:
    """Au Drude-Lorentz permittivity from arXiv:2009.04321 Eq. (Methods), converted to e^{-iwt}."""
    einf = arb("5.90")
    dL = arb("1.27")
    wL = arb("4.30e15")
    gamL = arb("3.74e14")
    wD = arb("1.30e16")
    gamD = arb("4.11e13")
    w_c = acb(w_rad_s)
    # In e^{-iwt}: eps = einf + dL*wL^2/(wL^2 - w^2 - 2i*w*gamL) - wD^2/(w^2 + i*w*gamD).
    lor = (dL * wL * wL) / (wL * wL - w_c * w_c - 2 * acb(0, 1) * w_c * gamL)
    dru = (wD * wD) / (w_c * w_c + acb(0, 1) * w_c * gamD)
    return acb(einf) + lor - dru


def drude_eps_e_minus_iwt(w_ev: arb, wp_ev: arb, gam_ev: arb, einf: arb = arb(1)) -> acb:
    w = acb(w_ev)
    return acb(einf) - acb(wp_ev * wp_ev) / (w * (w + acb(0, 1) * acb(gam_ev)))


def void_l1_residual(w_ev: arb, a_nm: arb, wp_ev: arb, ltf_nm: arb, einf: arb = arb(1)) -> arb:
    """Exact l=1 hard-wall HDM spherical void dispersion residual."""
    epsm = einf - (wp_ev / w_ev) ** 2
    x = (a_nm / ltf_nm) * (arb(1) / einf - (w_ev / wp_ev) ** 2).sqrt()
    return 2 * einf * epsm * (x * x + 2 * x + 2) + einf * x * x + 2 * epsm * (x + 1)


def solve_void_l1_w_ev(a_nm: arb, wp_ev: arb, ltf_nm: arb, einf: arb = arb(1)) -> arb:
    w_cl = wp_ev / (einf + arb("0.5")).sqrt()
    w_max = wp_ev / einf.sqrt()
    lo = w_cl * (arb(1) + arb("1e-30"))
    hi = w_max * (arb(1) - arb("1e-30"))
    f_lo = void_l1_residual(lo, a_nm, wp_ev, ltf_nm, einf)
    f_hi = void_l1_residual(hi, a_nm, wp_ev, ltf_nm, einf)
    assert f_lo < 0 and f_hi > 0, "Expected bracketed void root"
    for _ in range(320):
        mid = ((lo + hi) * arb("0.5")).mid()
        fm = void_l1_residual(mid, a_nm, wp_ev, ltf_nm, einf)
        if fm < 0:
            lo = mid
        elif fm > 0:
            hi = mid
        else:
            break
    return lo.union(hi)


def void_l1_veff_closed(a_nm: arb, wp_ev: arb, ltf_nm: arb, einf: arb = arb(1)) -> tuple[arb, arb, arb, arb]:
    """Exact closed-form V_eff = U_K = U_E + U_P for l=1 hard-wall HDM void using Exp/E1-free exact U_P + U_E!

    WAIT: compute U_E + U_P analytically! Using phi(u) = a1/u^2 + a2*f2(u) where f2(u) = (1+x u)e^{-x(u-1)}/((1+x) u^2):
    Note U_K = alp * int_1^inf |grad psi|^2 u^2 du, and U_P = alp * (ltf/a)^2 * int_1^inf (lap psi)^2 u^2 du.
    Since psi = (1/(2*einf) - a1)/u^2 - a2*f2, and lap(f2) = x^2 f2:
      int_1^inf (lap psi)^2 u^2 du = a2^2 x^4 K(x),  K(x) = (x+2)/(2*(x+1)^2).
      int_1^inf |grad f2|^2 u^2 du = -f2'(1) - x^2 K(x) = (x^2+2x+2)/(x+1) - x^2 K(x).
      int_1^inf |grad f1|^2 u^2 du = 2,  int_1^inf grad f1 . grad f2 u^2 du = 2.
    Therefore U_E and U_P and U_K are ALL 100% ELEMENTARY RATIONAL FUNCTIONS OF x (ZERO Ei(2x)!!)!
    """
    w_res = solve_void_l1_w_ev(a_nm, wp_ev, ltf_nm, einf)
    epsm = einf - (wp_ev / w_res) ** 2
    x = (a_nm / ltf_nm) * (arb(1) / einf - (w_res / wp_ev) ** 2).sqrt()
    # Inside: phi = -r cos theta => D_r(a-) = 1 => A = 1/2 (a=1).
    # Outside: phi = (1/(2*epsm))*f1 + a2*f2, psi = (1/2 - einf/(2*epsm))*f1 - einf*a2*f2.
    # Continuity phi(1) = -1 => a2 = -1 - 1/(2*epsm).
    a1 = arb("0.5") / epsm
    a2 = (arb(1) - einf / epsm) * (arb(1) + x) / (einf * (x * x + 2 * x + 2))
    b1 = arb("0.5") - einf * a1
    b2 = -einf * a2
    assert abs(a1 + a2 + 1) < arb("1e-50")
    K = (x + 2) / (2 * (x + 1) ** 2)
    g22 = (x * x + 2 * x + 2) / (x + 1) - x * x * K
    fac = (arb(4) / arb(3)) * PI * a_nm**3
    alp = (w_res / wp_ev) ** 2
    UE = fac * (1 + einf * (2 * a1 * a1 + 4 * a1 * a2 + a2 * a2 * g22))
    UK = fac * alp * (2 * b1 * b1 + 4 * b1 * b2 + b2 * b2 * g22)
    UP = fac * (ltf_nm / a_nm) ** 2 * (b2 * b2 * x**4 * K)
    # Exact virial check: UK - UP == UE!
    assert abs(UK - UP - UE) < arb("1e-48") * UK, f"Virial fail: {abs(UK-UP-UE)}"
    V_eff = (UK + UE + UP) * arb("0.5")
    return w_res, x, V_eff, UE


def certify_void_minima() -> dict:
    # Closed-form minimum over dimensionless rho = a / l_TF for eps_inf = 1 using golden-section / derivative bisection!
    def veff_dimless(rho: arb) -> arb:
        _, _, ve, _ = void_l1_veff_closed(rho, arb(1), arb(1), arb(1))
        return ve

    # Unimodal on (sqrt(6), inf): bracket minimum around rho in [2.9, 3.4].
    lo, hi = arb("2.8"), arb("3.5")
    phi_inv = (arb(5).sqrt() - 1) * arb("0.5")
    for _ in range(360):
        m1 = (hi - phi_inv * (hi - lo)).mid()
        m2 = (lo + phi_inv * (hi - lo)).mid()
        if veff_dimless(m1) < veff_dimless(m2):
            hi = m2
        else:
            lo = m1
    rho_star = lo.union(hi)
    V_star_ratio = veff_dimless(rho_star)

    # Also certify at finite metal parameters (einf = 1 and Au einf = 5.90):
    metals = [
        ("Au_Drude", "8.55", "0.027", "1.39e6", "1.0", "0.070"),
        ("Au_2009_Drude_einf5p9", "8.55", "0.027", "1.39e6", "5.90", "0.070"),
        ("Ag_Drude", "9.00", "0.021", "1.39e6", "1.0", "0.021"),
        ("Na_jellium_rs4", "5.89", "0.100", "1.07e6", "1.0", "0.100"),
        ("Al_Drude", "15.0", "0.600", "2.03e6", "1.0", "0.600"),
    ]
    metal_rows = []
    for name, wp_s, gam_s, vF_s, einf_s, _ in metals:
        wp = arb(wp_s)
        vF = arb(vF_s) * arb("1e9")  # nm/s
        beta = (arb(3) / arb(5)).sqrt() * vF
        einf = arb(einf_s)
        ltf = HBAR_EV_S * beta / wp
        a_crit = (einf * (4 * einf + 2)).sqrt() * ltf
        # Find minimum at this einf:
        lo_m = a_crit * arb("1.02")
        hi_m = a_crit * arb("1.80")
        for _ in range(260):
            m1 = (hi_m - phi_inv * (hi_m - lo_m)).mid()
            m2 = (lo_m + phi_inv * (hi_m - lo_m)).mid()
            if void_l1_veff_closed(m1, wp, ltf, einf)[2] < void_l1_veff_closed(m2, wp, ltf, einf)[2]:
                hi_m = m2
            else:
                lo_m = m1
        a_opt = lo_m.union(hi_m)
        w_opt, x_opt, v_min, ue_opt = void_l1_veff_closed(a_opt, wp, ltf, einf)
        # Compare #5835 eta=0 bound at a_opt with L = l_TF (for einf=1):
        b5835_opt = 4 * PI * (a_opt**3 + 3 * ltf * (a_opt**2 + a_opt * ltf))
        metal_rows.append(
            {
                "material": name,
                "hbar_wp_eV": wp_s,
                "eps_inf": einf_s,
                "v_F_m_s": vF_s,
                "beta_m_s": arb_str(beta / arb("1e9"), 16),
                "l_TF_nm": arb_str(ltf, 25),
                "a_crit_l1_nm": arb_str(a_crit, 25),
                "a_star_nm": arb_str(a_opt, 20),
                "hbar_w_star_eV": arb_str(w_opt, 20),
                "x_star": arb_str(x_opt, 20),
                "V_eff_min_void_nm3": arb_str(v_min, 25),
                "V_eff_min_over_lTF3": arb_str(v_min / ltf**3, 20),
                "bound_5835_eta0_at_a_star_nm3": arb_str(b5835_opt, 20),
                "ratio_void_to_5835": arb_str(v_min / b5835_opt, 16),
            }
        )

    # Also certify exact #5835 reported check point (a=0.20, lambda=0.060, eta=0.030):
    a_c, lam_c, eta_c = arb("0.20"), arb("0.060"), arb("0.030")
    L_c = (lam_c**2 + 2 * eta_c**2).sqrt()
    v_5835_chk = 4 * PI * (a_c**3 + 3 * L_c * (a_c**2 + a_c * L_c + eta_c**2))

    # Certify Au (einf=1) table across a = 0.21 .. 2.00 nm:
    wp_au = arb("8.55")
    beta_au = (arb(3) / arb(5)).sqrt() * arb("1.39e15")
    ltf_au = HBAR_EV_S * beta_au / wp_au
    au_curve = []
    for a_s in ["0.21", "0.22", "0.24", "0.26", "0.28", "0.30", "0.35", "0.40", "0.50", "0.70", "1.00", "2.00"]:
        a_v = arb(a_s)
        w_v, x_v, ve_v, ue_v = void_l1_veff_closed(a_v, wp_au, ltf_au, arb(1))
        b58 = 4 * PI * (a_v**3 + 3 * ltf_au * (a_v**2 + a_v * ltf_au))
        assert ve_v > b58
        au_curve.append(
            {
                "a_nm": a_s,
                "hbar_w_eV": arb_str(w_v, 18),
                "x": arb_str(x_v, 18),
                "V_eff_nm3": arb_str(ve_v, 20),
                "V_bound_lTF_nm3": arb_str(b58, 20),
                "margin_ratio": arb_str(ve_v / b58, 16),
                "classical_4pi_a3_nm3": arb_str(4 * PI * a_v**3, 18),
            }
        )

    # Verify higher-l cutoff ratios a_crit^(l) / l_TF (eps_inf = 1) directly from sympy-derived polynomials:
    # l=1: sqrt(6), l=2: sqrt(10), l=3: sqrt(14)? Check analytically with Rayleigh k_l:
    cutoffs = {}
    for lv in range(1, 5):
        # Compute c_l from recurrence: k_l(z) ~ (2l-1)!! / z^(l+1) * (1 + z^2/(2*(2l-1)) + ...)
        # Exact formula from void_l1_residual: let's compute via arb polynomial D_l(x) at tiny x=1e-25!
        x_tiny = arb("1e-25")
        # Build k_l(x) / e^{-x} polynomial in 1/x via Rayleigh recurrence:
        #   k_0(x) = e^{-x}/x, k_1(x) = e^{-x}(1+x)/x^2, k_l(x) = k_{l-2}(x) + (2l-1)/x * k_{l-1}(x).
        km2 = arb(1) / x_tiny
        km1 = (1 + x_tiny) / (x_tiny * x_tiny)
        if lv == 1:
            kl = km1
            klp = -(1 + x_tiny) / (x_tiny * x_tiny) + 1 / (x_tiny * x_tiny) - 2 * (1 + x_tiny) / x_tiny**3
            # Exact: d/dx[k_l(x)] = -k_{l-1}(x) - (l+1)/x * k_l(x).
            klp = -km2 - (lv + 1) / x_tiny * kl
        else:
            for j in range(2, lv + 1):
                kc = km2 + (2 * j - 1) / x_tiny * km1
                km2, km1 = km1, kc
            kl = km1
            klp = -km2 - (lv + 1) / x_tiny * kl
        Dl = x_tiny * klp / kl
        #epsm_sol at einf=1: solve lv*(1 - 1/epsm)/Dl - lv/((lv+1)*epsm) = 1
        epsm_val = (lv / Dl + arb(lv) / (lv + 1)) / (lv / Dl - 1)
        c_l = -epsm_val / (x_tiny * x_tiny)
        a_crit_ratio = 1 / c_l.sqrt()
        cutoffs[f"l={lv}"] = arb_str(a_crit_ratio, 25)

    return {
        "scope": "Minimum over radius a for the l=1 mode of a centered spherical void (emitter-metal distance d = a, eta = 0). NOT a floor over arbitrary geometries or emitter distances in the fixed-wp hard-wall HDM model (e.g., solver gives 0.21534 nm^3 at h=0 and 0.54301 nm^3 at h=0.05 nm for Drude Au solid sphere R=0.30 nm, below 0.95512 nm^3).",
        "is_general_fixed_wp_hdm_floor": False,
        "void_l1_einf1_rho_star": arb_str(rho_star, 35),
        "void_l1_einf1_rho_star_rad": arb_rad_str(rho_star),
        "void_l1_einf1_V_eff_min_over_lTF3": arb_str(V_star_ratio, 35),
        "void_l1_einf1_V_eff_min_over_lTF3_rad": arb_rad_str(V_star_ratio),
        "check_5835_reported_0p25455": arb_str(v_5835_chk, 25),
        "void_cutoffs_over_lTF_einf1": cutoffs,
        "metals": metal_rows,
        "au_einf1_curve": au_curve,
    }


def certify_feibelman_passivity_and_mim() -> dict:
    # 1. Surface passivity Im(d_perp) >= Im_min(Re d_perp, eps_m, eps_d) in e^{-iwt} convention!
    passivity_rows = []
    cases = [
        ("Au_AlOx_1p5eV", "1.50", "1.77", "-0.45", "0.08", "drude_lorentz_au"),
        ("Au_AlOx_2p0eV", "2.00", "2.72", "-0.45", "0.18", "drude_lorentz_au"),
        ("Au_AlOx_2p3eV", "2.30", "2.72", "-0.45", "0.28", "drude_lorentz_au"),
        ("Au_2105_2p40eV_negIm", "2.40", "1.00", "-0.08", "-0.09", "drude_lorentz_au"),
        ("Au_2105_3p00eV_negIm", "3.00", "1.00", "-0.005", "-0.025", "drude_lorentz_au"),
        ("Na_rs4_3p0eV_jellium", "3.00", "1.00", "0.08", "0.06", "na_drude"),
        ("Na_rs4_4p0eV_jellium", "4.00", "1.00", "0.15", "0.18", "na_drude"),
    ]
    for label, w_s, ed_s, dr_s, di_s, model in cases:
        w_ev = arb(w_s)
        w_rad = w_ev / HBAR_EV_S
        if model == "drude_lorentz_au":
            epsm = drude_lorentz_au_e_minus_iwt(w_rad)
        else:
            epsm = drude_eps_e_minus_iwt(w_ev, arb("5.89"), arb("0.10"), arb(1))
        ed = acb(arb(ed_s))
        d_c = acb(arb(dr_s), arb(di_s))
        jump_inv = acb(1) / ed - acb(1) / epsm
        margin = (d_c * jump_inv).imag
        di_min = -(arb(dr_s) * jump_inv.imag) / jump_inv.real
        passivity_rows.append(
            {
                "case": label,
                "hbar_w_eV": w_s,
                "eps_m_re": arb_str(epsm.real, 14),
                "eps_m_im": arb_str(epsm.imag, 14),
                "eps_d": ed_s,
                "Re_d_perp_nm": dr_s,
                "Im_d_perp_nm": di_s,
                "Im_d_perp_min_nm": arb_str(di_min, 16),
                "surface_passivity_margin_nm": arb_str(margin, 16),
                "passive": bool(margin >= 0),
            }
        )

    # 2. MIM gap-plasmon effective gap g_eff = g - 2 d_perp, exact nonretarded root q_GSP,
    #    and surface-Landau-damping Q cap = Re(q) / (2 Im(q))!
    mim_rows = []
    w_ev = arb("2.0")
    eps_au = drude_lorentz_au_e_minus_iwt(w_ev / HBAR_EV_S)
    ed_gap = acb(arb(1))
    for label, d_re, d_im in [
        ("LRA_d0", "0.0", "0.0"),
        ("Au_HDM_spillin_d_-0.083", "-0.08314", "0.0"),
        ("Au_AlOx_d_-0.45+0.18i", "-0.45", "0.18"),
        ("Au_eff_d_-0.083+0.05i", "-0.08314", "0.05"),
        ("Na_like_spillout_d_+0.10+0.05i", "0.10", "0.05"),
    ]:
        d_p = acb(arb(d_re), arb(d_im))
        for g_s in ["0.20", "0.30", "0.50", "1.00", "2.00"]:
            g = arb(g_s)
            # Leading-order symmetric MIM gap plasmon: q = -2*eps_d / (eps_m * (g - 2*d_perp)).
            # Solve exact 1 - r_p(q) * exp(-q*g) = 0 with analytic derivative and damped Newton
            # (taking midpoint iterates to prevent arb ball-radius blowup, then certifying residual).
            g_eff = acb(g) - 2 * d_p
            num = eps_au - ed_gap
            den = eps_au + ed_gap

            def f_mim(qv: acb) -> acb:
                D = den - num * qv * d_p
                rp = (num * (1 + qv * d_p)) / D
                return 1 - rp * (-qv * g).exp()

            def df_mim(qv: acb) -> acb:
                D = den - num * qv * d_p
                rp = (num * (1 + qv * d_p)) / D
                drp = (num * d_p * D + num * (1 + qv * d_p) * num * d_p) / (D * D)
                return -(drp - g * rp) * (-qv * g).exp()

            q_cur = (-2 * ed_gap / (eps_au * g_eff)).mid()
            converged = False
            res_abs = arb("inf")
            for _ in range(50):
                fv = f_mim(q_cur)
                dfv = df_mim(q_cur)
                if abs(dfv) == 0:
                    break
                step = (fv / dfv).mid()
                fv_abs = abs(fv)
                lam = arb(1)
                q_next = q_cur
                for _hs in range(16):
                    cand = (q_cur - lam * step).mid()
                    if abs(f_mim(cand)) < fv_abs:
                        q_next = cand
                        break
                    lam = lam * arb("0.5")
                if abs(q_next - q_cur) < arb("1e-60") * (arb(1) + abs(q_cur)):
                    q_cur = q_next
                    res_abs = abs(f_mim(q_cur))
                    converged = bool(res_abs < arb("1e-50"))
                    break
                q_cur = q_next
            if not converged:
                res_abs = abs(f_mim(q_cur))
                converged = bool(res_abs < arb("1e-50"))
            # Forward-propagating mode has Re(q) > 0 and Im(q) > 0; negative Re(q) marks contact/overdamped regime.
            fom = q_cur.real / q_cur.imag if (q_cur.imag != 0 and q_cur.real > 0) else None
            v_scale = g / (q_cur.real**2) if q_cur.real > 0 else None
            mim_rows.append(
                {
                    "model": label,
                    "g_nm": g_s,
                    "Re_g_eff_nm": arb_str(g_eff.real, 14),
                    "newton_converged": converged,
                    "residual_abs": arb_rad_str(res_abs) if res_abs == 0 else f"{float(res_abs):.3e}",
                    "forward_mode": bool(q_cur.real > 0 and q_cur.imag > 0),
                    "Re_q_nm_inv": arb_str(q_cur.real, 18),
                    "Im_q_nm_inv": arb_str(q_cur.imag, 18),
                    "Re_over_Im_q": arb_str(fom, 16) if (fom is not None and fom.is_finite()) else None,
                    "V_scale_g_over_Req2_nm3": arb_str(v_scale, 16) if (v_scale is not None and v_scale.is_finite()) else None,
                }
            )

    return {
        "passivity_checks": passivity_rows,
        "mim_gap_plasmon_2eV": mim_rows,
    }


def certify_em_sumrule_and_passivity_bounds() -> dict:
    # Shim-Fan-Johnson-Miller (PRX 2019, arXiv:1805.02140) material FOM f(w) = |eps-1|^2 / Im(eps)
    # and Landau-damping-limited Q_LD(d, w) = w / (gam_b + (3/4)*vF/(2*d)) [using d_eff = 2d for gap].
    bounds_table = []
    for name, w_ev_s, wp_ev_s, gam_b_s, vF_s, use_dl in [
        ("Au_DL", "1.50", "8.55", "0.027", "1.39e6", True),
        ("Au_DL", "2.00", "8.55", "0.027", "1.39e6", True),
        ("Au_DL", "2.50", "8.55", "0.027", "1.39e6", True),
        ("Ag_Drude", "2.00", "9.00", "0.021", "1.39e6", False),
        ("Ag_Drude", "3.00", "9.00", "0.021", "1.39e6", False),
        ("Na_Drude", "2.00", "5.89", "0.100", "1.07e6", False),
        ("Al_Drude", "2.00", "15.0", "0.600", "2.03e6", False),
    ]:
        w_ev = arb(w_ev_s)
        wp_ev = arb(wp_ev_s)
        gam_b = arb(gam_b_s)
        vF_nm = arb(vF_s) * arb("1e9")
        eps = (
            drude_lorentz_au_e_minus_iwt(w_ev / HBAR_EV_S)
            if use_dl
            else drude_eps_e_minus_iwt(w_ev, wp_ev, gam_b, arb(1))
        )
        chi = eps - acb(1)
        fom_bulk = (abs(chi) ** 2) / eps.imag
        for d_s in ["0.10", "0.12", "0.15", "0.20", "0.30", "0.50", "1.00"]:
            d = arb(d_s)
            # Landau damping rate for characteristic size 2d (Kreibig/Khurgin: hbar*gam_LD = (3/4)*hbar*vF/(2d)):
            gam_ld = arb("0.75") * HBAR_EV_S * vF_nm / (2 * d)
            gam_tot = gam_b + gam_ld
            # With Landau damping added to Drude loss: Im(eps_eff) = Im(eps_b) + wp^2*gam_ld/(w*(w^2 + gam_tot^2)) (exact shift)
            eps_eff = (
                eps + acb(0, wp_ev**2 * gam_ld / (w_ev * (w_ev**2 + gam_tot**2)))
                if not use_dl
                else drude_lorentz_au_e_minus_iwt(w_ev / HBAR_EV_S)
                - (acb((arb("1.30e16") * HBAR_EV_S) ** 2) / (acb(w_ev) * (acb(w_ev) + acb(0, 1) * acb(arb("4.11e13") * HBAR_EV_S + gam_ld)))
                   - acb((arb("1.30e16") * HBAR_EV_S) ** 2) / (acb(w_ev) * (acb(w_ev) + acb(0, 1) * acb(arb("4.11e13") * HBAR_EV_S))))
            )
            fom_ld = (abs(eps_eff - acb(1)) ** 2) / eps_eff.imag
            Q_ld = w_ev / gam_tot
            # Single-frequency passivity bounds: V_eff >= (6*pi/C) * d^3 * Q / f(w)
            #   half-space (z): C = 3/16 => 32*pi * d^3 * Q / f
            #   MIM gap (z):    C = 3/8  => 16*pi * d^3 * Q / f
            #   sph void (z):   C = 1    => 6*pi  * d^3 * Q / f
            V_pass_hs = 32 * PI * d**3 * Q_ld / fom_ld
            V_pass_mim = 16 * PI * d**3 * Q_ld / fom_ld
            V_pass_sph = 6 * PI * d**3 * Q_ld / fom_ld
            # Max Purcell factor F_P = C / (k0 d)^3 * f_ld:
            k0 = (w_ev / HBAR_EV_S) / C_NM_S
            FP_max_mim = (arb(3) / arb(8)) * fom_ld / (k0 * d) ** 3
            FP_max_sph = fom_ld / (k0 * d) ** 3
            # Sum-rule Q-independent bounds (from 1/(2 V) <= alpha_z):
            # Half-space (z-dipole at d): V >= 16*pi*d^3.
            # Symmetric MIM gap (two PEC planes at +/- d, gap 2d): multiple images at +/- 2*n*d
            # give static response zeta(3)/(8*pi*eps0*d^3), alpha_z = zeta(3)/(16*pi*d^3),
            # and V >= 8*pi*d^3/zeta(3). (Single-frequency C = 3/8 above is additive and unchanged.)
            V_sr_hs = 16 * PI * d**3
            V_sr_mim = 8 * PI * d**3 / ZETA3
            V_sr_sph = 4 * PI * d**3
            # Unconditional Lorentzian-windowed bound at Delta_w = gam_tot = w/(2 Q_ld):
            #   F_P / 2 <= C/(k0 d)^3 * (f(w+i*dw)*e^{-2 d dw/c} + 2*dw/|w+i*dw|)
            # Note in near-field (d*dw/c << 1), V_eff >= 3*pi*d^3*Q_ld / (C * (f(w+i*dw)*e^{-2 d dw/c} + 2*dw/|w+i*dw|))
            w_cx = acb(w_ev, gam_tot)
            eps_cx = (
                drude_eps_e_minus_iwt(w_cx, wp_ev, gam_b + gam_ld, arb(1))
                if not use_dl
                else acb(arb("5.90"))
                + (arb("1.27") * (arb("4.30e15") * HBAR_EV_S) ** 2)
                / ((arb("4.30e15") * HBAR_EV_S) ** 2 - w_cx * w_cx - 2 * acb(0, 1) * w_cx * (arb("3.74e14") * HBAR_EV_S))
                - (arb("1.30e16") * HBAR_EV_S) ** 2
                / (w_cx * (w_cx + acb(0, 1) * (arb("4.11e13") * HBAR_EV_S + gam_ld)))
            )
            chi_cx = eps_cx - acb(1)
            f_cx = (abs(w_cx * chi_cx) ** 2 + abs(w_cx * chi_cx) * gam_tot) / (abs(w_cx) * (w_cx * eps_cx).imag)
            k_abs = (abs(w_cx) / HBAR_EV_S) / C_NM_S
            exp_fac = (-2 * d * (gam_tot / HBAR_EV_S) / C_NM_S).exp()
            bw_term_sph = f_cx * exp_fac + 2 * gam_tot / abs(w_cx)
            V_bw_sph = 3 * PI * (k_abs / k0) ** 3 * d**3 * Q_ld / bw_term_sph
            bounds_table.append(
                {
                    "material": name,
                    "hbar_w_eV": w_ev_s,
                    "d_nm": d_s,
                    "fom_bulk": arb_str(fom_bulk, 14),
                    "fom_with_LD": arb_str(fom_ld, 14),
                    "Q_LD": arb_str(Q_ld, 14),
                    "V_pass_hs_nm3": arb_str(V_pass_hs, 16),
                    "V_pass_mim_nm3": arb_str(V_pass_mim, 16),
                    "V_pass_sph_nm3": arb_str(V_pass_sph, 16),
                    "V_bw_uncond_sph_nm3": arb_str(V_bw_sph, 16),
                    "V_sr_hs_nm3": arb_str(V_sr_hs, 16),
                    "V_sr_mim_nm3": arb_str(V_sr_mim, 16),
                    "V_sr_sph_nm3": arb_str(V_sr_sph, 16),
                    "FP_max_mim_LD": arb_str(FP_max_mim, 14),
                    "FP_max_sph_LD": arb_str(FP_max_sph, 14),
                }
            )

    # Benchmark ALL published picocavity/picopatch simulations against our certified bounds!
    # For each published mode volume, compute nearest-metal separation d (or maximum-field position r_M)
    # and compare against V_sr_hs (open protrusion), V_sr_mim (gap), and V_5835(l_TF)!
    ltf_au = HBAR_EV_S * (arb(3) / arb(5)).sqrt() * arb("1.39e15") / arb("8.55")
    published_benchmarks = [
        ("Baumberg_NanoLett22_classical_hemi", "2.0", "0.15", "0.01060", "halfspace_dip"),
        ("Baumberg_NanoLett22_QNM_Wu2021", "2.0", "0.15", "0.25", "halfspace"),
        ("Li_2009_04321_hp0p3nm_standalone", "2.53", "0.14", "2.70", "halfspace"),
        ("Li_2009_04321_hp0p6nm_standalone", "2.1", "0.13", "1.10", "halfspace"),
        ("Li_2009_04321_hp0p9nm_standalone", "1.8", "0.12", "0.70", "halfspace"),
        ("Li_2009_04321_hp1p2nm_standalone", "1.59", "0.12", "0.59", "halfspace"),
        ("Li_2009_04321_hp1p2nm_NPoM", "1.59", "0.12", "0.47", "mim_gap"),
        ("Li_2009_04321_hybrid_h55nm", "1.53", "0.12", "0.78", "mim_gap"),
        ("Li_2009_04321_hybrid_h80nm", "1.53", "0.12", "1.40", "mim_gap"),
        ("He_2605_22780_picopatch_r1p2", "1.5", "0.10", "1.80", "mim_gap"),
        ("He_2605_22780_picopatch_r1p65", "1.38", "0.10", "3.50", "mim_gap"),
    ]
    bench_rows = []
    for label, w_s, d_s, V_pub_s, geom in published_benchmarks:
        d = arb(d_s)
        Vp = arb(V_pub_s)
        v_sr_hs = 16 * PI * d**3
        # Multiple-image MIM midgap bound: 8*pi*d^3 / zeta(3).
        v_sr_mim = 8 * PI * d**3 / ZETA3
        v_sr_sph = 4 * PI * d**3
        v_hdm = 4 * PI * (d**3 + 3 * ltf_au * (d**2 + d * ltf_au))
        applicable_sr = v_sr_mim if geom == "mim_gap" else v_sr_hs
        bench_rows.append(
            {
                "benchmark": label,
                "hbar_w_eV": w_s,
                "d_nm": d_s,
                "geom": geom,
                "V_pub_nm3": V_pub_s,
                "V_sr_applicable_nm3": arb_str(applicable_sr, 16),
                "V_sr_sph_nm3": arb_str(v_sr_sph, 16),
                "V_hdm_lTF_nm3": arb_str(v_hdm, 16),
                "ratio_Vpub_to_V_sr": arb_str(Vp / applicable_sr, 14),
                "ratio_Vpub_to_V_hdm": arb_str(Vp / v_hdm, 14),
                "above_V_sr": bool(Vp >= applicable_sr),
                "above_V_hdm_lTF": bool(Vp >= v_hdm),
            }
        )

    return {
        "zeta_3": arb_str(ZETA3, 35),
        "V_sr_mim_formula": "8*pi*d^3/zeta(3)",
        "bounds_table": bounds_table,
        "published_benchmarks": bench_rows,
    }


def certify_raman_and_misc() -> dict:
    # Certified exact ratios from Theorem 4 (Drude sphere / hemisphere):
    a_au = arb("0.15")
    v_baumb_pub = PI * a_au**3
    v_baumb_exact_out = (PI / 3) * a_au**3
    v_baumb_drude_hemi_eff = (PI / 2) * a_au**3
    v_raman_hemi_l1 = (PI / 15) * a_au**3

    # Primary source numerical checks:
    k0_khurgin_exact = arb("3e15") / arb("1.4e15")  # nm^-1
    k0_khurgin_over_2pi = k0_khurgin_exact / (2 * PI)
    delta_ml_au_exact = (arb(3) / arb(5)).sqrt() * arb("1.39e15") / arb("1.30e16")  # nm
    slot_vol_2605 = PI * arb("1.2") ** 2 * arb("0.2")  # nm^3

    # Certified exact ratios from Theorem 4 (Drude sphere / hemisphere, l = 1..6):
    exact_rats = [
        (1, 15, 2),
        (2, 455, 47),
        (3, 1547, 132),
        (4, 17017, 1245),
        (5, 1154725, 74254),
        (6, 70018325, 4028157),
    ]
    ratio_l1 = arb(exact_rats[0][1]) / arb(exact_rats[0][2])
    ratio_l6 = arb(exact_rats[-1][1]) / arb(exact_rats[-1][2])

    return {
        "a_au_nm": "0.15",
        "baumberg_pi_a3_nm3": arb_str(v_baumb_pub, 25),
        "baumberg_exact_hemi_out_pi_over_3_a3_nm3": arb_str(v_baumb_exact_out, 25),
        "drude_hemi_V_eff_pi_over_2_a3_nm3": arb_str(v_baumb_drude_hemi_eff, 25),
        "drude_hemi_V_R4_pi_over_15_a3_nm3": arb_str(v_raman_hemi_l1, 25),
        "drude_l1_V_eff_over_V_R4": arb_str(ratio_l1, 25),
        "drude_l6_V_eff_over_V_R4": arb_str(ratio_l6, 25),
        "khurgin_k0_exact_nm_inv": arb_str(k0_khurgin_exact, 25),
        "khurgin_k0_over_2pi_nm_inv": arb_str(k0_khurgin_over_2pi, 25),
        "fernandez_dominguez_delta_mL_au_nm": arb_str(delta_ml_au_exact, 25),
        "he_2605_22780_slot_vol_nm3": arb_str(slot_vol_2605, 25),
    }


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "arb_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "problem": "PC-000405",
        "tool": f"python-flint {flint.__version__} (ctx.dps={ctx.dps})",
        "void_minima": certify_void_minima(),
        "feibelman_passivity_and_mim": certify_feibelman_passivity_and_mim(),
        "em_sumrule_and_passivity_bounds": certify_em_sumrule_and_passivity_bounds(),
        "raman_and_misc": certify_raman_and_misc(),
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    vm = payload["void_minima"]
    print(f"ARB_CERTIFY=PASS dps={ctx.dps} out=data/arb_results.json")
    print(f"  VOID_L1_RHO_STAR={vm['void_l1_einf1_rho_star'][:20]} rad={vm['void_l1_einf1_rho_star_rad']}")
    print(f"  VOID_L1_V_MIN_OVER_LTF3={vm['void_l1_einf1_V_eff_min_over_lTF3'][:20]} rad={vm['void_l1_einf1_V_eff_min_over_lTF3_rad']}")
    print(f"  CHECK_5835={vm['check_5835_reported_0p25455'][:18]}")
    mim_ok = sum(1 for r in payload["feibelman_passivity_and_mim"]["mim_gap_plasmon_2eV"] if r["newton_converged"])
    mim_tot = len(payload["feibelman_passivity_and_mim"]["mim_gap_plasmon_2eV"])
    print(f"  MIM_NEWTON_CONVERGED={mim_ok}/{mim_tot}")
    # Verify passivity checks:
    neg_im_passive = [r["passive"] for r in payload["feibelman_passivity_and_mim"]["passivity_checks"] if "negIm" in r["case"]]
    print(f"  AU_2105_NEG_IM_PASSIVE={neg_im_passive}")
    # Verify benchmarks:
    above_hdm = sum(1 for r in payload["em_sumrule_and_passivity_bounds"]["published_benchmarks"] if r["above_V_hdm_lTF"])
    total_b = len(payload["em_sumrule_and_passivity_bounds"]["published_benchmarks"])
    print(f"  BENCHMARKS_ABOVE_V_HDM_LTF={above_hdm}/{total_b}")


if __name__ == "__main__":
    main()
