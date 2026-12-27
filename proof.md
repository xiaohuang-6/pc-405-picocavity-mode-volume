# PC-000405 — Minimum Optical Mode Volume of a Plasmonic Picocavity

**Classification:** Certified **partial result** (problem remains open; see `arXiv:2503.00519v2`, Sec. 10, p. 49).  
**Time-harmonic convention:** $e^{-i\omega t}$ throughout (so passive bulk media satisfy $\Im\varepsilon(\omega)\ge 0$ and QNM poles lie in $\Im\widetilde{\omega}_m < 0$).  
**Builds explicitly on:** Accepted Physics Commons issue `#5835` (`misterjac`), which proved the sharp lossless hard-wall electron-fluid bound $V_{\mathrm{eff}} \ge 4\pi[a^3 + 3L(a^2 + aL + \eta^2)]$ with $L = \sqrt{\lambda^2 + 2\eta^2}$ attained by a tunable radial plasma-frequency profile $\omega_p(r)$.

---

## 0. Canonical Resonant Mode Volume Definition

For an optical emitter at $\mathbf{r}_0$ with unit dipole orientation $\hat{\mathbf{u}}$ in a background of refractive index $n_d$, the canonical quasinormal-mode (QNM) resonant mode volume is (Li et al. 2021, `arXiv:2009.04321`; Zhou et al. 2021, `arXiv:2102.07509`; Zhou et al. 2022, `arXiv:2105.06328`):

$$
V_{\mathrm{eff}}(\mathbf{r}_0,\hat{\mathbf{u}}) = \frac{1}{\Re\!\left[2\varepsilon_0 n_d^2 \bigl(\widetilde{\mathbf{E}}_m(\mathbf{r}_0)\cdot\hat{\mathbf{u}}\bigr)^2\right]}.
$$

In the lossless limit, the bilinear QNM norm reduces identically to the total stored electromagnetic plus nonlocal hydrodynamic kinetic and pressure energies:

$$
V_{\mathrm{eff}}(\mathbf{r}_0,\hat{\mathbf{u}}) = \frac{\frac{1}{2}\int_{\mathbb{R}^3}\!\left[\varepsilon_0 \partial_\omega(\omega\varepsilon)|\mathbf{E}|^2 + \mu_0|\mathbf{H}|^2 + \mathcal{E}_{\mathrm{NL}}\right]dV}{\varepsilon_0 n_d^2 |\mathbf{E}(\mathbf{r}_0)\cdot\hat{\mathbf{u}}|^2},
$$

and matches the modal Purcell factor $F_P(\omega_0) = \frac{3}{4\pi^2}(\lambda_0/n_d)^3 \frac{Q}{V_{\mathrm{eff}}} = \frac{6\pi c^3}{\omega_0^3 n_d^3}\frac{Q}{V_{\mathrm{eff}}}$ (verified symbolically in `src/symbolic_proofs.py` Theorem 3). For a normalized nonretarded mode $\mathbf{E}=-\nabla\phi$ with $\mathbf{E}(\mathbf{r}_0)\cdot\hat{\mathbf{u}}=1$, $V_{\mathrm{eff}} = U_E + U_K + U_P$ in units where $\frac{1}{2}\varepsilon_0|\mathbf{E}_0|^2=1$. Note that this agrees identically with `#5835` and with the electromagnetic sum-rule normalization $\int_0^\infty \rho_m^E(\omega)\,d\omega = \frac{1}{2V_{\mathrm{eff}}}$.

---

## 1. Theorem 1a/1b — Fixed-$\omega_p$ Hard-Wall HDM Variational Bound, Cutoff Radii, and Centered $\ell=1$ Void Minimum over Radius

### Theorem 1a (Lagrangian Dual Lower Bound and Singular Boundary-Layer Jump)

Consider a vacuum ball $B_a = \{r < a\}$ enclosing a unit dipole mode ($\phi(r) = -(r/a)\cos\theta$ on $r<a$, so $\phi(a)=-a\cos\theta$, $\partial_r\phi(a)=-\cos\theta$, rescaled to $u=r/a$) surrounded by an arbitrary 3D hard-wall hydrodynamic Drude metal ($\varepsilon_\infty=1$, $\mathbf{P}\cdot\hat{\mathbf{n}}=0$, $\omega_p(\mathbf{r})\le \omega_{p,\max}$, $\eta=0$, $\ell_{\mathrm{TF}}=\beta/\omega_{p,\max}$). Introducing the normalized functional for the dipolar ($\ell=1$) radial channel with weight parameter $s \in (0,1)$, $\gamma = \frac{s\alpha}{1-s}$, $\alpha = \omega^2/\omega_p^2$, $y = \sqrt{1+\gamma}/(\ell_{\mathrm{TF}}/a)$, and effective potential $\psi_{\mathrm{eff}}$ satisfying $\nabla^2(\phi+\psi_{\mathrm{eff}})=0$ and $\partial_u\psi_{\mathrm{eff}}(1)=0$:

$$
\mathcal{F}[\phi] = \int_1^\infty \left[|\nabla\phi|^2 + \gamma|\nabla\psi_{\mathrm{eff}}|^2 + \gamma\lambda^2(\nabla^2\psi_{\mathrm{eff}})^2\right] u^2\,du.
$$

**Proof (exact in SymPy, `src/symbolic_proofs.py`):** The Euler–Lagrange equation $\nabla^2(\nabla^2 - y^2)\phi = 0$ on $u>1$ with boundary data $\phi(1)=-1$, $\phi'(1)=-1$, $\psi_{\mathrm{eff}}'(1)=0$ yields the unique decaying solution $\psi_u = c_1 f_1 + c_2 f_2$, $\phi_u = (S_0 - 1)f_1 - \psi_u$, where $f_1(u)=u^{-2}$, $f_2(u)=(1+yu)e^{-y(u-1)}/[(1+y)u^2]$, and $c_2 = -3(1+y)/y^2$. The arbitrary constant $S_0$ cancels identically ($\partial_{S_0}\phi_u = 0$), and the Euler–Lagrange boundary identity holds with zero residual. Evaluating $\int_1^\infty f_2^2 u^2\,du = \frac{y+2}{2(y+1)^2}$ yields the exact closed form:

$$
J(\gamma, y) = \frac{3\left[3\gamma(y^2 + 2y + 2) + 2y^2 + 6y + 6\right]}{2y^2}.
$$

Taking the singular-perturbation limit $s \to 0^+$ ($\gamma \to 0^+$, $y \to a/\ell_{\mathrm{TF}}$) in $(1-s)\frac{4\pi a^3}{3}J(\gamma,y)$ yields

$$
\lim_{s\to 0^+} V_{\mathrm{eff}}^{\mathrm{dual}}(s) = 4\pi\left[a^3 + 3\ell_{\mathrm{TF}}(a^2 + a\ell_{\mathrm{TF}})\right],
$$

matching `#5835` at $\eta=0$ with **$L = \ell_{\mathrm{TF}} = \beta/\omega_p$** (and **not** $\beta/\omega$). Setting $s=0$ naively before optimizing drops the pressure boundary layer and yields only $U_E^{\mathrm{unconstr}} = 4\pi a^3$, missing the strictly positive singular boundary-layer jump $12\pi\ell_{\mathrm{TF}}(a^2 + a\ell_{\mathrm{TF}})$.

At the `#5835` published checkpoint ($a = 0.20\text{ nm}$, $\lambda = 0.060\text{ nm}$, $\eta = 0.030\text{ nm}$), 110-dps Arb evaluation gives $V_{\mathrm{eff}} = 0.2545515879012168256580228\text{ nm}^3$, matching the published `0.25455 nm³` identically.

### Theorem 1b (Exact Fixed-$\omega_p$ Multipole Cutoff Radii and Centered $\ell=1$ Spherical-Void Minimum over Radius)

Unlike the tunable-$\omega_p(r)$ fluid of `#5835` (where $\eta=0$ lets $V_{\mathrm{eff}}\to 0$ as $a\to 0$), a **homogeneous fixed-$\omega_p$** hard-wall HDM spherical void of radius $a$ (background permittivity $\varepsilon_\infty$) and solid sphere of radius $R$ both obey exact cutoff radii below which **no bound sub-$\omega_p/\sqrt{\varepsilon_\infty}$ localized surface plasmon exists**:

- **Spherical void** ($\ell=1\dots 4$, from $\ell(1-\varepsilon_\infty/\varepsilon_m)/(\varepsilon_\infty D_\ell(x)) - \ell/[(\ell+1)\varepsilon_m]=1$, $x = (a/\ell_{\mathrm{TF}})\sqrt{\varepsilon_\infty^{-1}-\omega^2/\omega_p^2}$, $D_\ell(x)=xk_\ell'(x)/k_\ell(x)$):
  - $\ell=1$: $\varepsilon_m(x) = -\dfrac{\varepsilon_\infty x^2}{2[\varepsilon_\infty(x^2+2x+2)+x+1]}$, cutoff $\dfrac{a_{\mathrm{crit}}^{(1)}}{\ell_{\mathrm{TF}}} = \sqrt{2\varepsilon_\infty(2\varepsilon_\infty+1)}$ ($\sqrt{6} \approx 2.44949$ at $\varepsilon_\infty=1$).
  - $\ell=2,3,4$ ($\varepsilon_\infty=1$): $3\sqrt{10}/2 \approx 4.74342$, $2\sqrt{105}/3 \approx 6.83130$, $3\sqrt{35}/2 \approx 8.87412$ (exact formulas for arbitrary $\varepsilon_\infty$ in `data/symbolic_results.json`).
- **Solid sphere** ($\ell=1\dots 4$, $\varepsilon_\infty=1$, $\varepsilon_d=1$, from $D_\ell^{(i)}(x)=x i_\ell'(x)/i_\ell(x)$):
  - Exact cutoff $\dfrac{R_{\mathrm{crit}}^{(\ell)}}{\ell_{\mathrm{TF}}} = \sqrt{\dfrac{\ell(2\ell+1)(2\ell+3)}{\ell+1}}$: $\sqrt{30}/2 \approx 2.73861$ ($\ell=1$), $\sqrt{210}/3 \approx 4.83046$ ($\ell=2$), $3\sqrt{21}/2 \approx 6.87386$ ($\ell=3$), $6\sqrt{55}/5 \approx 8.89944$ ($\ell=4$). This explains exactly why our C++17 QNM solver finds no bound sub-$\omega_p$ mode for Au $R=0.15\text{ nm}$ $\ell=1$ ($R/\ell_{\mathrm{TF}}=1.810 < 2.739$) or Na $R=0.50\text{ nm}$ $\ell=3,4$ ($R/\ell_{\mathrm{TF}}=5.398 < 6.874, 8.899$).

**Virial identity and centered $\ell=1$ spherical-void minimum over radius ($\varepsilon_\infty=1$, $\eta=0$, emitter–metal distance $d=a$):** For any lossless homogeneous HDM spherical void mode, $U_K - U_P = U_E$, so $V_{\mathrm{eff}} = U_K = U_E + U_P$ reduces to an **elementary rational function of $x$** (zero $\mathrm{Ei}(2x)$ integrals!), verified to $<10^{-48}U_K$ in 110-dps `python-flint` Arb. Because $V_{\mathrm{eff}}(a)\to\infty$ both as $a\to a_{\mathrm{crit}}^+$ (delocalization into the bulk plasma threshold) and as $a\to\infty$ ($4\pi a^3$ scaling), this **specific centered $\ell=1$ spherical-void family** (with the emitter fixed at the void center so emitter–metal distance equals $a$; $\hbar\omega^*\approx 8.43637\text{ eV}$ for Drude Au) achieves a strictly positive minimum over radius $a$ even at $\eta=0$:

$$
\rho^* = \frac{a^*}{\ell_{\mathrm{TF}}} = 3.1364202788920529379858999425010551 \quad (\mathrm{rad} = 2.035\times 10^{-76}),
$$
$$
\frac{V_{\mathrm{eff}}^{\mathrm{void},\ell=1,\min}}{\ell_{\mathrm{TF}}^3} = 1677.2065880762121011888405989235526 \quad (\mathrm{rad} = 8.238\times 10^{-70}).
$$

> **Scope restriction (not a general fixed-$\omega_p$ HDM floor):** The table below minimizes $V_{\mathrm{eff}}$ **only over radius $a$ for the $\ell=1$ mode of a centered spherical void** (emitter–metal distance equal to $a$). It is **not** a lower bound over arbitrary geometries or emitter distances in the fixed-$\omega_p$ hard-wall HDM model: our own C++17 solver (`data/solver_results.json`, `picocavity_atom_sphere_l1`) gives $V_{\mathrm{eff}} = 0.21534\text{ nm}^3$ ($< 0.95512\text{ nm}^3$) for a Drude Au solid sphere of radius $R = 0.30\text{ nm}$ ($\ell=1$, $\hbar\omega = 7.400\text{ eV}$, $\gamma = 0.07\text{ eV}$) with the emitter at its surface ($h=0$), and $V_{\mathrm{eff}} = 0.54301\text{ nm}^3$ ($< 0.95512\text{ nm}^3$) for the same $\ell=1$ solid-sphere mode with the emitter $h = 0.05\text{ nm}$ outside ($r_0 = 0.35\text{ nm}$; near-lossless $\gamma = 0.001\text{ eV}$ values are also checked in `au_R0p30_hwdm_near_lossless_check`). No floor over arbitrary geometries and emitter distances is proved here.

| Material | $\hbar\omega_p$ (eV) | $\varepsilon_\infty$ | $\ell_{\mathrm{TF}}$ (nm) | $a_{\mathrm{crit}}^{(1)}$ (nm) | $a^*$ (nm) | $\hbar\omega^*$ (eV) | $V_{\mathrm{eff}}^{\mathrm{void},\ell=1,\min}$ (nm³) | `#5835` ($\eta=0$) at $a^*$ (nm³) | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Au (Drude) | 8.55 | 1.00 | 0.082888 | 0.20303 | 0.25997 | 8.43637 | **0.95512** | 0.49931 | 1.9129× |
| Au (`2009.04321`) | 8.55 | 5.90 | 0.082888 | 1.01868 | 1.29258 | 3.50971 | **379.705** | 32.694 | 11.614× |
| Ag (Drude) | 9.00 | 1.00 | 0.078743 | 0.19288 | 0.24697 | 8.88039 | **0.81889** | 0.42810 | 1.9129× |
| Na (jellium $r_s=4$) | 5.89 | 1.00 | 0.092621 | 0.22687 | 0.29050 | 5.81172 | **1.33265** | 0.69668 | 1.9129× |
| Al (Drude) | 15.0 | 1.00 | 0.069000 | 0.16901 | 0.21641 | 14.8006 | **0.55097** | 0.28803 | 1.9129× |

---

## 2. Theorem 2a/2b — Feibelman $d$-Parameters, Spill-Out vs Spill-In, MIM Saturation, and Surface Passivity

Using the exact Feibelman Fresnel coefficients (`arXiv:1904.09279`, Eqs. `r_p`, `r_s`), SymPy (`src/symbolic_proofs.py`) verifies:

1. **Nonretarded planar reflection and SPP pole:** $r^{\mathrm{TM}}_{\mathrm{nr}} = \frac{(\varepsilon_m - \varepsilon_d)[1 + q(d_\perp + d_\parallel)]}{\varepsilon_m + \varepsilon_d - (\varepsilon_m - \varepsilon_d)q(d_\perp - d_\parallel)}$, giving $\varepsilon_m = -\varepsilon_d\frac{1+qd_{\mathrm{eff}}}{1-qd_{\mathrm{eff}}}$ with $d_{\mathrm{eff}} = d_\perp - d_\parallel$.
2. **Symmetric MIM gap plasmon and surface-Landau-damping $Q$ cap:** Expanding $1 - r^{\mathrm{TM}}_{\mathrm{nr}}e^{-qg} = 0$ (for $d_\parallel=0$) gives $q \simeq \frac{-2\varepsilon_d}{\varepsilon_m(g - 2d_\perp)}$, defining the **effective gap** $g_{\mathrm{eff}} = g - 2d_\perp$. When $g > 2\Re d_\perp$ and $\varepsilon_m \in \mathbb{R}_-$, $\Im q / \Re q = \frac{2\Im d_\perp}{g - 2\Re d_\perp}$.
3. **Nonclassical Mie $\to \alpha_\ell$ and spherical-void dual:** For $\ell = 1, 2, 3$, the nonretarded limit of the Feibelman Mie TM coefficient reproduces `arXiv:1904.09279` Eq. (`alpha_l_Feib`) identically. At linear order in $d_\perp$, both the $\ell=1$ sphere ($\varepsilon_m = -2 - 6d_\perp/R$) and void ($\varepsilon_m = -\frac{1}{2} - \frac{3d_\perp}{2a}$) redshift under electron spill-out ($\Re d_\perp > 0$) and blueshift under spill-in ($\Re d_\perp < 0$).
4. **Exact surface-passivity theorem** (Chen et al. 2024; `arXiv:2503.00519v2` `Christensen.tex` L204): In $e^{-i\omega t}$ convention, standalone surface passivity requires $\Im(\omega d_\perp\llbracket\varepsilon^{-1}\rrbracket) \ge 0$, i.e.
   $$
   \Im d_\perp \ge -\Re d_\perp\,\frac{\Im\llbracket\varepsilon^{-1}\rrbracket}{\Re\llbracket\varepsilon^{-1}\rrbracket} = \frac{\Re d_\perp\,\varepsilon_d\,\Im\varepsilon_m}{\varepsilon_d\Re\varepsilon_m - |\varepsilon_m|^2}.
   $$
   For noble metals ($\Re d_\perp < 0$, $\Re\varepsilon_m < 0$, $\Im\varepsilon_m > 0$, $\varepsilon_d > 0$), $\Im d_\perp^{\min} > 0$ strictly. **110-dps Arb certification:** Au–AlO$_x$ (`1901.03988`: $1.5$–$2.3\text{ eV}$) and Na jellium ($r_s=4$: $3$–$4\text{ eV}$) are **passive**, whereas the negative $\Im d_\perp$ values reported for Au in `arXiv:2105.06328` Fig. 2(b) are **non-passive** ($\Im d_\perp = -0.09\text{ nm}$ at $2.40\text{ eV}$: margin $-0.12094\text{ nm} < 0$; $-0.025\text{ nm}$ at $3.00\text{ eV}$: margin $-0.02803\text{ nm} < 0$; see erratum `E5`).
5. **Planar SPP QSR normalization:** The exact nonretarded electrostatic pole residue yields $q N_{\mathrm{tot}}^{\mathrm{es}} = \frac{4(1-x)}{1+x}$ ($x = qd_\perp$), with electrostatic volume part $q N_{V}^{\mathrm{es}} = \frac{2(x^2-x+2)}{(1+x)^2}$ and surface part $q N_S^{\mathrm{es}} = \frac{-2x(3x-1)}{(1+x)^2}$, so $N_S^{\mathrm{es}}/N_V^{\mathrm{es}} = \frac{x}{2} + \mathcal{O}(x^2)$. For comparison, `data/symbolic_results.json` records the algebraic difference between the full-wave operator $(2 \pm \omega\partial_\omega)$ of `arXiv:2105.06328` Eq. (`N_ms`) evaluated on the electrostatic profile (where $\mathbf{H}=0$ omits the magnetic term) and the pure electrostatic residue.

### Certified Exact MIM Gap-Plasmon Solutions at $\hbar\omega = 2.0\text{ eV}$ (Au Drude–Lorentz, `python-flint` 110 dps)

All **25/25** solutions of $1 - r^{\mathrm{TM}}_{\mathrm{nr}}(q)e^{-qg}=0$ converge via damped analytic Newton to residual $\le 5.603\times 10^{-110}$ (`data/arb_results.json`). Representative endpoints at $g = 0.20, 0.50, 2.00\text{ nm}$:

| Model ($d_\perp$ in nm) | $g = 0.20\text{ nm}$: $q$ ($\text{nm}^{-1}$), $\Re q/\Im q$, $g/(\Re q)^2$ | $g = 0.50\text{ nm}$ | $g = 2.00\text{ nm}$ |
|---|---|---|---|
| LRA ($0$) | $0.9954 + 0.0836i$, $11.91$, $0.202\text{ nm}^3$ | $0.3982 + 0.0334i$, $11.91$, $3.154\text{ nm}^3$ | $0.0995 + 0.0084i$, $11.91$, $201.8\text{ nm}^3$ |
| Au HDM ($-0.08314$) | $0.5188 + 0.0414i$, $12.52$, $0.743\text{ nm}^3$ | $0.2911 + 0.0238i$, $12.26$, $5.902\text{ nm}^3$ | $0.0911 + 0.0076i$, $12.02$, $240.8\text{ nm}^3$ |
| Au–AlO$_x$ ($-0.45+0.18i$) | $0.1464 + 0.0616i$, $2.38$, **$9.332\text{ nm}^3$** (46× LRA) | $0.1219 + 0.0428i$, $2.85$, $33.68\text{ nm}^3$ | $0.0646 + 0.0139i$, $4.63$, $479.8\text{ nm}^3$ |
| Au eff ($-0.08314+0.05i$) | $0.4677 + 0.1757i$, $2.66$, **$0.914\text{ nm}^3$** (4.5× LRA) | $0.2796 + 0.0689i$, $4.06$, $6.394\text{ nm}^3$ | $0.0905 + 0.0122i$, $7.44$, $244.3\text{ nm}^3$ |
| Na-like ($+0.10+0.05i$) | $-0.4175 + 1.7297i$, *no forward mode* ($g_{\mathrm{eff}}=0$) | $0.5876 + 0.3028i$, $1.94$, $1.448\text{ nm}^3$ | $0.1109 + 0.0165i$, $6.73$, $162.7\text{ nm}^3$ |

Spill-in **saturates** confinement volume upward ($4.5\times$–$46\times$ above LRA at $g=0.20\text{ nm}$), while spill-out **collapses** the forward mode altogether at $g = 2\Re d_\perp$ and crushes $\Re q/\Im q$ via surface Landau damping.

---

## 3. Theorem 3 — Electromagnetic Passivity, Sum-Rule, and Bandwidth-Averaged Lower Bounds

Using the Shim–Fan–Johnson–Miller near-field LDOS formalism (`arXiv:1805.02140`, PRX 9, 011043, 2019), SymPy verifies the exact dipole integrals $I_z^{\mathrm{hs}} = \pi/(2d^3)$, $I_x^{\mathrm{hs}} = \pi/(4d^3)$, $I_{\mathrm{avg}}^{\mathrm{hs}} = \pi/(3d^3)$, $I_{\mathrm{sph}} = 8\pi/(3d^3)$ and exact prefactors $C/(kd)^3$:

- Average half-space: $C = 1/8$ (exact match to `1805.02140`).
- Single $z$-dipole half-space: $C = 3/16$.
- Single $z$-dipole symmetric MIM gap: $C = 3/8$.
- Single $z$-dipole spherical void enclosure: $C = 1$.

Combining $F_P \le \frac{C}{(k_0 d)^3} f_{\mathrm{mat}}(\omega)$ with $f_{\mathrm{mat}} = |\varepsilon-1|^2/\Im\varepsilon$ yields single-frequency passivity bounds $V_{\mathrm{eff}} \ge \frac{6\pi}{C} d^3 \frac{Q}{f_{\mathrm{mat}}}$, where the single-frequency MIM constant $C = 3/8$ is a volume integral over the two half-spaces and is strictly additive. By contrast, integrating the electrostatic LDOS sum rule against the single-mode area $\int_0^\infty \rho_m^E(\omega)\,d\omega = \frac{1}{2V_{\mathrm{eff}}}$ depends on the static response at $\omega=0$ (attained by PEC boundaries, $\varepsilon(0)\to-\infty$). For a $z$-dipole midway between two parallel PEC planes at $z=\pm d$ (gap $2d$), **multiple images** at $z_n = \pm 2nd$ ($n=1,2,\dots$) all carry $+p\hat{\mathbf{z}}$, giving total static response $E_z^{\mathrm{img}}(0) = \sum_{n=1}^{\infty} 2\cdot\frac{2p}{4\pi\varepsilon_0(2nd)^3} = \frac{\zeta(3)}{8\pi\varepsilon_0 d^3}p$ and $\alpha_z^{\mathrm{MIM}} = \frac{\zeta(3)}{16\pi d^3}$ (rather than adding only the $n=1$ half-space terms). This yields the **$Q$-independent sum-rule lower bounds**:

$$
V_{\mathrm{eff}} \ge \begin{cases} 16\pi d^3 & (\text{half-space, } z\text{-dipole}), \\ \dfrac{8\pi d^3}{\zeta(3)} \approx 20.908\,d^3 & (\text{MIM gap, } z\text{-dipole, gap } 2d), \\ 4\pi d^3 & (\text{spherical void, } z\text{-dipole}). \end{cases}
$$

(Note that $4\pi d^3 < 8\pi d^3/\zeta(3) < 16\pi d^3$ because $1 < \zeta(3) \approx 1.20206 < 2$, and the single-frequency passivity constant $C = 3/8$ is unaffected.)

**Exact saturation:** At the classical Drude void resonance $\varepsilon_m = -1/2$ ($\chi = -3/2$, $\Im\varepsilon = \frac{3}{2}\gamma/\omega_0$, $Q = \omega_0/\gamma$, $f_{\mathrm{mat}}/Q = 3/2$), the single-frequency passivity bound and the sum-rule bound **both equal $4\pi d^3$ identically**. An unconditional Lorentzian-windowed bandwidth bound at $\Delta\omega = \gamma = \omega_0/(2Q)$ uses the exact self-convolution $\int_{-\infty}^\infty \frac{\gamma/\pi}{(\omega-\omega_0)^2+\gamma^2}\frac{\gamma^2}{(\omega-\omega_0)^2+\gamma^2}\,d\omega = \frac{1}{2}$, removing single-mode positivity assumptions (`data/arb_results.json`, 49 rows across Au-DL, Ag, Na, Al with bulk + Landau damping).

### Benchmark Audit of Published Picocavity / Picopatch Mode Volumes (110 dps Arb)

| Benchmark | $\hbar\omega$ (eV) | $d$ (nm) | Geom | $V_{\mathrm{pub}}$ (nm³) | $V_{\mathrm{sr,app}}$ (nm³) | $V_{\mathrm{HDM}}(\ell_{\mathrm{TF}})$ (nm³) | $V_{\mathrm{pub}}/V_{\mathrm{sr}}$ | $V_{\mathrm{pub}}/V_{\mathrm{HDM}}$ | Pass? |
|---|---:|---:|---|---:|---:|---:|---:|---:|:---:|
| Baumberg (`Nano Lett. 22`) classical hemi | 2.00 | 0.15 | half-space | 0.01060 | 0.16965 | 0.15157 | 0.0625× | 0.0699× | **NO** |
| Baumberg / Wu 2021 QNM | 2.00 | 0.15 | half-space | 0.25 | 0.16965 | 0.15157 | 1.474× | 1.649× | yes |
| Li (`2009.04321`) $h_p=0.3\text{ nm}$ | 2.53 | 0.14 | half-space | 2.70 | 0.13793 | 0.13199 | 19.58× | 20.46× | yes |
| Li (`2009.04321`) $h_p=0.6\text{ nm}$ | 2.10 | 0.13 | half-space | 1.10 | 0.11043 | 0.11409 | 9.961× | 9.642× | yes |
| Li (`2009.04321`) $h_p=0.9\text{ nm}$ | 1.80 | 0.12 | half-space | 0.70 | 0.08686 | 0.09779 | 8.059× | 7.158× | yes |
| Li (`2009.04321`) $h_p=1.2\text{ nm}$ | 1.59 | 0.12 | half-space | 0.59 | 0.08686 | 0.09779 | 6.793× | 6.033× | yes |
| Li (`2009.04321`) $h_p=1.2\text{ nm}$ NPoM | 1.59 | 0.12 | MIM gap | 0.47 | 0.03613 | 0.09779 | 13.01× | 4.806× | yes |
| Li (`2009.04321`) hybrid $h=55\text{ nm}$ | 1.53 | 0.12 | MIM gap | 0.78 | 0.03613 | 0.09779 | 21.59× | 7.976× | yes |
| Li (`2009.04321`) hybrid $h=80\text{ nm}$ | 1.53 | 0.12 | MIM gap | 1.40 | 0.03613 | 0.09779 | 38.75× | 14.32× | yes |
| He (`2605.22780`) picopatch $r=1.2\text{ nm}$ | 1.50 | 0.10 | MIM gap | 1.80 | 0.02091 | 0.06971 | 86.09× | 25.82× | yes |
| He (`2605.22780`) picopatch $r=1.65\text{ nm}$ | 1.38 | 0.10 | MIM gap | 3.50 | 0.02091 | 0.06971 | 167.4× | 50.20× | yes |

**10/11** published modes (every single quantum/QNM simulation) satisfy both $V_{\mathrm{sr}}$ and $V_{\mathrm{HDM}}(\ell_{\mathrm{TF}})$; **only** the classical point-dipole hemisphere estimate fails both.

---

## 4. Theorem 4 — Resonant Mode Volume $V_{\mathrm{eff}}$ vs Fourth-Power Raman Volume $V_{\mathrm{Raman}}^{(4)}$

For any nonnegative normalized electric energy density with peak $|\mathbf{E}(\mathbf{r}_0)|=1$, $|\mathbf{E}|^4 \le |\mathbf{E}|^2$ pointwise yields the ordering

$$
V_{\mathrm{Raman}}^{(4)} \le V_{E,\mathrm{out}} \le V_{\mathrm{eff}}.
$$

A **reverse upper bound** on $V_{\mathrm{eff}}/V_{\mathrm{Raman}}^{(4)}$ is impossible: a spike of amplitude $1$ on volume $v$ plus a plateau of amplitude $\varepsilon$ on volume $\Omega = M/\varepsilon^2$ gives $V_{\mathrm{eff}} = v + M$ and $V_{\mathrm{Raman}}^{(4)} = v + M\varepsilon^2 \to v$, so $V_{\mathrm{eff}}/V_{\mathrm{Raman}}^{(4)} \to (v+M)/v \to \infty$ (verified in SymPy).

For exact Drude sphere/hemisphere multipoles ($\varepsilon_m = -(\ell+1)/\ell$, interior virial $U_K = U_E$ verified for $\ell=1\dots 6$):

| $\ell$ | $V_{E,\mathrm{out}}/(\pi a^3)$ | $V_{\mathrm{eff}}^{\mathrm{sph}}/(\pi a^3)$ | $V_{\mathrm{eff}}^{\mathrm{hemi}}/(\pi a^3)$ | $V_{\mathrm{Raman}}^{(4),\mathrm{sph}}/(\pi a^3)$ | $V_{E,\mathrm{out}}/V_{\mathrm{Raman}}^{(4)}$ | $V_{\mathrm{eff}}/V_{\mathrm{Raman}}^{(4)}$ (exact) | Decimal |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | $2/3$ | $1$ | $1/2$ | $2/15$ | $5$ | $15/2$ | 7.5000 |
| 2 | $4/15$ | $4/9$ | $2/9$ | $188/4095$ | $273/47$ | $455/47$ | 9.6809 |
| 3 | $1/7$ | $1/4$ | $1/8$ | $33/1547$ | $221/33$ | $1547/132$ | 11.7197 |
| 4 | $4/45$ | $4/25$ | $2/25$ | $996/85085$ | $17017/2241$ | $17017/1245$ | 13.6683 |
| 5 | $2/33$ | $1/9$ | $1/18$ | $74254/10392525$ | $314925/37127$ | $1154725/74254$ | 15.5510 |
| 6 | $4/91$ | $4/49$ | $2/49$ | $2301804/490128275$ | $5386025/575451$ | $70018325/4028157$ | 17.3822 |

For the Baumberg (`Nano Lett. 22, 5859 (2022)`) exterior dipolar excess over the upper hemisphere $r>a$, the cross term integrates to zero identically ($\int_0^1 (3\mu^2-1)\,d\mu = 0$), yielding $\widetilde{V}_{\mathrm{out}} = \frac{\pi}{3}a^3 = 0.003534\text{ nm}^3 < 0.01\text{ nm}^3$ at $a=0.15\text{ nm}$ (vs stated $\pi a^3 = 0.010603\text{ nm}^3 > 0.01\text{ nm}^3$; see `E8`). The canonical dispersive Drude hemisphere has $V_{\mathrm{eff}} = \frac{\pi}{2}a^3 = 0.005301\text{ nm}^3$ and $V_{\mathrm{Raman}}^{(4)} = \frac{\pi}{15}a^3 = 0.000707\text{ nm}^3$.

---

## 5. Independent Zero-Dependency ISO C++17 Multipolar Solver (`src/hdm_sphere_solver.cpp`)

Compiled cleanly with `g++ -O2 -std=c++17 -Wall -Wextra` (zero warnings, zero external dependencies), double-replayed byte-identically (`CPP_REPLAY_BYTE_IDENTICAL=OK`), evaluating retarded/nonretarded Mie coefficients, radial-dipole Purcell factors ($\ell_{\max}=40$), radiative efficiency $\eta_{\mathrm{rad}}$, and nonretarded QNM pole mode volumes across LRA, HW-HDM, and Feibelman-SRF:

- **Exact LRA check** ($R=5\text{ nm}$ Na, $\ell=1$, $h=0$): `392.699072918 nm³` vs exact $\pi R^3 = 392.699081699\text{ nm}^3$ (`rel_err = 2.236e-08`).
- **48-row QNM sweep** ($R \in \{0.5, 1, 2, 5\}\text{ nm}$, $\ell=1\dots 4$): **46/48** rows converge to genuine bound sub-$\omega_p$ LSP poles; the exact 2 unbound cases (`R=0.5 nm` Na HW-HDM $\ell=3,4$) satisfy $R/\ell_{\mathrm{TF}}=5.398 < R_{\mathrm{crit}}^{(\ell)}/\ell_{\mathrm{TF}} \in \{6.874, 8.899\}$ and are cleanly reported as `"bound_lsp": false` with strict JSON `null`. For `R=0.5 nm`, $\ell=4$ Feibelman-SRF converges cleanly with linearized seeding to $\hbar\omega = 2.5330\text{ eV}$, $\gamma = 3.7523\text{ eV}$, $Q = 0.6751$, $V_{\mathrm{eff,tip}} = 0.00768\text{ nm}^3$.
- **12-row atom-scale Au sweep** ($R \in \{0.15, 0.30, 0.50, 1.00\}\text{ nm}$, $\ell=1$): `R=0.15 nm` HW-HDM is unbound (`R/l_TF = 1.810 < 2.739`, `"bound_lsp": false`, `null`), while Feibelman-SRF (`d=-0.083+0.05i nm`) yields $\hbar\omega=7.2517\text{ eV}$, $Q=3.139$, $V_{\mathrm{eff,tip}}=0.05928\text{ nm}^3$ ($5.6\times$ LRA `0.01060 nm³`). At `R=0.30 nm`, HW-HDM gives $\hbar\omega = 7.4002\text{ eV}$, $V_{\mathrm{eff,tip}} = 0.21534\text{ nm}^3$ ($h=0$) and $V_{\mathrm{eff}}(h=0.05\text{ nm}) = 0.54301\text{ nm}^3$ (both strictly below the centered $\ell=1$ spherical-void minimum over radius `0.95512 nm³`, confirming Theorem 1b is **not** a general floor of the fixed-$\omega_p$ hard-wall model).
- **21-row Purcell sweep** ($h=0.1\dots 2.0\text{ nm}$): at $h=0.1\text{ nm}$ on Na ($R=5\text{ nm}, 3.2\text{ eV}$), HW-HDM suppresses $F_P^{\mathrm{tot}}$ by $18\times$ (`3.55e6` vs `6.37e7`), whereas spill-out + Landau damping (Feibelman-SRF) boosts quenching to `1.77e9` ($\eta_{\mathrm{rad}} = 2.38\times 10^{-7}$).

---

## 6. Separate Note — Manual Literature-Reading Errata (`E1`–`E14`)

Separate from the certified mode-volume bounds in Sections 1–5, [`errata_notes.md`](errata_notes.md) records 14 errata notes (`E1`–`E14`, 5 major: `E1`–`E5`) from the author's **manual reading** of the primary sources (`data/errata_ledger.json`). No source quotes are programmatically compared against third-party files (`source_quotes_programmatically_verified = 0`, `source_text_checked_by_script = false`); `src/validate_errata.py` checks only ledger schema consistency and executes 7 standalone algebraic/arithmetic calculations (`E1`, `E3`–`E8`). Entries `E7` and `E8` are plain-text transcriptions of printed PDF equations.

---

## 7. Honest Scope and Remaining Open Problem

This submission is strictly a **partial result**. We prove exact variational, cutoff, centered $\ell=1$ spherical-void (minimum over radius at $d=a$; no general floor over arbitrary geometries or emitter distances is proved in fixed-$\omega_p$ hard-wall HDM), passivity, sum-rule, bandwidth-averaged, and $V_{\mathrm{eff}}$-vs-$V_{\mathrm{Raman}}^{(4)}$ theorems within macroscopic nonlocal electrodynamics (hard-wall HDM, Feibelman $d$-parameters, and local-conservation/passivity bounds), and benchmark them against published QNM/QHDM/picopatch values. Separate manual literature-reading notes on 14 primary-source errata appear in [`errata_notes.md`](errata_notes.md). We **do not** perform atomistic first-principles TDDFT simulations of gold/silver picocavities including $d$-band screening, crystallographic facets, molecular coordination bonds, or coupled electron-tunneling QED. Accordingly, PC-000405 remains open.

---

## 8. Sources Opened

1. Monticone, Mortensen et al., *Roadmap on Nonlocality in Photonic Materials and Metamaterials*, Opt. Mater. Express 15, 1544 (2025), `arXiv:2503.00519v2` (source opened).
2. Yang et al., *A General Theoretical and Experimental Framework for Nanoscale Electromagnetism*, Nature 576, 248–252 (2019), `arXiv:1901.03988` (source opened).
3. Gonçalves, Christensen, Rivera, Jauho, Mortensen, Soljačić, *Plasmon–Emitter Interactions at the Nanoscale*, Nat. Commun. 11, 366 (2020), `arXiv:1904.09279` (source opened).
4. Li, Zhou, Zhang, Chen, *Bright Optical Eigenmode with about 1 nm³ Volume*, Phys. Rev. Lett. 126, 257401 (2021), `arXiv:2009.04321` (source opened).
5. Zhou, Zhang, Chen, *A general framework of canonical quasinormal mode analysis for extreme nano-optics* (2021), `arXiv:2102.07509` (source opened).
6. Zhou, Zhang, Chen, *Quasinormal mode theory for nanoscale electromagnetism with quantum surface responses*, Phys. Rev. B 105, 125419 (2022), `arXiv:2105.06328` (source opened).
7. Baghramyan, Della Sala, Ciracì, *Laplacian-Level Quantum Hydrodynamic Theory* (2021), `arXiv:2006.03973` (source opened).
8. Shim, Fan, Johnson, Miller, *Fundamental limits to near-field optical response, over any bandwidth*, Phys. Rev. X 9, 011043 (2019), `arXiv:1805.02140` (source opened).
9. Zhao, Zhang, Miller, *Minimum Dielectric-Resonator Mode Volumes* (2020), `arXiv:2008.13241` (source opened).
10. Kuang, Miller, *Computational bounds to light–matter interactions via local conservation laws*, Phys. Rev. Lett. 125, 263607 (2020), `arXiv:2008.13325` (source opened).
11. Chao, Kuate Defo, Molesky, Rodriguez, *Maximum Electromagnetic Local Density of States via Material Structuring*, Nanophotonics 12, 549–557 (2023), `arXiv:2209.08668` (source opened).
12. Bundgaard, Hansen, Stamatopoulou, Tserkezis, *Quantum-informed plasmonics for strong coupling: the role of electron spill-out* (2023), `arXiv:2311.06030` (source opened).
13. Baydin et al., *Quantum Vacuum in Matter* (2025), `arXiv:2506.02170` (source opened).
14. He, Zapata-Herrera, Arrieta, Wan, Zhang, Aizpurua, Esteban, *Extreme Optical Field Confinement and Enhancement in a Plasmonic Picopatch within a Nanoparticle-on-Mirror Resonator* (2026), `arXiv:2605.22780` (PDF opened).
15. Baumberg, *Picocavities: a Primer*, Nano Lett. 22, 5859–5865 (2022), `doi:10.1021/acs.nanolett.2c01695` (PDF opened & visually inspected).
16. Kerner, Arul, Thompson, Baumberg, de Nijs, *Optical control of single-atom dynamics in plasmonic nanogaps*, Sci. Adv. 11, eadx3216 (2025) (PDF opened).
17. Physics Commons issue `#5835` (`misterjac`), *[PC-405] Solution: a sharp resonant volume bound for a nonlocal electron fluid and an explicit mode attaining it*.
