"""
Loss-budget check: what does a -0.49 dB link do to squeezed / entangled microwave states?

Model: every loss is a beam splitter with transmissivity tau = |S21|^2.
The lost fraction (1 - tau) is replaced by a thermal mode with N photons
(Planck occupation at the temperature of whatever absorbs / radiates that power).

Convention: quadrature variance of vacuum = 1  (Gonzalez-Raya convention).
Fesquet et al. use vacuum = 1/4; their noise threshold is converted below.

References
 [A] T. Gonzalez-Raya, M. Sanz, Quantum 6, 783 (2022)            - coplanar antenna
 [B] T. Gonzalez-Raya et al., Phys. Rev. Applied 18, 044002 (2022) - entanglement distribution
 [C] F. Fesquet et al., Phys. Rev. A 108, 032607 (2023)           - microwave CV-QKD
"""
import numpy as np

h, kB = 6.62607015e-34, 1.380649e-23


def n_thermal(f_hz, T_k):
    """Planck (Bose-Einstein) mean photon number per mode."""
    if T_k <= 0:
        return 0.0
    x = h * f_hz / (kB * T_k)
    return 0.0 if x > 700 else 1.0 / np.expm1(x)


def tau_from_db(s21_db):
    """Power transmissivity from |S21| in dB."""
    return 10 ** (s21_db / 10)


def db_from_var(V):
    """Squeezing in dB relative to vacuum (positive = below vacuum)."""
    return -10 * np.log10(V)


def squeezed_output_var(tau, N, s_in_db):
    """Squeezed-quadrature variance after a thermal beam splitter (vacuum = 1)."""
    v_in = 10 ** (-s_in_db / 10)
    return tau * v_in + (1 - tau) * (1 + 2 * N)


def max_loss_for_squeezing(N, s_in_db):
    """Largest (1 - tau) that still leaves V_out < 1:  2N(1-tau) < tau(1 - V_in)."""
    v_in = 10 ** (-s_in_db / 10)
    # (1-tau)(1+2N) + tau v_in < 1  ->  1 - tau < (1 - v_in) / (1 + 2N - v_in)
    return (1 - v_in) / (1 + 2 * N - v_in)


def eta_max_tms(N, n, r):
    """[B] Eq. (24): max reflectivity for which an asymmetric TMST state stays entangled."""
    term = 1 + 2 * n * (1 + n) / (1 - (1 + 2 * n) * np.cosh(2 * r))
    return 1.0 / (1.0 + N / term)


def bk_fidelity_asym(eta, N, n, r):
    """[B] Eq. (46): Braunstein-Kimble fidelity, coherent input, asymmetric resource."""
    val = (1 + (0.5 + N) * eta
           + (0.5 + n) * (2 - eta) * np.cosh(2 * r)
           - (1 + 2 * n) * np.sqrt(1 - eta) * np.sinh(2 * r))
    return 1.0 / val


def fesquet_coupled_noise(tau, N):
    """[C] Eq. (11): n_bar = (1/2)(1 - tau) n_th, secure only if n_bar < ~0.183."""
    return 0.5 * (1 - tau) * N


if __name__ == "__main__":
    f = 10e9                        # operating frequency
    s21_db = -0.49                  # simulated link (array pair, 70/80 mm aperture, 0.4 m, no windows)
    tau = tau_from_db(s21_db)
    loss = 1 - tau
    n_jpa, r = 0.01, 1.0            # [B] Table I: JPA thermal photons, squeezing parameter r = 1 (8.7 dB)

    print("=" * 74)
    print(f"Link: |S21| = {s21_db} dB  ->  tau = {tau:.4f},  lost fraction 1 - tau = {loss:.4f}")
    print(f"Frequency {f/1e9:.0f} GHz; TMS resource r = {r} ({20*r/np.log(10):.1f} dB), n_JPA = {n_jpa}")
    print("=" * 74)

    temps = [("20 mK (mixing chamber)", 0.020), ("1 K", 1.0), ("4 K (4K stage)", 4.0),
             ("300 K (room-temp air / outer window)", 300.0)]

    print("\n1) Thermal photons N per mode")
    for name, T in temps:
        print(f"   {name:40s} N(10 GHz) = {n_thermal(10e9, T):10.4g}   N(5 GHz) = {n_thermal(5e9, T):10.4g}")

    print("\n2) Single-mode squeezing after the link (dB below vacuum; negative = no squeezing left)")
    print(f"   {'bath':40s} {'3 dB in':>9s} {'5 dB in':>9s} {'10 dB in':>9s} {'inf in':>9s}")
    for name, T in temps:
        N = n_thermal(f, T)
        outs = [db_from_var(squeezed_output_var(tau, N, s)) for s in (3, 5, 10)]
        inf_out = db_from_var((1 - tau) * (1 + 2 * N))
        print(f"   {name:40s} " + " ".join(f"{o:9.2f}" for o in outs) + f" {inf_out:9.2f}")

    print("\n3) Maximum tolerable total loss for squeezing to survive")
    for name, T in temps:
        N = n_thermal(f, T)
        for s in (5, 10):
            L = max_loss_for_squeezing(N, s)
            print(f"   {name:40s} {s:2d} dB in: 1-tau < {L:.2e}  ({-10*np.log10(1-L):.4f} dB)")
    N300 = n_thermal(f, 300)
    ratio = loss / max_loss_for_squeezing(N300, 10)
    print(f"   -> at 300 K, the -0.49 dB link exceeds the budget by a factor of ~{ratio:.0f}")
    V300 = squeezed_output_var(tau, N300, 10)
    print(f"   -> output variance at 300 K = {V300:.0f} x vacuum (essentially thermal)")

    print("\n4) Two-mode entanglement [B] Eq.(24) and Braunstein-Kimble fidelity [B] Eq.(46)")
    for name, T in temps:
        N = n_thermal(f, T)
        em = eta_max_tms(N, n_jpa, r)
        F = bk_fidelity_asym(loss, N, n_jpa, r)
        ok = "entangled" if loss < em else "NOT entangled"
        print(f"   {name:40s} eta_max = {em:.3e} ({-10*np.log10(1-em):.4f} dB) -> {ok:13s} F_BK = {F:.3f}")
    print(f"   (reference: lossless F_BK = {bk_fidelity_asym(0, 0, n_jpa, r):.3f}; classical limit 0.5)")

    print("\n5) Fesquet CV-QKD coupled noise n_bar = (1/2)(1-tau)N, secure only if < 0.183")
    for name, T in temps:
        nb = fesquet_coupled_noise(tau, n_thermal(f, T))
        print(f"   {name:40s} n_bar = {nb:.3g}  -> {'below threshold' if nb < 0.183 else 'insecure'}")

    print("\n6) Cross-check: the budget the WMI papers actually spend")
    mu = 1.44e-6                    # [B] oxygen absorption at 5 GHz, per metre
    N5 = n_thermal(5e9, 300)
    em5 = eta_max_tms(N5, n_jpa, r)
    print(f"   [B] eta_max at 300 K, 5 GHz = {em5:.2e}  -> L_max = {-np.log(1-em5)/mu:.0f} m  (paper: ~550 m)")
    print(f"   [C] 200 m of air at 6.3e-3 dB/km: 1-tau = {1-10**(-6.3e-3*0.2/10):.2e}"
          f", n_bar = {fesquet_coupled_noise(10**(-6.3e-3*0.2/10), N5):.3f}  (threshold 0.183)")
    print(f"   [A] |r_R| < 0.026 -> |r_R|^2 = {0.026**2:.1e}")
    print(f"   Our antenna alone: 1-tau = {loss:.3f}  ->  {loss/em5:.0f}x the whole budget the papers spend on air")

    print("\n7) Bath temperature above which the -0.49 dB link fails")
    for label, cond in [("any squeezing (infinite input)", lambda N: (1 - tau) * (1 + 2 * N) >= 1),
                        ("TMS entanglement (r = 1)", lambda N: loss >= eta_max_tms(N, n_jpa, r)),
                        ("QKD noise threshold", lambda N: fesquet_coupled_noise(tau, N) >= 0.183)]:
        Ts = np.linspace(0.01, 20, 20000)
        Tc = next(T for T in Ts if cond(n_thermal(f, T)))
        print(f"   {label:35s} T > {Tc:.2f} K")

    print("\n8) Loss decomposition template (fill in simulated |S11|)")
    for s11_db in (-10, -20, -30):
        refl = 10 ** (s11_db / 10)
        print(f"   |S11| = {s11_db} dB: mismatch {refl:.4f}, radiation/spillover/ohmic {1-refl-tau:.4f}"
              f" ({100*(1-refl-tau)/loss:.0f}% of the loss)")
