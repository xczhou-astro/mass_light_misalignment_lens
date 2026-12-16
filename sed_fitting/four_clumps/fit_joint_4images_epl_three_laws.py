#!/usr/bin/env python3
"""
Joint 4-Image Bayesian MCMC SED Fitting under Fixed EPL+Shear Magnifications
across Three Extinction Laws (SMC Bar, Calzetti, Milky Way) and Two Dust Planes
(Foreground Lens Screen z=1.535, Source Plane z=3.417).

Outputs saved to:
  sed_fitting/results/epl_fixed_mu_3laws/
    - summary_all_models.csv
    - {plane}_{law}_sed_curves.csv
    - {plane}_{law}_sed_photometry.csv
    - {plane}_{law}_mcmc_samples.csv
  plots/joint_4img_epl_three_laws_comparison.png
"""

import sys
from pathlib import Path

import bagpipes as pipes
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

Z_LENS = 1.535
Z_SOURCE = 3.417

BASE_DIR = Path("/users/xczhou/system/jwst_spring")
SED_DIR = BASE_DIR / "sed_fitting"
FILT_DIR = SED_DIR / "filters"
PHOT_CSV = BASE_DIR / "legacy" / "sed_fitting" / "clumps_f277w_photoz" / "f277w_clumps_photometry.csv"
HMC_H5 = BASE_DIR / "modelling_F277W_EPL" / "pixelated_hmc" / "hmc_samples.h5"
OUT_DIR = SED_DIR / "results" / "epl_fixed_mu_3laws"
PLOT_PATH = BASE_DIR / "plots" / "joint_4img_epl_three_laws_comparison.png"

BANDS = ["F090W", "F115W", "F150W", "F200W", "F277W", "F356W", "F410M", "F444W"]
PIVOT_UM = np.array([0.902, 1.154, 1.501, 1.990, 2.786, 3.563, 4.082, 4.421])
FILT_LIST = [str(FILT_DIR / f"{b}.dat") for b in BANDS]
IMAGES = ["West", "North", "East", "South"]
IMG_COLORS = {"West": "#e74c3c", "North": "#27ae60", "East": "#e67e22", "South": "#2980b9"}

# Fixed EPL+Shear C1-Quad relative magnifications (relative to West)
MU_REL_EPL = np.array([1.0, 1.31399, 0.96028, 1.34195])


def calzetti_k(w_um):
    w = np.atleast_1d(w_um).astype(float)
    k = np.zeros_like(w)
    m1 = (w >= 0.12) & (w < 0.63)
    m2 = (w >= 0.63) & (w <= 2.20)
    m_fuv = w < 0.12
    m_ir = w > 2.20
    k[m1] = 2.659 * (-2.156 + 1.509 / w[m1] - 0.198 / (w[m1] ** 2) + 0.011 / (w[m1] ** 3)) + 4.05
    k[m2] = 2.659 * (-1.857 + 1.040 / w[m2]) + 4.05
    if np.any(m_fuv):
        k012 = 2.659 * (-2.156 + 1.509 / 0.12 - 0.198 / (0.12 ** 2) + 0.011 / (0.12 ** 3)) + 4.05
        k[m_fuv] = k012 * (0.12 / w[m_fuv])
    if np.any(m_ir):
        k22 = 2.659 * (-1.857 + 1.040 / 2.20) + 4.05
        k[m_ir] = k22 * (2.20 / w[m_ir]) ** 1.5
    return np.maximum(k, 0.0)


def smc_k(w_um):
    w = np.atleast_1d(w_um).astype(float)
    return np.maximum(1.39 * (1.0 / w) ** 1.2, 0.0)


def mw_k(w_um):
    w = np.atleast_1d(w_um).astype(float)
    x = 1.0 / w
    c1, c2, c3, c4 = -0.175, 0.807, 2.99, 0.319
    x0, gamma = 4.596, 0.99
    D = x ** 2 / ((x ** 2 - x0 ** 2) ** 2 + (x * gamma) ** 2)
    F = np.zeros_like(x)
    m = x >= 5.9
    F[m] = 0.5392 * (x[m] - 5.9) ** 2 + 0.05644 * (x[m] - 5.9) ** 3
    k = c1 + c2 * x + c3 * D + c4 * F + 3.10
    return np.maximum(k, 0.0)


LAWS = [
    ("smc_bar", "SMC Bar (Pei+92)", smc_k, 2.74),
    ("calzetti", "Calzetti (2000)", calzetti_k, 4.05),
    ("milky_way", "Milky Way (Fitz+99)", mw_k, 3.10),
]

PLANES = [
    ("lens_screen", "Lens_Screen", Z_LENS),
    ("source_plane", "Source_Plane", Z_SOURCE),
]


def load_mu_w_samples(n_draws=1000, seed=42):
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, "/users/xczhou/system/herculens_wrapper")
    from herculens.MassModel.mass_model import MassModel

    mm = MassModel(["EPL", "SHEAR"])
    with h5py.File(HMC_H5, "r") as f:
        s = f["samples"]
        n_tot = s["lens_theta_E_0"].shape[0]
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_tot, size=min(n_draws, n_tot), replace=False))
        te = np.asarray(s["lens_theta_E_0"][idx], dtype=float)
        gam = np.asarray(s["lens_gamma_0"][idx], dtype=float)
        cx = np.asarray(s["lens_center_x_0"][idx], dtype=float)
        cy = np.asarray(s["lens_center_y_0"][idx], dtype=float)
        q = np.asarray(s["lens_q_0"][idx], dtype=float)
        phi = np.asarray(s["lens_phi_0"][idx], dtype=float)
        g1 = np.asarray(s["lens_gamma1_1"][idx], dtype=float)
        g2 = np.asarray(s["lens_gamma2_1"][idx], dtype=float)

    ell = (1.0 - q) / (1.0 + q)
    phi_rad = np.deg2rad(phi)
    e1 = ell * np.cos(2.0 * phi_rad)
    e2 = ell * np.sin(2.0 * phi_rad)

    @jax.jit
    def eval_mu(a, b, c, d, ee1, ee2, s1, s2):
        kw = [
            {"theta_E": a, "gamma": b, "center_x": c, "center_y": d, "e1": ee1, "e2": ee2},
            {"ra_0": 0.0, "dec_0": 0.0, "gamma1": s1, "gamma2": s2},
        ]
        return jnp.abs(mm.magnification(jnp.array([-0.36]), jnp.array([0.0]), kw))[0]

    mus = np.array([
        float(eval_mu(te[i], gam[i], cx[i], cy[i], e1[i], e2[i], g1[i], g2[i]))
        for i in range(len(idx))
    ])
    return mus


def run_one_model(obs_flx, obs_err, mg, mc, cgs_to_mujy, wavs_aa, wavs_obs_um,
                  plane_slug, plane_label, z_dust, law_slug, law_label, k_func, rv,
                  mu_w_draws):
    k_curve = k_func(wavs_obs_um / (1.0 + z_dust))
    bounds = [
        (0.01, 1.80),   # age [Gyr]
        (-2.0, 0.70),   # log10(tau) [Gyr]
        (-1.7, 0.18),   # log10(Z/Zsun)
        (7.5, 11.0),    # log10(M_formed)
        (0.0, 2.0),     # Av_W
        (0.0, 3.0),     # Av_N
        (0.0, 3.0),     # Av_E
        (0.0, 3.0),     # Av_S
    ]
    lo_arr = np.array([b[0] for b in bounds])
    hi_arr = np.array([b[1] for b in bounds])

    def in_bounds(th):
        return bool(np.all((th >= lo_arr) & (th <= hi_arr)))

    def predict(th):
        age, log_tau, log_z, log_m, av_w, av_n, av_e, av_s = th
        mc["delayed"]["age"] = float(age)
        mc["delayed"]["tau"] = float(10.0 ** log_tau)
        mc["delayed"]["metallicity"] = float(10.0 ** log_z)
        mc["delayed"]["massformed"] = float(log_m)
        mg.update(mc)
        spec_int = mg.spectrum_full
        pred = np.zeros((4, len(BANDS)))
        for i, av in enumerate((av_w, av_n, av_e, av_s)):
            atten = 10.0 ** (-0.4 * av * (k_curve / rv))
            pred[i] = MU_REL_EPL[i] * mg.filter_set.get_photometry(spec_int * atten, Z_SOURCE) * cgs_to_mujy
        return pred

    def chi2_fn(th):
        if not in_bounds(th):
            return 1e12
        pred = predict(th)
        return float(np.sum(((obs_flx - pred) / obs_err) ** 2))

    # Multi-start Powell MAP
    starts = [
        np.array([0.15, -1.1, -0.9, 9.0, 0.05, 0.80, 0.65, 1.30]),
        np.array([0.05, -1.5, -0.8, 8.8, 0.20, 1.10, 0.90, 1.60]),
    ]
    best_res = None
    for x0 in starts:
        r = minimize(chi2_fn, x0, method="Powell", options={"maxiter": 2500, "ftol": 1e-6})
        if best_res is None or r.fun < best_res.fun:
            best_res = r

    theta_map = np.clip(best_res.x, lo_arr, hi_arr)
    pred_map = predict(theta_map)
    chi2_map = float(np.sum(((obs_flx - pred_map) / obs_err) ** 2))
    n_data = obs_flx.size
    n_par = len(theta_map)
    dof = n_data - n_par
    bic = chi2_map + n_par * np.log(n_data)

    # Save MAP continuous SED curves and 8-band photometry
    spec_int_flam = mg.spectrum_full.copy()
    flam_to_uJy = (wavs_aa ** 2) / 2.99792458e18 * 1e29
    abs_mu_w_med = float(np.median(mu_w_draws))
    m_w = (wavs_obs_um >= 0.3) & (wavs_obs_um <= 10.0)
    curve_data = {
        "wavelength_um": wavs_obs_um[m_w],
        "f_nu_int_delensed_uJy": (spec_int_flam[m_w] * flam_to_uJy[m_w]) / abs_mu_w_med,
        "f_lambda_int_delensed": spec_int_flam[m_w] / abs_mu_w_med,
    }
    avs_map = theta_map[4:]
    for i, name in enumerate(IMAGES):
        atten = 10.0 ** (-0.4 * avs_map[i] * (k_curve / rv))
        s_flam = MU_REL_EPL[i] * spec_int_flam * atten
        curve_data[f"f_nu_{name}_uJy"] = s_flam[m_w] * flam_to_uJy[m_w]
        curve_data[f"f_lambda_{name}"] = s_flam[m_w]

    tag = f"{plane_slug}_{law_slug}"
    pd.DataFrame(curve_data).to_csv(OUT_DIR / f"{tag}_sed_curves.csv", index=False)

    phot_rows = []
    for i, name in enumerate(IMAGES):
        for j, b in enumerate(BANDS):
            phot_rows.append({
                "image": name,
                "filter": b,
                "pivot_um": PIVOT_UM[j],
                "obs_uJy": obs_flx[i, j],
                "err_uJy": obs_err[i, j],
                "model_uJy": pred_map[i, j],
                "Av_map_mag": avs_map[i],
                "mu_rel_west": MU_REL_EPL[i],
            })
    pd.DataFrame(phot_rows).to_csv(OUT_DIR / f"{tag}_sed_photometry.csv", index=False)

    # Adaptive Metropolis-Hastings MCMC (4 chains x 2500 steps, burn=800)
    rng = np.random.default_rng(12345)
    step_scales = np.array([0.015, 0.07, 0.08, 0.03, 0.018, 0.022, 0.022, 0.025])
    n_chains, n_steps, burn = 4, 2500, 800
    ndim = len(theta_map)
    chains = []
    for _ in range(n_chains):
        cur = np.clip(theta_map + rng.normal(0, 0.3 * step_scales), lo_arr + 1e-4, hi_arr - 1e-4)
        cur_lp = -0.5 * chi2_fn(cur)
        chain = np.empty((n_steps, ndim))
        for s in range(n_steps):
            prop = cur.copy()
            if s < burn or (s % 2 == 0):
                j = rng.integers(0, ndim)
                prop[j] += rng.normal(0, step_scales[j] * 1.4)
            else:
                cov_est = np.cov(chain[:s].T) + 1e-6 * np.eye(ndim)
                prop = rng.multivariate_normal(cur, ((2.38 ** 2) / ndim * 0.4) * cov_est)
            prop_lp = -0.5 * chi2_fn(prop) if in_bounds(prop) else -np.inf
            if np.log(rng.uniform()) < (prop_lp - cur_lp):
                cur, cur_lp = prop, prop_lp
            chain[s] = cur
        chains.append(chain[burn:])

    samples = np.vstack(chains)  # (6800, 8)
    thin_idx = np.linspace(0, len(samples) - 1, len(mu_w_draws), dtype=int)
    s_thin = samples[thin_idx]

    log_mstar_obs = np.empty(len(thin_idx))
    sfr_obs = np.empty(len(thin_idx))
    for j in range(len(thin_idx)):
        th = s_thin[j]
        mc["delayed"]["age"] = float(th[0])
        mc["delayed"]["tau"] = float(10.0 ** th[1])
        mc["delayed"]["metallicity"] = float(10.0 ** th[2])
        mc["delayed"]["massformed"] = float(th[3])
        mg.update(mc)
        log_mstar_obs[j] = float(mg.sfh.stellar_mass)
        sfr_obs[j] = float(mg.sfh.sfr)

    mstar_int = (10.0 ** log_mstar_obs) / mu_w_draws
    log_mstar_int = np.log10(mstar_int)
    log_mformed_int = s_thin[:, 3] - np.log10(mu_w_draws)
    sfr_int = sfr_obs / mu_w_draws
    ssfr_gyr = (sfr_int / mstar_int) * 1e9

    df_samp = pd.DataFrame({
        "log10_Mstar_live_int_Msun": log_mstar_int,
        "Mstar_live_int_Msun": mstar_int,
        "log10_Mformed_int_Msun": log_mformed_int,
        "SFR_int_Msun_yr": sfr_int,
        "sSFR_Gyr-1": ssfr_gyr,
        "Age_Myr": s_thin[:, 0] * 1000.0,
        "tau_Myr": (10.0 ** s_thin[:, 1]) * 1000.0,
        "Metallicity_Zsun": 10.0 ** s_thin[:, 2],
        "Av_West_mag": s_thin[:, 4],
        "Av_North_mag": s_thin[:, 5],
        "Av_East_mag": s_thin[:, 6],
        "Av_South_mag": s_thin[:, 7],
        "abs_mu_West_EPL": mu_w_draws,
    })
    df_samp.to_csv(OUT_DIR / f"{tag}_mcmc_samples.csv", index=False)

    summary = {
        "dust_plane": plane_label,
        "z_dust": z_dust,
        "extinction_law": law_label,
        "Rv": rv,
        "chi2_map": chi2_map,
        "dof": dof,
        "red_chi2": chi2_map / dof,
        "BIC": bic,
    }
    for col in [
        "log10_Mstar_live_int_Msun", "SFR_int_Msun_yr", "sSFR_Gyr-1",
        "Age_Myr", "tau_Myr", "Metallicity_Zsun",
        "Av_West_mag", "Av_North_mag", "Av_East_mag", "Av_South_mag",
    ]:
        p16, p50, p84 = np.percentile(df_samp[col], [16, 50, 84])
        summary[f"{col}_p50"] = float(p50)
        summary[f"{col}_err_lo"] = float(p50 - p16)
        summary[f"{col}_err_hi"] = float(p84 - p50)

    print(
        f"[{plane_label:12s} | {law_label:19s}] chi2={chi2_map:6.2f} (red={chi2_map/dof:.2f}, BIC={bic:6.2f}) | "
        f"logM*={summary['log10_Mstar_live_int_Msun_p50']:.3f} (+{summary['log10_Mstar_live_int_Msun_err_hi']:.3f}/-{summary['log10_Mstar_live_int_Msun_err_lo']:.3f}) | "
        f"SFR={summary['SFR_int_Msun_yr_p50']:.2f} | Av=({summary['Av_West_mag_p50']:.2f}, {summary['Av_North_mag_p50']:.2f}, {summary['Av_East_mag_p50']:.2f}, {summary['Av_South_mag_p50']:.2f})"
    )
    return summary, curve_data, pred_map


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_phot = pd.read_csv(PHOT_CSV)
    obs_flx = np.vstack([[df_phot.iloc[i][f"{b}_flux_ujy"] for b in BANDS] for i in range(4)])
    obs_err = np.vstack([[df_phot.iloc[i][f"{b}_err_ujy"] for b in BANDS] for i in range(4)])

    mc = {
        "redshift": Z_SOURCE,
        "delayed": {"age": 0.1, "tau": 0.1, "massformed": 9.0, "metallicity": 0.2},
        "nebular": {"logU": -2.5},
        "dust": {"type": "Calzetti", "Av": 0.0},
    }
    mg = pipes.models.model_galaxy(mc, filt_list=FILT_LIST, phot_units="mujy")
    cgs_to_mujy = mg.photometry / mg.filter_set.get_photometry(mg.spectrum_full, Z_SOURCE)
    wavs_aa = mg.wavelengths * (1.0 + Z_SOURCE)
    wavs_obs_um = wavs_aa / 1e4

    mu_w_draws = load_mu_w_samples(n_draws=1000, seed=42)
    print(f"Loaded EPL |mu_W| posterior: median={np.median(mu_w_draws):.4f}")

    all_summaries = []
    lens_screen_curves = {}
    for plane_slug, plane_label, z_dust in PLANES:
        for law_slug, law_label, k_func, rv in LAWS:
            summ, curve_data, pred_map = run_one_model(
                obs_flx, obs_err, mg, mc, cgs_to_mujy, wavs_aa, wavs_obs_um,
                plane_slug, plane_label, z_dust, law_slug, law_label, k_func, rv,
                mu_w_draws,
            )
            all_summaries.append(summ)
            if plane_slug == "lens_screen":
                lens_screen_curves[law_slug] = (law_label, summ, curve_data, pred_map)

    df_all = pd.DataFrame(all_summaries)
    df_all.to_csv(OUT_DIR / "summary_all_models.csv", index=False)

    # 3-panel comparison plot for foreground Lens Screen (z_dust=1.535)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180, sharey=True)
    for ax, (law_slug, _, _, _) in zip(axes, LAWS):
        law_label, summ, curve_data, pred_map = lens_screen_curves[law_slug]
        w = curve_data["wavelength_um"]
        for i, name in enumerate(IMAGES):
            c = IMG_COLORS[name]
            ax.plot(w, curve_data[f"f_nu_{name}_uJy"], color=c, lw=1.2, alpha=0.85,
                    label=f"{name} ($A_V={summ[f'Av_{name}_mag_p50']:.2f}$)")
            ax.errorbar(PIVOT_UM, obs_flx[i], yerr=obs_err[i], fmt="o", ms=4.5,
                        color=c, mec="k", mew=0.4, capsize=2, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.75, 5.2)
        ax.set_ylim(0.015, 3.0)
        ax.set_xticks(PIVOT_UM)
        ax.set_xticklabels(BANDS, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Filter Band", fontsize=10)
        ax.set_title(
            f"{law_label} ($z_{{\\rm dust}}=1.535$)\n"
            f"$\\chi^2/\\mathrm{{dof}} = {summ['chi2_map']:.1f}/{summ['dof']}$ ($\\mathrm{{BIC}}={summ['BIC']:.1f}$), "
            f"$\\log M_\\star = {summ['log10_Mstar_live_int_Msun_p50']:.2f}$",
            fontsize=9.5,
        )
        ax.grid(True, which="major", ls="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8, frameon=True)
    axes[0].set_ylabel(r"Flux Density $F_\nu$ [$\mu$Jy]", fontsize=10.5)
    fig.suptitle(r"Fixed EPL+Shear $\mu_{\rm rel}$ Joint 4-Image SED Fits ($z_l=1.535, z_s=3.417$)", fontsize=12)
    plt.tight_layout()
    fig.savefig(PLOT_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary -> {OUT_DIR / 'summary_all_models.csv'}")
    print(f"Saved plot    -> {PLOT_PATH}")


if __name__ == "__main__":
    main()
