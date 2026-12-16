#!/usr/bin/env python3
"""Fit STARRED empirical PSF and extract 41x41 lens cutouts for F090W, F115W, F150W, F200W.

For each short band:
1. coadds/{band}_COWLS_pa19p978_scale0p060/
     - psf_modelled.fits (31x31, normalized to 1)
     - selection.json
     - quality.json
     - quality.png
     - radial_profiles.csv
     - star_residuals.fits (1, 51, 51)
     - {band}_coadd/
         - Data_cutout.fits (41x41, MJy/sr)
         - noise.fits (41x41, MJy/sr)
         - mask_1.fits (41x41)
         - mask_2.fits (41x41)
         - mask_out.fits (41x41)
         - psf_modelled.fits (31x31)
2. jwst_spring/{band}_coadd/ (convenience copy matching F277W_coadd and F444W_coadd)
3. jwst_spring/F090_coadd/ (symlink to F090W_coadd)
"""

import json
import os
import sys
import time
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS

os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
import jax
jax.config.update("jax_enable_x64", True)

from starred.psf.psf import PSF
from starred.psf.loss import Loss
from starred.optim.optimization import Optimizer
from starred.psf.parameters import ParametersPSF
from starred.utils.noise_utils import propagate_noise

ROOT = Path("/Users/xczhou/Desktop/modelling/jwst_spring")
BANDS = ["F090W", "F115W", "F150W", "F200W"]

# Reference Star 1 at RA=150.083025, Dec=2.354977
# On COWLS 60as grid, maps to approximately (40.16, 297.72)
STAR_RA = 150.083025
STAR_DEC = 2.354977
STAMP_SIZE = 51
OUTPUT_PSF_SIZE = 31
SCALE = 0.06

# Reference 41x41 arc mask from F277W_coadd
mask_1_ref = fits.getdata(ROOT / "F277W_coadd/mask_1.fits").astype(np.uint8)
mask_2_ref = np.zeros((41, 41), dtype=np.uint8)
mask_out_ref = np.zeros((41, 41), dtype=np.uint8)

for band in BANDS:
    t0 = time.time()
    coadd_dir = ROOT / "coadds" / f"{band}_COWLS_pa19p978_scale0p060"
    coadd_fits = coadd_dir / f"{band}_coadd.fits"
    
    print(f"\n=========================================================")
    print(f"Processing {band} coadd: {coadd_fits.name}")
    print(f"=========================================================")
    
    with fits.open(coadd_fits) as h:
        sci = h["SCI"].data.astype(np.float64)
        err = h["ERR"].data.astype(np.float64)
        wcs_full = WCS(h["SCI"].header)
        prim_hdr = h[0].header
        
    star_x, star_y = wcs_full.world_to_pixel_values(STAR_RA, STAR_DEC)
    star_x, star_y = float(star_x), float(star_y)
    print(f"Star 1 position in {band}: x={star_x:.2f}, y={star_y:.2f}")

    # =========================================================
    # 1. STARRED Empirical PSF Fitting
    # =========================================================
    print(f"Extracting star stamp ({STAMP_SIZE}x{STAMP_SIZE})...")
    star_cutout = Cutout2D(sci, (star_x, star_y), STAMP_SIZE, mode="partial", fill_value=np.nan)
    err_cutout = Cutout2D(err, (star_x, star_y), STAMP_SIZE, mode="partial", fill_value=np.nan)

    raw_data = star_cutout.data.copy()
    raw_err = err_cutout.data.copy()

    data = raw_data[np.newaxis, :, :].copy()
    sigma_2 = (raw_err**2)[np.newaxis, :, :].copy()

    masks = np.ones_like(data, dtype=bool)
    bad = np.isnan(data) | np.isinf(data) | np.isnan(sigma_2) | np.isinf(sigma_2) | (sigma_2 <= 0)
    masks[bad] = False
    data[bad] = 0.0
    sigma_2[bad] = 1e6

    norm = data[0].max() / 100.0
    data /= norm
    sigma_2 /= norm**2

    subsampling = 4
    N = 1
    model = PSF(image_size=STAMP_SIZE, number_of_sources=N,
                upsampling_factor=subsampling, convolution_method="scipy",
                include_moffat=True, elliptical_moffat=True)

    kwargs_init, kwargs_fixed, kwargs_up, kwargs_down = model.smart_guess(data, fixed_background=True)
    kwargs_init["kwargs_gaussian"]["x0"] = np.array([0.0])
    kwargs_init["kwargs_gaussian"]["y0"] = np.array([0.0])

    parameters = ParametersPSF(kwargs_init, kwargs_fixed, kwargs_up=kwargs_up, kwargs_down=kwargs_down)
    loss = Loss(data, model, parameters, sigma_2, N, regularization_terms="l1_starlet",
                regularization_strength_scales=0, regularization_strength_hf=0, masks=masks)
    optim = Optimizer(loss, parameters, method="Newton-CG")
    best_fit, _, _, _ = optim.minimize(maxiter=500, restart_from_init=True)
    kwargs_partial = parameters.args2kwargs(best_fit)

    print("Propagating noise in starlet space...")
    W = propagate_noise(model, np.sqrt(sigma_2), kwargs_partial, masks=masks,
                        wavelet_type_list=["starlet"], method="MC", num_samples=300,
                        seed=1, likelihood_type="chi2", verbose=False, upsampling_factor=subsampling)[0]

    kwargs_moffat_fixed = {"C": kwargs_partial["kwargs_moffat"]["C"]}
    kwargs_fixed = {
        "kwargs_moffat": kwargs_moffat_fixed,
        "kwargs_gaussian": {},
        "kwargs_background": {},
        "kwargs_distortion": kwargs_partial["kwargs_distortion"]
    }
    parameters = ParametersPSF(kwargs_partial, kwargs_fixed, kwargs_up, kwargs_down)
    loss = Loss(data, model, parameters, sigma_2, N, regularization_terms="l1_starlet",
                regularization_strength_scales=3.0, regularization_strength_hf=3.0,
                regularization_strength_positivity=1000.0, W=W, regularize_full_psf=False, masks=masks)

    optim = Optimizer(loss, parameters, method="adabelief")
    best_fit, _, _, _ = optim.minimize(max_iterations=2000, init_learning_rate=1e-2,
                                       schedule_learning_rate=True, restart_from_init=False,
                                       stop_at_loss_increase=False, progress_bar=False)
    kwargs_final = parameters.args2kwargs(best_fit)

    # Extract native-resolution PSF and crop to 31x31
    final_psf_low = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=False))
    cy_psf, cx_psf = final_psf_low.shape[0] // 2, final_psf_low.shape[1] // 2
    half_out = OUTPUT_PSF_SIZE // 2
    psf_31 = final_psf_low[cy_psf - half_out : cy_psf + half_out + 1, cx_psf - half_out : cx_psf + half_out + 1].copy()
    psf_31 = np.maximum(psf_31, 0.0)
    psf_31 = psf_31 / np.sum(psf_31)

    # Write psf_modelled.fits in coadds dir
    out_psf_path = coadd_dir / "psf_modelled.fits"
    hdr_psf = fits.Header()
    hdr_psf["METHOD"] = "STARRED"
    hdr_psf["NSTARS"] = 1
    hdr_psf["FITSIZE"] = STAMP_SIZE
    hdr_psf["PSFSIZE"] = OUTPUT_PSF_SIZE
    hdr_psf["OUTSAMP"] = 1
    hdr_psf["SCALE"] = SCALE
    hdr_psf["STAR_RA"] = STAR_RA
    hdr_psf["STAR_DEC"] = STAR_DEC
    hdr_psf["NORM"] = True
    fits.writeto(out_psf_path, psf_31.astype(np.float32), header=hdr_psf, overwrite=True)
    print(f"Saved empirical PSF: {out_psf_path.name}, peak={psf_31.max():.4f}, sum={psf_31.sum():.6f}")

    # Compute model image on stamp in physical units
    model_stamp_norm = np.asarray(model.model(**kwargs_final))[0]
    model_stamp = model_stamp_norm * norm
    data_stamp = raw_data
    err_stamp = raw_err

    res_norm = (data_stamp - model_stamp) / err_stamp
    star_residuals = res_norm[np.newaxis, :, :].astype(np.float32)
    fits.writeto(coadd_dir / "star_residuals.fits", star_residuals, overwrite=True)

    # Selection JSON
    selection_data = {
        "input_fits": str(coadd_fits.resolve()),
        "science_hdu": 1,
        "noise_hdu": 2,
        "stars": [
            {
                "x": float(star_x),
                "y": float(star_y)
            }
        ],
        "stamp_size": STAMP_SIZE,
        "output_size": OUTPUT_PSF_SIZE
    }
    with open(coadd_dir / "selection.json", "w") as f:
        json.dump(selection_data, f, indent=2)

    # Quality metrics
    yy, xx = np.indices((STAMP_SIZE, STAMP_SIZE))
    r_star = np.hypot(xx - (STAMP_SIZE - 1) / 2.0, yy - (STAMP_SIZE - 1) / 2.0)
    valid_mask = np.isfinite(res_norm)
    core_mask = valid_mask & (r_star <= 8.0)
    wing_mask = valid_mask & (r_star > 8.0) & (r_star <= 25.0)

    bg_level = float(kwargs_final.get("kwargs_background", {}).get("background", np.array([0.0]))[0] * norm)

    quality_data = {
        "fit_stars": [
            {
                "id": 1,
                "x": float(star_x),
                "y": float(star_y),
                "local_background": round(bg_level, 7),
                "nearby_peaks_masked": 0,
                "valid_pixels": int(np.sum(valid_mask)),
                "rms_residual_sigma": round(float(np.sqrt(np.mean(res_norm[valid_mask]**2))), 4),
                "core_rms_sigma": round(float(np.sqrt(np.mean(res_norm[core_mask]**2))), 4),
                "wing_rms_sigma": round(float(np.sqrt(np.mean(res_norm[wing_mask]**2))), 4),
                "p95_abs_residual_sigma": round(float(np.percentile(np.abs(res_norm[valid_mask]), 95)), 4)
            }
        ],
        "independent_validation": None
    }
    with open(coadd_dir / "quality.json", "w") as f:
        json.dump(quality_data, f, indent=2)

    # Radial profiles CSV
    radii = np.arange(0.5, 26.0, 1.0)
    rad_rows = ["id,radius_pix,data_mean,model_mean"]
    for r in radii:
        annulus = (r_star >= r - 0.5) & (r_star < r + 0.5) & valid_mask
        if np.any(annulus):
            d_m = float(np.mean(data_stamp[annulus]))
            m_m = float(np.mean(model_stamp[annulus]))
        else:
            d_m, m_m = 0.0, 0.0
        rad_rows.append(f"1,{r:.1f},{d_m},{m_m}")

    with open(coadd_dir / "radial_profiles.csv", "w") as f:
        f.write("\n".join(rad_rows) + "\n")

    # Quality plot
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    im0 = axes[0].imshow(data_stamp, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(data_stamp.max()) * 1e-4, 1e-3), vmax=data_stamp.max()))
    axes[0].set_title(f"Star data (peak={data_stamp.max():.1f} MJy/sr)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(model_stamp, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(data_stamp.max()) * 1e-4, 1e-3), vmax=data_stamp.max()))
    axes[1].set_title(f"STARRED model (peak={model_stamp.max():.1f})")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(res_norm, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    axes[2].set_title(f"Normalized Residual (RMS={quality_data['fit_stars'][0]['rms_residual_sigma']:.3f}σ)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    d_means = [float(row.split(",")[2]) for row in rad_rows[1:]]
    m_means = [float(row.split(",")[3]) for row in rad_rows[1:]]
    axes[3].semilogy(radii, d_means, "o-", label="Data", ms=4)
    axes[3].semilogy(radii, m_means, "s-", label="Model", ms=4)
    axes[3].set_xlabel("Radius [pixels]")
    axes[3].set_ylabel("Mean Surface Brightness [MJy/sr]")
    axes[3].set_title("Radial Profile")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(coadd_dir / "quality.png", dpi=150)
    plt.close(fig)
    print("Quality diagnostics complete.")

    # =========================================================
    # 2. Extract Central 41x41 Cutouts for Lens Modelling
    # =========================================================
    coadd_sub_dir = coadd_dir / f"{band}_coadd"
    coadd_sub_dir.mkdir(parents=True, exist_ok=True)

    top_coadd_dir = ROOT / f"{band}_coadd"
    top_coadd_dir.mkdir(parents=True, exist_ok=True)

    cy, cx = sci.shape[0] // 2, sci.shape[1] // 2
    crop_half = 20
    slc = (slice(cy - crop_half, cy + crop_half + 1), slice(cx - crop_half, cx + crop_half + 1))

    cutout_sci = sci[slc].astype(np.float32)
    cutout_err = err[slc].astype(np.float32)

    # Build proper WCS header for the cutout
    cutout_wcs = wcs_full.slice(slc)
    hdr_cutout = cutout_wcs.to_header(relax=True)
    hdr_cutout["BUNIT"] = "MJy/sr"
    hdr_cutout["PIXSCALE"] = SCALE
    hdr_cutout["CUTRA"] = 150.076969
    hdr_cutout["CUTDEC"] = 2.360764
    hdr_cutout["CUTNPIX"] = 41
    hdr_cutout["CUTSIDE"] = (41 * SCALE, "Cutout side length [arcsec]")
    hdr_cutout["SRCFILE"] = f"{band}_coadd.fits"
    hdr_cutout["FILTER"] = band
    hdr_cutout["TELESCOP"] = "JWST"
    hdr_cutout["INSTRUME"] = "NIRCAM"
    hdr_cutout["YPA"] = 19.978031604406112

    hdr_mask = hdr_cutout.copy()
    hdr_mask["BUNIT"] = "1"

    for d in [coadd_sub_dir, top_coadd_dir]:
        fits.writeto(d / "Data_cutout.fits", cutout_sci, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "noise.fits", cutout_err, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "mask_1.fits", mask_1_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_2.fits", mask_2_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_out.fits", mask_out_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "psf_modelled.fits", psf_31.astype(np.float32), header=hdr_psf, overwrite=True)

    dt = time.time() - t0
    print(f"[{band} DONE in {dt:.1f}s] Saved cutouts to both {coadd_sub_dir} and {top_coadd_dir}")

# Create symlink for F090_coadd -> F090W_coadd
f090_symlink = ROOT / "F090_coadd"
f090w_dir = ROOT / "F090W_coadd"
if f090_symlink.exists() or f090_symlink.is_symlink():
    f090_symlink.unlink()
f090_symlink.symlink_to(f090w_dir)
print(f"Created symlink: {f090_symlink} -> {f090w_dir.name}")

print("\nAll 4 short bands (F090W, F115W, F150W, F200W) processed successfully!")

