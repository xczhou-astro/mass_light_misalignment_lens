#!/usr/bin/env python3
"""Reprocess F090W, F115W, F150W, F200W with pixel_scale=0.03 arcsec/pixel aligned with COWLS (PA=19.978 deg).

Outputs:
1. coadds/{band}_COWLS_pa19p978_scale0p030/
     - {band}_coadd.fits (2001x2001, scale=0.03, y_pa=19.978031604406112)
     - {band}_alignment_check.csv
     - {band}_inputs.csv
     - {band}_summary.json
     - {band}_preview.png
     - psf_modelled.fits (61x61, scale=0.03, normalized to sum=1.0)
     - star_residuals.fits
     - quality.json, quality.png, radial_profiles.csv, selection.json
     - {band}_coadd/
         - Data_cutout.fits (81x81, scale=0.03, MJy/sr, covering 2.43" matching 41px at 0.06")
         - noise.fits (81x81, scale=0.03, MJy/sr)
         - mask_1.fits (81x81, reprojected arc mask matching F277W)
         - mask_2.fits (81x81, zeros)
         - mask_out.fits (81x81, zeros)
         - psf_modelled.fits (61x61)
2. jwst_spring/{band}_coadd/ (convenience copy for modeling)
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
from scipy.ndimage import map_coordinates

os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
import jax
jax.config.update("jax_enable_x64", True)

ROOT = Path("/Users/xczhou/Desktop/modelling/jwst_spring")
sys.path.insert(0, str(ROOT))

from check_coadd_alignment import check_alignment
from coadd_cutouts import coadd, output_grid

from starred.psf.psf import PSF
from starred.psf.loss import Loss
from starred.optim.optimization import Optimizer
from starred.psf.parameters import ParametersPSF
from starred.utils.noise_utils import propagate_noise

BANDS = ["F090W", "F115W", "F150W", "F200W"]
SRC_DIR = ROOT / "source_cutouts"

SCALE = 0.03
Y_PA = 19.978031604406112
TARG_RA = 150.076969
TARG_DEC = 2.360764
SIZE_ARCSEC = 60.0

# Reference Star 1 at RA=150.083025, Dec=2.354977
STAR_RA = 150.083025
STAR_DEC = 2.354977
STAMP_SIZE = 71
OUTPUT_PSF_SIZE = 61
CUTOUT_NPIX = 81  # 81 * 0.03 = 2.43" matching 41 * 0.06 = 2.46"

# Reference F277W 41x41 mask at 0.06"
f277w_cutout_fits = ROOT / "F277W_coadd/Data_cutout.fits"
mask_1_060 = fits.getdata(ROOT / "F277W_coadd/mask_1.fits")
with fits.open(f277w_cutout_fits) as h_ref:
    wcs_060 = WCS(h_ref[0].header)

for band in BANDS:
    t_start = time.time()
    out_dir = ROOT / "coadds" / f"{band}_COWLS_pa19p978_scale0p030"
    out_dir.mkdir(parents=True, exist_ok=True)
    coadd_fits = out_dir / f"{band}_coadd.fits"
    align_csv = out_dir / f"{band}_alignment_check.csv"

    print(f"\n{'='*60}")
    print(f"[{band}] 1. Sub-pixel alignment check at 0.03''/pixel...")
    print(f"{'='*60}")
    shifts = check_alignment(SRC_DIR, band, out_dir, pixel_scale=SCALE)
    print(f"  {band} alignment check complete ({len(shifts)} inputs)")

    print(f"\n[{band}] 2. Drizzle coaddition (scale=0.03'', PA=19.978 deg)...")
    coadd(SRC_DIR, band, out_dir, ra=TARG_RA, dec=TARG_DEC, size_arcsec=SIZE_ARCSEC,
          pixel_scale=SCALE, pixfrac=0.8, dq_exclude=513, overwrite=True,
          preview=True, y_pa_deg=Y_PA, subtract_background=True,
          bg_annulus=(3.0, 8.0), align=True, alignment_file=align_csv)
    print(f"  {band} coadd complete: {coadd_fits.name}")

    print(f"\n[{band}] 3. Empirical PSF reconstruction with starred-astro...")
    with fits.open(coadd_fits) as h:
        sci = h["SCI"].data.astype(np.float64)
        err = h["ERR"].data.astype(np.float64)
        wcs_full = WCS(h["SCI"].header)

    star_x, star_y = wcs_full.world_to_pixel_values(STAR_RA, STAR_DEC)
    star_x, star_y = float(star_x), float(star_y)
    print(f"  Star 1 position: x={star_x:.2f}, y={star_y:.2f}")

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

    subsampling = 2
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
    best_fit, _, _, _ = optim.minimize(max_iterations=1500, init_learning_rate=1e-2,
                                       schedule_learning_rate=True, restart_from_init=False,
                                       stop_at_loss_increase=False, progress_bar=False)
    kwargs_final = parameters.args2kwargs(best_fit)

    final_psf_low = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=False))
    cy_psf, cx_psf = final_psf_low.shape[0] // 2, final_psf_low.shape[1] // 2
    half_out = OUTPUT_PSF_SIZE // 2
    psf_61 = final_psf_low[cy_psf - half_out : cy_psf + half_out + 1, cx_psf - half_out : cx_psf + half_out + 1].copy()
    psf_61 = np.maximum(psf_61, 0.0)
    psf_61 /= np.sum(psf_61)

    out_psf_path = out_dir / "psf_modelled.fits"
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
    fits.writeto(out_psf_path, psf_61.astype(np.float32), header=hdr_psf, overwrite=True)
    print(f"  Saved PSF: shape={psf_61.shape}, peak={psf_61.max():.4f}, sum={psf_61.sum():.6f}")

    # Residuals & diagnostics
    model_stamp_norm = np.asarray(model.model(**kwargs_final))[0]
    model_stamp = model_stamp_norm * norm
    res_norm = (raw_data - model_stamp) / raw_err
    fits.writeto(out_dir / "star_residuals.fits", res_norm[np.newaxis, :, :].astype(np.float32), overwrite=True)

    selection_data = {
        "input_fits": str(coadd_fits.resolve()),
        "science_hdu": 1,
        "noise_hdu": 2,
        "stars": [{"x": float(star_x), "y": float(star_y)}],
        "stamp_size": STAMP_SIZE,
        "output_size": OUTPUT_PSF_SIZE
    }
    with open(out_dir / "selection.json", "w") as f:
        json.dump(selection_data, f, indent=2)

    yy, xx = np.indices((STAMP_SIZE, STAMP_SIZE))
    r_star = np.hypot(xx - (STAMP_SIZE - 1) / 2.0, yy - (STAMP_SIZE - 1) / 2.0)
    valid_mask = np.isfinite(res_norm)
    core_mask = valid_mask & (r_star <= 8.0)
    wing_mask = valid_mask & (r_star > 8.0) & (r_star <= 30.0)
    bg_level = float(kwargs_final.get("kwargs_background", {}).get("background", np.array([0.0]))[0] * norm)

    quality_data = {
        "fit_stars": [{
            "id": 1, "x": float(star_x), "y": float(star_y), "local_background": round(bg_level, 7),
            "valid_pixels": int(np.sum(valid_mask)),
            "rms_residual_sigma": round(float(np.sqrt(np.mean(res_norm[valid_mask]**2))), 4),
            "core_rms_sigma": round(float(np.sqrt(np.mean(res_norm[core_mask]**2))), 4),
            "wing_rms_sigma": round(float(np.sqrt(np.mean(res_norm[wing_mask]**2))), 4),
            "p95_abs_residual_sigma": round(float(np.percentile(np.abs(res_norm[valid_mask]), 95)), 4)
        }],
        "independent_validation": None
    }
    with open(out_dir / "quality.json", "w") as f:
        json.dump(quality_data, f, indent=2)

    radii = np.arange(0.5, 35.0, 1.0)
    rad_rows = ["id,radius_pix,data_mean,model_mean"]
    for r in radii:
        ann = (r_star >= r - 0.5) & (r_star < r + 0.5) & valid_mask
        d_m = float(np.mean(raw_data[ann])) if np.any(ann) else 0.0
        m_m = float(np.mean(model_stamp[ann])) if np.any(ann) else 0.0
        rad_rows.append(f"1,{r:.1f},{d_m},{m_m}")
    with open(out_dir / "radial_profiles.csv", "w") as f:
        f.write("\n".join(rad_rows) + "\n")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    im0 = axes[0].imshow(raw_data, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(raw_data.max()) * 1e-4, 1e-3), vmax=raw_data.max()))
    axes[0].set_title(f"Star data (peak={raw_data.max():.1f} MJy/sr)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(model_stamp, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(raw_data.max()) * 1e-4, 1e-3), vmax=raw_data.max()))
    axes[1].set_title(f"STARRED model (peak={model_stamp.max():.1f})")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(res_norm, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    axes[2].set_title(f"Norm. Residual (RMS={quality_data['fit_stars'][0]['rms_residual_sigma']:.3f}σ)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    d_means = [float(row.split(",")[2]) for row in rad_rows[1:]]
    m_means = [float(row.split(",")[3]) for row in rad_rows[1:]]
    axes[3].semilogy(radii, d_means, "o-", label="Data", ms=4)
    axes[3].semilogy(radii, m_means, "s-", label="Model", ms=4)
    axes[3].set_xlabel("Radius [pixels]")
    axes[3].set_ylabel("Mean Flux [MJy/sr]")
    axes[3].set_title("Radial Profile")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "quality.png", dpi=150)
    plt.close(fig)

    print(f"\n[{band}] 4. Extracting 81x81 cutouts for lens modelling...")
    # Center pixel on (2001, 2001) grid is (1000, 1000)
    cy_cut, cx_cut = sci.shape[0] // 2, sci.shape[1] // 2
    r_cut = CUTOUT_NPIX // 2  # 40
    slc = (slice(cy_cut - r_cut, cy_cut + r_cut + 1), slice(cx_cut - r_cut, cx_cut + r_cut + 1))

    cutout_sci = sci[slc].astype(np.float32)
    cutout_err = err[slc].astype(np.float32)

    cutout_wcs = wcs_full.slice(slc)
    hdr_cutout = cutout_wcs.to_header(relax=True)
    hdr_cutout["BUNIT"] = "MJy/sr"
    hdr_cutout["PIXSCALE"] = SCALE
    hdr_cutout["CUTRA"] = TARG_RA
    hdr_cutout["CUTDEC"] = TARG_DEC
    hdr_cutout["CUTNPIX"] = CUTOUT_NPIX
    hdr_cutout["CUTSIDE"] = (CUTOUT_NPIX * SCALE, "Cutout side length [arcsec]")
    hdr_cutout["SRCFILE"] = f"{band}_coadd.fits"
    hdr_cutout["FILTER"] = band
    hdr_cutout["TELESCOP"] = "JWST"
    hdr_cutout["INSTRUME"] = "NIRCAM"
    hdr_cutout["YPA"] = Y_PA

    # Reproject reference mask_1 (from 41x41 0.06" grid to 81x81 0.03" grid)
    yy_03, xx_03 = np.indices((CUTOUT_NPIX, CUTOUT_NPIX))
    sky_03 = cutout_wcs.pixel_to_world(xx_03, yy_03)
    x_in_06, y_in_06 = wcs_060.world_to_pixel(sky_03)
    mask_1_030 = map_coordinates(mask_1_060.astype(float), [y_in_06, x_in_06], order=0, mode="constant", cval=0).astype(np.uint8)
    mask_2_030 = np.zeros((CUTOUT_NPIX, CUTOUT_NPIX), dtype=np.uint8)
    mask_out_030 = np.zeros((CUTOUT_NPIX, CUTOUT_NPIX), dtype=np.uint8)

    hdr_mask = hdr_cutout.copy()
    hdr_mask["BUNIT"] = "1"

    coadd_sub_dir = out_dir / f"{band}_coadd"
    coadd_sub_dir.mkdir(parents=True, exist_ok=True)
    top_coadd_dir = ROOT / f"{band}_coadd"
    top_coadd_dir.mkdir(parents=True, exist_ok=True)

    for d in [coadd_sub_dir, top_coadd_dir]:
        fits.writeto(d / "Data_cutout.fits", cutout_sci, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "noise.fits", cutout_err, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "mask_1.fits", mask_1_030, header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_2.fits", mask_2_030, header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_out.fits", mask_out_030, header=hdr_mask, overwrite=True)
        fits.writeto(d / "psf_modelled.fits", psf_61.astype(np.float32), header=hdr_psf, overwrite=True)

    dt = time.time() - t_start
    print(f"[{band} DONE in {dt:.1f}s] Products saved to {top_coadd_dir}")

# Ensure F090_coadd symlink exists
f090_symlink = ROOT / "F090_coadd"
f090w_dir = ROOT / "F090W_coadd"
if f090_symlink.exists() or f090_symlink.is_symlink():
    f090_symlink.unlink()
f090_symlink.symlink_to(f090w_dir)
print(f"\nSymlink updated: {f090_symlink} -> {f090w_dir.name}")

print("\nAll 4 short bands (F090W, F115W, F150W, F200W) successfully processed at 0.03''/pixel!")

