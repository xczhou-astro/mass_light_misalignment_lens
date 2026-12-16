#!/usr/bin/env python3
"""Generate oversample = 3 empirical PSF for F277W using STARRED-astro.

Saves to:
- /Users/xczhou/Desktop/modelling/jwst_spring/F277W_coadd/psf_modelled_oversample3.fits
- /Users/xczhou/Desktop/modelling/jwst_spring/F277W_coadd/psf_modelled_native.fits (copy of native 1x for clarity)
Note: The original un-oversampled psf_modelled.fits in F277W_coadd is strictly preserved.
"""
import os
import sys
import time
from pathlib import Path
import numpy as np
import shutil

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
COADD_DIR = ROOT / "coadds" / "F277W_COWLS_pa19p978_scale0p060"
F277W_COADD_DIR = ROOT / "F277W_coadd"

SCALE_NATIVE = 0.060
OVERSAMPLE = 3
SCALE_HIGH = SCALE_NATIVE / OVERSAMPLE  # 0.020

STAR_RA = 150.083025
STAR_DEC = 2.354977
STAMP_SIZE = 51
OUTPUT_NATIVE_SIZE = 31
OUTPUT_HIGH_SIZE = OUTPUT_NATIVE_SIZE * OVERSAMPLE  # 93

def run():
    t0 = time.time()
    coadd_fits = COADD_DIR / "F277W_coadd.fits"
    print(f"Loading coadd from {coadd_fits}...")
    with fits.open(coadd_fits, memmap=False) as h:
        sci = h["SCI"].data.astype(np.float64)
        err = h["ERR"].data.astype(np.float64)
        wcs_full = WCS(h["SCI"].header)

    star_x, star_y = (float(v) for v in wcs_full.world_to_pixel_values(STAR_RA, STAR_DEC))
    print(f"Star 1 position: x={star_x:.2f}, y={star_y:.2f}")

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

    print(f"Initializing STARRED model with upsampling_factor={OVERSAMPLE}...")
    model = PSF(
        image_size=STAMP_SIZE,
        number_of_sources=1,
        upsampling_factor=OVERSAMPLE,
        convolution_method="scipy",
        include_moffat=True,
        elliptical_moffat=True,
    )

    kwargs_init, kwargs_fixed, kwargs_up, kwargs_down = model.smart_guess(data, fixed_background=True)
    kwargs_init["kwargs_gaussian"]["x0"] = np.array([0.0])
    kwargs_init["kwargs_gaussian"]["y0"] = np.array([0.0])

    parameters = ParametersPSF(kwargs_init, kwargs_fixed, kwargs_up=kwargs_up, kwargs_down=kwargs_down)
    loss = Loss(
        data,
        model,
        parameters,
        sigma_2,
        1,
        regularization_terms="l1_starlet",
        regularization_strength_scales=0,
        regularization_strength_hf=0,
        masks=masks,
    )
    print("Step 1: Newton-CG initial analytic optimization...")
    optim = Optimizer(loss, parameters, method="Newton-CG")
    best_fit, _, _, _ = optim.minimize(maxiter=1000, restart_from_init=True)
    kwargs_partial = parameters.args2kwargs(best_fit)

    print("Step 2: Propagating noise in starlet space...")
    W = propagate_noise(
        model,
        np.sqrt(sigma_2),
        kwargs_partial,
        masks=masks,
        wavelet_type_list=["starlet"],
        method="MC",
        num_samples=500,
        seed=1,
        likelihood_type="chi2",
        verbose=False,
        upsampling_factor=OVERSAMPLE,
    )[0]

    kwargs_moffat_fixed = {"C": kwargs_partial["kwargs_moffat"]["C"]}
    kwargs_fixed = {
        "kwargs_moffat": kwargs_moffat_fixed,
        "kwargs_gaussian": {},
        "kwargs_background": {},
        "kwargs_distortion": kwargs_partial["kwargs_distortion"],
    }
    parameters = ParametersPSF(kwargs_partial, kwargs_fixed, kwargs_up, kwargs_down)
    loss = Loss(
        data,
        model,
        parameters,
        sigma_2,
        1,
        regularization_terms="l1_starlet",
        regularization_strength_scales=3.0,
        regularization_strength_hf=3.0,
        regularization_strength_positivity=1000.0,
        W=W,
        regularize_full_psf=False,
        masks=masks,
    )

    print("Step 3: AdaBelief refinement...")
    optim = Optimizer(loss, parameters, method="adabelief")
    best_fit, _, _, _ = optim.minimize(
        max_iterations=3000,
        init_learning_rate=1e-2,
        schedule_learning_rate=True,
        restart_from_init=False,
        stop_at_loss_increase=False,
        progress_bar=False,
    )
    kwargs_final = parameters.args2kwargs(best_fit)

    print("Extracting high-resolution (3x) PSF...")
    full_psf_high = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=True))
    cy_h, cx_h = full_psf_high.shape[0] // 2, full_psf_high.shape[1] // 2
    half_h = OUTPUT_HIGH_SIZE // 2  # 46
    psf_high = full_psf_high[cy_h - half_h : cy_h + half_h + 1, cx_h - half_h : cx_h + half_h + 1].copy()
    psf_high = np.maximum(psf_high, 0.0)
    psf_high /= np.sum(psf_high)

    # Header for 3x PSF
    hdr_high = fits.Header()
    hdr_high["METHOD"] = "STARRED"
    hdr_high["FILTER"] = "F277W"
    hdr_high["SCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["PIXSCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["OUTSAMP"] = (OVERSAMPLE, "supersampling factor relative to 0.060 coadd")
    hdr_high["PSFSUP"] = (OVERSAMPLE, "supersampling factor")
    hdr_high["PSFSSAMP"] = (OVERSAMPLE, "supersampling factor relative to image pixels")
    hdr_high["FITSIZE"] = STAMP_SIZE
    hdr_high["PSFSIZE"] = OUTPUT_HIGH_SIZE
    hdr_high["NORM"] = True
    hdr_high["STAR_RA"] = STAR_RA
    hdr_high["STAR_DEC"] = STAR_DEC

    # Ensure F277W_coadd directory exists
    F277W_COADD_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Save oversample=3 PSF as psf_modelled_oversample3.fits
    out_oversample3 = F277W_COADD_DIR / "psf_modelled_oversample3.fits"
    fits.writeto(out_oversample3, psf_high.astype(np.float32), header=hdr_high, overwrite=True)
    print(f"Saved: {out_oversample3} (shape={psf_high.shape}, peak={psf_high.max():.4f}, sum={psf_high.sum():.6f})")

    # 2. Check native un-oversampled PSF
    orig_native = F277W_COADD_DIR / "psf_modelled.fits"
    if orig_native.exists():
        native_shape = fits.getdata(orig_native).shape
        print(f"Original native PSF preserved at: {orig_native} (shape={native_shape})")
        # Also copy as psf_modelled_native.fits for clarity
        native_copy = F277W_COADD_DIR / "psf_modelled_native.fits"
        shutil.copy2(orig_native, native_copy)
        print(f"Also saved clarity copy at: {native_copy}")

    # Also save to coadds/F277W_COWLS_pa19p978_scale0p060
    COADD_DIR.mkdir(parents=True, exist_ok=True)
    fits.writeto(COADD_DIR / "psf_modelled_oversample3.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)
    (COADD_DIR / "F277W_coadd").mkdir(parents=True, exist_ok=True)
    fits.writeto(COADD_DIR / "F277W_coadd" / "psf_modelled_oversample3.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)

    dt = time.time() - t0
    print(f"\n[DONE] F277W oversample=3 PSF generation completed in {dt:.1f}s.")

if __name__ == "__main__":
    run()

