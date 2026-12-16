#!/usr/bin/env python3
"""Extract a native-grid lens cutout and a complete fixed 1-sigma noise map.

Poisson variance is VAR_POISSON, including the pipeline's sky/dark photon
contributions. The Gaussian-approximation non-Poisson term is the propagated
VAR_RNOISE + VAR_FLAT. No new random noise, Poisson term, background estimate,
or correlated-noise correction is added to the calibrated image.
"""

import argparse
import json
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np


def center_slices(wcs, shape, ra, dec, size):
    """Crop about the nearest input pixel to the requested sky position."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 2 != 1:
        raise ValueError("size must be a positive odd integer")
    x, y = (float(v) for v in wcs.world_to_pixel_values(ra, dec))
    if not np.isfinite([x, y]).all():
        raise ValueError("Target maps to non-finite pixels")
    cx, cy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
    radius = size // 2
    x0, y0 = cx - radius, cy - radius
    if x0 < 0 or y0 < 0 or x0 + size > shape[1] or y0 + size > shape[0]:
        raise ValueError("Requested cutout extends outside the coadd")
    return (slice(y0, y0 + size), slice(x0, x0 + size)), (x, y)


def noise_components(var_poisson, var_rnoise, var_flat):
    """Return variances and standard deviations, using float64 arithmetic."""
    vp, vr, vf = (np.asarray(a, dtype=np.float64) for a in (var_poisson, var_rnoise, var_flat))
    if not (vp.shape == vr.shape == vf.shape):
        raise ValueError("Variance arrays must have identical shapes")
    vg = vr + vf
    total = vp + vg
    valid = np.isfinite(vp) & np.isfinite(vr) & np.isfinite(vf)
    valid &= (vp >= 0) & (vr >= 0) & (vf >= 0) & (total > 0)
    variances = dict(VAR_POISSON=vp, VAR_RNOISE=vr, VAR_FLAT=vf,
                     VAR_GAUSSIAN=vg, VAR_TOTAL=total)
    sigma = {name.replace("VAR_", "SIGMA_"): np.sqrt(np.where(valid, value, np.nan))
             for name, value in variances.items()}
    return variances, sigma, valid


def prepare_cutout(input_fits, output_dir, ra=150.076969, dec=2.360764,
                   size=41, expected_scale=0.063, overwrite=False):
    input_fits = Path(input_fits).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    names = ("image.fits", "noise.fits", "noise_poisson.fits", "noise_gaussian.fits", "mask.fits", "variance_components.fits")
    if not overwrite and any((output_dir / name).exists() for name in names):
        raise FileExistsError(f"Products already exist in {output_dir}; use --overwrite")
    with fits.open(input_fits, memmap=False) as hdul:
        if hdul[0].header.get("RGBONLY", False):
            raise ValueError("Use a scientific coadd, not an RGB-only reprojection")
        wcs = WCS(hdul["SCI"].header)
        if not wcs.has_celestial or wcs.pixel_n_dim != 2:
            raise ValueError("SCI must have a two-dimensional celestial WCS")
        scales = proj_plane_pixel_scales(wcs) * 3600
        if not np.allclose(scales, expected_scale, rtol=0, atol=1e-9):
            raise ValueError(f"Pixel scales {scales} differ from expected {expected_scale}")
        slc, (target_x, target_y) = center_slices(wcs, hdul["SCI"].shape, ra, dec, size)
        science = np.array(hdul["SCI"].section[slc], copy=True)
        inherited_error = np.array(hdul["ERR"].section[slc], dtype=np.float64)
        vp, vr, vf = (hdul[name].section[slc] for name in ("VAR_POISSON", "VAR_RNOISE", "VAR_FLAT"))
        variances, sigma, valid = noise_components(vp, vr, vf)
        covered = hdul["COVERAGE_MASK"].section[slc] > 0
        valid &= covered & np.isfinite(science) & np.isfinite(inherited_error) & (inherited_error > 0)
        if not valid.any():
            raise ValueError("Cutout has no valid SCI/noise pixels")
        np.testing.assert_allclose(sigma["SIGMA_TOTAL"][valid], inherited_error[valid], rtol=2e-5, atol=0)
        noise = np.where(valid, sigma["SIGMA_TOTAL"], np.nan)
        nexp = np.array(hdul["NEXP"].section[slc], copy=True)
        expmap = np.array(hdul["EXPMAP"].section[slc], copy=True)
        coadd_header = hdul[0].header.copy()
        inputs = hdul["INPUTS"].copy() if "INPUTS" in hdul else None
        crop_wcs = wcs.slice(slc)
        header = crop_wcs.to_header(relax=True)
        for key in ("TELESCOP", "INSTRUME", "FILTER", "COADD_N", "EFFEXPTM", "PIXFRAC", "KERNEL", "YPA"):
            if key in coadd_header:
                header[key] = coadd_header[key]
        header["BUNIT"] = "MJy/sr"
        header["PIXSCALE"] = float(expected_scale)
        header["CUTRA"], header["CUTDEC"] = float(ra), float(dec)
        header["CUTNPIX"] = size
        header["CUTSIDE"] = (size * expected_scale, "Cutout side length [arcsec]")
        header["CUTX0"], header["CUTY0"] = slc[1].start, slc[0].start
        header["TARGPX"] = target_x - slc[1].start
        header["TARGPY"] = target_y - slc[0].start
        header["SRCFILE"] = str(input_fits)
        header["COVAR"] = (False, "Pixel covariance is not represented")
        header["NOISEFAC"] = (1.0, "No empirical noise rescaling applied")
        header["GAUSDEF"] = "VAR_RNOISE+VAR_FLAT"
        header.add_history("Native pixel crop only; no interpolation or background subtraction.")
        header.add_history("Poisson=VAR_POISSON; Gaussian approximation=VAR_RNOISE+VAR_FLAT.")
        header.add_history("Total noise=sqrt(VAR_POISSON+VAR_RNOISE+VAR_FLAT), not variance.")
        header.add_history("VAR_FLAT is calibration uncertainty, not an independent white-noise field.")
        header.add_history("No added random realization or extra Poisson noise; covariance uncorrected.")
    output_dir.mkdir(parents=True, exist_ok=True)

    def array_header(unit, kind):
        result = header.copy()
        result["BUNIT"], result["MAPTYPE"] = unit, kind
        return result

    def image_hdu(array, name, unit="MJy/sr", kind="SIGMA"):
        return fits.ImageHDU(array, header=array_header(unit, kind), name=name)

    image_hdus = [fits.PrimaryHDU(science, header=array_header("MJy/sr", "SCI")),
                  image_hdu(valid.astype(np.uint8), "VALID_MASK", "1", "MASK"),
                  image_hdu(nexp, "NEXP", "1", "NEXP"), image_hdu(expmap, "EXPMAP", "s", "EXPTIME")]
    if inputs is not None:
        image_hdus.append(inputs)
    fits.HDUList(image_hdus).writeto(output_dir / "image.fits", overwrite=overwrite, checksum=True)
    noise_header = array_header("MJy/sr", "SIGMA")
    noise_header["NOISETYP"] = "TOTAL"
    noise_hdus = [fits.PrimaryHDU(noise, header=noise_header)]
    for key in ("SIGMA_POISSON", "SIGMA_GAUSSIAN", "SIGMA_RNOISE", "SIGMA_FLAT"):
        noise_hdus.append(image_hdu(sigma[key], key))
    fits.HDUList(noise_hdus).writeto(output_dir / "noise.fits", overwrite=overwrite, checksum=True)
    for filename, key in (("noise_poisson.fits", "SIGMA_POISSON"), ("noise_gaussian.fits", "SIGMA_GAUSSIAN")):
        fits.PrimaryHDU(sigma[key], header=array_header("MJy/sr", key)).writeto(output_dir / filename, overwrite=overwrite, checksum=True)
    fits.PrimaryHDU(valid.astype(np.uint8), header=array_header("1", "VALID_MASK")).writeto(output_dir / "mask.fits", overwrite=overwrite, checksum=True)
    variance_hdus = [fits.PrimaryHDU(variances["VAR_TOTAL"], header=array_header("(MJy/sr)^2", "VARIANCE"))]
    for key, array in variances.items():
        if key != "VAR_TOTAL":
            variance_hdus.append(image_hdu(array, key, "(MJy/sr)^2", "VARIANCE"))
    fits.HDUList(variance_hdus).writeto(output_dir / "variance_components.fits", overwrite=overwrite, checksum=True)
    report = dict(
        input_fits=str(input_fits), band=header.get("FILTER"), pixel_scale_arcsec=expected_scale,
        shape=[size, size], field_arcsec=size * expected_scale,
        requested_ra_deg=ra, requested_dec_deg=dec,
        y_axis_pa_deg=float(header.get("YPA", 0.0)),
        target_pixel_xy=[header["TARGPX"], header["TARGPY"]],
        input_slices_yx=[[slc[0].start, slc[0].stop], [slc[1].start, slc[1].stop]],
        valid_pixels=int(valid.sum()), noise_kind="standard deviation", units="MJy/sr",
        poisson_variance="VAR_POISSON (pipeline photon noise; not source-only)",
        gaussian_approximation_variance="VAR_RNOISE + VAR_FLAT",
        total_variance="VAR_POISSON + VAR_RNOISE + VAR_FLAT",
        flat_field_is_calibration_uncertainty=True,
        extra_poisson_added=False, extra_background_added=False,
        random_noise_added_to_science=False, correlated_noise_correction_applied=False,
        interpolation_applied=False, background_subtraction_applied=False,
        total_sigma_range=[float(noise[valid].min()), float(noise[valid].max())],
        total_sigma_median=float(np.median(noise[valid])),
        poisson_sigma_median=float(np.median(sigma["SIGMA_POISSON"][valid])),
        gaussian_sigma_median=float(np.median(sigma["SIGMA_GAUSSIAN"][valid])),
        nexp_range=[int(nexp.min()), int(nexp.max())],
        files={name: str(output_dir / name) for name in names},
        modelling_usage="Use image.fits plus noise.fits as a complete fixed sigma map; do not add another Poisson term.",
        variance_reference="https://jwst-docs.stsci.edu/accessing-jwst-data/jwst-science-data-overview",
    )
    (output_dir / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    make_preview(science, noise, sigma["SIGMA_POISSON"], sigma["SIGMA_GAUSSIAN"], expected_scale, output_dir / "preview.png", float(header.get("YPA", 0.0)))
    print(f"Created {output_dir}: {size} x {size} pixels, {size * expected_scale:g} arcsec")
    print(f"Target pixel (x,y): ({header['TARGPX']:.8f}, {header['TARGPY']:.8f}); valid: {valid.sum()}/{size**2}")
    print(f"Median sigma: total={report['total_sigma_median']:.6g}, Poisson={report['poisson_sigma_median']:.6g}, Gaussian approx={report['gaussian_sigma_median']:.6g} MJy/sr")
    return output_dir


def make_preview(science, total, poisson, gaussian, scale, path, y_pa_deg=0.0, unit_label="MJy/sr"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.visualization import AsinhStretch, ImageNormalize

    half = science.shape[0] * scale / 2
    extent = [-half, half, -half, half]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5), constrained_layout=True)
    fig.suptitle(f"F277W lens cutout | {science.shape[0]} x {science.shape[1]} pixels | {scale:g} arcsec/pixel\nImage +y PA = {y_pa_deg:.3f} deg east of north", fontsize=13)
    limits = np.nanpercentile(science, [2, 99.5])
    im = axes[0, 0].imshow(science, origin="lower", extent=extent, cmap="gray_r",
                            norm=ImageNormalize(vmin=limits[0], vmax=limits[1], stretch=AsinhStretch(0.05)), interpolation="nearest")
    axes[0, 0].set_title("Galaxy / lens + source")
    fig.colorbar(im, ax=axes[0, 0], label=unit_label, shrink=0.8)
    maximum = float(np.nanmax(total))
    for ax, image, title in ((axes[0, 1], total, "Total noise (1 sigma)"),
                              (axes[1, 0], poisson, "Poisson noise (1 sigma)"),
                              (axes[1, 1], gaussian, "Gaussian approximation: read + flat")):
        im = ax.imshow(image, origin="lower", extent=extent, cmap="magma", vmin=0, vmax=maximum, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, label=unit_label, shrink=0.8)
    for ax in axes.flat:
        ax.set_xlabel("Image x offset [arcsec]")
        ax.set_ylabel("Image y offset [arcsec]")
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_fits", nargs="?", type=Path, default=Path("coadds/F277W/F277W_coadd.fits"))
    parser.add_argument("--output-dir", type=Path, default=Path("modelling_inputs/F277W_41px"))
    parser.add_argument("--ra", type=float, default=150.076969)
    parser.add_argument("--dec", type=float, default=2.360764)
    parser.add_argument("--size-pixels", type=int, default=41)
    parser.add_argument("--pixel-scale", type=float, default=0.063, help="Verify input scale; do not resample")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare_cutout(args.input_fits, args.output_dir, args.ra, args.dec, args.size_pixels, args.pixel_scale, args.overwrite)
