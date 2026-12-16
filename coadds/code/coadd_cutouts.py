#!/usr/bin/env python3
"""Drizzle one band of calibrated MJy/sr cutouts onto a common TAN grid.

Input weights are 1/VAR_RNOISE. ERR**2 and the three variance components
are propagated with squared drizzle coefficients, independently of weights.
Output ERR is a marginal pixel uncertainty; covariance is not stored.
"""

import argparse
import csv
import json
import logging
from pathlib import Path

import astropy
from astropy import units as u
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import drizzle
from drizzle.resample import Drizzle
from drizzle.utils import calc_pixmap
import numpy as np

from get_fits_coverage import BANDS


VAR_NAMES = ("VAR_RNOISE", "VAR_POISSON", "VAR_FLAT")
SHORT_BANDS = ("F090W", "F115W", "F150W", "F200W")


def default_pixel_scale(band):
    """Requested output sampling for each NIRCam channel, arcsec/pixel."""
    if band not in BANDS:
        raise ValueError(f"Unknown band: {band}")
    return 0.031 if band in SHORT_BANDS else 0.063


def output_grid(ra, dec, size_arcsec, pixel_scale, y_pa_deg=0.0):
    """Odd-sized grid with +y PA east of north; target at the central pixel."""
    if not np.isfinite([ra, dec, size_arcsec, pixel_scale, y_pa_deg]).all():
        raise ValueError("Grid parameters must be finite")
    if size_arcsec <= 0 or pixel_scale <= 0 or not -90 <= dec <= 90:
        raise ValueError("Size/scale must be positive and Dec within [-90, 90]")
    n = int(np.ceil(size_arcsec / pixel_scale))
    n += n % 2 == 0
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.radesys = "ICRS"
    wcs.wcs.crval = [ra % 360, dec]
    wcs.wcs.crpix = [(n + 1) / 2, (n + 1) / 2]
    wcs.wcs.cdelt = [-pixel_scale / 3600, pixel_scale / 3600]
    angle = np.deg2rad(y_pa_deg)
    wcs.wcs.pc = [[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle), np.cos(angle)]]
    wcs.array_shape = (n, n)
    return wcs, (n, n)


def read_exposure(path, band, dq_exclude=513, subtract_background=False,
                  bg_annulus=(3.0, 8.0), target_ra=150.076969, target_dec=2.360764):
    """Read only necessary arrays, rejecting missing/mismatched inputs.

    If subtract_background is True, measures local sky background in an annulus
    [bg_annulus[0], bg_annulus[1]] arcsec around (target_ra, target_dec) to avoid
    the central lens galaxy and arcs, and subtracts it from science before coaddition.
    """
    with fits.open(path, memmap=False) as hdul:
        if hdul[0].header.get("FILTER") != band:
            raise ValueError(f"{path}: FILTER does not match {band}")
        if u.Unit(hdul["SCI"].header.get("BUNIT", "")) != u.MJy / u.sr:
            raise ValueError(f"{path}: SCI must be calibrated in MJy/sr")
        science = np.array(hdul["SCI"].data, dtype=np.float32)
        error = np.array(hdul["ERR"].data, dtype=np.float32)
        variances = [np.array(hdul[name].data, dtype=np.float32) for name in VAR_NAMES]
        dq = np.asarray(hdul["DQ"].data, dtype=np.uint32)
        coverage = np.asarray(hdul["COVERAGE"].data) if "COVERAGE" in hdul else np.ones(science.shape, dtype=np.uint8)
        if science.ndim != 2 or any(a.shape != science.shape for a in [error, dq, coverage, *variances]):
            raise ValueError(f"{path}: SCI/ERR/DQ/variance/coverage shapes differ")
        wcs = WCS(hdul["SCI"].header, fobj=hdul).celestial
        if not wcs.has_celestial:
            raise ValueError(f"{path}: SCI has no celestial WCS")
        good = np.isfinite(science) & np.isfinite(error) & (error > 0)
        good &= (dq & np.uint32(dq_exclude)) == 0
        good &= coverage > 0
        for variance in variances:
            good &= np.isfinite(variance) & (variance >= 0)
        good &= variances[0] > 0
        if not np.any(good):
            raise ValueError(f"{path}: no valid pixels")
        primary = hdul[0].header
        exptime = float(primary["EFFEXPTM"])
        if not np.isfinite(exptime) or exptime <= 0:
            raise ValueError(f"{path}: invalid EFFEXPTM")

        # Measure background in a local annulus around target to avoid the lens & arcs
        source_scale = float(np.sqrt(np.prod(proj_plane_pixel_scales(wcs))) * 3600)
        tx, ty = wcs.world_to_pixel_values(target_ra, target_dec)
        y_idx, x_idx = np.indices(science.shape)
        r_arcsec = np.hypot(x_idx - tx, y_idx - ty) * source_scale
        sky_pixels = good & (r_arcsec >= bg_annulus[0]) & (r_arcsec < bg_annulus[1])
        if np.sum(sky_pixels) >= 50:
            median = float(sigma_clipped_stats(science[sky_pixels], sigma=3, maxiters=5)[1])
        else:
            median = float(sigma_clipped_stats(science[good][::8], sigma=3, maxiters=5)[1])

        bg_subtracted = median if subtract_background else 0.0
        science_out = np.where(good, science - bg_subtracted, 0.0).astype(np.float32)

        info = dict(
            original_file=primary.get("ORIGFILE", path.name),
            original_relative_path=primary.get("SRCFILE", ""),
            detector=primary.get("DETECTOR", "UNKNOWN"),
            exptime_s=exptime, nx=science.shape[1], ny=science.shape[0],
            valid_pixels=int(good.sum()), valid_fraction=float(good.mean()),
            background_median_mjysr=median,
            background_subtracted_mjysr=bg_subtracted,
        )
        weight = np.zeros(science.shape, dtype=np.float32)
        weight[good] = 1.0 / variances[0][good]
        if not np.isfinite(weight).all():
            raise ValueError(f"{path}: read-noise weight overflow")
        data2 = [np.where(good, error**2, 0).astype(np.float32)]
        data2.extend(np.where(good, v, 0).astype(np.float32) for v in variances)
        return science_out, weight, data2, wcs, info


def context_maps(context, durations):
    """Count distinct contributing exposures, and sum their exposure times."""
    context = np.asarray(context, dtype=np.int32)
    if context.ndim == 2:
        context = context[None]
    nexp = np.zeros(context.shape[1:], dtype=np.uint16)
    expmap = np.zeros(context.shape[1:], dtype=np.float32)
    for i, duration in enumerate(durations):
        contributed = (context[i // 32].view(np.uint32) & (np.uint32(1) << np.uint32(i % 32))) != 0
        nexp += contributed.astype(np.uint16)
        expmap += contributed * np.float32(duration)
    return nexp, expmap


def coadd(input_root, band, output_dir, ra=150.076969, dec=2.360764,
          size_arcsec=60.0, pixel_scale=None, pixfrac=0.8, dq_exclude=513,
          overwrite=False, preview=True, y_pa_deg=0.0,
          subtract_background=False, bg_annulus=(3.0, 8.0),
          align=False, alignment_file=None, exclude_patterns=None):
    if pixel_scale is None:
        pixel_scale = default_pixel_scale(band)
    input_root = Path(input_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    paths = sorted((input_root / band).glob("*/*cutout*.fits"))
    if exclude_patterns:
        paths = [p for p in paths if not any(pat in p.as_posix() for pat in exclude_patterns)]
    if not paths:
        raise FileNotFoundError(f"No {band} cutouts in {input_root / band}")
    if not np.isfinite(pixfrac) or not 0 < pixfrac <= 1:
        raise ValueError("pixfrac must be in (0, 1]")
    wcs, shape = output_grid(ra, dec, size_arcsec, pixel_scale, y_pa_deg)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{band}_coadd.fits"
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; use --overwrite")
    # Load alignment shifts if requested
    shifts = {}
    if align:
        align_csv = Path(alignment_file) if alignment_file else (output_dir / f"{band}_alignment_check.csv")
        if not align_csv.exists():
            from check_coadd_alignment import check_alignment
            check_alignment(input_root, band, output_dir, ra, dec, pixel_scale)
            align_csv = output_dir / f"{band}_alignment_check.csv"
        if align_csv.exists():
            with open(align_csv, encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    p_name = Path(row["cutout_path"]).name
                    shifts[p_name] = (float(row["template_shift_x_pix"]), float(row["template_shift_y_pix"]))
            logging.info("Applied relative alignment shifts for %d exposures", len(shifts))

    combined = Drizzle(out_shape=shape, kernel="square", fillval="NaN", fillval2="NaN")
    records, seen = [], set()
    for i, path in enumerate(paths):
        science, weight, data2, source_wcs, info = read_exposure(
            path, band, dq_exclude,
            subtract_background=subtract_background,
            bg_annulus=bg_annulus,
            target_ra=ra, target_dec=dec,
        )
        if info["original_file"] in seen:
            raise ValueError(f"Duplicate exposure {info['original_file']}; refusing to double-count")
        seen.add(info["original_file"])
        pixmap = calc_pixmap(source_wcs, wcs, shape=science.shape)
        if align and path.name in shifts:
            dx, dy = shifts[path.name]
            pixmap[0] -= dx
            pixmap[1] -= dy
            info["align_shift_x_pix"] = dx
            info["align_shift_y_pix"] = dy
        # MJy/sr is surface brightness: iscale=1. No PHOTMJSR/AREA or extra
        # exposure-time scaling is applied to already calibrated science.
        source_scale = float(np.sqrt(np.prod(proj_plane_pixel_scales(source_wcs))) * 3600)
        combined.add_image(
            science, exptime=info["exptime_s"], pixmap=pixmap, data2=data2,
            weight_map=weight, iscale=1.0, pixel_scale_ratio=pixel_scale / source_scale,
            pixfrac=pixfrac, in_units="cps",
        )
        record = dict(context_id=i, cutout_path=path.relative_to(input_root).as_posix(), **info)
        records.append(record)
        logging.info("%d/%d %s: %.1f%% valid input pixels", i + 1, len(paths), path.name, 100 * info["valid_fraction"])
        del science, weight, data2, pixmap
    nexp, expmap = context_maps(combined.out_ctx, [r["exptime_s"] for r in records])
    covered = combined.out_wht > 0
    if not np.any(covered):
        raise ValueError("No valid input pixels overlap the requested output grid")
    error = np.sqrt(combined.out_img2[0]).astype(np.float32)
    ivar = np.zeros(shape, dtype=np.float32)
    valid_err = covered & np.isfinite(error) & (error > 0)
    ivar[valid_err] = 1 / np.square(error[valid_err])
    primary = fits.Header()
    primary["TELESCOP"] = "JWST"
    primary["INSTRUME"] = "NIRCAM"
    primary["FILTER"] = band
    primary["DETECTOR"] = "MULTIPLE" if len({r['detector'] for r in records}) > 1 else records[0]["detector"]
    primary["COADD"] = True
    primary["COADD_N"] = len(records)
    primary["EFFEXPTM"] = (sum(r["exptime_s"] for r in records), "Sum of input times; see EXPMAP")
    primary["CUTRA"], primary["CUTDEC"] = ra % 360, dec
    primary["CUTSIZE"] = (size_arcsec, "Requested field side length [arcsec]")
    primary["PIXSCALE"] = (pixel_scale, "Output pixel scale [arcsec/pixel]")
    primary["YPA"] = (float(y_pa_deg % 360), "Output +y PA east of north [deg]")
    primary["PIXFRAC"], primary["KERNEL"] = pixfrac, "square"
    primary["WHTTYPE"] = "IVM_RNOISE"
    primary["DQEXCL"] = (dq_exclude, "Bit mask excluded from input pixels")
    primary["DRIZVER"] = drizzle.__version__
    primary["ASTRVER"] = astropy.__version__
    primary["BKGSUB"] = (subtract_background, "Per-exposure background subtracted before drizzle")
    primary["ASTREFIN"] = (align, "Use input WCS adjusted by relative alignment shifts")
    if subtract_background:
        primary["BKG_ANN1"] = (bg_annulus[0], "Inner radius of sky annulus [arcsec]")
        primary["BKG_ANN2"] = (bg_annulus[1], "Outer radius of sky annulus [arcsec]")
        primary["BKG_MEAN"] = (float(np.mean([r["background_subtracted_mjysr"] for r in records])), "Mean subtracted background [MJy/sr]")
    primary.add_history("Drizzle square kernel; calibrated MJy/sr retained with iscale=1.")
    primary.add_history("Weights=1/VAR_RNOISE; ERR**2 propagated with squared coefficients.")
    primary.add_history("ERR contains marginal variance only, without pixel covariance.")
    primary.add_history("Input DQ masks used; no new outlier rejection or PSF matching.")
    primary.add_history("Input exposures drizzled directly onto final oriented grid; no post-rotation.")
    spatial = wcs.to_header()
    spatial["PIXAR_SR"] = (float((pixel_scale * u.arcsec).to_value(u.rad)**2), "Nominal output pixel area [sr]")

    def image_hdu(data, name, unit=None):
        header = spatial.copy()
        if unit:
            header["BUNIT"] = unit
        return fits.ImageHDU(data, header=header, name=name)

    hdus = [fits.PrimaryHDU(header=primary),
            image_hdu(combined.out_img, "SCI", "MJy/sr"),
            image_hdu(error, "ERR", "MJy/sr"),
            image_hdu(combined.out_wht, "WEIGHT", "(MJy/sr)^-2"),
            image_hdu(ivar, "IVAR", "(MJy/sr)^-2"),
            image_hdu(nexp, "NEXP"), image_hdu(expmap, "EXPMAP", "s"),
            image_hdu(covered.astype(np.uint8), "COVERAGE_MASK")]
    for name, variance in zip(VAR_NAMES, combined.out_img2[1:]):
        hdus.append(image_hdu(variance, name, "(MJy/sr)^2"))
    ctx_header = fits.Header()
    ctx_header["COMMENT"] = "Input i corresponds to plane i//32, bit i%32; see INPUTS.context_id."
    # Context has a non-spatial plane axis; its (y,x) grid is the SCI grid.
    hdus.append(fits.ImageHDU(combined.out_ctx, header=ctx_header, name="CONTEXT"))
    hdus.append(fits.BinTableHDU(Table(rows=records), name="INPUTS"))
    fits.HDUList(hdus).writeto(target, overwrite=overwrite, checksum=True)
    with (output_dir / f"{band}_inputs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    center = (shape[0] // 2, shape[1] // 2)
    summary = dict(
        band=band, ra_deg=ra % 360, dec_deg=dec, input_root=str(input_root),
        output_fits=str(target), n_inputs=len(records), shape=list(shape),
        requested_size_arcsec=size_arcsec, grid_size_arcsec=shape[0] * pixel_scale,
        pixel_scale_arcsec=pixel_scale, pixfrac=pixfrac, kernel="square",
        y_axis_pa_deg=float(y_pa_deg % 360), post_coadd_rotation=False,
        weights="1/VAR_RNOISE", dq_excluded_bits=dq_exclude,
        drizzle_version=drizzle.__version__, astropy_version=astropy.__version__,
        numpy_version=np.__version__, total_input_exptime_s=sum(r["exptime_s"] for r in records),
        covered_fraction=float(covered.mean()), center_nexp=int(nexp[center]),
        center_exptime_s=float(expmap[center]), center_err_mjysr=float(error[center]),
        max_nexp=int(nexp.max()), coverage_histogram={str(i): int(np.sum(nexp == i)) for i in range(len(records) + 1)},
        additional_background_subtraction=subtract_background, astrometric_refinement=align,
        extra_outlier_rejection=False, pixel_covariance_included=False,
    )
    if subtract_background:
        summary["subtracted_backgrounds_mjysr"] = [r["background_subtracted_mjysr"] for r in records]
        summary["mean_subtracted_background_mjysr"] = float(np.mean([r["background_subtracted_mjysr"] for r in records]))
    (output_dir / f"{band}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if preview:
        make_preview(combined.out_img, error, nexp, pixel_scale, band, output_dir / f"{band}_preview.png", y_pa_deg)
    logging.info("Created %s; target NEXP=%d, coverage=%.1f%%", target, summary["center_nexp"], summary["covered_fraction"] * 100)
    return target


def make_preview(science, error, nexp, scale, band, path, y_pa_deg=0.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.visualization import AsinhStretch, ImageNormalize

    n = science.shape[0]
    half = n * scale / 2
    extent = [-half, half, -half, half]
    cy, cx = n // 2, n // 2
    radius = max(1, min(int(round(3 / scale)), n // 2))
    zoom = science[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1]
    limit = (radius + 0.5) * scale
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5), constrained_layout=True)
    orientation = "North up, east left" if y_pa_deg % 360 == 0 else f"Image +y PA = {y_pa_deg % 360:.3f} deg east of north"
    fig.suptitle(f"{band}  |  {int(nexp.max())} exposures  |  {scale:g} arcsec/pixel\n{orientation}", fontsize=14)
    for ax, data, ext, title in (
        (axes[0, 0], science, extent, "Coadded field"),
        (axes[0, 1], zoom, [-limit, limit, -limit, limit], "Target: central 6 arcsec"),
    ):
        finite = data[np.isfinite(data)]
        vmin, vmax = np.percentile(finite, [5, 99.7]) if finite.size else (0, 1)
        vmax = max(vmax, vmin + 1e-8)
        norm = ImageNormalize(vmin=vmin, vmax=vmax, stretch=AsinhStretch(0.05))
        image = ax.imshow(data, origin="lower", extent=ext, cmap="gray_r", norm=norm)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, label="MJy/sr", shrink=0.8)
    axes[0, 0].plot(0, 0, "+", color="tab:red", markersize=10, markeredgewidth=1)
    image = axes[1, 0].imshow(nexp, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=max(1, int(nexp.max())))
    axes[1, 0].set_title("Contributing exposures")
    fig.colorbar(image, ax=axes[1, 0], label="NEXP", shrink=0.8)
    finite_err = error[np.isfinite(error)]
    vmax = float(np.percentile(finite_err, 95)) if finite_err.size else 1
    image = axes[1, 1].imshow(error, origin="lower", extent=extent, cmap="magma", vmin=0, vmax=vmax)
    axes[1, 1].set_title("Marginal pixel uncertainty")
    fig.colorbar(image, ax=axes[1, 1], label="MJy/sr", shrink=0.8)
    for ax in axes.flat:
        ax.set_xlabel("Image x offset [arcsec]")
        ax.set_ylabel("Image y offset [arcsec]")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path, nargs="?", default=Path("source_cutouts"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--band", choices=BANDS, default="F150W")
    selection.add_argument("--all-bands", action="store_true", help="Process all eight bands sequentially")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ra", type=float, default=150.076969)
    parser.add_argument("--dec", type=float, default=2.360764)
    parser.add_argument("--size-arcsec", type=float, default=60.0)
    parser.add_argument("--pixel-scale", type=float, help="Override channel defaults: short=0.031, long=0.063 arcsec/pixel")
    parser.add_argument("--pixfrac", type=float, default=0.8)
    parser.add_argument("--y-pa", type=float, default=0.0, help="Output image +y PA east of north [deg]; applied during drizzle")
    parser.add_argument("--dq-exclude", type=int, default=513, help="Excluded DQ bits: default DO_NOT_USE | NON_SCIENCE")
    parser.add_argument("--subtract-background", action="store_true",
                        help="Subtract local sky background from each exposure before drizzling")
    parser.add_argument("--bg-annulus", nargs=2, type=float, default=[3.0, 8.0],
                        help="Inner and outer radii [arcsec] around target for sky background estimation (default: 3.0 8.0)")
    parser.add_argument("--align", action="store_true",
                        help="Align exposures using relative shifts before drizzling")
    parser.add_argument("--alignment-file", type=Path,
                        help="CSV file containing relative shifts from check_coadd_alignment.py")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    bands = BANDS if args.all_bands else (args.band,)
    outputs, summaries = [], []
    for band in bands:
        directory = (args.output_dir or Path("coadds")) / band if args.all_bands else (args.output_dir or Path("coadds") / band)
        outputs.append(coadd(args.input_root, band, directory,
                             args.ra, args.dec, args.size_arcsec, args.pixel_scale, args.pixfrac,
                             args.dq_exclude, args.overwrite, not args.no_preview, y_pa_deg=args.y_pa,
                             subtract_background=args.subtract_background,
                             bg_annulus=tuple(args.bg_annulus),
                             align=args.align,
                             alignment_file=args.alignment_file))
        summaries.append(json.loads((directory / f"{band}_summary.json").read_text()))
    if args.all_bands:
        root = args.output_dir or Path("coadds")
        columns = ("band", "pixel_scale_arcsec", "n_inputs", "center_nexp", "total_input_exptime_s", "covered_fraction", "output_fits")
        with (root / "all_bands_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summaries)
        if not args.no_preview:
            make_band_overview(outputs, root / "all_bands_targets.png")


def make_band_overview(paths, output_path):
    """Show the same central sky region for all bands, with independent stretches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.visualization import AsinhStretch, ImageNormalize

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), constrained_layout=True)
    for ax, path in zip(axes.flat, paths):
        with fits.open(path, memmap=True) as hdul:
            scale = hdul[0].header["PIXSCALE"]
            n = hdul["SCI"].header["NAXIS1"]
            center = n // 2
            radius = int(round(3 / scale))
            data = hdul["SCI"].section[center - radius:center + radius + 1, center - radius:center + radius + 1]
            finite = data[np.isfinite(data)]
            vmin, vmax = np.percentile(finite, [5, 99.7]) if finite.size else (0, 1)
            norm = ImageNormalize(vmin=vmin, vmax=max(vmax, vmin + 1e-8), stretch=AsinhStretch(0.05))
            limit = (radius + 0.5) * scale
            ax.imshow(data, origin="lower", extent=[-limit, limit, -limit, limit], cmap="gray_r", norm=norm)
            ax.set_title(f"{hdul[0].header['FILTER']} | {scale:g} arcsec/pixel\n{hdul[0].header['COADD_N']} exposures", fontsize=11)
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            ax.set_xlabel("West [arcsec]")
            ax.set_ylabel("North [arcsec]")
    fig.suptitle("Central 6 arcsec | north up, east left | independent intensity stretches", fontsize=13)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
