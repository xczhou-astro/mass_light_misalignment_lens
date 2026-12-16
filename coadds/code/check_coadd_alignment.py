#!/usr/bin/env python3
"""Diagnostic translation fits at the target; does not modify input/output WCS.

Each exposure is compared to the mean of all other exposures in a central
0.9-arcsec radius, on a 6-arcsec patch. These morphology-based shifts are
consistency estimates, not an absolute astrometric calibration.
"""

import argparse
import csv
from pathlib import Path
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates, shift
from scipy.optimize import least_squares

from coadd_cutouts import default_pixel_scale, output_grid


def check_alignment(input_root, band, output_dir, ra=150.076969, dec=2.360764, pixel_scale=None,
                    exclude_patterns=None):
    if pixel_scale is None:
        pixel_scale = default_pixel_scale(band)
    input_root = Path(input_root).expanduser().resolve()
    paths = sorted((input_root / band).glob("*/*cutout*.fits"))
    if exclude_patterns:
        paths = [p for p in paths if not any(pat in p.as_posix() for pat in exclude_patterns)]
    if len(paths) < 2:
        raise ValueError("Alignment comparison needs at least two exposures")
    wcs, shape = output_grid(ra, dec, 6, pixel_scale)
    y, x = np.indices(shape)
    sky = wcs.pixel_to_world(x, y)
    images, masks = [], []
    for path in paths:
        with fits.open(path, memmap=False) as h:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                source_wcs = WCS(h["SCI"].header)
            sx, sy = source_wcs.world_to_pixel(sky)
            data, error, dq = h["SCI"].data, h["ERR"].data, h["DQ"].data
            good = np.isfinite(data) & np.isfinite(error) & (error > 0) & ((dq & 513) == 0)
            if "COVERAGE" in h:
                good &= h["COVERAGE"].data > 0
            values = map_coordinates(np.where(good, data, 0), [sy, sx], order=1, mode="constant", cval=0)
            valid = map_coordinates(good.astype(float), [sy, sx], order=1, mode="constant", cval=0) > 0.99
            images.append(np.where(valid, values, np.nan))
            masks.append(valid)
    images = np.asarray(images)
    center = (shape[0] - 1) / 2
    region = (x - center)**2 + (y - center)**2 < (0.9 / pixel_scale)**2
    records = []
    for i, data in enumerate(images):
        others = np.delete(images, i, axis=0)
        count = np.sum(np.isfinite(others), axis=0)
        reference = np.zeros(shape)
        np.divide(np.nansum(others, axis=0), count, out=reference, where=count > 0)
        valid = region & binary_erosion(masks[i] & (count > 0), iterations=2)
        if np.sum(valid) < 100:
            raise ValueError(f"Not enough unmasked central pixels for {paths[i]}")
        image = gaussian_filter(np.nan_to_num(data), 0.8)
        reference = gaussian_filter(reference, 0.8)

        def residual(parameters):
            dx, dy, amplitude, background = parameters
            model = amplitude * shift(reference, [dy, dx], order=3, mode="constant", cval=0) + background
            return (image - model)[valid]

        fit = least_squares(residual, [0, 0, 1, 0], bounds=([-3, -3, 0.5, -0.1], [3, 3, 2, 0.1]))
        dx, dy, amplitude, background = [float(v) for v in fit.x]
        record = dict(cutout_path=paths[i].relative_to(input_root).as_posix(),
                      template_shift_x_pix=dx, template_shift_y_pix=dy,
                      shift_mas=float(np.hypot(dx, dy) * pixel_scale * 1000),
                      amplitude=amplitude, background_mjysr=background,
                      n_fit_pixels=int(np.sum(valid)), fit_success=bool(fit.success))
        records.append(record)
        print(f"{paths[i].name}: relative shift {record['shift_mas']:.2f} mas")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{band}_alignment_check.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path, nargs="?", default=Path("source_cutouts"))
    parser.add_argument("--band", default="F150W")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ra", type=float, default=150.076969)
    parser.add_argument("--dec", type=float, default=2.360764)
    parser.add_argument("--pixel-scale", type=float, help="Default: short=0.031, long=0.063 arcsec/pixel")
    args = parser.parse_args()
    check_alignment(args.input_root, args.band, args.output_dir or Path("coadds") / args.band,
                    args.ra, args.dec, args.pixel_scale)
