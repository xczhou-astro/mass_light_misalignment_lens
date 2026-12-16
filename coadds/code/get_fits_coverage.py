#!/usr/bin/env python3
"""Index the ICRS sky bounds of cos_matches/<field>/<band>/*match.fits.

Only headers and any WCS distortion tables are read; science arrays are not
loaded. Bounds describe the image rectangle, including masked/empty pixels.
See README.md for output columns and limitations when selecting cutouts.
"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


BANDS = ("F090W", "F115W", "F150W", "F200W", "F277W", "F356W", "F410M", "F444W")
FILE_COLUMNS = (
    "band", "field", "relative_path", "hdu_index", "extname", "nx", "ny",
    "ra_min_deg", "ra_max_deg", "ra_wrap", "ra_span_deg",
    "dec_min_deg", "dec_max_deg", "center_ra_deg", "center_dec_deg",
    "corner0_ra_deg", "corner0_dec_deg", "corner1_ra_deg", "corner1_dec_deg",
    "corner2_ra_deg", "corner2_dec_deg", "corner3_ra_deg", "corner3_dec_deg",
    "edge_step_pixels",
)
SUMMARY_COLUMNS = (
    "band", "n_found", "n_ok", "n_failed", "ra_min_deg", "ra_max_deg",
    "ra_wrap", "ra_span_deg", "dec_min_deg", "dec_max_deg",
)
ERROR_COLUMNS = ("band", "field", "relative_path", "error")


def circular_bounds(ra):
    """Smallest increasing-RA arc containing a set of angles, in degrees."""
    values = np.sort(np.mod(ra, 360.0))
    gaps = np.diff(np.r_[values, values[0] + 360.0])
    gap_index = int(np.argmax(gaps))
    start = float(values[(gap_index + 1) % len(values)])
    end = float(values[gap_index])
    return start, end, float((end - start) % 360.0)


def union_ra_bounds(rows):
    """Cover entire file RA intervals, preserving intervals that cross zero."""
    intervals = []
    for row in rows:
        lo, hi = row["ra_min_deg"], row["ra_max_deg"]
        if row["ra_wrap"]:
            intervals.extend([(lo, 360.0), (0.0, hi)])
        else:
            intervals.append((lo, hi))
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    gaps = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
    gaps.append(merged[0][0] + 360.0 - merged[-1][1])
    i = int(np.argmax(gaps))
    if gaps[i] <= 0.0:
        return 0.0, 360.0, 360.0
    return merged[(i + 1) % len(merged)][0], merged[i][1] % 360.0, 360.0 - gaps[i]


def boundary_pixels(nx, ny, step):
    """Sample outer pixel edges in order: lower left, right, upper right, left.

    Astropy's zero-based pixel centers run from 0 to n-1, so outer edges are
    -0.5 and n-0.5. Spacing never exceeds `step` pixels; corners are included.
    """
    xs = np.linspace(-0.5, nx - 0.5, int(np.ceil(nx / step)) + 1)
    ys = np.linspace(-0.5, ny - 0.5, int(np.ceil(ny / step)) + 1)
    return (
        np.concatenate([xs, np.full_like(ys, nx - 0.5), xs[::-1], np.full_like(ys, -0.5)]),
        np.concatenate([np.full_like(xs, -0.5), ys, np.full_like(xs, ny - 0.5), ys[::-1]]),
    )


def select_hdu(hdul, requested=None):
    """Prefer SCI; permit primary-only images, but never silently choose ERR/DQ."""
    if requested is not None:
        key = int(requested) if requested.isdecimal() else requested
        return hdul.index_of(key)
    if "SCI" in hdul:
        return hdul.index_of("SCI")
    if hdul[0].header.get("NAXIS") == 2:
        return 0
    raise ValueError("No SCI extension or 2-D primary image; specify --hdu NAME_OR_INDEX")


def get_coverage(path, root, band, edge_step=1.0, hdu=None):
    """Return one file's bounds, center, and four WCS-transformed corners."""
    with fits.open(path, memmap=True) as hdul:
        index = select_hdu(hdul, hdu)
        image = hdul[index]
        header = image.header
        if not isinstance(image, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            raise ValueError("Selected HDU is not an image")
        if header.get("NAXIS") != 2:
            raise ValueError("Selected image must be two-dimensional")
        nx, ny = int(header["NAXIS1"]), int(header["NAXIS2"])
        if nx <= 0 or ny <= 0:
            raise ValueError("Image has an empty pixel axis")
        wcs = WCS(header, fobj=hdul)
        if not wcs.has_celestial or wcs.pixel_n_dim != 2 or wcs.world_n_dim != 2:
            raise ValueError("Selected image has no usable 2-D celestial WCS")
        # pixel_to_world includes SIP and other distortion terms and respects
        # celestial axis order. Convert to ICRS before storing RA and Dec.
        x, y = boundary_pixels(nx, ny, edge_step)
        boundary = wcs.pixel_to_world(x, y).icrs
        ra, dec = boundary.ra.deg, boundary.dec.deg
        center = wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
        corners = wcs.pixel_to_world(
            [-0.5, nx - 0.5, nx - 0.5, -0.5],
            [-0.5, -0.5, ny - 0.5, ny - 0.5],
        ).icrs
        if not all(np.all(np.isfinite(v)) for v in (
            ra, dec, center.ra.deg, center.dec.deg, corners.ra.deg, corners.dec.deg,
        )):
            raise ValueError("WCS returned non-finite coordinates")
        ra_min, ra_max, span = circular_bounds(ra)
        # The boundary method is intended for small JWST fields, not all-sky
        # or pole-containing images. Reject these instead of giving bad bounds.
        if span >= 180:
            raise ValueError("RA footprint is too wide for a small-field coverage index")
        row = {
            "band": band, "field": path.parent.parent.relative_to(root).as_posix(),
            "relative_path": path.relative_to(root).as_posix(),
            "hdu_index": index, "extname": image.name, "nx": nx, "ny": ny,
            "ra_min_deg": ra_min, "ra_max_deg": ra_max, "ra_wrap": ra_min > ra_max,
            "ra_span_deg": span, "dec_min_deg": float(np.min(dec)),
            "dec_max_deg": float(np.max(dec)), "center_ra_deg": float(center.ra.deg),
            "center_dec_deg": float(center.dec.deg), "edge_step_pixels": edge_step,
        }
        for i in range(4):
            row[f"corner{i}_ra_deg"] = float(corners.ra.deg[i])
            row[f"corner{i}_dec_deg"] = float(corners.dec.deg[i])
        return row


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Server directory containing cos_matches fields")
    parser.add_argument("--output-dir", type=Path, default=Path("fits_coverage"))
    parser.add_argument("--bands", nargs="+", choices=BANDS, default=list(BANDS))
    parser.add_argument("--pattern", default="*match.fits", help="Filename glob inside each band folder")
    parser.add_argument("--hdu", help="Explicit HDU name or index; default: SCI, otherwise primary")
    parser.add_argument("--edge-step", type=float, default=1.0, help="Maximum boundary sample spacing in pixels (default: 1)")
    args = parser.parse_args(argv)
    if not np.isfinite(args.edge_step) or args.edge_step <= 0:
        parser.error("--edge-step must be finite and positive")
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Root directory does not exist: {root}")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    all_rows, summaries, errors = [], [], []
    for band in dict.fromkeys(args.bands):
        paths = sorted(root.glob(f"*/{band}/{args.pattern}"))
        rows = []
        for i, path in enumerate(paths, 1):
            try:
                rows.append(get_coverage(path, root, band, args.edge_step, args.hdu))
            except Exception as exc:
                errors.append({
                    "band": band, "field": path.parent.parent.relative_to(root).as_posix(),
                    "relative_path": path.relative_to(root).as_posix(),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                logging.warning("%s: %s", path, exc)
            if i % 100 == 0:
                logging.info("%s: processed %d / %d", band, i, len(paths))
        summary = dict.fromkeys(SUMMARY_COLUMNS, "")
        summary.update(band=band, n_found=len(paths), n_ok=len(rows), n_failed=len(paths) - len(rows))
        if rows:
            lo, hi, span = union_ra_bounds(rows)
            summary.update(
                ra_min_deg=lo, ra_max_deg=hi, ra_wrap=lo > hi, ra_span_deg=span,
                dec_min_deg=min(r["dec_min_deg"] for r in rows),
                dec_max_deg=max(r["dec_max_deg"] for r in rows),
            )
        write_csv(output / f"{band}_coverage.csv", rows, FILE_COLUMNS)
        all_rows.extend(rows)
        summaries.append(summary)
        logging.info("%s: found %d, indexed %d, failed %d", band, len(paths), len(rows), len(paths) - len(rows))
    write_csv(output / "all_coverage.csv", all_rows, FILE_COLUMNS)
    write_csv(output / "band_summary.csv", summaries, SUMMARY_COLUMNS)
    write_csv(output / "errors.csv", errors, ERROR_COLUMNS)
    logging.info("Root: %s; output: %s", root, output)
    if not all_rows:
        logging.error("No files indexed. Check root/pattern and errors.csv")
        return 1
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
