#!/usr/bin/env python3
"""Cut every matching JWST exposure around an ICRS source and record provenance."""

import argparse
import csv
import logging
from pathlib import Path
import re

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata.utils import overlap_slices
from astropy.wcs import Sip, WCS

from get_fits_coverage import BANDS, select_hdu, write_csv


MANIFEST_COLUMNS = (
    "band", "field", "relative_path", "original_filename", "output_path", "status",
    "reason", "ra_deg", "dec_deg", "size_arcsec", "hdu_index", "x_original",
    "y_original", "nx_cutout", "ny_cutout", "coverage_fraction",
    "sci_finite_fraction", "center_valid", "skipped_hdus",
)
SUMMARY_COLUMNS = (
    "band", "status", "n_candidates", "n_center_hits", "n_written", "n_partial",
    "n_invalid_center", "n_outside_image", "n_errors",
)
WCS_KEY = re.compile(
    r"^(WCSAXES|WCSNAME|RADESYS|EQUINOX|LONPOLE|LATPOLE|"
    r"(CTYPE|CUNIT|CRVAL|CRPIX|CDELT|CROTA)\d+|"
    r"(CD|PC|PV|PS)\d+_\d+|(A|B|AP|BP)_(ORDER|DMAX|\d+_\d+))$"
)


def in_bounds(row, ra, dec):
    lo, hi = float(row["ra_min_deg"]), float(row["ra_max_deg"])
    ra = ra % 360.0
    # Tolerance only protects decimal serialization at a sampled boundary.
    eps = 1e-8
    inside_ra = lo - eps <= ra <= hi + eps if lo <= hi else ra >= lo - eps or ra <= hi + eps
    return inside_ra and float(row["dec_min_deg"]) - eps <= dec <= float(row["dec_max_deg"]) + eps


def candidates(root, bands, coverage=None):
    result = {band: [] for band in bands}
    if coverage is None:
        for band in bands:
            result[band] = [{"relative_path": p.relative_to(root).as_posix()} for p in sorted(root.glob(f"*/{band}/*match.fits"))]
    else:
        with coverage.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            required = {"band", "relative_path", "ra_min_deg", "ra_max_deg", "dec_min_deg", "dec_max_deg"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Coverage CSV must be all_coverage.csv or a per-band coverage CSV")
            for row in reader:
                if row["band"] in result:
                    result[row["band"]].append(row)
    return result


def shifted_header(header, wcs, x0, y0, source, relative_path, position, size, partial):
    shifted = wcs.deepcopy()
    shifted.wcs.crpix -= [x0, y0]
    if shifted.sip is not None:
        sip = shifted.sip
        shifted.sip = Sip(sip.a, sip.b, sip.ap, sip.bp, sip.crpix - [x0, y0])
    result = header.copy()
    for key in list(result):
        if WCS_KEY.match(key) or key in ("S_REGION", "CHECKSUM", "DATASUM", "CUTRAD", "CUTRUNIT"):
            del result[key]
    result.update(shifted.to_header(relax=True))
    mark_header(result, source, relative_path, position, size, partial, x0, y0)
    return result


def mark_header(header, source, relative_path, position, size, partial, x0, y0):
    for key in ("CHECKSUM", "DATASUM", "S_REGION", "CUTRAD", "CUTRUNIT", "ORIGFILE", "SRCFILE"):
        header.pop(key, None)
    header["ORIGFILE"] = source.name
    header["SRCFILE"] = relative_path
    header["CUTRA"] = (float(position.ra.deg), "Requested ICRS RA [deg]")
    header["CUTDEC"] = (float(position.dec.deg), "Requested ICRS Dec [deg]")
    header["CUTSIZE"] = (size, "Requested square side length [arcsec]")
    header["CUTUNIT"] = "arcsec"
    header["CUTPART"] = (partial, "True if cutout required edge padding")
    header["CUTX0"] = (x0, "Zero-based origin in input, may be negative")
    header["CUTY0"] = (y0, "Zero-based origin in input, may be negative")
    header.add_history("cutout_source.py: pixel-aligned cutout; no reprojection or coaddition.")


def cutout_file(path, root, band, position, size, output, hdu=None, overwrite=False):
    relative_path = path.relative_to(root).as_posix()
    row = dict.fromkeys(MANIFEST_COLUMNS, "")
    row.update(
        band=band, field=path.parent.parent.relative_to(root).as_posix(),
        relative_path=relative_path, original_filename=path.name,
        ra_deg=float(position.ra.deg), dec_deg=float(position.dec.deg), size_arcsec=size,
    )
    with fits.open(path, memmap=False) as hdul:
        index = select_hdu(hdul, hdu)
        science = hdul[index]
        if not isinstance(science, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) or science.header.get("NAXIS") != 2:
            raise ValueError("Selected HDU is not a 2-D image")
        nx, ny = science.header["NAXIS1"], science.header["NAXIS2"]
        wcs = WCS(science.header, fobj=hdul)
        if not wcs.has_celestial or wcs.pixel_n_dim != 2 or wcs.world_n_dim != 2:
            raise ValueError("Selected image has no usable 2-D celestial WCS")
        if any(v is not None for v in (wcs.cpdis1, wcs.cpdis2, wcs.det2im1, wcs.det2im2)):
            raise ValueError("Lookup-table WCS is unsupported; TAN/SIP WCS is supported")
        x, y = (float(v) for v in wcs.world_to_pixel(position))
        row.update(hdu_index=index, x_original=x, y_original=y)
        if not np.isfinite([x, y]).all() or not (-0.5 <= x < nx - 0.5 and -0.5 <= y < ny - 0.5):
            row.update(status="outside_image", reason="Target is outside the actual image rectangle")
            return row
        ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
        center_valid = bool(np.isfinite(science.section[iy:iy + 1, ix:ix + 1]).all())
        if "DQ" in hdul and hdul["DQ"].shape == (ny, nx):
            # JWST DQ bit 0 is DO_NOT_USE. Other flags alone need not invalidate data.
            center_valid &= not bool(int(hdul["DQ"].section[iy:iy + 1, ix:ix + 1][0, 0]) & 1)
        row["center_valid"] = center_valid
        if not center_valid:
            row.update(status="invalid_center", reason="Non-finite SCI or DQ DO_NOT_USE at target pixel")
            return row
        # Measure local scales with the full SIP WCS. Output follows detector
        # axes; angular side lengths are approximate because scale varies.
        sx = wcs.pixel_to_world(x - 0.5, y).separation(wcs.pixel_to_world(x + 0.5, y)).arcsec
        sy = wcs.pixel_to_world(x, y - 0.5).separation(wcs.pixel_to_world(x, y + 0.5)).arcsec
        if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0:
            raise ValueError("Invalid local angular pixel scale")
        shape = (int(np.ceil(size / sy)), int(np.ceil(size / sx)))
        original, destination = overlap_slices((ny, nx), shape, (y, x), mode="partial")
        y0 = original[0].start - destination[0].start
        x0 = original[1].start - destination[1].start
        mask = np.zeros(shape, dtype=np.uint8)
        mask[destination] = 1
        fraction = float(np.mean(mask))
        partial = fraction < 1.0
        row.update(nx_cutout=shape[1], ny_cutout=shape[0], coverage_fraction=fraction)
        primary_header = hdul[0].header.copy()
        mark_header(primary_header, path, relative_path, position, size, partial, x0, y0)
        output_hdus = [fits.PrimaryHDU(header=primary_header)]
        skipped = []
        for i, image in enumerate(hdul):
            if not isinstance(image, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) or image.shape != (ny, nx):
                if i != 0:
                    skipped.append(f"{i}:{image.name}")
                continue
            if image.name == "COVERAGE":
                skipped.append(f"{i}:COVERAGE (replaced)")
                continue
            data = image.section[original]
            fill = np.nan if np.issubdtype(data.dtype, np.floating) else (1 if image.name == "DQ" else 0)
            cropped = np.full(shape, fill, dtype=data.dtype)
            cropped[destination] = data
            if i == index:
                row["sci_finite_fraction"] = float(np.mean(np.isfinite(data)) * fraction)
            # These ancillary arrays share the SCI pixel grid. Retain their
            # units/metadata, and assign the same shifted spatial WCS.
            header = shifted_header(image.header, wcs, x0, y0, path, relative_path, position, size, partial)
            if i == 0:
                output_hdus[0] = fits.PrimaryHDU(cropped, header=header)
            else:
                output_hdus.append(fits.ImageHDU(cropped, header=header))
        mask_header = shifted_header(fits.Header(), wcs, x0, y0, path, relative_path, position, size, partial)
        mask_header["BUNIT"] = "1"
        mask_header["COMMENT"] = "COVERAGE: 1=input rectangle, 0=edge padding; not a data-quality mask."
        output_hdus.append(fits.ImageHDU(mask, header=mask_header, name="COVERAGE"))
        name = f"{path.stem}_cutout_s{size:g}as.fits"
        target = output / band / row["field"] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList(output_hdus).writeto(target, overwrite=overwrite, checksum=True)
        row.update(output_path=str(target.resolve()), status="written_partial" if partial else "written", skipped_hdus=";".join(skipped))
        return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Path to cos_matches")
    parser.add_argument("--coverage", type=Path, help="Optional all_coverage.csv; otherwise scan original FITS directly")
    parser.add_argument("--ra", type=float, default=150.076969)
    parser.add_argument("--dec", type=float, default=2.360764)
    parser.add_argument("--size-arcsec", type=float, default=60.0, help="Square SIDE length, not radius (default: 60)")
    parser.add_argument("--bands", nargs="+", choices=BANDS, default=list(BANDS))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--hdu", help="Override science HDU; otherwise use index HDU or auto-select SCI/primary")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not np.isfinite([args.ra, args.dec, args.size_arcsec]).all() or not -90 <= args.dec <= 90 or args.size_arcsec <= 0:
        parser.error("RA/Dec/size must be finite, Dec in [-90,90], and size positive")
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Root directory does not exist: {root}")
    position = SkyCoord(args.ra * u.deg, args.dec * u.deg, frame="icrs")
    bands = list(dict.fromkeys(args.bands))
    try:
        entries = candidates(root, bands, args.coverage.expanduser() if args.coverage else None)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = (args.output_dir or Path(f"cutouts_ra{position.ra.deg:.6f}_dec{position.dec.deg:.6f}_s{args.size_arcsec:g}as")).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summaries = []
    # Flush each candidate's result so provenance survives interrupted runs.
    with (output / "source_files.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for band in bands:
            counts = dict(n_candidates=0, n_center_hits=0, n_written=0, n_partial=0, n_invalid_center=0, n_outside_image=0, n_errors=0)
            seen = set()
            for entry in entries[band]:
                relative = Path(entry["relative_path"])
                if relative in seen:
                    continue
                seen.add(relative)
                counts["n_candidates"] += 1
                row = dict.fromkeys(MANIFEST_COLUMNS, "")
                row.update(band=band, relative_path=str(relative), original_filename=relative.name,
                           ra_deg=float(position.ra.deg), dec_deg=float(position.dec.deg), size_arcsec=args.size_arcsec)
                try:
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("Index relative_path must be relative to root without '..'")
                    if "ra_min_deg" in entry and not in_bounds(entry, position.ra.deg, position.dec.deg):
                        continue
                    row = cutout_file(root / relative, root, band, position, args.size_arcsec, output,
                                      args.hdu or entry.get("hdu_index"), args.overwrite)
                    status = row["status"]
                    if status.startswith("written"):
                        counts["n_written"] += 1
                        counts["n_partial"] += status == "written_partial"
                        counts["n_center_hits"] += 1
                    elif status == "invalid_center":
                        counts["n_invalid_center"] += 1
                        counts["n_center_hits"] += 1
                    else:
                        counts["n_outside_image"] += 1
                except Exception as exc:
                    row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
                    counts["n_errors"] += 1
                    logging.warning("%s: %s", relative, exc)
                writer.writerow(row)
                stream.flush()
            status = "ok" if counts["n_written"] else ("invalid_center" if counts["n_invalid_center"] else "not_found")
            if counts["n_errors"]:
                status = "incomplete"
            summaries.append(dict(band=band, status=status, **counts))
            write_csv(output / "band_summary.csv", summaries, SUMMARY_COLUMNS)
            logging.info("%s: %d written (%d partial), %d invalid center, %d errors", band, counts["n_written"], counts["n_partial"], counts["n_invalid_center"], counts["n_errors"])
    logging.info("Source-file map: %s", output / "source_files.csv")
    if not any(s["n_written"] for s in summaries):
        return 1
    return 0 if all(s["status"] == "ok" for s in summaries) else 2


if __name__ == "__main__":
    raise SystemExit(main())
