#!/usr/bin/env python3
"""Express a calibrated coadd in reference equivalent electrons, not raw counts.

A single global factor preserves the coadd morphology and pixel S/N:
    K = sum_i(t_i * gain_ref / PHOTMJSR_i)
    T_ref = sum_i(t_i), P_ref = T_ref / sum_i(t_i / PHOTMJSR_i)
    I_equiv = K * I_MJy/sr.
This is a declared reference-unit convention. It is NOT the sum of detected
electrons: input weighting, coverage, flat correction and drizzle are retained.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table


def reference_calibration(coadd_path,input_root,gain):
    if not np.isfinite(gain) or gain<=0:
        raise ValueError('gain must be positive and finite')
    rows=[]
    with fits.open(coadd_path) as h:
        if h[0].header.get('FILTER')!='F277W':
            raise ValueError('This gain configuration is for F277W only')
        for row in h['INPUTS'].data:
            path=Path(input_root)/row['cutout_path']
            with fits.open(path) as f:
                phot=float(f['SCI'].header['PHOTMJSR'])
                time=float(f[0].header['EFFEXPTM'])
                if not np.isfinite([phot,time]).all() or min(phot,time)<=0:
                    raise ValueError(f'Invalid photometry or time: {path}')
                if not np.isclose(time,float(row['exptime_s']),rtol=1e-7):
                    raise ValueError('Input time differs from coadd provenance')
                rows.append(dict(cutout_path=str(row['cutout_path']),detector=f[0].header['DETECTOR'],
                                 exptime_s=time,photmjsr=phot,gain_ref=gain,response=time*gain/phot))
        total=sum(r['exptime_s'] for r in rows)
        if not np.isclose(total,h[0].header['EFFEXPTM'],rtol=1e-7):
            raise ValueError('Summed time differs from coadd header')
    factor=sum(r['response'] for r in rows)
    return dict(gain_ref=gain,reference_exptime_s=total,
                photometric_reference=total/sum(r['exptime_s']/r['photmjsr'] for r in rows),
                conversion_electron_per_mjysr=factor,inputs=rows,
                definition='K=sum(t_i*gain_ref/PHOTMJSR_i); a global reference equivalent-electron unit',
                actual_detected_counts=False,poisson_variance_equals_signal=False,
                noise_recomputed=False,noise_covariance_corrected=False)


def annotate(header,cal,limits):
    header['EQUIV']=(True,'Equivalent electrons; not raw counts')
    header['ORIGUNIT']='MJy/sr'
    header['ECONV']=(cal['conversion_electron_per_mjysr'],'Global electron/(MJy/sr) reference conversion')
    header['GAINREF']=(cal['gain_ref'],'Assumed mean input gain [electron/DN]')
    header['PHOTREF']=(cal['photometric_reference'],'Reference PHOTMJSR=Tref/sum(t_i/P_i)')
    header['EXPTIME']=(cal['reference_exptime_s'],'Nominal summed input time [s]; not noise teff')
    header['TREF']=(cal['reference_exptime_s'],'Reference exposure for equivalent electrons [s]')
    header['EXPMIN']=(limits[0],'Minimum positive local coverage time [s]')
    header['EXPMAX']=(limits[1],'Maximum local coverage time [s]')
    header['POISSIMP']=(False,'Variance is not equal to SCI')
    header['COVAR']=(False,'Pixel covariance not represented by ERR')
    header.add_history('Global reference-unit conversion; flat correction and coadd weights retained.')
    header.add_history('SCI and sigma multiplied by ECONV; variances by ECONV squared.')
    header.add_history('Inverse variances and drizzle WEIGHT divided by ECONV squared.')
    header.add_history('EXPTIME/TREF are reference durations, not Poisson-effective exposure times.')
    header.add_history('Use propagated ERR; do not replace it with sqrt(SCI).')


def convert_fits(source,destination,cal,limits):
    """Scale arrays by their declared units; masks, timing and context stay intact."""
    factor=cal['conversion_electron_per_mjysr']
    with fits.open(source,memmap=False) as old:
        if old[0].header.get('EQUIV',False):
            raise ValueError('Refusing to convert an already converted product')
        result=fits.HDUList([h.copy() for h in old])
    for h in result:
        for key in ['CHECKSUM','DATASUM']:
            if key in h.header:del h.header[key]
        annotate(h.header,cal,limits)
        unit=h.header.get('BUNIT','')
        conversions={'MJy/sr':(factor,'electron'),'(MJy/sr)^2':(factor**2,'electron2'),
                     '(MJy/sr)^-2':(factor**-2,'electron-2')}
        if unit in conversions:
            multiplier,newunit=conversions[unit]
            if h.data is None:raise ValueError('Declared array unit without array')
            h.data=np.asarray(h.data,dtype=np.float64)*multiplier
            h.header['BUNIT']=newunit
        elif 'MJy' in unit:
            raise ValueError(f'Unrecognized calibrated unit {unit}')
        if h.name=='INPUTS':
            table=Table(h.data)
            lookup={r['cutout_path']:r for r in cal['inputs']}
            table['PHOTMJSR']=[lookup[str(p)]['photmjsr'] for p in table['cutout_path']]
            table['GAIN_REF']=cal['gain_ref']
            table['E_RESPONSE']=[lookup[str(p)]['response'] for p in table['cutout_path']]
            new=fits.BinTableHDU(table,header=h.header,name='INPUTS')
            result[result.index_of('INPUTS')]=new
    if result[0].data is None and 'SCI' in result:
        result[0].header['BUNIT']='electron'
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    result.writeto(destination,overwrite=False,checksum=True)
    result.close()


def coverage_limits(path):
    with fits.open(path) as h:
        a=h['EXPMAP'].data
        good=np.isfinite(a)&(a>0)
        return [float(a[good].min()),float(a[good].max())]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coadd',type=Path,default=Path('coadds/F277W_COWLS_pa19p978_scale0p063/F277W_coadd.fits'))
    p.add_argument('--input-root',type=Path,default=Path('source_cutouts'))
    p.add_argument('--cutout-dir',type=Path,default=Path('modelling_inputs/F277W_COWLS_pa19p978_41px'))
    p.add_argument('--output',type=Path)
    p.add_argument('--gain',type=float,default=1.82)
    args=p.parse_args()
    out=args.output or args.coadd.parent/'electrons'
    if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
    cal=reference_calibration(args.coadd,args.input_root,args.gain)
    full=out/'F277W_coadd_electrons.fits'
    convert_fits(args.coadd,full,cal,coverage_limits(args.coadd))
    cutout=out/'cutout_41px'
    limits=coverage_limits(args.cutout_dir/'image.fits')
    names=['image.fits','noise.fits','noise_poisson.fits','noise_gaussian.fits','mask.fits','variance_components.fits']
    for name in names:convert_fits(args.cutout_dir/name,cutout/name,cal,limits)
    dataset=json.loads((args.cutout_dir/'dataset.json').read_text())
    if 'psf' in dataset:dataset.pop('psf')
    dataset['input_fits']=str(full.resolve())
    dataset['units']='electron (reference equivalent counts)'
    dataset['files']={name:str((cutout/name).resolve()) for name in names}
    dataset['electron_conversion']=cal
    dataset['reference_exptime_s']=cal['reference_exptime_s']
    for name in ['total_sigma_range','total_sigma_median','poisson_sigma_median','gaussian_sigma_median']:
        if name in dataset:dataset[name]=(np.asarray(dataset[name])*cal['conversion_electron_per_mjysr']).tolist()
    dataset['modelling_usage']='Use image.fits with noise.fits in equivalent electrons; EXPTIME is nominal/reference, not a replacement for the propagated sigma map.'
    (cutout/'dataset.json').write_text(json.dumps(dataset,indent=2)+'\n')
    cal['source_coadd']=str(args.coadd.resolve())
    cal['output_coadd']=str(full.resolve())
    cal['output_cutout_directory']=str(cutout.resolve())
    (out/'conversion.json').write_text(json.dumps(cal,indent=2)+'\n')
    from prepare_lens_cutout import make_preview
    make_preview(fits.getdata(cutout/'image.fits'),fits.getdata(cutout/'noise.fits'),
                 fits.getdata(cutout/'noise_poisson.fits'),fits.getdata(cutout/'noise_gaussian.fits'),
                 .063,cutout/'preview_electrons.png',dataset.get('y_axis_pa_deg',0),unit_label='Equivalent electrons')
    print(json.dumps({k:v for k,v in cal.items() if k!='inputs'},indent=2))


if __name__=='__main__':main()
