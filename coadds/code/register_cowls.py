#!/usr/bin/env python3
"""Infer a WCS-free COWLS cutout orientation by image similarity registration.

Interpolated products here are registration diagnostics, not scientific coadds.
The inferred output WCS can be used to drizzle native exposures only once.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.visualization import ImageNormalize, AsinhStretch


def mapping(shape, params, parity=1):
    """Reference -> north-up source pixels; theta is output +y PA east of north."""
    angle,cx,cy,k=params
    y,x=np.indices(shape,dtype=float)
    u=parity*(x-(shape[1]-1)/2)
    v=y-(shape[0]-1)/2
    t=np.deg2rad(angle)
    return cy+k*(np.sin(t)*u+np.cos(t)*v),cx+k*(np.cos(t)*u-np.sin(t)*v)


def solve(source,reference,center,scale,parity,exclude_core=True):
    # Use surrounding galaxies to break the central lens's approximate 180-deg symmetry.
    y,x=np.indices(reference.shape)
    radius=np.hypot(x-(reference.shape[1]-1)/2,y-(reference.shape[0]-1)/2)
    good=np.isfinite(reference)&(x>5)&(x<reference.shape[1]-6)&(y>5)&(y<reference.shape[0]-6)
    if exclude_core:
        good &=radius>15
    sampling=np.s_[::2,::2]
    good=good[sampling]
    bg=float(np.nanmedian(reference))
    transformed=np.arcsinh((gaussian_filter(reference-bg,.7))/.02)[sampling][good]
    transformed-=transformed.mean()
    transformed/=np.linalg.norm(transformed)
    prepared=gaussian_filter(np.nan_to_num(source-np.nanmedian(source)),.7)
    def objective(params):
        yy,xx=mapping(reference.shape,params,parity)
        candidate=map_coordinates(prepared,[yy[sampling][good],xx[sampling][good]],order=1,mode='constant',cval=0,prefilter=False)
        candidate=np.arcsinh(candidate/.02)
        candidate-=candidate.mean()
        norm=np.linalg.norm(candidate)
        return 1-float(candidate@transformed/norm) if norm>0 else 2.
    trials=[]
    for angle in np.arange(-180,180,3):
        p=[angle,center[0],center[1],scale]
        trials.append((objective(p),p))
    seeds=[]
    for score,p in sorted(trials,key=lambda z:z[0]):
        if all(abs((p[0]-q[0]+180)%360-180)>20 for q in seeds):
            seeds.append(p)
        if len(seeds)==4:break
    refined=[]
    for p in seeds:
        bounds=[(p[0]-12,p[0]+12),(center[0]-12,center[0]+12),(center[1]-12,center[1]+12),(scale*.97,scale*1.03)]
        opt=minimize(objective,p,method='Powell',bounds=bounds,options=dict(xtol=1e-6,ftol=1e-10,maxiter=180))
        refined.append(opt)
    best=min(refined,key=lambda o:o.fun)
    # Compare the fit with the stated reference scale fixed.
    fixed=minimize(lambda p:objective([*p,scale]),best.x[:3],method='Powell',
                   bounds=[(best.x[0]-3,best.x[0]+3),(center[0]-12,center[0]+12),(center[1]-12,center[1]+12)],
                   options=dict(xtol=1e-6,ftol=1e-10,maxiter=120))
    return dict(parity=parity,free_scale_params=best.x.tolist(),free_scale_correlation=1-float(best.fun),
                fixed_scale_params=[*fixed.x.tolist(),scale],fixed_scale_correlation=1-float(fixed.fun),
                optimizer_success=bool(best.success))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('coadds/F277W/F277W_coadd.fits'))
    parser.add_argument('--reference',type=Path,default=Path('../COSJ100018+022138/F277W/data.fits'))
    parser.add_argument('--output',type=Path,default=Path('alignment/COWLS_F277W'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with fits.open(args.source) as h:
        source=np.asarray(h['SCI'].data,dtype=float)
        source_wcs=WCS(h['SCI'].header)
        source_scale=float(h[0].header['PIXSCALE'])
    reference=np.asarray(fits.getdata(args.reference),dtype=float)
    center=source_wcs.world_to_pixel_values(150.076969,2.360764)
    scale=.06/source_scale
    solutions=[]
    for parity in [1,-1]:
        sol=solve(source,reference,center,scale,parity)
        solutions.append(sol)
        print(json.dumps(sol),flush=True)
    best=max(solutions,key=lambda r:r['fixed_scale_correlation'])
    angle,cx,cy,k=best['fixed_scale_params']
    yy,xx=mapping(reference.shape,best['fixed_scale_params'],best['parity'])
    aligned=map_coordinates(np.nan_to_num(source),[yy,xx],order=3,mode='constant',cval=np.nan)
    # Robust photometric comparison; brightness scaling is a nuisance parameter.
    y,x=np.indices(reference.shape)
    radius=np.hypot(x-(reference.shape[1]-1)/2,y-(reference.shape[0]-1)/2)
    valid=np.isfinite(aligned)&np.isfinite(reference)&(radius<95)
    regression=minimize(lambda p:np.mean(np.sqrt(1+((p[0]*aligned[valid]+p[1]-reference[valid])/.01)**2)-1),
                        [1.,0.],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-10))
    amplitude,background=regression.x
    display_model=amplitude*aligned+background
    ra,dec=source_wcs.pixel_to_world_values(cx,cy)
    out_wcs=WCS(naxis=2)
    out_wcs.wcs.ctype=['RA---TAN','DEC--TAN']
    out_wcs.wcs.cunit=['deg','deg']
    out_wcs.wcs.crval=[float(ra),float(dec)]
    out_wcs.wcs.crpix=[(reference.shape[1]+1)/2,(reference.shape[0]+1)/2]
    t=np.deg2rad(angle);s=.06/3600
    out_wcs.wcs.cd=np.array([[-s*np.cos(t)*best['parity'],s*np.sin(t)],
                              [s*np.sin(t)*best['parity'],s*np.cos(t)]])
    out_wcs.wcs.radesys='ICRS'
    out_wcs.array_shape=reference.shape
    header=out_wcs.to_header()
    header['PIXSCALE']=.06
    header['YPA']=(float(angle%360),'Image-inferred +y axis PA east of north [deg]')
    header['WCSINFER']=(True,'WCS inferred from image registration, not COWLS metadata')
    fits.writeto(args.output/'cowls_inferred_grid.fits',np.zeros(reference.shape,dtype='uint8'),header,overwrite=True)
    header['DIAGONLY']=True
    header['HISTORY']='Interpolated from existing coadd for alignment inspection only.'
    fits.HDUList([fits.PrimaryHDU(aligned,header),fits.ImageHDU(reference,name='COWLS'),
                  fits.ImageHDU(reference-display_model,name='RESIDUAL')]).writeto(args.output/'registration_preview.fits',overwrite=True)
    report=dict(reference=str(args.reference.resolve()),source=str(args.source.resolve()),
                convention='source_x=cx+k*(parity*cos(theta)*u-sin(theta)*v); source_y=cy+k*(parity*sin(theta)*u+cos(theta)*v)',
                reference_shape=list(reference.shape),assumed_reference_scale_arcsec=.06,
                source_scale_arcsec=source_scale,reference_y_pa_deg=float(angle%360),
                image_content_rotation_ccw_deg=float((-angle+180)%360-180),
                parity=best['parity'],source_pixel_of_reference_center_xy=[float(cx),float(cy)],
                reference_center_radec=[float(ra),float(dec)],
                fitted_reference_scale_arcsec=float(best['free_scale_params'][3]*source_scale),
                field_correlation=best['fixed_scale_correlation'],
                all_solutions=solutions,photometric_scale=float(amplitude),photometric_offset=float(background),
                caution='Relative image registration; COWLS has no independently verified WCS. Interpolated preview is not a new science coadd.')
    (args.output/'registration.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    norm=ImageNormalize(vmin=-.008,vmax=.6,stretch=AsinhStretch(.03))
    axes[0].imshow(reference,origin='lower',cmap='gray_r',norm=norm)
    axes[1].imshow(display_model,origin='lower',cmap='gray_r',norm=norm)
    axes[0].set_title('COWLS reference | 0.06 arcsec/pixel')
    axes[1].set_title('Our coadd mapped to inferred COWLS grid')
    axes[2].imshow(reference,origin='lower',cmap='gray_r',norm=norm)
    smooth=gaussian_filter(aligned,.8)
    axes[2].contour(smooth,levels=[.025,.08,.25,1.],colors=['cyan','deepskyblue','orange','red'],linewidths=.8)
    axes[2].set_title('Our contours over COWLS')
    for ax in axes:ax.set(xlabel='Reference x (pixel)',ylabel='Reference y (pixel)')
    fig.savefig(args.output/'registration_overlay.png',dpi=170)
    plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
