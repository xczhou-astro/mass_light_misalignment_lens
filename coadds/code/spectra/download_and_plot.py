"""Retrieve delivered MAST/DJA spectra and make diagnostic plots for 8690."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
import requests
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from astropy.io import fits

OUT = Path(__file__).resolve().parent
CACHE = Path('/Users/xczhou/.codex/visualizations/2026/11/26/01a2189d-b32f-7922-be68-e0997fb8643b/nirspec_8690/aperture')
Z = 1.5348012
MODES = [('prism-clear','clear-prism','PRISM / CLEAR','#226e9c'),
         ('g235h-f170lp','f170lp-g235h','G235H / F170LP','#b65b18'),
         ('g395h-f290lp','f290lp-g395h','G395H / F290LP','#7655a2')]
jobs = []
for dja_mode,mast_mode,title,color in MODES:
    fn = f'gto-wide-cos02-v4_{dja_mode}_1214_8690.spec.fits'
    jobs.append(('DJA',fn,'https://s3.amazonaws.com/msaexp-nirspec/extractions/gto-wide-cos02-v4/'+fn))
    for kind in ['x1d','s2d']:
        fn = f'jw01214-o002_s000008690_nirspec_{mast_mode}_{kind}.fits'
        jobs.append(('MAST',fn,'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+fn))

def download(job):
    provider,fn,url = job
    dest=OUT/provider/fn
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        if (CACHE/fn).exists():
            shutil.copy2(CACHE/fn,dest)
        else:
            response=requests.get(url,timeout=45)
            response.raise_for_status()
            partial=dest.with_suffix('.fits.part')
            partial.write_bytes(response.content)
            with fits.open(partial) as hdus:
                hdus.verify('exception')
            partial.rename(dest)
    with fits.open(dest) as hdus:
        hdus.verify('exception')
    result=dict(provider=provider,filename=fn,url=url,bytes=dest.stat().st_size,
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    print(f'{provider}: {fn} ({result["bytes"]:,} bytes)',flush=True)
    return result

with ThreadPoolExecutor(max_workers=3) as pool:
    downloads=list(pool.map(download,jobs))
shutil.copy2(CACHE/'jw01214002001_01_msa.fits',OUT/'MAST'/'jw01214002001_01_msa.fits')

spectra=[]
for dja_mode,mast_mode,title,color in MODES:
    path=OUT/'DJA'/f'gto-wide-cos02-v4_{dja_mode}_1214_8690.spec.fits'
    with fits.open(path) as hdus:
        table=hdus['SPEC1D'].data
        assert hdus['SPEC1D'].columns['wave'].unit=='um'
        assert hdus['SPEC1D'].columns['flux'].unit=='uJy'
        w,f,e,n=[np.array(table[c],dtype=float) for c in ['wave','flux','err','npix']]
        sci=np.array(hdus['SCI'].data,dtype=float)
        weight=np.array(hdus['WHT'].data,dtype=float)
        profile=np.array(hdus['PROFILE'].data,dtype=float)
        hdr=hdus['SCI'].header.copy()
    valid=np.isfinite(w)&np.isfinite(f)&np.isfinite(e)&(e>0)&(n>0)
    spectra.append(dict(title=title,color=color,w=w,f=f,e=e,valid=valid,
                        sci=sci,weight=weight,profile=profile,header=hdr))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.labelsize':11,
                     'axes.titlesize':12,'pdf.fonttype':42,'svg.fonttype':'none'})

# Approximate vacuum wavelengths; these are guides, not identified detections.
lines=[('[O II]',.37285),('4000 A break',.4000),('[O III]',.500824),
       ('H alpha',.656461),('[S III] 9069',.90686),('[S III] 9531',.95311),
       ('He I',1.08333),('Pa beta',1.28216),('Pa alpha',1.87561)]

def weighted_bins(s,width):
    """Bin contiguous valid pixels only, preserving detector and data gaps."""
    valid=s['valid']
    sections=np.split(np.flatnonzero(valid),np.flatnonzero(np.diff(np.flatnonzero(valid))>1)+1)
    wave=[];flux=[];err=[]
    for section in sections:
        for start in range(0,len(section),width):
            idx=section[start:start+width]
            if not len(idx):continue
            ivar=1/s['e'][idx]**2
            wave.append(np.average(s['w'][idx],weights=ivar))
            flux.append(np.average(s['f'][idx],weights=ivar))
            err.append(1/np.sqrt(ivar.sum()))
        wave.append(np.nan);flux.append(np.nan);err.append(np.nan)
    return np.array(wave),np.array(flux),np.array(err)

fig,axes=plt.subplots(3,1,figsize=(14,11))
fig.subplots_adjust(left=.075,right=.98,top=.88,bottom=.08,hspace=.48)
for j,(ax,s) in enumerate(zip(axes,spectra)):
    w,f,e,valid=s['w'],s['f'],s['e'],s['valid']
    raw=np.where(valid,f,np.nan)
    ax.plot(w,raw,color='#afb7c0',alpha=.65,lw=.55,label='Native pixels' if j else 'Delivered spectrum')
    bw,bf,be=weighted_bins(s,1 if j==0 else 8)
    ax.fill_between(bw,bf-be,bf+be,color=s['color'],alpha=.20,lw=0,label='1 sigma uncertainty')
    ax.plot(bw,bf,color=s['color'],lw=1 if j else .9,label='8-pixel inverse-variance bins' if j else 'Native pixels')
    finite_flux=f[valid]
    lo,hi=np.nanpercentile(finite_flux,[1,99.5])
    span=max(hi-lo,1)
    ax.set_ylim(min(0,lo-.15*span),hi+.48*span)
    ax.set_xlim(w.min(),w.max())
    ax.axhline(0,color='#8893a2',lw=.7)
    ax.grid(color='#e5e9ee',lw=.6)
    for label,rest in lines:
        obs=rest*(1+Z)
        if not w.min()<=obs<=w.max():continue
        if j==0 and label=='[S III] 9069':continue
        ax.axvline(obs,color='#b5474b',lw=.7,ls=(0,(3,3)),alpha=.7)
        label_x=obs
        ha='center'
        if (obs-w.min())/(w.max()-w.min())<.025:label_x=w.min()+.012*(w.max()-w.min());ha='left'
        ax.text(label_x,.98,label,transform=ax.get_xaxis_transform(),rotation=90,
                ha=ha,va='top',fontsize=8,color='#9a3b43')
    valid_wave=w[valid]
    ax.set_title(f"{s['title']}  |  {valid_wave.min():.3f}–{valid_wave.max():.3f} microns",loc='left',fontweight='bold')
    ax.set_xlabel('Observed wavelength [micron]')
    ax.set_ylabel('Flux density [microJy]')
    ax.legend(loc='upper right',fontsize=8,framealpha=.95)
fig.suptitle('Source 8690: delivered NIRSpec 1D spectra',fontsize=20,y=.972)
fig.text(.5,.931,'PRISM, G235H and G395H  |  Program 1214, observation 002  |  DJA v4.4',ha='center',color='#526173',fontsize=11)
fig.text(.5,.904,'Dashed lines: expected positions at z = 1.5348; component attribution has not been verified.',ha='center',color='#9a3b43',fontsize=10)
fig.text(.075,.025,'High-resolution binning is for display only. FITS files retain native pixels; gaps are masked. Fluxes shown as delivered.',fontsize=9,color='#526173')
for ext in ['png','pdf']:
    fig.savefig(OUT/f'8690_spectra_1d.{ext}',dpi=180,facecolor='white')
plt.close(fig)

fig,axes=plt.subplots(3,1,figsize=(14,8.5))
fig.subplots_adjust(left=.085,right=.91,top=.86,bottom=.1,hspace=.68)
stats=[]
for ax,s in zip(axes,spectra):
    w=s['w'];sci=s['sci'];weight=s['weight'];profile=s['profile'];hdr=s['header']
    edges=np.r_[w[0]-(w[1]-w[0])/2,(w[:-1]+w[1:])/2,w[-1]+(w[-1]-w[-2])/2]
    scale=hdr['YPIXSCL'];trace=hdr['YTRACE']
    yedge=(np.arange(sci.shape[0]+1)-.5-trace)*scale
    data=np.ma.masked_where(~np.isfinite(sci)|(weight<=0),sci)
    vals=data.compressed()
    vmin,vmax=np.percentile(vals,[2,99])
    vmax=max(vmax,abs(vmin)*.7,.01)
    norm=AsinhNorm(linear_width=max(vmax/8,.01),vmin=-vmax*.6,vmax=vmax)
    mesh=ax.pcolormesh(edges,yedge,data,cmap='RdBu_r',norm=norm,rasterized=True)
    ax.axhline(0,color='#2c9e48',lw=.8,ls='--',label='Nominal target trace')
    ax.set_xlim(w.min(),w.max());ax.set_ylim(-1.5,1.5)
    ax.set_ylabel('Along-slit offset [arcsec]')
    ax.set_xlabel('Observed wavelength [micron]')
    ax.set_title(s['title'],loc='left',fontweight='bold')
    cax=fig.add_axes([.925,ax.get_position().y0,.012,ax.get_position().height])
    cb=fig.colorbar(mesh,cax=cax)
    cb.set_ticks([-vmax*.5,0,vmax*.5,vmax])
    cb.set_ticklabels([f'{t:.2g}' for t in [-vmax*.5,0,vmax*.5,vmax]])
    cb.ax.tick_params(labelsize=8)
    cb.set_label('microJy / pixel',fontsize=8)
    stats.append(dict(mode=s['title'],wave_unit='micron',flux_unit='microJy',native_pixels=len(w),
                      valid_pixels=int(s['valid'].sum()),spatial_scale_arcsec=scale,trace_row=trace,
                      image_unit=hdr.get('BUNIT')))
fig.suptitle('Source 8690: delivered NIRSpec 2D spectra',fontsize=20,y=.967)
fig.text(.5,.912,'Green dashed line: nominal target trace  |  Color stretch is independent for each grating',ha='center',color='#526173')
fig.text(.085,.031,'Along-slit coordinate is not celestial north. Signed off-trace structure may include nod-subtraction residuals.',fontsize=9,color='#526173')
for ext in ['png','pdf']:
    fig.savefig(OUT/f'8690_spectra_2d.{ext}',dpi=180,facecolor='white')
plt.close(fig)

manifest=dict(source_id=8690,program=1214,observation=2,source_ra_deg=150.07694848054405,
              source_dec_deg=2.3607568198401894,reference_redshift=Z,
              redshift_component_attribution='not verified',downloaded='2026-11-26',
              catalogue_url='https://zenodo.org/records/15472354',files=downloads,
              plot_data='DJA v4.4 delivered SPEC1D, SCI, WHT; no component separation or recalibration',
              plot_statistics=stats)
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('PLOTS:',OUT/'8690_spectra_1d.png',OUT/'8690_spectra_2d.png',flush=True)
