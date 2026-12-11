"""Scalar pupil model with dispersive lens and quantized surface relief.

Coordinates are in mm, phase in radians. The lens is represented by its
thickness-dependent optical path. Propagation uses the focal Fresnel transform.
The physical surface separation is recorded but is not ray traced in this model.
"""
import numpy as np
from scipy import fft, ndimage
from functools import lru_cache

def index(wavelength,material='silica'):
    w=np.asarray(wavelength)/1000
    if material=='bk7':
        b=[1.03961212,.231792344,1.01046945];c=[.00600069867,.0200179144,103.560653]
    else:
        b=[.6961663,.4079426,.8974794];c=np.square([.0684043,.1162414,9.896161])
    return np.sqrt(1+sum(bb*w*w/(w*w-cc) for bb,cc in zip(b,c)))

R0=6.22
F0=R0/(index(550,'bk7')-1)
S0=1/(1/F0-1/1000)
H2PI=.00055/(index(550)-1)
TERMS=[(i,j) for d in range(3,8) for i in range(d+1) for j in [d-i]]

@lru_cache(maxsize=5)
def geometry(n):
    v=(np.arange(n)+.5)/n*2-1;x,y=np.meshgrid(v,v);r2=x*x+y*y;mask=r2<=1
    basis=np.stack([r2**k for k in range(1,7)]+[x**i*y**j for i,j in TERMS])
    mean=basis[:,mask].mean(1);std=basis[:,mask].std(1)
    basis=(basis-mean[:,None,None])/std[:,None,None]
    return x,y,r2,mask,basis

@lru_cache(maxsize=1)
def initial_coeff():
    x,y,r2,m,b=geometry(256);r=3*np.sqrt(r2)
    sag=R0-np.sqrt(np.maximum(R0*R0-r*r,1e-8))
    opd=-(index(550,'bk7')-1)*sag+np.sqrt(S0*S0+r*r)-S0+np.sqrt(1000**2+r*r)-1000
    target=-2*np.pi/.00055*opd
    return np.linalg.lstsq(b[:6,m].T,target[m]-target[m].mean(),rcond=None)[0]

def phase_surface(params,n=512):
    x,y,r2,m,b=geometry(n);p=np.asarray(params['coef']);a=params.get('mix',.5)
    init=initial_coeff();phase=np.einsum('i,ijk->jk',init,b[:6])
    if params['kind']=='refractive':phase[:]=0
    elif params['kind']=='cubic':phase=params.get('strength',25)*(x**3+y**3)
    elif params['kind']=='radial':phase+=np.einsum('i,ijk->jk',p[:6],b[:6])
    else:phase+=a*np.einsum('i,ijk->jk',p[:6],b[:6])+(1-a)*np.einsum('i,ijk->jk',p[6:],b[6:])
    height=np.remainder(phase,2*np.pi)/(2*np.pi)*H2PI
    quant=np.floor(height/H2PI*16+.5)%16*H2PI/16
    return phase,height,quant,m

def response(params,z=1.,w=550.,field=(0.,0.),n=512,pad=2,size=97,mode='quantized',delta=None,focus_shift=0.):
    x,y,r2,m,b=geometry(n);r=3*np.sqrt(r2);r4=r2*r2
    phase,height,quant,_=phase_surface(params,n)
    h=height if mode=='continuous' else quant
    delta=np.zeros(7) if delta is None else np.asarray(delta)
    if np.any(delta[2:4]):h=ndimage.shift(h,(delta[3]/1000/(6/n),delta[2]/1000/(6/n)),order=1,mode='nearest')
    if delta[1]>0:
        smooth=ndimage.gaussian_filter(h,max(.01,delta[1]*.18))
        h=.8*h+.2*smooth
    h=h*(1+delta[0]/(H2PI*1e6))
    R=R0*(1+params.get('curvature',0));s=S0+(focus_shift+delta[5])/1000
    sag=R-np.sqrt(np.maximum(R*R-r*r,1e-8))
    opd=-(index(w,'bk7')-1)*sag+np.sqrt((z*1000)**2+r*r)-z*1000+np.sqrt(s*s+r*r)-s
    fx,fy=field
    # Low-order field dependence is an explicit pupil aberration approximation.
    opd+=.00012*(fx*x+fy*y)*r2+.00008*(fx*fx-fy*fy)*(x*x-y*y)
    opd+=delta[6]/1000*(2*r2-1)/2
    # Tilt is represented by its leading astigmatic pupil term after recentering.
    opd+=delta[4]*.0005*(x*x-y*y)
    phi=2*np.pi/(w*1e-6)*(opd+(index(w)-1)*h)
    if mode=='design':phi=2*np.pi/(w*1e-6)*opd+phase*.00055/(w*1e-6)
    if params['kind']=='refractive':phi=2*np.pi/(w*1e-6)*opd
    pupil=m*np.exp(1j*phi);N=n*pad
    amp=fft.fftshift(fft.fft2(pupil,s=(N,N)))
    intensity=np.abs(amp)**2;energy=intensity.sum()/(N*N)/m.sum()
    intensity/=intensity.sum()
    dx=w*1e-6*s/(6*pad)
    vv=(np.arange(size)-size//2)*.003;xx,yy=np.meshgrid(vv,vv)
    psf=np.zeros((size,size))
    for oy in [-1/3,0,1/3]:
        for ox in [-1/3,0,1/3]:
            psf+=ndimage.map_coordinates(intensity,[(yy+oy*.003)/dx+N//2,(xx+ox*.003)/dx+N//2],order=1,mode='constant')/9*(.003/dx)**2
    captured=psf.sum();psf/=max(captured,1e-20)
    otf=np.abs(fft.fftshift(fft.fft2(fft.ifftshift(intensity))))
    otf/=otf[N//2,N//2]
    freq=np.linspace(0,166.6666667,121);df=1/(N*dx)
    # Average horizontal and vertical directional MTF.
    a=ndimage.map_coordinates(otf,[np.full_like(freq,N//2),N//2+freq/df],order=1)
    bb=ndimage.map_coordinates(otf,[N//2+freq/df,np.full_like(freq,N//2)],order=1)
    return psf,(a+bb)/2,dict(energy=float(energy),captured=float(captured),dx_mm=float(dx))
