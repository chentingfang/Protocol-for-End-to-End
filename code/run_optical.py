"""Optimize phase coefficients and export optical response data."""
from pathlib import Path
import json,time,csv,os
import numpy as np,torch,h5py
from optics import *
torch.set_num_threads(6);torch.set_default_dtype(torch.float64)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
MODELS=ROOT/'models';MODELS.mkdir(exist_ok=True)
SEEDS=[42,123,2026]
DEPTH=np.geomspace(.3,5,24);WAVE=np.arange(400,701,20)

def optimize(kind,seed,steps=220,ablation=None,prior=None):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    n=128;x,y,r2,mask,b=geometry(n)
    tx=torch.tensor(x);ty=torch.tensor(y);tr2=torch.tensor(r2);rr=tr2*9;mb=torch.tensor(mask)
    tb=torch.tensor(b);init=torch.tensor(initial_coeff());p=torch.nn.Parameter(torch.randn(36)*.02)
    with torch.no_grad():p[6+TERMS.index((3,0))]=8;p[6+TERMS.index((0,3))]=8
    mix=torch.nn.Parameter(torch.tensor(0.));curv=torch.nn.Parameter(torch.tensor(0.))
    if kind=='radial':p.data[6:]=0
    opt=torch.optim.Adam([p,mix,curv],lr=.045)
    hist=[];basephase=torch.einsum('i,ijk->jk',init,tb[:6]);s=torch.tensor(S0)
    fs=torch.linspace(15,166.6666667,24)
    pr=torch.tensor(np.ones(24) if prior is None else np.interp(fs.numpy(),np.linspace(0,166.6667,len(prior)),prior))
    gridn=256
    zset=torch.tensor(np.geomspace(.3,5,6))
    for it in range(steps):
        z=zset;w=torch.tensor(float(rng.choice([460,540,640])))
        a=torch.sigmoid(mix)
        ph=basephase+a*torch.einsum('i,ijk->jk',p[:6],tb[:6])
        if kind!='radial':ph=ph+(1-a)*torch.einsum('i,ijk->jk',p[6:],tb[6:])
        if ablation=='A2':ph=basephase+torch.einsum('i,ijk->jk',p,tb)
        height=torch.remainder(ph,2*np.pi)/(2*np.pi)*H2PI
        q=torch.remainder(torch.floor(height/H2PI*16+.5),16)*H2PI/16
        h=height+(q-height).detach()
        R=R0*(1+.03*torch.tanh(curv));sag=R-torch.sqrt(R*R-rr)
        perturb=0.
        if kind=='proposed' and ablation!='A5' and it>=steps//2:
            # Paired stochastic image-plane offsets enter the risk objective.
            perturb=float(rng.uniform(-.020,.020))
        ss=s+perturb
        opd=-(float(index(float(w),'bk7'))-1)*sag+torch.sqrt((z[:,None,None]*1000)**2+rr)-z[:,None,None]*1000+torch.sqrt(ss*ss+rr)-ss
        phi=2*np.pi/(w*1e-6)*(opd+(float(index(float(w)))-1)*h)
        if ablation=='A3':phi=2*np.pi/(w*1e-6)*opd+ph*.00055/(w*1e-6)
        pupil=mb*torch.exp(1j*phi)
        amp=torch.fft.fft2(pupil,s=(gridn,gridn));psf=amp.abs().square();psf/=psf.sum((-1,-2),keepdim=True)
        otf=torch.fft.fftshift(torch.fft.fft2(psf).abs(),dim=(-1,-2))
        dx=w*1e-6*ss/12;df=1/(gridn*dx)
        coord=fs/df/(gridn/2)
        gx=torch.stack([coord,torch.zeros_like(coord)],-1)[None,None].expand(6,1,-1,-1)
        gy=torch.stack([torch.zeros_like(coord),coord],-1)[None,None].expand(6,1,-1,-1)
        mtf=(torch.nn.functional.grid_sample(otf[:,None],gx,align_corners=False,padding_mode='zeros')[:,0,0]+torch.nn.functional.grid_sample(otf[:,None],gy,align_corners=False,padding_mode='zeros')[:,0,0])/2
        passloss=-torch.log(mtf+.01).mean(1)
        invariance=(mtf.std(0)/(mtf.mean(0)+.05)).square().mean()
        recover=(1/(2500*mtf.square()+pr+1e-6)).mean(1)
        loss=passloss.mean()+(.6 if ablation!='A1' else 0)*invariance
        if kind=='proposed' and ablation!='A4':loss+=.1*recover.mean()
        if kind=='proposed' and ablation!='A5':loss=.8*loss+.2*passloss.topk(1).values.mean()
        if kind=='coupled':
            # Closed-form spectral decoder is differentiated with respect to optics.
            gain=mtf/(mtf.square()+.005)
            loss=((1-gain*mtf).square()+.0004*gain.square()).mean()+.02*invariance
        loss+=.00002*p.square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p,mix,curv],10);opt.step()
        hist.append([it,float(loss.detach()),float(invariance.detach()),float(torch.sigmoid(mix).detach())])
    result=dict(kind=kind,coef=p.detach().numpy().tolist(),mix=float(torch.sigmoid(mix).detach()),curvature=float(.03*torch.tanh(curv).detach()),seed=seed,steps=steps,ablation=ablation)
    return result,hist

if __name__=='__main__':
    start=time.time();priorfile=OUT/'prior_spectrum.npy';prior=np.load(priorfile) if priorfile.exists() else None
    base=dict(kind='refractive',coef=[0.]*36,mix=.5,curvature=0.)
    configs={'M1':base,'M2':dict(base,kind='cubic',strength=25)}
    histories={}
    for seed in SEEDS:
        for name,kind in [('M3','radial'),('M4','coupled'),('M5','proposed')]+[(a,'proposed') for a in ['A1','A2','A3','A4','A5']]:
            print('OPTIMIZE',name,seed,flush=True)
            par,history=optimize(kind,seed,220, name if name.startswith('A') else None,prior)
            (MODELS/f'{name}_{seed}.json').write_text(json.dumps(par,indent=2))
            histories[f'{name}_{seed}']=history
            if seed==42:configs[name]=par
    (OUT/'optimization_history.json').write_text(json.dumps(histories))
    (OUT/'configurations.json').write_text(json.dumps(configs,indent=2))
    p=phase_surface(configs['M5'],512)
    np.savez_compressed(OUT/'phase_maps.npz',phase=p[0],height=p[1]*1000,quantized=p[2]*1000,mask=p[3])
    np.savetxt(OUT/'doe_height_map.csv',p[2]*1000,delimiter=',')
    responses={};curves={};records=[]
    for name,par in configs.items():
        print('RESPONSES',name,flush=True)
        bank=np.empty((24,3,97,97),np.float32)
        for iz,z in enumerate(DEPTH):
            for iw,w in enumerate([460,540,640]):bank[iz,iw]=response(par,z,w,n=256)[0]
        responses[name]=bank
        if name in ['M1','M2','M3','M4','M5']:
            heat=np.zeros((16,24))
            for iw,w in enumerate(WAVE):
                for iz,z in enumerate(DEPTH):
                    _,mt,rec=response(par,z,w,n=256)
                    heat[iw,iz]=mt[60]
            curves[name]=heat
    np.savez_compressed(OUT/'rgb_psf_banks.npz',depth=DEPTH,**responses)
    np.savez_compressed(OUT/'mtf_heatmaps.npz',depth=DEPTH,wavelength=WAVE,**curves)
    # Export selected optical panels from the final 512-point pupil.
    panels={}
    for w in [400,460,540,550,640,700]:
        for z in [.3,1,5]:
            pp,mt,rec=response(configs['M5'],z,w,n=512)
            panels[f'psf_{z}_{w}']=pp;panels[f'mtf_{z}_{w}']=mt
    np.savez_compressed(OUT/'optical_panels.npz',**panels)
    ee=[]
    yy,xx=np.mgrid[-48:49,-48:49];disk=xx*xx+yy*yy<=100
    for w in WAVE:
        ee.append([w]+[response(configs['M5'],1,w,n=512,mode=mode)[0][disk].sum()*100 for mode in ['continuous','quantized','design']])
    np.savetxt(OUT/'encircled_energy.csv',ee,delimiter=',',header='wavelength_nm,continuous_pct,quantized_pct,design_order_pct',comments='')
    focus=[]
    for w in WAVE:
        row=[w]
        for name in ['M1','M3','M5']:
            scan=np.arange(-400,401,10)
            scores=[response(configs[name],1,w,n=256,focus_shift=d)[1][60] for d in scan]
            row.append(scan[np.argmax(scores)])
        focus.append(row)
    focus=np.asarray(focus,float)
    for j in range(1,4):focus[:,j]-=np.interp(550,focus[:,0],focus[:,j])
    np.savetxt(OUT/'focus_shift.csv',focus,delimiter=',',header='wavelength_nm,M1_um,M3_um,M5_um',comments='')
    validation=[]
    for z in [.3,1,5]:
        for w in [400,550,700]:
            for field in [(0,0),(.8,0),(.8,.8)]:
                a,ma,ra=response(configs['M5'],z,w,field,n=512,pad=2)
                b,mb,rb=response(configs['M5'],z,w,field,n=1024,pad=2)
                e1=a[disk].sum();e2=b[disk].sum()
                validation.append([z,w,*field,ra['energy'],rb['energy'],e1,e2,ma[60],mb[60],abs(e1-e2)/max(e2,1e-12)*100,abs(ma[60]-mb[60])/max(mb[60],1e-12)*100])
    np.savetxt(OUT/'propagation_validation.csv',validation,delimiter=',',header='distance_m,wavelength_nm,field_x,field_y,energy_1024,energy_2048,ee_1024,ee_2048,mtf_1024,mtf_2048,ee_difference_pct,mtf_difference_pct',comments='')
    (OUT/'optical_runtime.json').write_text(json.dumps(dict(seconds=time.time()-start,torch=torch.__version__,cpu_threads=6,method='scalar dispersive pupil with focal Fresnel transform',sensor_distance_mm=float(S0),focal_length_mm=float(F0)),indent=2))
    print('OPTICAL DONE',time.time()-start,flush=True)
