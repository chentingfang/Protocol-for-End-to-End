"""Evaluate image restoration, matched perturbations and component removals."""
from pathlib import Path
import csv,json,time,platform
import numpy as np
from PIL import Image
from scipy import fft,ndimage
from skimage.metrics import structural_similarity
from optics import response,phase_surface,geometry,S0,F0,H2PI
from train_prior import linear,srgb,DnCNN
import torch
torch.set_num_threads(6)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';RAW=ROOT/'data/raw'
SIZE=192;SEEDS=[42,123,2026];rng=np.random.default_rng(2026)

def loadrgb(path):
    im=Image.open(path).convert('RGB');im.thumbnail((320,256));w,h=im.size
    scale=max(SIZE/w,SIZE/h);im=im.resize((round(w*scale),round(h*scale))) if scale>1 else im
    ar=np.asarray(im,np.float32)/255;y=(ar.shape[0]-SIZE)//2;x=(ar.shape[1]-SIZE)//2
    return linear(ar[y:y+SIZE,x:x+SIZE])

def transfer(psf,shape):
    hh=np.zeros(shape);h,w=psf.shape;hh[:h,:w]=psf
    hh=np.roll(hh,(-h//2+1,-w//2+1),(0,1))
    return fft.fft2(hh)

def forward(im,psfs,seed=42):
    hs=np.stack([transfer(p,im.shape[:2]) for p in psfs],-1)
    obs=fft.ifft2(fft.fft2(im,axes=(0,1))*hs,axes=(0,1)).real
    r=np.random.default_rng(seed);obs=np.clip(obs,0,1)
    obs=(r.poisson(obs*10000)+r.normal(0,2,obs.shape))/10000
    return np.round(np.clip(obs,0,1)*4095)/4095

def restore(obs,psfs,reg=.002,mode='Wiener'):
    hs=np.stack([transfer(p,obs.shape[:2]) for p in psfs],-1)
    y=fft.fft2(obs,axes=(0,1));x=fft.ifft2(np.conj(hs)*y/(abs(hs)**2+reg),axes=(0,1)).real
    if mode=='TV-ADMM':
        rho=.03;lam=.0015
        fx=fft.fftfreq(obs.shape[1]);fy=fft.fftfreq(obs.shape[0]);den=4*np.sin(np.pi*fx)[None,:]**2+4*np.sin(np.pi*fy)[:,None]**2
        d=np.zeros(x.shape+(2,));u=np.zeros_like(d)
        for _ in range(20):
            div=(d[...,0]-u[...,0])-np.roll(d[...,0]-u[...,0],1,0)+(d[...,1]-u[...,1])-np.roll(d[...,1]-u[...,1],1,1)
            x=fft.ifft2((np.conj(hs)*y-rho*fft.fft2(div,axes=(0,1)))/(abs(hs)**2+rho*den[...,None]+1e-6),axes=(0,1)).real
            g=np.stack([np.roll(x,-1,0)-x,np.roll(x,-1,1)-x],-1);v=g+u
            d=np.maximum(1-lam/(rho*np.maximum(np.sqrt((v*v).sum(-1,keepdims=True)),1e-12)),0)*v;u+=g-d
    elif mode=='DnCNN-PnP':
        with torch.no_grad():
            xx=torch.tensor(np.clip(x,0,1).transpose(2,0,1)[None],dtype=torch.float32)
            dd=NET(xx).numpy()[0].transpose(1,2,0)
        x=.8*x+.2*dd
    return np.clip(x,0,1)

def quality(gt,out):
    a=np.clip(srgb(gt),0,1)[16:-16,16:-16];b=np.clip(srgb(out),0,1)[16:-16,16:-16]
    psnr=-10*np.log10(max(np.mean((a-b)**2),1e-12))
    ssim=structural_similarity(a,b,data_range=1,channel_axis=2)
    return float(psnr),float(ssim)

def depth_forward(im,depth,bank,depths,seed):
    # Front-to-back visibility uses blurred premultiplied alpha at eight layers.
    sel=np.linspace(0,len(depths)-1,8).round().astype(int);edges=np.r_[0,(depths[sel][1:]+depths[sel][:-1])/2,10]
    result=np.zeros_like(im);alpha_total=np.zeros(im.shape[:2])
    for j in range(7,-1,-1):
        m=((depth>=edges[j])&(depth<edges[j+1])).astype(float)
        hs=[transfer(p,im.shape[:2]) for p in bank[sel[j]]]
        alpha=fft.ifft2(fft.fft2(m)*sum(hs)/3).real.clip(0,1)
        col=np.stack([fft.ifft2(fft.fft2(im[...,c]*m)*hs[c]).real for c in range(3)],-1)
        result=col+result*(1-alpha[...,None]);alpha_total=alpha+alpha_total*(1-alpha)
    result/=np.maximum(alpha_total[...,None],.05)
    r=np.random.default_rng(seed);result=np.clip(result,0,1)
    return np.round(np.clip((r.poisson(result*10000)+r.normal(0,2,result.shape))/10000,0,1)*4095)/4095

def ci(x,seed=42):
    rr=np.random.default_rng(seed);x=np.asarray(x)
    boot=x[rr.integers(len(x),size=(1000,len(x)))].mean(1)
    return [float(x.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]

def writecsv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    start=time.time();params=json.loads((OUT/'configurations.json').read_text())
    with np.load(OUT/'rgb_psf_banks.npz') as archive:banks={k:archive[k] for k in archive.files}
    depths=banks['depth']
    NET=DnCNN().eval();NET.load_state_dict(torch.load(ROOT/'models/denoiser.pt',map_location='cpu',weights_only=True))
    tests=sorted((RAW/'DIV2K_valid').glob('*.png'));divims=[loadrgb(p) for p in tests]
    # Tune one shared decoder regularization on training images 11 and 12.
    val=[loadrgb(p) for p in sorted((RAW/'DIV2K_train').glob('*.png'))[10:12]]
    search=[]
    for reg in [.0001,.0003,.001,.003,.01,.03]:
        scores=[]
        for im in val:
            for name in ['M1','M2','M3','M4','M5']:
                for iz in [0,8,16,23]:scores.append(quality(im,restore(forward(im,banks[name][iz],5),banks[name][iz],reg))[0])
        search.append((np.mean(scores),reg))
    reg=max(search)[1];print('REG',reg,flush=True)
    rows=[];stats={};divmetrics={}
    for name in ['M1','M2','M3','M4','M5']:
        print('DIV2K EVALUATE',name,len(divims),flush=True)
        arr=np.empty((len(divims),24,2))
        for ii,im in enumerate(divims):
            for iz,z in enumerate(depths):
                ob=forward(im,banks[name][iz],801+ii);re=restore(ob,banks[name][iz],reg)
                arr[ii,iz]=quality(im,re)
                rows.append(dict(dataset='DIV2K',image=tests[ii].stem,method=name,distance_m=float(z),PSNR_dB=arr[ii,iz,0],SSIM=arr[ii,iz,1]))
        divmetrics[name]=arr;stats[name]=[ci(arr[:,i,0]) for i in range(24)]
    writecsv('div2k_image_metrics.csv',rows)
    np.savez_compressed(OUT/'div2k_metrics.npz',**divmetrics)
    (OUT/'depth_statistics.json').write_text(json.dumps(stats))
    nyupaths=sorted((RAW/'NYU').glob('*.npz'));nyu=[]
    for p in nyupaths:
        q=np.load(p);rgb=Image.fromarray(q['rgb']).resize((256,192));depth=Image.fromarray(q['depth']).resize((256,192),resample=Image.Resampling.NEAREST)
        im=linear(np.asarray(rgb,np.float32)/255)[:,32:224];d=np.asarray(depth)[:,32:224];nyu.append((p.stem,im,np.clip(d,.3,5)))
    nyumetrics={};rows=[];gallery={};decoder=np.zeros((5,3));lpipsrows=[]
    try:
        import lpips
        percept=lpips.LPIPS(net='squeeze',verbose=False).eval()
    except Exception as e:
        print('LPIPS unavailable',str(e),flush=True);percept=None
    for mi,name in enumerate(params):
        print('NYU EVALUATE',name,flush=True);vals=[]
        for ii,(id,im,d) in enumerate(nyu):
            ob=depth_forward(im,d,banks[name],depths,42+ii)
            iz=int(np.argmin(abs(depths-np.median(d))));psfs=banks[name][iz]
            rec=restore(ob,psfs,reg);ps,ss=quality(im,rec);lp=None
            if percept is not None:
                with torch.no_grad():
                    a=torch.tensor(np.clip(srgb(im),0,1)[16:-16,16:-16].transpose(2,0,1)[None],dtype=torch.float32)*2-1
                    b=torch.tensor(np.clip(srgb(rec),0,1)[16:-16,16:-16].transpose(2,0,1)[None],dtype=torch.float32)*2-1
                    lp=float(percept(a,b))
            vals.append([ps,ss,lp if lp is not None else np.nan]);rows.append(dict(dataset='NYU',image=id,method=name,PSNR_dB=ps,SSIM=ss,LPIPS=lp))
            if ii<3:
                gallery[f'{ii}_reference']=im;gallery[f'{ii}_depth']=d;gallery[f'{ii}_{name}_observed']=ob;gallery[f'{ii}_{name}_restored']=rec
            if name in ['M1','M2','M3','M4','M5']:
                for ri,mode in enumerate(['Wiener','DnCNN-PnP','TV-ADMM']):
                    decoder[mi,ri]+=quality(im,rec if ri==0 else restore(ob,psfs,reg,mode))[0]/len(nyu)
        nyumetrics[name]=np.array(vals)
    writecsv('nyu_image_metrics.csv',rows);np.savez_compressed(OUT/'nyu_metrics.npz',**nyumetrics)
    np.savez_compressed(OUT/'image_gallery.npz',**gallery);np.save(OUT/'decoder_metrics.npy',decoder)
    # Matched perturbation tests on a fixed source image and fixed decoder kernel.
    nominal={};robust={};perturbrows=[];tolerancecurves={}
    im=divims[0];z=1.;ww=[460,540,640]
    # Six error classes; decenter uses two independent coordinates.
    delta=np.zeros((1000,7));rr=np.random.default_rng(2026)
    delta[:,0]=np.clip(rr.normal(0,20,1000),-60,60)
    delta[:,1]=rr.uniform(0,3,1000);delta[:,2:4]=np.clip(rr.normal(0,5,(1000,2)),-15,15)
    delta[:,4]=rr.uniform(-.05,.05,1000);delta[:,5]=rr.uniform(-20,20,1000);delta[:,6]=rr.uniform(-.1375,.1375,1000)
    for name in ['M1','M2','M3','M4','M5','A5']:
        par=params[name];ker=np.stack([response(par,z,w,n=128)[0] for w in ww]);ob=forward(im,ker,42);nominal[name]=quality(im,restore(ob,ker,reg))[0]
        vals=[]
        for j,dd in enumerate(delta):
            pp=np.stack([response(par,z,w,n=128,delta=dd)[0] for w in ww]);ps=quality(im,restore(forward(im,pp,42),ker,reg))[0];vals.append(ps)
            perturbrows.append(dict(method=name,draw=j,PSNR_dB=ps,loss_dB=nominal[name]-ps,etch_nm=dd[0],sidewall_deg=dd[1],decenter_x_um=dd[2],decenter_y_um=dd[3],tilt_deg=dd[4],sensor_um=dd[5],surface_um=dd[6]))
            if j%250==0:print('PERTURB',name,j,flush=True)
        robust[name]=vals
    for j,(lo,hi) in enumerate([(-60,60),(0,3),(-15,15),(-.05,.05),(-20,20),(-.1375,.1375)]):
        xx=np.linspace(lo,hi,21);cur=[]
        for name in ['A5','M5']:
            ker=np.stack([response(params[name],1,w,n=128)[0] for w in ww]);base=quality(im,restore(forward(im,ker,42),ker,reg))[0];yy=[]
            for v in xx:
                dd=np.zeros(7);dd[[0,1,2,4,5,6][j]]=v
                pp=np.stack([response(params[name],1,w,n=128,delta=dd)[0] for w in ww]);yy.append(base-quality(im,restore(forward(im,pp,42),ker,reg))[0])
            cur.append(yy)
        tolerancecurves[str(j)]=dict(x=xx.tolist(),expectation=cur[0],cvar=cur[1])
    writecsv('perturbation_metrics.csv',perturbrows)
    (OUT/'robustness.json').write_text(json.dumps(dict(nominal=nominal,psnr=robust,sensitivity=tolerancecurves)))
    summary={}
    for name in ['M1','M2','M3','M4','M5']:
        a=nyumetrics[name];ok=(divmetrics[name][:,:,0].mean(0)>=28)&(divmetrics[name][:,:,1].mean(0)>=.85)
        best=(0.,None,None);s=None
        for i,v in enumerate(np.r_[ok,False]):
            if v and s is None:s=i
            if not v and s is not None:
                end=i-1;span=depths[end]-depths[s]
                if span>=best[0]:best=(float(span),float(depths[s]),float(depths[end]))
                s=None
        tail=np.sort(robust[name])[:100].mean()
        summary[name]=dict(PSNR_mean=float(a[:,0].mean()),PSNR_sd=float(a[:,0].std(ddof=1)),PSNR_CI=ci(a[:,0])[1:],SSIM_mean=float(a[:,1].mean()),SSIM_sd=float(a[:,1].std(ddof=1)),LPIPS_mean=float(a[:,2].mean()),LPIPS_sd=float(a[:,2].std(ddof=1)),DOF_span_m=best[0],DOF_near_m=best[1],DOF_far_m=best[2],decoder_drop_dB=float(max(0,decoder[int(name[1])-1,0]-decoder[int(name[1])-1,1:].min())),tail_loss_dB=float(nominal[name]-tail))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'evaluation_run.json').write_text(json.dumps(dict(seconds=time.time()-start,DIV2K_test_images=len(divims),NYU_test_frames=len(nyu),restorer='shared regularized Wiener',regularization=reg,nyu_layers=8,metric_crop_px=16,primary_seed=42,LPIPS='SqueezeNet' if percept else None,python=platform.python_version()),indent=2))
    print('EVALUATION DONE',time.time()-start,flush=True)
