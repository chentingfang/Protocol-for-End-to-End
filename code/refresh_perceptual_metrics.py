"""Use the same valid crop for every reported image-quality metric."""
from pathlib import Path
import csv,json,numpy as np,torch,lpips
from PIL import Image
from evaluate import depth_forward,restore,linear,srgb,ci
torch.set_num_threads(6)
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';RAW=ROOT/'data/raw'
if __name__=='__main__':
    run=json.loads((R/'evaluation_run.json').read_text());reg=run['regularization']
    with np.load(R/'rgb_psf_banks.npz') as archive:banks={k:archive[k] for k in archive.files}
    depths=banks['depth'];nyu=[]
    for p in sorted((RAW/'NYU').glob('*.npz')):
        q=np.load(p);im=linear(np.asarray(Image.fromarray(q['rgb']).resize((256,192)),np.float32)/255)[:,32:224]
        d=np.asarray(Image.fromarray(q['depth']).resize((256,192),resample=Image.Resampling.NEAREST))[:,32:224]
        nyu.append((p.stem,im,np.clip(d,.3,5)))
    net=lpips.LPIPS(net='squeeze',verbose=False).eval();old=np.load(R/'nyu_metrics.npz');metrics={k:old[k].copy() for k in old.files};rows=list(csv.DictReader((R/'nyu_image_metrics.csv').open()));gallery={}
    for name in metrics:
        for i,(id,im,d) in enumerate(nyu):
            ob=depth_forward(im,d,banks[name],depths,42+i);iz=int(np.argmin(abs(depths-np.median(d))));rec=restore(ob,banks[name][iz],reg)
            with torch.no_grad():
                a=torch.tensor(np.clip(srgb(im),0,1)[16:-16,16:-16].transpose(2,0,1)[None],dtype=torch.float32)*2-1
                b=torch.tensor(np.clip(srgb(rec),0,1)[16:-16,16:-16].transpose(2,0,1)[None],dtype=torch.float32)*2-1
                value=float(net(a,b))
            metrics[name][i,2]=value
            if i in [0,2,4]:
                j=[0,2,4].index(i);gallery[f'{j}_reference']=im;gallery[f'{j}_depth']=d;gallery[f'{j}_{name}_observed']=ob;gallery[f'{j}_{name}_restored']=rec
            for row in rows:
                if row['method']==name and row['image']==id:row['LPIPS']=value
        print('PERCEPTUAL CROP',name,flush=True)
    np.savez_compressed(R/'nyu_metrics.npz',**metrics);np.savez_compressed(R/'image_gallery.npz',**gallery)
    (R/'gallery_frames.json').write_text(json.dumps({str(j):nyu[i][0] for j,i in enumerate([0,2,4])},indent=2))
    with (R/'nyu_image_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=json.loads((R/'summary.json').read_text());scenes=json.loads((ROOT/'data/nyu_scenes.json').read_text());groups=np.array([scenes[i[0]] for i in nyu]);unique=np.unique(groups)
    for name in summary:
        a=metrics[name];summary[name]['LPIPS_mean']=float(a[:,2].mean());summary[name]['LPIPS_sd']=float(a[:,2].std(ddof=1))
        rr=np.random.default_rng(42);boot=[np.concatenate([a[groups==g,0] for g in rr.choice(unique,len(unique),replace=True)]).mean() for _ in range(1000)]
        summary[name]['PSNR_CI']=np.percentile(boot,[2.5,97.5]).tolist()
    (R/'summary.json').write_text(json.dumps(summary,indent=2))
    run['LPIPS_crop_px']=16;run['NYU_scene_count']=len(unique);(R/'evaluation_run.json').write_text(json.dumps(run,indent=2))
