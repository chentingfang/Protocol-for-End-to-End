"""Acquire source image pairs using byte-range requests and retain provenance."""
from pathlib import Path
import io, json, zipfile, requests, h5py, numpy as np, hashlib, time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw'; RAW.mkdir(parents=True,exist_ok=True)

class RangeFile(io.RawIOBase):
    def __init__(self,url,block=1<<20):
        self.url=url;self.block=block;self.pos=0;self.cache={};self.s=requests.Session()
        r=self.s.get(url,headers={'Range':'bytes=0-511'},timeout=60);r.raise_for_status()
        self.size=int(r.headers['Content-Range'].split('/')[-1])
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,n,w=0):
        self.pos=n if w==0 else self.pos+n if w==1 else self.size+n
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        end=min(self.size,self.pos+n);out=[]
        while self.pos<end:
            b=self.pos//self.block
            if b not in self.cache:
                a=b*self.block;z=min(self.size,a+self.block)-1
                for attempt in range(4):
                    try:
                        r=self.s.get(self.url,headers={'Range':f'bytes={a}-{z}'},timeout=90)
                        r.raise_for_status()
                        if r.status_code!=206:raise IOError('Byte-range response required')
                        self.cache[b]=r.content;break
                    except Exception:
                        if attempt==3:raise
                        time.sleep(1)
            data=self.cache[b];o=self.pos%self.block;k=min(len(data)-o,end-self.pos)
            out.append(data[o:o+k]);self.pos+=k
        return b''.join(out)
    def readinto(self,b):
        s=self.read(len(b));b[:len(s)]=s;return len(s)

def div2k(kind,ids):
    url=f'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_{kind}_HR.zip'
    f=RangeFile(url);z=zipfile.ZipFile(f)
    folder=RAW/f'DIV2K_{kind}';folder.mkdir(exist_ok=True)
    rows=[]
    for i in ids:
        name=f'DIV2K_{kind}_HR/{i:04d}.png';p=folder/f'{i:04d}.png'
        if not p.exists():p.write_bytes(z.read(name))
        rows.append(dict(dataset='DIV2K',id=f'{i:04d}',split='train' if kind=='train' else 'test',path=str(p.relative_to(ROOT)),source=url,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        print('DIV2K',kind,i,flush=True)
    return rows

def nyu(ids):
    url='https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat'
    f=RangeFile(url,1<<18)
    h=h5py.File(f,'r');print({k:(v.shape,v.chunks) for k,v in h.items() if isinstance(v,h5py.Dataset)},flush=True)
    folder=RAW/'NYU';folder.mkdir(exist_ok=True);rows=[];scenes={}
    for idx in ids:
        p=folder/f'{idx:04d}.npz'
        if not p.exists():
            rgb=np.asarray(h['images'][idx-1]).transpose(2,1,0)
            depth=np.asarray(h['depths'][idx-1]).T.astype(np.float32)
            np.savez_compressed(p,rgb=rgb,depth=depth)
            Image.fromarray(rgb).save(folder/f'{idx:04d}_rgb.png')
        ref=h['scenes'][0,idx-1];scene=''.join(chr(int(x)) for x in h[ref][:].ravel());scenes[f'{idx:04d}']=scene
        rows.append(dict(dataset='NYU',id=f'{idx:04d}',split='test',scene=scene,path=str(p.relative_to(ROOT)),source=url,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        print('NYU',idx,flush=True)
    (ROOT/'data'/'nyu_scenes.json').write_text(json.dumps(scenes,indent=2))
    return rows

if __name__=='__main__':
    spliturl='https://raw.githubusercontent.com/computational-imaging/single_spad_depth/master/data/nyu_depth_v2/splits.mat'
    # Read the canonical split distributed by the dataset authors.
    candidates=['https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2/splits.mat','https://raw.githubusercontent.com/ankurhanda/nyuv2-meta-data/master/splits.mat']
    from scipy.io import loadmat
    for u in candidates:
        try:
            r=requests.get(u,timeout=30);r.raise_for_status();d=loadmat(io.BytesIO(r.content))
            testids=d['testNdxs'].ravel().astype(int);(RAW/'splits.mat').write_bytes(r.content);break
        except Exception as e:print('Split source retry',type(e).__name__,flush=True)
    else:raise RuntimeError('Canonical split unavailable')
    np.save(RAW/'nyu_test_ids.npy',testids)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(div2k,'train',range(1,13)),pool.submit(div2k,'valid',range(801,901)),pool.submit(nyu,testids[:18])]
        rows=[]
        for f in fs:rows+=f.result()
    (ROOT/'data'/'sources.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('DONE',len(rows),flush=True)
