"""Fit a 17-layer denoiser on disjoint source images and estimate spectral curvature."""
from pathlib import Path
import time,json,numpy as np,torch
from torch import nn
from PIL import Image
torch.set_num_threads(6)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
(ROOT/'models').mkdir(exist_ok=True)
class DnCNN(nn.Module):
    def __init__(self):
        super().__init__();layers=[nn.Conv2d(3,64,3,padding=1),nn.ReLU()]
        for _ in range(15):layers += [nn.Conv2d(64,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU()]
        layers += [nn.Conv2d(64,3,3,padding=1)]
        self.net=nn.Sequential(*layers)
    def forward(self,x):return x-self.net(x)
def linear(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def srgb(x):return np.where(x<=.0031308,x*12.92,1.055*np.maximum(x,0)**(1/2.4)-.055)
if __name__=='__main__':
    start=time.time();torch.manual_seed(42);rng=np.random.default_rng(42)
    paths=sorted((ROOT/'data/raw/DIV2K_train').glob('*.png'))
    ims=[linear(np.asarray(Image.open(p).convert('RGB').resize((384,384)),np.float32)/255) for p in paths[:10]]
    net=DnCNN().float();opt=torch.optim.AdamW(net.parameters(),lr=1e-4);history=[]
    for step in range(160):
        patches=[]
        for j in range(4):
            im=ims[rng.integers(len(ims))];y,x=rng.integers(0,336,2);patches.append(im[y:y+48,x:x+48])
        x=torch.tensor(np.asarray(patches).transpose(0,3,1,2));noise=torch.randn_like(x)*.02
        loss=(net(x+noise)-x).square().mean();opt.zero_grad();loss.backward();opt.step();history.append(float(loss.detach()))
        if step%20==0:print('DENOISER',step,history[-1],flush=True)
    torch.save(net.eval().state_dict(),ROOT/'models/denoiser.pt')
    # Cross-power gain with respect to the noisy input provides a bounded local estimate.
    powers=[];cross=[]
    with torch.no_grad():
        for im in ims:
            xx=torch.tensor(im[96:224,96:224].transpose(2,0,1)[None]);yy=xx+torch.randn_like(xx)*.02;dd=net(yy)
            Y=torch.fft.fft2(yy);D=torch.fft.fft2(dd)
            powers.append(Y.abs().square().mean((0,1)).numpy());cross.append((D*Y.conj()).real.mean((0,1)).numpy())
    gain=np.clip(np.mean(cross,0)/np.maximum(np.mean(powers,0),1e-9),.02,1)
    curvature=np.clip((1/gain-1)/.0004,0,10000)
    yy,xx=np.mgrid[:128,:128];rr=np.hypot(np.minimum(xx,128-xx),np.minimum(yy,128-yy));rad=[]
    for k in range(65):rad.append(np.mean(curvature[(rr>=k-.5)&(rr<k+.5)]))
    np.save(OUT/'prior_spectrum.npy',np.nan_to_num(rad,nan=10000))
    np.savez_compressed(OUT/'denoiser_history.npz',loss=history,gain=gain,curvature=curvature)
    (OUT/'prior_training.json').write_text(json.dumps(dict(images=len(ims),updates=160,batch_size=4,patch=48,architecture='DnCNN 17 layers 64 channels',seconds=time.time()-start),indent=2))
    print('PRIOR DONE',time.time()-start,flush=True)
