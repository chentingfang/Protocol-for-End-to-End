"""Create five multipanel figures and three table plates from saved results."""
from pathlib import Path
import json,csv,textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,Normalize
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,PathPatch,Rectangle
from matplotlib.path import Path as MPath
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import NullFormatter
from PIL import Image
from optics import geometry,initial_coeff,H2PI,F0,S0

ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';F=ROOT/'figures';T=ROOT/'tables';Q=ROOT/'qa'
for p in [F,T,Q]:p.mkdir(exist_ok=True)
COLORS=['#6D7885','#387CB4','#D59C32','#8D68AB','#158C82']
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.linewidth':.8,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.8,'xtick.direction':'out','ytick.direction':'out'})
config=json.loads((R/'configurations.json').read_text());gallery=np.load(R/'image_gallery.npz');ph=np.load(R/'phase_maps.npz');pan=np.load(R/'optical_panels.npz');heats=np.load(R/'mtf_heatmaps.npz');depth=heats['depth'];wave=heats['wavelength'];summary=json.loads((R/'summary.json').read_text());rob=json.loads((R/'robustness.json').read_text());run=json.loads((R/'evaluation_run.json').read_text())

def save(fig,name,folder=F):
    for ext in ['pdf','svg','png']:fig.savefig(folder/f'{name}.{ext}',dpi=600 if ext=='png' else 300,bbox_inches='tight',pad_inches=.10)
    fig.savefig(Q/f'{name}_preview.png',dpi=130,bbox_inches='tight',pad_inches=.1)
    plt.close(fig);print('EXPORTED',name,flush=True)
def clean(ax):ax.set_xticks([]);ax.set_yticks([]);[s.set_visible(False) for s in ax.spines.values()]
def tag(fig,x,y,letter,title):
    fig.text(x,y,f'({letter})',fontweight='bold',fontsize=13,va='top');fig.text(x+.034,y-.001,title,fontsize=12,va='top')
def box(ax,xy,w,h,text,color='#EEF5F8',edge='#A6B7C3',size=10):
    p=FancyBboxPatch(xy,w,h,boxstyle='round,pad=0.012,rounding_size=0.018',fc=color,ec=edge,lw=.85);ax.add_patch(p)
    ax.text(xy[0]+w/2,xy[1]+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.35)
def arrow(ax,start,end,color='#536877',style='-',rad=0):
    p=FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=12,lw=1.3,color=color,linestyle=style,connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0);ax.add_patch(p)
def rgb(im):
    return np.clip(np.where(im<=.0031308,im*12.92,1.055*np.maximum(im,0)**(1/2.4)-.055),0,1)
def psfax(ax,arr,title=None,scale=False):
    im=ax.imshow(arr,cmap='magma',norm=LogNorm(1e-6,.15),extent=[-145.5,145.5,-145.5,145.5],origin='lower',interpolation='nearest')
    ax.set_xlim(-90,90);ax.set_ylim(-90,90);clean(ax)
    if title:ax.set_title(title,pad=6)
    if scale:
        ax.plot([25,75],[-73,-73],color='white',lw=2);ax.text(50,-64,'50 µm',color='white',ha='center',fontsize=8)
    return im

def figure1():
    fig=plt.figure(figsize=(13.2,9.5));gs=fig.add_gridspec(2,2,left=.055,right=.98,top=.94,bottom=.045,height_ratios=[1,1.03],hspace=.34,wspace=.19)
    ax=fig.add_subplot(gs[0,:]);ax.set_xlim(-1,19);ax.set_ylim(-4,4.5);ax.axis('off');tag(fig,.03,.99,'A','Refractive–diffractive optical architecture')
    ax.plot([-1,18.2],[0,0],color='#B7C1C8',lw=.7,ls=(0,(5,4)))
    yy=np.linspace(-3,3,120);back=7-(6.22-np.sqrt(6.22**2-yy**2))
    verts=[(5,-3),(5,3)]+list(zip(back[::-1],yy[::-1]))+[(5,-3)]
    ax.add_patch(PathPatch(MPath(verts),fc='#D8E9F5',ec='#2B5877',lw=1.3,zorder=5,alpha=.85))
    ax.add_patch(Rectangle((8.44,-3),.12,6,fc='#ACD7D1',ec='#177A73',lw=1.2,zorder=6))
    for i in range(17):ax.plot([8.57,8.66],[-2.8+i*.34,-2.8+i*.34],color='#177A73',lw=.7,zorder=7)
    sensor=5+S0;ax.add_patch(Rectangle((sensor,-2.5),.18,5,fc='#4E5C6C',zorder=6))
    for col,offset in zip(['#387CB4','#D59C32','#158C82'],[-.24,0,.24]):
        for h in [-2.6,-1.3,1.3,2.6]:
            ax.plot([-.3,5],[offset,h],color=col,lw=.9,alpha=.75,zorder=2)
            ax.plot([5,7,8.5,sensor],[h,h*.94,h*.79,offset*.55],color=col,lw=.9,alpha=.85,zorder=2)
    ax.text(0,3.5,'Object distances\n0.3–5.0 m',ha='center',va='center')
    ax.text(6.0,3.65,'N-BK7 lens',ha='center');ax.text(8.5,3.15,'16-level DOE',ha='center');ax.text(sensor,3.2,'Image sensor',ha='center')
    ax.text(6,-3.65,'Plano-convex\n2.0 mm thickness',ha='center',va='center',fontsize=9)
    ax.text(sensor,-3.65,'3.0 µm pixel pitch\n1024 × 1024 target',ha='center',va='center',fontsize=9)
    ax.annotate('',(3.8,3),(3.8,-3),arrowprops={'arrowstyle':'<->','lw':.9,'color':'#526575'})
    ax.text(3.45,0,'6.0 mm aperture',rotation=90,ha='center',va='center',fontsize=9,bbox=dict(fc='white',ec='none',pad=1))
    ax.annotate('',(8.5,-2.8),(7,-2.8),arrowprops={'arrowstyle':'<->','lw':.85,'shrinkA':0,'shrinkB':0})
    ax.text(7.75,-3.22,'1.5 mm',ha='center',fontsize=9)
    ax.text(12.2,2.75,'Nominal f = 12 mm   |   F/2.0',ha='center',fontsize=10,color='#243F53')
    ax=fig.add_subplot(gs[1,0]);ax.set_xlim(0,1);ax.set_ylim(-.04,1.03);ax.axis('off');tag(fig,.03,.50,'B','Public data and image formation')
    ax.imshow(rgb(gallery['0_reference']),extent=[.04,.23,.75,.98]);ax.imshow(gallery['0_depth'],cmap='viridis',vmin=.3,vmax=5,extent=[.27,.46,.75,.98])
    ax.text(.25,.70,'NYU RGB + aligned depth',ha='center',fontsize=9)
    p=sorted((ROOT/'data/raw/DIV2K_valid').glob('*.png'))[0];ax.imshow(Image.open(p),extent=[.67,.89,.75,.98]);ax.text(.78,.70,'DIV2K RGB',ha='center',fontsize=9);ax.set_aspect('auto')
    box(ax,(.04,.46),.39,.13,'Depth-layer composition');box(ax,(.57,.46),.39,.13,'Linear-light reference')
    arrow(ax,(.25,.67),(.25,.61));arrow(ax,(.77,.67),(.77,.61))
    box(ax,(.04,.22),.92,.13,'Dispersive pupil → DOE phase → PSF convolution')
    arrow(ax,(.25,.44),(.25,.37));arrow(ax,(.77,.44),(.77,.37))
    box(ax,(.04,0),.92,.12,'Poisson counts + read noise + 12-bit quantization',color='#F3F4F6')
    arrow(ax,(.5,.20),(.5,.14))
    ax=fig.add_subplot(gs[1,1]);ax.set_xlim(0,1);ax.set_ylim(-.04,1.03);ax.axis('off');tag(fig,.535,.50,'C','Independent optical and decoder objectives')
    box(ax,(.04,.78),.40,.17,'Optical parameters\nPhase + mix + curvature',color='#E8F4F1');box(ax,(.59,.78),.37,.17,'Frozen DnCNN\nSpectral prior')
    box(ax,(.04,.48),.92,.17,'MTF consistency + passband protection\n+ recoverability + CVaR tail risk',color='#E8F4F1')
    arrow(ax,(.24,.76),(.24,.67),'#158C82');arrow(ax,(.77,.76),(.77,.67),'#158C82')
    ax.add_patch(FancyArrowPatch((.04,.54),(.04,.85),connectionstyle='arc3,rad=-.55',arrowstyle='-|>',mutation_scale=12,lw=1.2,color='#158C82',linestyle=(0,(4,3)),clip_on=False))
    box(ax,(.04,.23),.92,.12,'Fixed optical response → image restoration',color='#EEF1F8');arrow(ax,(.5,.46),(.5,.37))
    box(ax,(.04,0),.92,.12,'Phase relief     PSF / MTF     Restored images',color='#F3F4F6');arrow(ax,(.5,.21),(.5,.14))
    save(fig,'Figure_1_Workflow')

def figure2():
    fig=plt.figure(figsize=(13.2,9.0));g=fig.add_gridspec(2,2,left=.06,right=.96,top=.91,bottom=.08,hspace=.47,wspace=.32,width_ratios=[1.15,1])
    tag(fig,.02,.98,'A','Dual-basis phase construction');tag(fig,.545,.98,'B','Continuous and quantized surface relief')
    sub=g[0,0].subgridspec(1,3,wspace=.10);x,y,r2,m,b=geometry(512);par=config['M5'];co=np.asarray(par['coef']);a=par['mix']
    radial=np.einsum('i,ijk->jk',initial_coeff()+a*co[:6],b[:6]);edof=(1-a)*np.einsum('i,ijk->jk',co[6:],b[6:])
    axes=[]
    for j,(ar,ttl) in enumerate(zip([radial,edof,ph['phase']],['Achromatic','Extended DOF','Combined'])):
        ax=fig.add_subplot(sub[0,j]);axes.append(ax);im=ax.imshow(np.where(m,np.angle(np.exp(1j*ar)),np.nan),cmap='twilight',vmin=-np.pi,vmax=np.pi,extent=[-1,1,-1,1],origin='lower');ax.set_title(ttl,fontsize=10);ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1] if j==0 else []);ax.set_xlabel('Normalized x');
        if j==0:ax.set_ylabel('Normalized y')
    c=fig.colorbar(im,ax=axes,location='bottom',fraction=.055,pad=.24,shrink=.75,ticks=[-np.pi,0,np.pi]);c.ax.set_xticklabels(['−π','0','π']);c.set_label('Wrapped phase (rad)',fontsize=9)
    ax=fig.add_subplot(g[0,1]);vv=(np.arange(512)+.5)/512*6-3
    ax.plot(vv,ph['height'][256],color='#616E7A',lw=1.1,label='Continuous');ax.step(vv,ph['quantized'][256],where='mid',color=COLORS[-1],lw=1.05,label='16 levels')
    ax.set(xlabel='Pupil position (mm)',ylabel='Relief height (µm)',xlim=(-3,3),ylim=(-.03,H2PI*1000*1.08));ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=9);ax.text(.04,.85,f'Level increment = {H2PI*1000/16:.3f} µm',transform=ax.transAxes,fontsize=9,bbox=dict(fc='white',ec='none',pad=2))
    inset=ax.inset_axes([.38,.28,.26,.25]);inset.plot(vv,ph['height'][256],color='#616E7A',lw=.9);inset.step(vv,ph['quantized'][256],where='mid',color=COLORS[-1],lw=1.1);inset.set_xlim(0,.65);inset.set_ylim(.99,1.22);inset.set_xticks([0,.6]);inset.set_yticks([1,1.2]);inset.tick_params(labelsize=7);inset.set_title('Central detail',fontsize=8,pad=3)
    tag(fig,.02,.47,'C','Wavelength-dependent intensity');tag(fig,.545,.47,'D','Energy concentration across the spectrum')
    sub=g[1,0].subgridspec(1,3,wspace=.10);axes=[]
    for j,w in enumerate([400,550,700]):
        ax=fig.add_subplot(sub[0,j]);axes.append(ax);im=psfax(ax,pan[f'psf_1_{w}'],f'{w} nm',j==2)
    c=fig.colorbar(im,ax=axes,location='bottom',fraction=.055,pad=.18,shrink=.75);c.set_label('Normalized intensity',fontsize=9)
    ax=fig.add_subplot(g[1,1]);ee=np.genfromtxt(R/'encircled_energy.csv',delimiter=',',names=True)
    for i,(key,label,col) in enumerate(zip(ee.dtype.names[1:],['Continuous relief','16-level relief','Design-order model'],['#647786',COLORS[-1],COLORS[3]])):
        ax.plot(ee['wavelength_nm'],ee[key],'-o' if i else '--',ms=3,color=col,label=label,markevery=2)
    ax.set(xlabel='Wavelength (nm)',ylabel='Encircled energy (%)',xlim=(400,700));ax.legend(frameon=False,loc='best',fontsize=9);ax.text(.04,.06,'Radius = 30 µm (10 sensor pixels)',transform=ax.transAxes,fontsize=9)
    save(fig,'Figure_2_Phase_and_Propagation')

def figure3():
    fig=plt.figure(figsize=(13.2,11.0));g=fig.add_gridspec(2,2,left=.07,right=.96,top=.93,bottom=.07,hspace=.35,wspace=.35,height_ratios=[1.25,1])
    tag(fig,.025,.985,'A','Depth–wavelength PSF response');tag(fig,.545,.985,'B','MTF at 83.33 lp/mm')
    sub=g[0,0].subgridspec(3,3,wspace=.06,hspace=.11);axes=[]
    for i,z in enumerate([.3,1,5]):
        for j,w in enumerate([460,540,640]):
            ax=fig.add_subplot(sub[i,j]);axes.append(ax);im=psfax(ax,pan[f'psf_{z}_{w}'],f'{w} nm' if i==0 else None,scale=(i==2 and j==2))
            if j==0:ax.text(-.08,.5,f'{z:.1f} m',rotation=90,transform=ax.transAxes,ha='right',va='center',fontsize=10)
    c=fig.colorbar(im,ax=axes,location='bottom',fraction=.025,pad=.045,shrink=.7);c.set_label('Normalized intensity',fontsize=9)
    sub=g[0,1].subgridspec(2,1,hspace=.40);axes=[];vmax=max(heats['M2'].max(),heats['M5'].max())
    for j,name in enumerate(['M2','M5']):
        ax=fig.add_subplot(sub[j]);axes.append(ax);im=ax.pcolormesh(depth,wave,heats[name],shading='nearest',cmap='viridis',vmin=0,vmax=vmax,rasterized=True);ax.set_xscale('log');ax.set_xticks([.3,.5,1,2,5],labels=['0.3','0.5','1','2','5']);ax.set_ylabel('Wavelength (nm)');ax.set_title('M2  Cubic phase' if j==0 else 'M5  Prior + CVaR',loc='left',fontsize=10);ax.set_xlabel('Object distance (m)' if j==1 else '')
    for axis in axes:axis.xaxis.set_minor_formatter(NullFormatter())
    c=fig.colorbar(im,ax=axes,fraction=.04,pad=.035);c.set_label('MTF')
    tag(fig,.025,.435,'C','Spatial frequency response at 550 nm');tag(fig,.545,.435,'D','Best-focus position relative to 550 nm')
    ax=fig.add_subplot(g[1,0]);freq=np.linspace(0,166.6666667,121)
    for z,c in zip([.3,1,5],[COLORS[1],COLORS[2],COLORS[-1]]):ax.plot(freq,pan[f'mtf_{z}_550'],color=c,label=f'{z:.1f} m')
    ax.axvline(83.333,color='#7A8791',ls='--',lw=1);ax.text(86,.88,'83.33 lp/mm',fontsize=9,color='#566571')
    ax.set(xlabel='Spatial frequency (lp/mm)',ylabel='MTF',xlim=(0,166.67),ylim=(0,1));ax.legend(frameon=False)
    ax=fig.add_subplot(g[1,1]);fs=np.genfromtxt(R/'focus_shift.csv',delimiter=',',names=True)
    for key,lab,c in zip(fs.dtype.names[1:],['M1  Refractive','M3  Radial DOE','M5  Prior + CVaR'],[COLORS[0],COLORS[2],COLORS[-1]]):ax.plot(fs['wavelength_nm'],fs[key],'-o',ms=3,label=lab,color=c)
    ax.axhline(0,color='#B7C0C7',lw=.8);ax.set(xlabel='Wavelength (nm)',ylabel='Longitudinal focus shift (µm)',xlim=(400,700));ax.legend(frameon=False,fontsize=9)
    save(fig,'Figure_3_PSF_and_MTF')

def figure4():
    ids=json.loads((R/'gallery_frames.json').read_text())
    fig=plt.figure(figsize=(13.2,14.6));outer=fig.add_gridspec(3,1,left=.055,right=.965,top=.96,bottom=.055,height_ratios=[.85,2.7,1],hspace=.20)
    tag(fig,.02,.99,'A','Public RGB-D frame and optical observation')
    gg=outer[0].subgridspec(1,3,wspace=.10)
    for j,(key,title) in enumerate([('0_reference','NYU RGB reference'),('0_depth','Aligned depth'),('0_M5_observed','M5 optical observation')]):
        ax=fig.add_subplot(gg[j]);clean(ax);ax.set_title(title,fontsize=11)
        if j==1:
            im=ax.imshow(gallery[key],cmap='viridis',vmin=.3,vmax=5);c=fig.colorbar(im,ax=ax,fraction=.04,pad=.02);c.set_label('Depth (m)',fontsize=9)
        else:ax.imshow(rgb(gallery[key]))
    tag(fig,.02,.795,'B','Matched image regions across phase designs')
    gg=outer[1].subgridspec(6,5,height_ratios=[1,.40,1,.40,1,.40],hspace=.08,wspace=.035)
    for i in range(3):
        for j,(suffix,title) in enumerate([('reference','Reference'),('M5_observed','Observed'),('M2_restored','M2  Cubic'),('M4_restored','M4  Spectral E2E'),('M5_restored','M5  Prior + CVaR')]):
            ar=rgb(gallery[f'{i}_{suffix}']);ax=fig.add_subplot(gg[2*i,j]);ax.imshow(ar);clean(ax)
            if i==0:ax.set_title(title,fontsize=10,pad=7)
            if j==0:ax.text(-.045,.5,f'NYU {ids[str(i)]}',rotation=90,transform=ax.transAxes,ha='right',va='center',fontsize=9)
            x0,y0=60,60;ww,hh=72,40;ax.add_patch(Rectangle((x0,y0),ww,hh,fill=False,ec='white',lw=1))
            ax=fig.add_subplot(gg[2*i+1,j]);ax.imshow(ar[y0:y0+hh,x0:x0+ww]);clean(ax)
    tag(fig,.02,.28,'C',f'Depth-dependent restoration on {run["DIV2K_test_images"]} DIV2K images')
    ax=fig.add_subplot(outer[2]);stats=json.loads((R/'depth_statistics.json').read_text())
    for j,name in enumerate(['M1','M2','M3','M4','M5']):
        a=np.asarray(stats[name]);ax.plot(depth,a[:,0],color=COLORS[j],ls=['-','--','-.','-','-'][j],lw=2.5 if j==4 else 1.7,label={'M1':'M1  Refractive','M2':'M2  Cubic','M3':'M3  Radial DOE','M4':'M4  Spectral E2E','M5':'M5  Prior + CVaR'}[name]);ax.fill_between(depth,a[:,1],a[:,2],color=COLORS[j],alpha=.12,lw=0)
    ax.axhline(28,color='#8B969F',lw=.9,ls='--');ax.text(.32,28.25,'28 dB threshold',fontsize=8,color='#5C6872');ax.set_xscale('log');ax.set_xticks([.3,.5,1,2,5],labels=['0.3','0.5','1','2','5']);ax.xaxis.set_minor_formatter(NullFormatter());ax.set(xlabel='Object distance (m)',ylabel='PSNR (dB)',xlim=(.3,5));ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,.82),fontsize=9)
    ax.text(.99,.92,'Shading: 95% image bootstrap CI',transform=ax.transAxes,va='top',ha='right',fontsize=9)
    save(fig,'Figure_4_Image_Restoration')

def figure5():
    fig=plt.figure(figsize=(13.2,11));g=fig.add_gridspec(2,2,left=.09,right=.96,top=.92,bottom=.075,hspace=.45,wspace=.36,height_ratios=[.85,1.45])
    tag(fig,.025,.985,'A','Paired component-removal analysis');tag(fig,.545,.985,'B','Joint tolerance distribution')
    ax=fig.add_subplot(g[0,0]);metrics=np.load(R/'nyu_metrics.npz');labels=['Full','w/o Invariance','w/o Dual basis','w/o Full propagation','w/o Deep prior','w/o CVaR'];mean=[];err=[]
    scenes=json.loads((ROOT/'data/nyu_scenes.json').read_text());groups=np.array([scenes[p.stem] for p in sorted((ROOT/'data/raw/NYU').glob('*.npz'))]);unique=np.unique(groups)
    for name in ['M5','A1','A2','A3','A4','A5']:
        d=metrics[name][:,0]-metrics['M5'][:,0];rr=np.random.default_rng(42)
        b=[np.concatenate([d[groups==u] for u in rr.choice(unique,len(unique),replace=True)]).mean() for _ in range(1000)]
        q=np.percentile(b,[2.5,97.5]);mean.append(d.mean());err.append([max(0,d.mean()-q[0]),max(0,q[1]-d.mean())])
    y=np.arange(6);ax.errorbar(mean,y,xerr=np.asarray(err).T,fmt='o',ms=6,color=COLORS[-1],ecolor='#708A91',capsize=3,lw=1.2);ax.axvline(0,color='#AEBAC3',lw=.8);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('PSNR difference from full design (dB)');ax.text(.02,.98,'95% paired scene bootstrap CI',transform=ax.transAxes,fontsize=8,va='top')
    ax=fig.add_subplot(g[0,1]);values=[rob['psnr']['A5'],rob['psnr']['M5']];parts=ax.violinplot(values,positions=[1,2],showextrema=False,widths=.70)
    for p,c in zip(parts['bodies'],[COLORS[3],COLORS[-1]]):p.set_facecolor(c);p.set_edgecolor(c);p.set_alpha(.28)
    for j,v in enumerate(values):
        ax.scatter(j+1,np.median(v),s=35,color=['#8058A0',COLORS[-1]][j],zorder=4);ax.scatter(j+1,np.percentile(v,10),s=38,marker='v',color='#233C4B',zorder=4)
    ax.set_xticks([1,2],['Expectation only','Expectation + CVaR']);ax.set_ylabel('PSNR (dB)');ax.scatter([],[],s=30,color='#536C7B',label='Median');ax.scatter([],[],s=30,color='#233C4B',marker='v',label='10th percentile');ax.legend(frameon=False,fontsize=8,loc='lower left');ax.text(.04,.95,'1,000 matched joint perturbations',transform=ax.transAxes,va='top',fontsize=8)
    tag(fig,.025,.56,'C','Individual error sensitivity');tag(fig,.545,.56,'D','Restoration backend dependence')
    sub=g[1,0].subgridspec(3,2,wspace=.52,hspace=.72)
    names=['Etch depth error (nm)','Sidewall angle (°)','Lateral decenter x (µm)','DOE tilt (°)','Sensor offset (µm)','Surface coefficient (µm)']
    for i in range(6):
        ax=fig.add_subplot(sub[i//2,i%2]);a=rob['sensitivity'][str(i)];ax.plot(a['x'],a['expectation'],color=COLORS[3],label='Expectation');ax.plot(a['x'],a['cvar'],color=COLORS[-1],label='CVaR');ax.axhline(0,color='#BCC6CC',lw=.6);ax.set_xlabel(names[i],fontsize=8,labelpad=2);ax.tick_params(labelsize=8);ax.set_ylabel('PSNR loss (dB)',fontsize=8,labelpad=2)
        if i in [0,1,3,5]:ax.set_ylim(-.1,.2);ax.set_yticks([-.1,0,.1,.2])
        if i==0:ax.legend(frameon=False,fontsize=7,loc='upper right')
    ax=fig.add_subplot(g[1,1]);d=np.load(R/'decoder_metrics.npy');im=ax.imshow(d,cmap='YlGnBu',aspect='auto',vmin=d.min()-1,vmax=d.max()+1);ax.set_xticks(range(3),['Wiener','DnCNN-PnP','TV-ADMM']);ax.set_yticks(range(5),['M1  Refractive','M2  Cubic','M3  Radial','M4  Spectral E2E','M5  Prior + CVaR']);ax.tick_params(length=0,labelsize=9)
    for i in range(5):
        for j in range(3):ax.text(j,i,f'{d[i,j]:.2f}',ha='center',va='center',fontsize=11,color='white' if d[i,j]>(d.min()+d.max())/2 else '#163445')
    c=fig.colorbar(im,ax=ax,fraction=.045,pad=.045);c.set_label('Mean PSNR (dB)');ax.text(.5,-.17,f'{run["NYU_test_frames"]} NYU test frames; identical observations',ha='center',transform=ax.transAxes,fontsize=9)
    save(fig,'Figure_5_Ablation_and_Robustness')

def tables():
    table1=[['Category','Parameter','Executed configuration'],['Optics','Lens / DOE material','N-BK7 / fused silica'],['Optics','Nominal focal length / F-number','12 mm / 2.0'],['Optics','Entrance pupil / focus distance','6.0 mm / 1.0 m'],['Optics','Surface radius / allowed variation','−6.22 mm / ±3%'],['Optics','Reference sensor distance',f'{S0:.6f} mm from phase plane'],['DOE','Quantization / level increment',f'16 / {H2PI*1000/16:.6f} µm'],['Spectrum','Range / primary sampling','400–700 nm / 16 wavelengths'],['Depth','Range / sampling','0.3–5.0 m / 24 log-spaced positions'],['Computation','Optical update grid / updates','128 × 128 pupil / 220 per design'],['Computation','Panel pupil / FFT grid','512 × 512 / 1024 × 1024'],['Computation','Validation pupil / FFT grid','1024 × 1024 / 2048 × 2048'],['Computation','Field approximation','Low-order pupil aberration; 27 checks'],['Detector','Pixel pitch / counts / read noise','3 µm / 10,000 electrons / 2 electrons'],['Detector','ADC / black level','12 bit / 0'],['Data','DIV2K train / tuning / test','10 / 2 / 100 images'],['Data','NYU Depth V2 test subset',f'{run["NYU_test_frames"]} canonical test frames'],['Prior','DnCNN / updates / patch','17 layers, 64 channels / 160 / 48 × 48'],['Restoration','Primary decoder / regularization',f'Shared Wiener / {run["regularization"]}'],['Restoration','Additional decoders','DnCNN-PnP / TV-ADMM'],['Statistics','Optical seeds / image evaluation','42, 123, 2026 / seed 42 design'],['Statistics','Bootstrap / joint error draws','1,000 image resamples / 1,000 draws'],['Hardware','Execution backend','CPU; PyTorch 2.13.0+cpu']]
    table2=[['ID','Configuration','Invariance','Dual basis','Quantized model','Learned prior','CVaR'],['M1','Refractive only','—','—','—','—','—'],['M2','Cubic phase (25 rad)','—','—','Yes','—','—'],['M3','Radial DOE','Yes','—','Yes','—','—'],['M4','Coupled spectral E2E','Weak (0.02)','Yes','Yes','—','—'],['M5','Prior + CVaR','Yes','Yes','Yes','Yes','Yes'],['A1','w/o Invariance','—','Yes','Yes','Yes','Yes'],['A2','w/o Dual basis','Yes','—','Yes','Yes','Yes'],['A3','w/o Full propagation','Yes','Yes','Design order¹','Yes','Yes'],['A4','w/o Deep prior','Yes','Yes','Yes','—','Yes'],['A5','w/o CVaR','Yes','Yes','Yes','Yes','—']]
    table3=[['Method','PSNR (dB) ↑','SSIM ↑','LPIPS ↓','DOF span (m) ↑','Decoder drop (dB) ↓','Tail loss (dB) ↓']]
    for name,lab in zip(['M1','M2','M3','M4','M5'],['M1  Refractive','M2  Cubic','M3  Radial DOE','M4  Spectral E2E','M5  Prior + CVaR']):
        a=summary[name];table3.append([lab,f'{a["PSNR_mean"]:.2f} ± {a["PSNR_sd"]:.2f}',f'{a["SSIM_mean"]:.3f} ± {a["SSIM_sd"]:.3f}',f'{a["LPIPS_mean"]:.3f} ± {a["LPIPS_sd"]:.3f}' if np.isfinite(a['LPIPS_mean']) else 'Not evaluated',f'{a["DOF_span_m"]:.3f}',f'{a["decoder_drop_dB"]:.2f}',f'{a["tail_loss_dB"]:.2f}'])
    notes=['Executed settings; scalar dispersive pupil propagation and focal Fresnel transform. Surface spacing is retained in the architecture, not in an independent ray trace.', '¹ A3 uses the design-order approximation during optimization and the full 16-level relief during evaluation. M4 differentiates a closed-form spectral decoder.',f'Mean ± image SD across {run["NYU_test_frames"]} test frames, seed 42 optical design. LPIPS uses SqueezeNet. DOF requires PSNR ≥ 28 dB and SSIM ≥ 0.85 on 100 DIV2K images. Tail loss uses one fixed image and 1,000 joint draws.']
    titles=['Optical System Dataset and Computational Configuration','Comparison Methods and Component Removals','Quantitative Imaging Performance']
    for j,rows in enumerate([table1,table2,table3]):
        with (T/f'Table_{j+1}.csv').open('w',newline='',encoding='utf-8-sig') as f:csv.writer(f).writerows(rows)
        (T/f'Table_{j+1}.json').write_text(json.dumps(dict(title=titles[j],rows=rows,note=notes[j]),ensure_ascii=False,indent=2),encoding='utf-8')
        h=1.7+.38*len(rows);fig,ax=plt.subplots(figsize=(13.2,h));ax.axis('off');widths=([.16,.35,.49] if j==0 else [.06,.25,.13,.12,.17,.14,.10] if j==1 else [.19,.16,.15,.14,.12,.12,.12]);widths=np.array(widths)/sum(widths)
        y=.94;rh=.82/len(rows)
        for i,row in enumerate(rows):
            xx=0
            for k,cell in enumerate(row):
                text='\n'.join(textwrap.wrap(str(cell),width=max(10,int(widths[k]*130)))) if i==0 else str(cell)
                ax.text(xx+.008,y-rh*.5,text,ha='left',va='center',fontsize=9.5 if j==0 else 9,fontweight='bold' if i==0 else 'normal',transform=ax.transAxes)
                xx+=widths[k]
            if i==0:ax.plot([0,1],[y-rh,y-rh],color='#273C4B',lw=.9,transform=ax.transAxes)
            y-=rh
        ax.plot([0,1],[.94,.94],color='#273C4B',lw=1.1,transform=ax.transAxes);ax.plot([0,1],[y,y],color='#273C4B',lw=1.1,transform=ax.transAxes)
        ax.text(0,.065,'\n'.join(textwrap.wrap(notes[j],155)),ha='left',va='top',fontsize=8,transform=ax.transAxes)
        save(fig,f'Table_{j+1}',T)

if __name__=='__main__':
    figure1();figure2();figure3();figure4();figure5();tables()
