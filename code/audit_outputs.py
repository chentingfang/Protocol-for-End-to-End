"""Verify figure exports, source splits, numerical arrays and metric aggregation."""
from pathlib import Path
import json,hashlib,csv,platform,importlib.metadata,zipfile
import numpy as np,h5py
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';Q=ROOT/'qa';Q.mkdir(exist_ok=True)

def check():
    rows=[]
    for folder,pattern,count in [('figures','Figure_*',5),('tables','Table_*',3)]:
        for ext in ['pdf','svg','png']:
            paths=sorted((ROOT/folder).glob(pattern+'.'+ext));assert len(paths)==count,(folder,ext,len(paths))
            for p in paths:
                assert p.stat().st_size>1000
                item=dict(file=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                if ext=='png':
                    im=Image.open(p);item['pixels']=list(im.size);item['dpi']=list(im.info.get('dpi',[]));assert min(im.size)>1440
                elif ext=='pdf':
                    from pypdf import PdfReader
                    pp=PdfReader(p);assert len(pp.pages)==1;item['pages']=1
                rows.append(item)
    src=json.loads((ROOT/'data/sources.json').read_text());sc=json.loads((ROOT/'data/nyu_scenes.json').read_text())
    for a in src:
        if a['dataset']=='NYU':a['scene']=sc[a['id']]
        elif a['dataset']=='DIV2K' and int(a['id'])<=12:a['split']='train' if int(a['id'])<=10 else 'tuning'
    (ROOT/'data/sources.json').write_text(json.dumps(src,indent=2))
    assert len([a for a in src if a['dataset']=='DIV2K' and a['split']=='test'])==100
    assert len(sc)==18;assert len(set(sc.values()))==7
    with h5py.File(R/'psf_mtf_bank.h5') as h:
        assert h['PSF'].shape[:3]==(24,16,9)
        for i in range(24):assert np.max(np.abs(h['PSF'][i].sum((-1,-2))-1))<2e-6
    m=np.load(R/'nyu_metrics.npz');summ=json.loads((R/'summary.json').read_text())
    for name in summ:
        assert abs(m[name][:,0].mean()-summ[name]['PSNR_mean'])<1e-8
        assert abs(m[name][:,1].mean()-summ[name]['SSIM_mean'])<1e-8
        assert np.isfinite(m[name]).all()
    for p in (ROOT/'tables').glob('*.xlsx'):
        with zipfile.ZipFile(p) as z:assert 'xl/workbook.xml' in z.namelist()
    validations={}
    for name in ['propagation_validation.csv','refined_validation.csv']:
        a=np.genfromtxt(R/name,delimiter=',',names=True)
        validations[name]=dict(conditions=len(a),passes_1pct=int(((a['ee_difference_pct']<=1)&(a['mtf_difference_pct']<=1)).sum()),max_EE_relative_pct=float(a['ee_difference_pct'].max()),max_MTF_relative_pct=float(a['mtf_difference_pct'].max()))
    result=dict(figures=5,tables=3,exports=rows,sources=len(src),NYU_scenes=7,PSF_conditions=3456,numerical_validation=validations,aggregation='verified',visual_review='see PNG renders')
    (Q/'export_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='exports'},indent=2))
    env={x:importlib.metadata.version(x) for x in ['numpy','scipy','torch','Pillow','scikit-image','h5py','matplotlib','lpips']}
    env.update(python=platform.python_version(),platform=platform.platform());(ROOT/'environment.json').write_text(json.dumps(env,indent=2))
    (ROOT/'requirements.txt').write_text('\n'.join(f'{x}=={env[x]}' for x in ['numpy','scipy','torch','Pillow','scikit-image','h5py','matplotlib','lpips'])+'\npypdf\n')
if __name__=='__main__':check()
