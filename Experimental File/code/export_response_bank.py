"""Archive the complete depth, spectral and field grid for the final design."""
from pathlib import Path
import numpy as np,h5py,json,time
from optics import response
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';p=json.loads((R/'configurations.json').read_text())['M5']
if __name__=='__main__':
    start=time.time();depth=np.geomspace(.3,5,24);wave=np.arange(400,701,20);fields=np.array([(x,y) for x in [-.8,0,.8] for y in [-.8,0,.8]])
    with h5py.File(R/'psf_mtf_bank.h5','w') as h:
        for name,a in [('distance_m',depth),('wavelength_nm',wave),('field_xy',fields),('frequency_lpmm',np.linspace(0,166.6666667,121))]:h.create_dataset(name,data=a)
        ps=h.create_dataset('PSF',shape=(24,16,9,97,97),dtype='f4',chunks=(1,1,1,97,97),compression='gzip',compression_opts=3)
        mt=h.create_dataset('MTF',shape=(24,16,9,121),dtype='f4',compression='gzip');en=h.create_dataset('energy',shape=(24,16,9),dtype='f8')
        cap=h.create_dataset('captured_energy_fraction',shape=(24,16,9),dtype='f8')
        h.attrs['pupil_grid']=256;h.attrs['fft_grid']=512;h.attrs['pixel_pitch_um']=3.;h.attrs['model']='scalar dispersive pupil focal Fresnel transform'
        for i,z in enumerate(depth):
            for j,w in enumerate(wave):
                for k,field in enumerate(fields):
                    a,b,c=response(p,z,w,field=field,n=256);ps[i,j,k]=a;mt[i,j,k]=b;en[i,j,k]=c['energy'];cap[i,j,k]=c['captured']
            h.flush();print('BANK',i+1,24,flush=True)
    (R/'bank_run.json').write_text(json.dumps(dict(conditions=3456,seconds=time.time()-start,pupil=256,fft=512),indent=2))
