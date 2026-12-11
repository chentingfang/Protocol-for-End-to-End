"""Perform a finer independent pupil quadrature and retain both checks."""
from pathlib import Path
import numpy as np,json,time
from optics import response
R=Path(__file__).resolve().parents[1]/'results';p=json.loads((R/'configurations.json').read_text())['M5']
if __name__=='__main__':
    rows=[];yy,xx=np.mgrid[-48:49,-48:49];disk=xx*xx+yy*yy<=100
    for z in [.3,1,5]:
        for w in [400,550,700]:
            for field in [(0,0),(.8,0),(.8,.8)]:
                a,ma,ra=response(p,z,w,field,n=1024,pad=2)
                b,mb,rb=response(p,z,w,field,n=2048,pad=2)
                e1=a[disk].sum();e2=b[disk].sum()
                rows.append([z,w,*field,e1,e2,ma[60],mb[60],abs(e1-e2)/max(e2,1e-12)*100,abs(ma[60]-mb[60])/max(mb[60],1e-12)*100])
            print('REFINED',z,w,flush=True)
    np.savetxt(R/'refined_validation.csv',rows,delimiter=',',header='distance_m,wavelength_nm,field_x,field_y,ee_2048,ee_4096,mtf_2048,mtf_4096,ee_difference_pct,mtf_difference_pct',comments='')
