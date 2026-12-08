"""Read-only inputs, continuous left-end sampling, and causal forecast banks."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .data import read_data
from .paths import ROOT, DATA, RESULTS

def load_inputs(clean_small=False):
    raw=read_data();out={};out['one']=np.roll(raw['one'],1,axis=0)
    for key in ['load','pv','price']:
        flat=raw[key].ravel();first=out['one'][0,0] if key=='price' else 0.
        out[key]=np.r_[first,flat[:-1]].reshape(365,144)
        assert np.array_equal(out[key][1:,0],raw[key][:-1,-1])
        assert np.array_equal(out[key][:,1:],raw[key][:,:-1])
    out['forecast']=raw['forecast'].copy()
    if clean_small:
        out['pv']=np.where(out['pv']<10,0,out['pv'])
        # Apply the same causal value rule to observed input, not published predictions.
    return out

def audit_inputs(dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    raw=read_data();d=load_inputs();v=raw['pv'];mask=(v[:,1:-1]>0)&(v[:,:-2]==0)&(v[:,2:]==0)
    ids=np.argwhere(mask);rows=[]
    for day,k in ids:
        slot=int(k+1);rows.append({'date':str(pd.Timestamp('2025-01-01').date()+pd.Timedelta(days=int(day))),
                                  'measurement_hour':float((slot+1)/6),'power_kw':float(v[day,slot])})
    pd.DataFrame(rows).to_csv(dest/'pv_isolated_points.csv',index=False)
    example=pd.DataFrame({'hour':np.arange(36,49)/6,'pv_kw':d['pv'][333,36:49],
                          'load_kw':d['load'][333,36:49]})
    example.to_csv(dest/'pv_nov30_dawn.csv',index=False)
    tiny=(d['pv']>0)&(d['pv']<10)
    audit={'sampling':'start; annual observations shifted continuously, never rolled within each day',
           'first_unobserved':'2025-01-01 00:00: load/PV=0 startup placeholder; excluded from training means and residuals',
           'isolated_positive_count':len(rows),'isolated_max_kw':max(r['power_kw'] for r in rows),
           'isolated_energy_kwh':sum(r['power_kw'] for r in rows)/6,
           'isolated_fraction_percent':100*sum(r['power_kw'] for r in rows)/v.sum(),
           'small_positive_count':int(tiny.sum()),'small_positive_energy_kwh':float(d['pv'][tiny].sum()/6),
           'annual_start_load_kwh':float(d['load'].sum()/6),'annual_start_pv_kwh':float(d['pv'].sum()/6),
           'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA).glob('*.xlsx') if not p.name.startswith('~$')}}
    (dest/'input_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    return audit

def mean_past(a,ids):
    if not len(ids):return np.zeros(144)
    block=a[ids].copy();valid=np.ones_like(block)
    if 0 in ids:block[ids==0,0]=0;valid[ids==0,0]=0
    return block.sum(0)/np.maximum(valid.sum(0),1)

class ForecastBank:
    def __init__(self,data,window=14):
        self.data=data;self.window=window;N=len(data['load'])
        self.pred=np.full((N,5,288),np.nan);self.pvpred=np.full((N,4,288),np.nan)
        self.price=np.zeros((N,288));self.loadbase=np.zeros((N,288))
        for day in range(N):
            ids=np.arange(max(0,day-window),day)
            p=mean_past(data['price'],ids);p=p if len(ids) else data['one'][:,0]
            v=mean_past(data['pv'],ids);loads=[]
            for target in [day,day+1]:
                same=ids[(target-ids)%7==0];loads.append(mean_past(data['load'],same if len(same) else ids))
            l=np.concatenate(loads);pv=np.tile(v,2)
            self.price[day]=np.tile(p,2);self.loadbase[day]=l
            self.pred[day,0]=l-pv
            self.pred[day,0,0]=data['load'][day,0]-data['pv'][day,0]
            for j,h in enumerate([0,6,12,18]):
                start=6*h;bias=0. if not start else float((data['load'][day,start-5:start+1]-l[start-5:start+1]).mean())
                lp=np.maximum(l+bias,0);fp=pv.copy();times=np.arange(start,288)/6
                covered=times<=h+24
                points=np.r_[data['pv'][day,start],data['forecast'][day,j]]
                fp[start+np.flatnonzero(covered)]=np.interp(times[covered],np.arange(h,h+25),points)
                self.pvpred[day,j,start:]=fp[start:]
                self.pred[day,j+1,start:]=lp[start:]-fp[start:]
                self.pred[day,j+1,start]=data['load'][day,start]-data['pv'][day,start]

    def scenarios(self,day,kind,start,K,lookahead=2):
        end=144*lookahead;forecast=self.pred[day,kind,start:end]
        ids=np.arange(max(1,day-K),day)
        if not len(ids):return forecast[None]/6
        real=self.data['load'][ids]-self.data['pv'][ids]
        residual=real-self.pred[ids,kind,:144]
        parts=[residual[:,start:]]
        if lookahead==2:parts.append(real-self.pred[ids,0,:144])
        net=(forecast+np.concatenate(parts,axis=1))/6
        net[:,0]=(self.data['load'][day,start]-self.data['pv'][day,start])/6
        return net

def select_window(data):
    rows=[]
    for W in [7,14,28]:
        bank=ForecastBank(data,W)
        error=(data['load']-data['pv'])[7:31]-bank.pred[7:31,0,:144]
        rows.append({'window':W,'jan_mae_kw':float(abs(error).mean())})
    return min(rows,key=lambda r:r['jan_mae_kw'])['window'],rows

