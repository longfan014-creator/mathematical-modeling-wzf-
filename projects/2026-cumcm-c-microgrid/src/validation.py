"""Independent reconstruction of revised main-policy physics, fees and Excel."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from .forecast import ROOT,load_inputs
from .export import interval,event_rows

def validate(out):
    out=Path(out);data=load_inputs();eta=.9;g=np.sqrt(eta)
    daily=pd.read_csv(out/'daily_metrics.csv');annual=pd.read_csv(out/'annual_comparison.csv',index_col=0)
    q1=pd.read_csv(out/'q1_schedule.csv');qs=json.loads((out/'q1_summary.json').read_text())
    a=data['one'];net=(a[:,1]-a[:,2])/6
    assert np.array_equal(q1.time_start_hour.to_numpy(),np.arange(144)/6) or np.allclose(q1.time_start_hour,np.arange(144)/6)
    supply=q1.purchase_kwh+q1.discharge_kwh-q1.charge_kwh-net
    assert supply.min()>-1e-5
    assert abs(q1.soc_end_kwh-q1.soc_start_kwh-g*q1.charge_kwh+q1.discharge_kwh/g).max()<1e-5
    assert np.max(q1.discharge_kwh-a[:,1]/6)<1e-5
    assert abs(float(a[:,0]@q1.purchase_kwh)-qs['cost'])<1e-6
    assert qs['variables']==576 and abs(q1.soc_start_kwh.iloc[0]-6000)<1e-6 and abs(q1.soc_end_kwh.iloc[-1]-6000)<1e-6
    wb=load_workbook(out/'result1.xlsx',read_only=True,data_only=True)
    assert np.allclose([row[1] for row in list(wb['计划购电量'].values)[1:145]],np.roll(q1.purchase_kwh.to_numpy(),-1),atol=1e-7)
    for k,row in enumerate(list(wb['充放电量'].values)[1:7]):
        assert abs(row[1]-q1.charge_kwh.iloc[k*24:(k+1)*24].sum())<1e-5
        assert abs(row[2]-q1.discharge_kwh.iloc[k*24:(k+1)*24].sum())<1e-5
    wb.close();checks={}
    boundary=json.loads((out/'template_export_check.json').read_text(encoding='utf-8'))
    from .paths import DATA
    for name,file in [('q2','result2'),('q3','result3'),('q4_2','result4-2'),('q4_3','result4-3')]:
        f=pd.read_csv(out/f'{name}_dispatch.csv.gz');assert len(f)==334*144
        ids=f.day.to_numpy(int);slots=f.slot.to_numpy(int)
        n=(data['load'][ids,slots]-data['pv'][ids,slots])/6
        p=data['price'][ids,slots] if name.startswith('q4') else data['one'][slots,0]
        assert np.allclose(p,f.price,atol=1e-8)
        w=f.unused_contract+f.curtailed_pv+f.battery_discard
        bal=f.contract+f.emergency+f.discharge-f.charge-w-n
        dyn=f.soc_end-f.soc_start-g*f.charge+f.discharge/g
        assert abs(bal).max()<1e-5 and abs(dyn).max()<1e-5
        assert max(abs(f.soc_start.to_numpy()[1:]-f.soc_end.to_numpy()[:-1]))<1e-5
        assert f.soc_start.min()>=1200-1e-5 and f.soc_end.max()<=10800+1e-5
        assert min(f.charge.min(),f.discharge.min(),f.plan.min(),f.contract.min(),f.emergency.min())>-1e-7
        assert max(f.charge.max(),f.discharge.max())<=5000/6+1e-5
        assert np.minimum(f.charge,f.discharge).max()<1e-6 and f.battery_discard.max()<1e-5
        assert (f.discharge-data['load'][ids,slots]/6).max()<1e-5
        assert f.unused_contract.max()>=0 and (f.unused_contract-f.contract).max()<1e-5
        assert (f.curtailed_pv-data['pv'][ids,slots]/6).max()<1e-5
        cost=p*(f.plan+1.5*np.maximum(f.contract-f.plan,0)+.5*np.maximum(f.plan-f.contract,0)+5*f.emergency)
        byday=cost.groupby(f.day).sum();record=daily[daily.variant==name].set_index('day')
        err=float(abs(byday-record.cost).max());assert err<1e-5
        assert abs(cost.sum()-annual.loc[name,'cost'])<1e-4
        wb=load_workbook(out/f'{file}.xlsx',read_only=True,data_only=True)
        planrows=list(wb['计划购电量'].values);battery=list(wb['充放电量'].values)
        adjustrows=list(wb['调整购电量'].values) if '调整购电量' in wb else None
        template=load_workbook(DATA/'附件5'/f'{file}.xlsx',read_only=True)
        assert list(planrows[0])==list(next(template['计划购电量'].values))
        tail=boundary[file]['boundary']
        shifted={k:np.r_[f[k].to_numpy()[1:],tail[k]].reshape(334,144) for k in ('plan','contract','price')}
        template.close()
        all_events=[]
        for j,day in enumerate(range(31,365)):
            dayf=f[f.day==day];row=planrows[j+1]
            assert np.allclose(np.asarray(row[1:145],float),shifted['plan'][j],atol=1e-7,rtol=0)
            if adjustrows:assert np.allclose(np.asarray(adjustrows[j+1][1:145],float),shifted['contract'][j],atol=1e-7,rtol=0)
            assert abs(row[145]-shifted['plan'][j].sum())<1e-5
            assert abs(row[146]-float(shifted['price'][j]@shifted['plan'][j]))<1e-5
            for k in range(6):
                row=battery[1+j*6+k];chunk=dayf.iloc[k*24:(k+1)*24]
                assert row[1]==f'{k*4}:00-{(k+1)*4}:00'
                assert abs(row[2]-chunk.charge.sum())<1e-5 and abs(row[3]-chunk.discharge.sum())<1e-5
                if k==0:assert abs(row[5]-dayf.soc_start.iloc[0])<1e-5
                if k==1:assert abs(row[5]-dayf.soc_end.iloc[-1])<1e-5
            all_events+=event_rows(pd.Timestamp('2025-01-01')+pd.Timedelta(days=day),dayf.emergency.to_numpy())
        if tail['emergency']>1e-7:all_events.append([pd.Timestamp('2026-01-01'),'00:00-00:10',tail['emergency']])
        actual_events=[x[:3] for x in list(wb['紧急购电量'].values)[1:] if x[0] is not None]
        assert len(actual_events)==len(all_events)
        for x,y in zip(actual_events,all_events):assert pd.Timestamp(x[0])==y[0] and x[1]==y[1] and abs(x[2]-y[2])<1e-5
        wb.close();checks[name]={'slots':len(f),'balance':float(abs(bal).max()),'dynamic':float(abs(dyn).max()),'cost_error_max':err,'excel':'all slots, blocks, boundaries and emergency intervals match'}
    for name,block in daily.groupby('variant'):
        assert abs(block.initial_soc.to_numpy()[1:]-block.final_soc.to_numpy()[:-1]).max()<1e-6
    result={'passed':True,'q1':'no-emergency LP, eta=.9 round trip, original source order corrected','main':checks}
    (out/'export_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REVISION VALIDATION PASS',json.dumps(result,ensure_ascii=False))
    return result

