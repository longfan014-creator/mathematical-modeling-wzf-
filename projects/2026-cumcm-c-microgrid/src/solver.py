"""Reproduce revised inputs, Q1, annual closed loops, controls and sensitivities."""
from pathlib import Path
from dataclasses import replace,asdict
import json,time,hashlib,platform
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from .forecast import ROOT,load_inputs,audit_inputs,ForecastBank,select_window
from .model import Config,solve_q1,simulate_day
from .export import export_workbook,export_q1,event_rows,interval
from .paths import RESULTS

MAIN={'q2':'result2','q3':'result3','q4_2':'result4-2','q4_3':'result4-3'}
SELECTED=[78,171,265,354]

def write_json(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def amend_notes(path):
    wb=load_workbook(path)
    if '口径说明' in wb:
        ws=wb['口径说明'];ws.cell(2,2,'所有测量时刻用于后十分钟；年度零点继承前一日0:00+1，禁止逐日循环。')
        ws.append(['储能','往返效率η=0.9，对称损耗分配；日末自由，下一日继承真实状态。'])
        ws.append(['辅助合同','48小时前瞻中的次日合同只作规划，未进入当天实际账单。'])
    if '汇总与说明' in wb:
        ws=wb['汇总与说明']
        for row in ws:
            if row[0].value=='充放电量':row[1].value='母线侧kWh；单一往返效率η=0.9，两侧对称分配损耗。'
            if row[0].value=='时间修正':row[1].value='周期起点取值：附件1第145行先行，再接第2—144行。'
    wb.save(path)

def annual(data,bank,cfg,kw,name,vref,keep=False):
    E=6000.;rows=[];days={};start=time.perf_counter()
    for day in range(31,365):
        r=simulate_day(data,bank,day,E,cfg,**kw);s=r['summary'];E=r['E'][-1]
        s['value_adjusted_cost']=s['cost']-vref*(s['final_soc']-s['initial_soc'])
        rows.append({'variant':name,'day':day,'date':str(pd.Timestamp('2025-01-01').date()+pd.Timedelta(days=day)),**s})
        if keep:days[day]=r
        if day in [130,230,330]:print(name,day,round(time.perf_counter()-start,1),flush=True)
    print('ANNUAL',name,round(sum(r['cost'] for r in rows),3),'end',round(E,3),flush=True)
    return rows,days

def export_main(name,days,out):
    export_workbook(MAIN[name],days,out);amend_notes(out/f'{MAIN[name]}.xlsx')
    detail=[];logs=[]
    for day,r in days.items():
        detail.append(pd.DataFrame({'day':day,'slot':np.arange(144),'plan':r['P'],'contract':r['A'],'charge':r['c'],'discharge':r['d'],
                         'emergency':r['e'],'soc_start':r['E'][:-1],'soc_end':r['E'][1:],'unused_contract':r['wg'],'curtailed_pv':r['wv'],'battery_discard':r['wb'],'fallback':r['fallback'],'price':r['price']}))
        logs.extend([{'day':day,**x} for x in r['logs']])
    pd.concat(detail).to_csv(out/f'{name}_dispatch.csv.gz',index=False,float_format='%.9f',compression={'method':'gzip','mtime':0})
    pd.DataFrame(logs).to_csv(out/f'{name}_optimization_log.csv',index=False)

def run_full(data,bank,cfg,window,tuning,out,q1,qsum):
    start=time.perf_counter();vref=float(np.sqrt(.9)*data['price'][:31].ravel()[1:].mean());allrows=[];main={}
    rolling=dict(use_pv=True,updates=(6,12,18))
    variants=[('q2',cfg,{}),('q3',cfg,rolling),('q4_2',cfg,dict(floating=True)),('q4_3',cfg,dict(**rolling,floating=True)),
              ('q3_00',cfg,dict(use_pv=True)),('q3_no06',cfg,dict(use_pv=True,updates=(12,18))),
              ('q3_no12',cfg,dict(use_pv=True,updates=(6,18))),('q3_no18',cfg,dict(use_pv=True,updates=(6,12))),
              ('q3_refund',replace(cfg,refund=True),rolling),('q4_3_refund',replace(cfg,refund=True),dict(**rolling,floating=True)),
              ('q2_daily6000',replace(cfg,fixed_daily=True),{}),('q3_daily6000',replace(cfg,fixed_daily=True),rolling),
              ('q2_24h',replace(cfg,lookahead=1),{}),('q3_24h',replace(cfg,lookahead=1),rolling),
              ('q2_no_storage',replace(cfg,power=0),{}),
              ('q4_2_knownprice',cfg,dict(floating=True,known_price=True)),('q4_3_knownprice',cfg,dict(**rolling,floating=True,known_price=True))]
    for name,conf,kw in variants:
        rows,days=annual(data,bank,conf,kw,name,vref,name in MAIN);allrows+=rows
        if name in MAIN:main[name]=days;export_main(name,days,out)
        pd.DataFrame(allrows).to_csv(out/'daily_metrics.csv',index=False)
    clean=load_inputs(clean_small=True);cleanbank=ForecastBank(clean,window)
    rows,_=annual(clean,cleanbank,cfg,rolling,'q3_clean_small',vref);allrows+=rows
    frame=pd.DataFrame(allrows);frame.to_csv(out/'daily_metrics.csv',index=False)
    additive=['plan_fee','adjust_fee','emergency_fee','cost','value_adjusted_cost','plan_kwh','contract_kwh','emergency_kwh','curtailed_pv_kwh','unused_contract_kwh','battery_discard_kwh','charge_kwh','discharge_kwh','fallback','terminal_failures','efc']
    agg={x:'sum' for x in additive};agg.update(initial_soc='first',final_soc='last',soc_min='min',soc_max='max',balance_error='max',dynamic_error='max',lp_primal='max',lp_dual='max')
    totals=frame.groupby('variant').agg(agg)
    totals['distinct_daily_end_states']=frame.groupby('variant').final_soc.apply(lambda x:len(np.unique(np.round(x,6))))
    totals.to_csv(out/'annual_comparison.csv')
    pd.DataFrame(tuning).to_csv(out/'january_window_selection.csv',index=False)
    warm=[]
    for day in range(31):
        n=(data['load'][day]-data['pv'][day])/6
        P=np.maximum((data['load'][day-1]-data['pv'][day-1])/6,0) if day else np.zeros(144)
        e=np.maximum(n-P,0)
        warm.append({'day':day,'initial_soc':6000,'final_soc':6000,'plan_kwh':P.sum(),'emergency_kwh':e.sum(),'fixed_cost':float(data['one'][:,0]@(P+5*e))})
    pd.DataFrame(warm).to_csv(out/'january_warmup.csv',index=False)
    actual=data['load']-data['pv'];metrics=[]
    for kind,label in enumerate(['history','00','06','12','18']):
        st=max(0,(kind-1)*36);err=actual[31:,st:]-bank.pred[31:,kind,st:144]
        metrics.append({'kind':label,'mae':abs(err).mean(),'rmse':np.sqrt((err**2).mean()),'n':err.size,'unit':'kW'})
    for j in range(3):
        err=data['pv'][31:,72:108]-bank.pvpred[31:,j,72:108]
        metrics.append({'kind':f'pv_common12_18_release{6*j:02d}','mae':abs(err).mean(),'rmse':np.sqrt((err**2).mean()),'n':err.size,'unit':'kW'})
    perr=data['price'][31:]-bank.price[31:,:144]
    metrics.append({'kind':'price','mae':abs(perr).mean(),'rmse':np.sqrt((perr**2).mean()),'n':perr.size,'unit':'yuan/kWh'})
    pd.DataFrame(metrics).to_csv(out/'forecast_metrics.csv',index=False)
    rng=np.random.default_rng(20260911);boot=[]
    for name in ['q3_00','q3_no06','q3_no12','q3_no18','q3_daily6000','q3_24h','q3_clean_small']:
        for metric in ['cost','value_adjusted_cost']:
            delta=frame[frame.variant==name][metric].to_numpy()-frame[frame.variant=='q3'][metric].to_numpy()
            starts=rng.integers(0,334,size=(2000,48));ids=((starts[:,:,None]+np.arange(7))%334).reshape(2000,-1)[:,:334]
            samples=delta[ids].mean(1)
            boot.append({'comparison':name+' minus q3','metric':metric,'annual_saving':delta.sum(),'daily_mean_saving':delta.mean(),'ci_low':np.quantile(samples,.025),'ci_high':np.quantile(samples,.975)})
    pd.DataFrame(boot).to_csv(out/'forecast_value_bootstrap.csv',index=False)
    sample=[int((pd.Timestamp(2025,m,20)-pd.Timestamp('2025-01-01')).days) for m in range(2,13)]+[171]
    changes=[('base',cfg),('eta085',replace(cfg,eta=.85)),('eta095',replace(cfg,eta=.95)),('loss_charge',replace(cfg,loss_share=1)),('loss_discharge',replace(cfg,loss_share=0)),
             ('K7',replace(cfg,scenarios=7)),('K21',replace(cfg,scenarios=21)),('tube0',replace(cfg,tube=0)),('tube600',replace(cfg,tube=600)),('tube2400',replace(cfg,tube=2400)),
             ('value0',replace(cfg,terminal_value=0)),('value05',replace(cfg,terminal_value=.5)),('value15',replace(cfg,terminal_value=1.5)),('horizon24',replace(cfg,lookahead=1))]
    sens=[]
    for label,conf in changes:
        for day in sample:
            r=simulate_day(data,bank,day,6000,conf,**rolling);s=r['summary'];s['value_adjusted_cost']=s['cost']-vref*(s['final_soc']-6000)
            sens.append({'parameter':label,'day':day,**s})
    pd.DataFrame(sens).to_csv(out/'sensitivity.csv',index=False)
    efficiencies=[]
    for eta,share in [(.81,.5),(.85,.5),(.9,.5),(.95,.5),(.9,0),(.9,1)]:
        _,s=solve_q1(data,replace(cfg,eta=eta,loss_share=share));efficiencies.append(s)
    pd.DataFrame(efficiencies).to_csv(out/'q1_efficiency.csv',index=False)
    table1=[];table2=[];table3=[]
    for name,days in main.items():
        for day in SELECTED:
            r=days[day];date=pd.Timestamp('2025-01-01')+pd.Timedelta(days=day)
            table1.append({'variant':name,'date':date.strftime('%m-%d'),**{interval(t):float(r['A'][t]) for t in [60,72,84,96,108,120]},**r['summary']})
            for k in range(6):table2.append({'variant':name,'date':date.strftime('%m-%d'),'interval':interval(k*24,(k+1)*24),'charge_kwh':r['c'][k*24:(k+1)*24].sum(),'discharge_kwh':r['d'][k*24:(k+1)*24].sum(),'soc0':r['E'][0],'soc24':r['E'][-1]})
            ev=event_rows(date,r['e'])
            if not ev:table3.append({'variant':name,'date':date.strftime('%m-%d'),'interval':'无','emergency_kwh':0.})
            for _,span,e in ev:table3.append({'variant':name,'date':date.strftime('%m-%d'),'interval':span,'emergency_kwh':e})
    for i,tab in enumerate([table1,table2,table3],1):pd.DataFrame(tab).to_csv(out/f'selected_table{i}.csv',index=False)
    np.savez_compressed(out/'plot_data.npz',load=data['load'],pv=data['pv'],price=data['price'],one=data['one'],pred=bank.pred[:,:,:144],pvpred=bank.pvpred[:,:,:144],
                        q1_A=q1['A'],q1_c=q1['c'],q1_d=q1['d'],q1_E=q1['E'],**{f'{name}_{day}_{key}':main[name][day][key] for name in MAIN for day in SELECTED for key in ['P','A','E','c','d','e','price']})
    audit={'main_days':334,'variants':len(totals),'sensitivity_rows':len(sens),'window':window,'seed':20260911,'parameters':asdict(cfg),'v_ref':vref,'runtime_seconds':time.perf_counter()-start,
           'max_balance_error':float(frame.balance_error.max()),'max_dynamic_error':float(frame.dynamic_error.max()),'max_lp_primal':float(frame.lp_primal.max()),'max_lp_dual':float(frame.lp_dual.max()),
           'max_battery_discard_kwh':float(frame.battery_discard_kwh.max()),'counterfactual_terminal_failures':int(frame.terminal_failures.sum()),'python':platform.python_version()}
    write_json(out/'validation.json',audit);assert audit['max_battery_discard_kwh']<1e-5
    print('FULL REVISION PASS',audit,flush=True)

def main(smoke=False):
    out=RESULTS;out.mkdir(parents=True,exist_ok=True)
    audit_inputs(out);data=load_inputs();window,tuning=select_window(data);bank=ForecastBank(data,window);cfg=Config()
    q1,qsum=solve_q1(data);write_json(out/'q1_summary.json',qsum)
    pd.DataFrame({'time_start_hour':np.arange(144)/6,'purchase_kwh':q1['A'],'charge_kwh':q1['c'],'discharge_kwh':q1['d'],'soc_start_kwh':q1['E'][:-1],'soc_end_kwh':q1['E'][1:]}).to_csv(out/'q1_schedule.csv',index=False)
    export_q1(q1,qsum,out);amend_notes(out/'result1.xlsx');print('Q1',qsum,'WINDOW',window,flush=True)
    if smoke:
        checks={}
        for name,conf,kw in [('q2',cfg,{}),('q3',cfg,dict(use_pv=True,updates=(6,12,18))),('q4_3',cfg,dict(use_pv=True,updates=(6,12,18),floating=True)),('refund',replace(cfg,refund=True),dict(use_pv=True,updates=(6,12,18))),('daily6000',replace(cfg,fixed_daily=True),dict(use_pv=True,updates=(6,12,18)))]:
            E=6000.;rows=[]
            for day in [31,32,33]:
                r=simulate_day(data,bank,day,E,conf,**kw);E=r['E'][-1];rows.append(r['summary'])
            checks[name]=rows;print('SMOKE',name,[(round(x['cost'],2),round(x['final_soc'],2)) for x in rows],flush=True)
        write_json(out/'smoke_summary.json',checks);print('SMOKE REVISION PASS');return
    run_full(data,bank,cfg,window,tuning,out,q1,qsum)

