"""Check plotted quantities against saved dispatch and annual result tables."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from PIL import Image
R=Path(__file__).resolve().parent;S=R/'source_data';D=R/'plot_data'
manifest=json.loads((R/'figure_manifest.json').read_text(encoding='utf-8'))
annual=pd.read_csv(S/'annual_comparison.csv').set_index('variant')
daily=pd.read_csv(S/'daily_metrics.csv')
z=np.load(S/'plot_data.npz');checks=[]
for variant in ['q2','q3','q4_2','q4_3']:
    f=pd.read_csv(S/(variant+'_dispatch.csv.gz'))
    assert len(f)==334*144
    cost=(f.price*(f.plan+1.5*np.maximum(f.contract-f.plan,0)+.5*np.maximum(f.plan-f.contract,0)+5*f.emergency)).sum()
    assert abs(cost-annual.loc[variant,'cost'])<.01
    for d in [78,171,265,354]:
        sub=f[f.day==d].sort_values('slot')
        assert np.allclose(sub.contract,z[f'{variant}_{d}_A'])
        assert np.allclose(np.r_[sub.soc_start.iloc[0],sub.soc_end],z[f'{variant}_{d}_E'])
    dd=daily[daily.variant==variant]
    assert abs(dd.cost.sum()-cost)<.01
    checks.append({'variant':variant,'dispatch_rows':len(f),'cost_yuan':float(cost),'annual_difference_yuan':float(cost-annual.loc[variant,'cost'])})
for file,expected in manifest['source_sha256'].items():
    assert hashlib.sha256((S/file).read_bytes()).hexdigest()==expected
sens=pd.read_csv(D/'11_sensitivity_recomputed.csv')
assert len(sens)==50
assert sens.soc_min.min()>-1e-7
assert sens.primal.max()<1e-7 and sens.dual.max()<1e-7
q1=json.loads((S/'q1_summary.json').read_text())
for var,base in [('eta',.9),('loss_share',.5),('usable_capacity',9600),('power',5000)]:
    vals=sens[(sens.parameter==var)&np.isclose(sens.value,base)]
    assert len(vals)==1 and abs(vals.cost.iloc[0]-q1['cost'])<1e-7
curve=pd.read_csv(D/'10_cost_curve.csv');scenarios=pd.read_csv(D/'10_scenarios.csv')
p=np.sort(scenarios.net_demand_kwh)[11]
assert abs(curve.expected_cost_over_price.min()-(p+5*np.maximum(scenarios.net_demand_kwh-p,0).mean()))<1e-6
images=[]
for record in manifest['figures']:
    key=record['id']
    for ext in ['png','pdf','svg']:assert (R/'figures'/(key+'.'+ext)).stat().st_size>1000
    with Image.open(R/'figures'/(key+'.png')) as im:
        dpi=im.info.get('dpi',(0,0));assert min(dpi)>399
        if im.mode=='RGBA':assert im.getchannel('A').getextrema()==(255,255)
        images.append({'id':key,'width_px':im.width,'height_px':im.height,'dpi':dpi})
layout=json.loads((R/'layout_checks.json').read_text())
assert not any(a['text_outside_canvas'] for a in layout)
report={'passed':True,'annual_dispatch_checks':checks,'figure_count':len(images),'sensitivity_solutions':len(sens),
        'sensitivity_max_primal_residual':float(sens.primal.max()),'sensitivity_max_dual_residual':float(sens.dual.max()),
        'source_hashes_unchanged':True,'empirical_quantile_cost_verified':True,'text_outside_canvas':False,'images':images}
(R/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ['images','annual_dispatch_checks']},ensure_ascii=False))
