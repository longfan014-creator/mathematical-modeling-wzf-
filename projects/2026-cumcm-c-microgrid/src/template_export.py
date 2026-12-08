"""Export saved dispatch to unchanged official templates."""
from copy import copy
from datetime import datetime
import json
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from .paths import DATA, RESULTS
from .forecast import load_inputs, ForecastBank, mean_past
from .data import read_data
from .model import Config, solve_lp, control
from .export import event_rows


def boundary_dispatch(initial, floating, use_pv):
    data = load_inputs()
    raw = read_data()
    ids = np.arange(351, 365)
    for key in ('load', 'pv', 'price'):
        prediction = mean_past(data[key], ids)
        prediction[0] = raw[key][-1, -1]
        data[key] = np.vstack((data[key], prediction))
    # Latest available bulletin: Dec 31 18:00, covering Jan 1 01:00--18:00.
    hourly = data['pv'][-1, np.arange(1, 25) * 6 % 144].copy()
    hourly[:18] = raw['forecast'][-1, 3, 6:24]
    data['forecast'] = np.concatenate((data['forecast'], np.tile(hourly, (1, 4, 1))))
    bank = ForecastBank(data, 14)
    cfg = Config()
    prices = bank.price[365].copy() if floating else np.tile(data['one'][:, 0], 2)
    prices[0] = data['price'][365, 0] if floating else data['one'][0, 0]
    net = bank.scenarios(365, int(use_pv), 0, cfg.scenarios, cfg.lookahead)
    sol = solve_lp(net, prices, initial, cfg, current_len=144)
    actual_net = (data['load'][365, 0] - data['pv'][365, 0]) / 6
    floor = .8 * data['load'][:365].ravel()[1:].min() / 6
    end, c, d, e, w, _ = control(initial, sol['A'][0], actual_net,
                                sol['E'][1], cfg, data['load'][365, 0]/6, 143, floor)
    assert abs(end-initial-cfg.gain*c+d/cfg.release) < 1e-7
    assert abs(sol['A'][0]+e+d-c-w-actual_net) < 1e-7
    return dict(plan=float(sol['A'][0]), contract=float(sol['A'][0]),
                price=float(prices[0]), charge=c, discharge=d, emergency=e,
                soc_start=initial, soc_end=end, load_kw=float(data['load'][365, 0]),
                pv_kw=float(data['pv'][365, 0]), balance_error=float(abs(sol['A'][0]+e+d-c-w-actual_net)))


def fill_blocks(ws, dispatch):
    styles = [[copy(c._style) for c in row] for row in ws.iter_rows(min_row=2, max_row=7)]
    labels = [[c.value for c in row] for row in ws.iter_rows(min_row=2, max_row=7)]
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.value = None
    for i, (day, block) in enumerate(dispatch.groupby('day', sort=True)):
        for k in range(6):
            r = 2 + i*6+k
            values = [datetime(2025, 1, 1)+pd.Timedelta(days=int(day)) if k==0 else None,
                      labels[k][1], float(block.charge.iloc[k*24:(k+1)*24].sum()),
                      float(block.discharge.iloc[k*24:(k+1)*24].sum()), labels[k][4],
                      float(block.soc_start.iloc[0]) if k==0 else (float(block.soc_end.iloc[-1]) if k==1 else None)]
            for j, value in enumerate(values, 1):
                cell=ws.cell(r,j);cell._style=copy(styles[k][j-1]);cell.value=value


def export_saved(output=None):
    output = RESULTS if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    templates = DATA/'附件5'
    q1 = pd.read_csv(RESULTS/'q1_schedule.csv')
    wb = load_workbook(templates/'result1.xlsx')
    for i, value in enumerate(np.roll(q1.purchase_kwh.to_numpy(), -1), 2):
        wb.worksheets[0].cell(i,2,float(value))
    ws=wb.worksheets[1]
    for k in range(6):
        ws.cell(k+2,2,float(q1.charge_kwh.iloc[k*24:(k+1)*24].sum()))
        ws.cell(k+2,3,float(q1.discharge_kwh.iloc[k*24:(k+1)*24].sum()))
    ws.cell(2,5,float(q1.soc_start_kwh.iloc[0]));ws.cell(3,5,float(q1.soc_end_kwh.iloc[-1]))
    wb.save(output/'result1.xlsx')
    report={}
    for key, name in [('q2','result2'),('q3','result3'),('q4_2','result4-2'),('q4_3','result4-3')]:
        f=pd.read_csv(RESULTS/f'{key}_dispatch.csv.gz')
        assert len(f)==334*144
        tail=boundary_dispatch(float(f.soc_end.iloc[-1]), key.startswith('q4'), key in ('q3','q4_3'))
        shifted={c:np.r_[f[c].to_numpy()[1:],tail[c]].reshape(334,144) for c in ('plan','contract','price')}
        wb=load_workbook(templates/f'{name}.xlsx')
        for sheet, column in [('计划购电量','plan'),('调整购电量','contract')]:
            if sheet not in wb:continue
            ws=wb[sheet]
            for i in range(334):
                for j,value in enumerate(shifted[column][i],2):ws.cell(i+2,j,float(value))
                ws.cell(i+2,146,float(shifted[column][i].sum()))
                p=shifted['plan'][i];a=shifted['contract'][i];price=shifted['price'][i]
                fee=price@p if column=='plan' else price@(p+1.5*np.maximum(a-p,0)+.5*np.maximum(p-a,0))
                ws.cell(i+2,147,float(fee))
        fill_blocks(wb['充放电量'],f)
        ws=wb['紧急购电量'];styles=[copy(c._style) for c in ws[2]]
        for row in ws.iter_rows(min_row=2):
            for c in row:c.value=None
        events=[]
        for day,block in f.groupby('day',sort=True):
            events.extend(event_rows(datetime(2025,1,1)+pd.Timedelta(days=int(day)),block.emergency.to_numpy()))
        if tail['emergency']>1e-7:events.append([datetime(2026,1,1),'00:00-00:10',tail['emergency']])
        for i,row in enumerate(events,2):
            for j,v in enumerate(row,1):
                c=ws.cell(i,j);c._style=copy(styles[j-1]);c.value=v
        wb.save(output/f'{name}.xlsx')
        report[name]={'boundary':tail,'purchase_period':'2025-02-01 00:10 to 2026-01-01 00:10',
                      'battery_period':'2025-02-01 00:00 to 2026-01-01 00:00'}
        original=load_workbook(templates/f'{name}.xlsx')
        check=load_workbook(output/f'{name}.xlsx')
        assert original.sheetnames==check.sheetnames
        for s in original:
            assert [c.value for c in s[1]]==[c.value for c in check[s.title][1]]
            for a,b in zip(s[1],check[s.title][1]):assert a._style==b._style
        for sheet,column in [('计划购电量','plan'),('调整购电量','contract')]:
            if sheet in check:
                actual=np.array([[check[sheet].cell(i+2,j+2).value for j in range(144)] for i in range(334)])
                assert np.allclose(actual,shifted[column],atol=1e-7,rtol=0)
        report[name]['template_headers_and_all_purchase_cells_verified']=True
    (output/'template_export_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    export_saved()
