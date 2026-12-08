"""Fill official workbook copies, correcting the documented 10-minute labels."""
from pathlib import Path
from copy import copy
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from .paths import ROOT, DATA, RESULTS
def clock(i): return f'{i//6:02d}:{(i%6)*10:02d}'
def interval(i,j=None): return clock(i)+'-'+clock(i+1 if j is None else j)
def event_rows(date,e):
    # Merge only consecutive positive intervals; retain the raw 10-minute values separately.
    mask=e>1e-7; rows=[];t=0
    while t<144:
        if not mask[t]:t+=1;continue
        j=t+1
        while j<144 and mask[j]:j+=1
        rows.append([date,interval(t,j),float(e[t:j].sum())]);t=j
    return rows

def prepare_sheet(ws,header,rows):
    # Only template demonstration contents are replaced in an output copy.
    for region in list(ws.merged_cells.ranges):ws.unmerge_cells(str(region))
    oldmax=ws.max_row
    for row in ws.iter_rows():
        for cell in row:cell.value=None
    for j,value in enumerate(header,1):ws.cell(1,j,value)
    for i,row in enumerate(rows,2):
        for j,value in enumerate(row,1):
            c=ws.cell(i,j,value)
            if isinstance(value,(float,np.floating)):c.number_format='0.000000'
            elif isinstance(value,pd.Timestamp):c.number_format='yyyy-mm-dd'
    for c in ws[1]:
        c.font=Font(bold=True,color='174A63');c.fill=PatternFill('solid',fgColor='DEF2F7')
        c.alignment=Alignment(horizontal='center')
    ws.freeze_panes='B2';ws.column_dimensions['A'].width=15

def export_workbook(name,days,output):
    wb=load_workbook(DATA/'附件5'/f'{name}.xlsx')
    notes=[['时间口径','输入数据右端标签00:10对应00:00-00:10；输出修正原模板整体偏移，不改输入附件。'],
           ['单位','计划、调整、紧急、充放电、储电量均kWh；价格元/kWh，费用元。'],
           ['调整购电量','每格最后生效的合同总量，不是相对于原计划的差值。'],
           ['费用','计划表全天购电费=计划费；调整表全天购电费=调整后合同总费用（计划费+调整费）；每日结算表给含紧急电的总费。'],
           ['计分期','2025-02-01至2025-12-31，共334天；1月为训练与保持6000kWh的连续热身。']]
    purchase=[];adjust=[];battery=[];events=[];daily=[]
    for day,r in days.items():
        date=pd.Timestamp('2025-01-01')+pd.Timedelta(days=day);s=r['summary']
        purchase.append([date,*map(float,r['P']),s['plan_kwh'],s['plan_fee']])
        adjust.append([date,*map(float,r['A']),s['contract_kwh'],s['plan_fee']+s['adjust_fee']])
        for k in range(6):
            battery.append([date,interval(24*k,24*(k+1)),float(r['c'][24*k:24*(k+1)].sum()),float(r['d'][24*k:24*(k+1)].sum()),'00:00' if k==0 else ('24:00' if k==1 else None),float(r['E'][0]) if k==0 else (float(r['E'][-1]) if k==1 else None)])
        events+=event_rows(date,r['e'])
        daily.append([date]+[s[k] for k in ['plan_fee','adjust_fee','emergency_fee','cost','contract_kwh','emergency_kwh','curtailed_pv_kwh','unused_contract_kwh']])
    hdr=['日期\\时间']+[interval(t) for t in range(144)]+['全天购电量','全天购电费']
    prepare_sheet(wb['计划购电量'],hdr,purchase)
    if '调整购电量' in wb:prepare_sheet(wb['调整购电量'],hdr,adjust)
    prepare_sheet(wb['充放电量'],['日期','时间段','充电量','放电量','时刻','储电量'],battery)
    prepare_sheet(wb['紧急购电量'],['日期','购电时间段','购电量'],events)
    prepare_sheet(wb.create_sheet('每日结算'),['日期','计划费','调整费','紧急费','总费用','生效合同量','紧急电量','弃光','未用合同'],daily)
    prepare_sheet(wb.create_sheet('口径说明'),['项目','说明'],notes)
    wb.save(output/f'{name}.xlsx')

def export_q1(q1,summary,output):
    wb=load_workbook(DATA/'附件5/result1.xlsx')
    prepare_sheet(wb['计划购电量'],['时间段','购电量'],[[interval(t),float(q1['A'][t])] for t in range(144)])
    rows=[]
    for k in range(6):rows.append([interval(k*24,(k+1)*24),float(q1['c'][k*24:(k+1)*24].sum()),float(q1['d'][k*24:(k+1)*24].sum()),'00:00' if k==0 else ('24:00' if k==1 else None),6000 if k<2 else None])
    prepare_sheet(wb['充放电量'],['时间段','充电量','放电量','时刻','储电量'],rows)
    prepare_sheet(wb.create_sheet('汇总与说明'),['指标','值'],[['全天购电量',summary['purchase_kwh']],['全天购电费',summary['cost']],['时间修正','从00:00-00:10开始，到23:50-24:00结束；原附件只读。'],['充放电量','交流母线侧kWh，充放电效率各90%。']])
    wb.save(output/'result1.xlsx')
