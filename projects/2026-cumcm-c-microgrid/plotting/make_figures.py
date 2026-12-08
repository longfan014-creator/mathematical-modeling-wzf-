"""Publication figure suite. Read-only source snapshots; all plotted data are exported.
Run: python make_figures.py. Requires numpy pandas scipy matplotlib pillow.
"""
from pathlib import Path
import sys, json, hashlib, warnings, os, logging
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'work_cache')
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageOps, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source_data'; OUT=ROOT/'figures'; PD=ROOT/'plot_data'; PRE=ROOT/'previews'
for p in [OUT,PD,PRE]: p.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'source_model'))
from model import Config,solve_q1
FONT=Path('C:/Windows/Fonts/msyh.ttc')
fm.fontManager.addfont(str(FONT)); FAMILY=fm.FontProperties(fname=str(FONT)).get_name()
BLUE='#2166AC'; GREEN='#21856C'; GOLD='#B08B18'; YELLOW='#E8C95B'; INK='#213847'; GRAY='#607583'
PALEBLUE='#EAF2FA'; PALEGREEN='#E9F4EE'; PALEYELLOW='#FCF5DC'
plt.rcParams.update({'font.family':[FAMILY,'DejaVu Sans'],'font.size':9,'axes.titlesize':10.5,'axes.labelsize':9,
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':GRAY,'ytick.color':GRAY,
 'axes.edgecolor':'#91A4AE','axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
 'axes.unicode_minus':False,'grid.color':'#DCE5E8','grid.linewidth':.55,'grid.alpha':.65,
 'legend.frameon':False,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'path','savefig.facecolor':'white','figure.facecolor':'white','mathtext.fontset':'dejavusans'})
z=np.load(SRC/'plot_data.npz'); ann=pd.read_csv(SRC/'annual_comparison.csv').set_index('variant')
daily=pd.read_csv(SRC/'daily_metrics.csv',parse_dates=['date']); q1=json.loads((SRC/'q1_summary.json').read_text())
days=[78,171,265,354]; dates=['2025-03-20','2025-06-21','2025-09-23','2025-12-21']
seasons=['春季代表日','夏季代表日','秋季代表日','冬季代表日']; hour=np.arange(144)/6
names={'q2':'问题二','q3':'问题三','q4_2':'问题四·历史预测','q4_3':'问题四·预报更新'}
records=[]; qa=[]; booklet=PdfPages(ROOT/'全部图件_科研图册.pdf')
cuts=np.quantile(z['one'][:,0],[1/3,2/3])

def axes_clean(ax):
    ax.grid(axis='y',zorder=0); ax.set_axisbelow(True)
def title(fig,main,sub=''):
    fig.suptitle(main,x=.075,y=.985,ha='left',fontsize=14,fontweight='bold',color=INK)
    if sub: fig.text(.075,.925,sub,fontsize=8.5,color=GRAY,ha='left',va='top')
def foot(fig,text): fig.text(.075,.025,text,fontsize=7.5,color=GRAY,va='bottom')
def new_axes(rows=1,cols=1,size=(7.2,4.5),**kw):
    fig,axs=plt.subplots(rows,cols,figsize=size,**kw)
    fig.subplots_adjust(left=.10,right=.93,bottom=.14,top=.84,hspace=.5,wspace=.42)
    for a in np.asarray(axs).ravel(): axes_clean(a)
    return fig,axs
def datafile(name,frame):
    frame.to_csv(PD/(name+'.csv'),index=False,encoding='utf-8-sig')
def save(fig,key,caption,location,notes,sources):
    fig.canvas.draw(); renderer=fig.canvas.get_renderer(); fw,fh=fig.canvas.get_width_height()
    outside=[]
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            b=t.get_window_extent(renderer)
            if b.width and b.height and (b.x0 < -2 or b.y0 < -2 or b.x1>fw+2 or b.y1>fh+2): outside.append(t.get_text())
    qa.append({'figure':key,'text_outside_canvas':outside})
    for ext in ['pdf','svg','png']: fig.savefig(OUT/(key+'.'+ext),dpi=400)
    fig.savefig(PRE/(key+'.png'),dpi=130)
    booklet.savefig(fig)
    records.append(dict(id=key,caption=caption,location=location,notes=notes,sources=sources,
                        width_mm=round(fig.get_figwidth()*25.4,1),height_mm=round(fig.get_figheight()*25.4,1)))
    plt.close(fig); print('DONE',key,flush=True)
def box(ax,x,y,w,h,text,color=PALEBLUE,edge=BLUE,fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.016',
                              fc=color,ec=edge,lw=.85))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,linespacing=1.65,color=INK)
def arrow(ax,a,b,color=GRAY,style='-|>',rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=12,lw=1.2,color=color,
                                connectionstyle=f'arc3,rad={rad}',shrinkA=3,shrinkB=3))
def bands(ax,p):
    cls=np.digitize(p,cuts); colors=[PALEBLUE,PALEGREEN,PALEYELLOW]
    starts=np.r_[0,np.flatnonzero(np.diff(cls))+1,144]
    for a,b in zip(starts[:-1],starts[1:]): ax.axvspan(a/6,b/6,color=colors[cls[a]],zorder=0,lw=0)
def timeaxis(ax): ax.set(xlim=(0,24),xticks=np.arange(0,25,4),xlabel='时刻 / h')
def bandnote(): return f'底色：低 / 中 / 高价格；阈值 {cuts[0]:.4f}、{cuts[1]:.4f} 元/kWh（附件1三分位数，非官方峰谷分类）。'

# 01 — progressive framework
fig=plt.figure(figsize=(7.2,9.2)); ax=fig.add_axes([.045,.07,.91,.81]); ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
title(fig,'四个问题的递进求解框架','统一物理约束，逐步引入供需不确定性、预报更新与波动电价')
texts=[('01  确定性单日优化','给定供需与电价 → 144步线性规划\n日首末电量相等；求得充放电互斥最优解','33,801.48 元\n单日最低费用',PALEBLUE,BLUE),
 ('02  供需不确定下的计划','同星期负载均值 + 历史光伏均值\n14个误差情景；两日288步规划 + 期末电量估价','节省 27.16%\n相对同情景无储能',PALEGREEN,GREEN),
 ('03  预报更新与合同调整','每6小时更新光伏预报；修正负载偏差\n滚动重优化；按式(22)比较保持 / 调整合同','紧急电量 ↓88.20%\n相对问题二',PALEYELLOW,GOLD),
 ('04  波动电价下的策略','未来电价未知 → 14日同时段均价预测\n分别重求零点计划与日内更新策略','费用 ↓0.1546%\n更新策略相对历史预测',PALEBLUE,BLUE)]
for i,(a,b,c,fc,ec) in enumerate(texts):
    y=.78-i*.237
    box(ax,.04,y,.61,.16,a+'\n'+b,fc,ec,9.5)
    box(ax,.71,y+.023,.25,.114,c,'white',ec,9)
    arrow(ax,(.655,y+.08),(.704,y+.08),ec)
    if i<3: arrow(ax,(.345,y-.002),(.345,y-.067))
ax.text(.5,.014,'跨日状态连续  +  设备约束  +  实际执行回算  +  对照与灵敏度检验',ha='center',fontsize=9,color=GREEN)
foot(fig,'问题二至四：正式运行期为2025年2月1日至12月31日，共334天；各百分比的比较基准不同。')
save(fig,'01_framework','四个问题的递进求解框架：从确定性线性规划到波动电价下的滚动合同调整。','§2 问题分析末尾','问题四为预测电价驱动的滚动LP，未标成电价情景两阶段随机规划。',['q1_summary.json','annual_comparison.csv','source_model/model.py'])

# 02 — energy accounting
fig=plt.figure(figsize=(7.2,5.8));ax=fig.add_axes([.045,.13,.91,.71]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
title(fig,'光储微电网的能量流与物理约束','箭头表示电能流向；图中流量均按10分钟电量计（kWh）')
box(ax,.015,.62,.23,.19,'外部电网\n计划 / 合同 + 紧急供电',PALEBLUE,BLUE,9)
box(ax,.015,.12,.23,.19,'光伏阵列\n发电量 '+r'$V_t\Delta$',PALEGREEN,GREEN,10)
box(ax,.405,.40,.19,.19,'微网母线\n能量平衡','white',GRAY,10)
box(ax,.755,.62,.23,.19,'小区负载\n需求 '+r'$L_t\Delta$',PALEBLUE,BLUE,10)
box(ax,.755,.12,.23,.19,'储能电池\n内部电量 $E_t$',PALEYELLOW,GOLD,10)
arrow(ax,(.245,.7),(.40,.53),BLUE); ax.text(.28,.665,'$A_t+e_t$',fontsize=11,color=BLUE)
arrow(ax,(.245,.22),(.40,.445),GREEN);ax.text(.265,.29,r'$V_t\Delta$',fontsize=11,color=GREEN)
arrow(ax,(.60,.54),(.75,.7),BLUE);ax.text(.62,.67,r'$L_t\Delta$',fontsize=11,color=BLUE)
arrow(ax,(.60,.43),(.76,.25),GOLD);ax.text(.69,.39,'充电 $c_t$',fontsize=9,color=GOLD)
arrow(ax,(.77,.16),(.57,.40),GREEN,rad=-.2);ax.text(.57,.16,'放电 $u_t$',fontsize=9,color=GREEN)
arrow(ax,(.50,.60),(.50,.85),GRAY);ax.text(.5,.92,'未使用供给 $w_t$\n弃光 $w_t^v$ + 未用合同 $w_t^g$',ha='center',fontsize=9)
ax.text(.5,.015,r'$A_t+e_t+V_t\Delta+u_t=L_t\Delta+c_t+w_t$',ha='center',fontsize=12,color=INK)
foot(fig,'1200 ≤ E ≤ 10800 kWh；充 / 放电功率 ≤ 5000 kW；往返效率 η = 0.9。\n仅问题一：E₀ = Eₜ = 6000 kWh；问题二至四跨日连续。eₜ为紧急购电，不是失负荷；问题一 Aₜ = Pₜ。')
save(fig,'02_energy_flow','光储微电网能量流动及物理约束示意图。','§1 或符号说明之前','功率乘Δ后换算电量；w_t为总富余供给，弃光单独用w_t^v。',['source_model/model.py'])

# 03 — input exploration
fig,axs=new_axes(2,1,(7.2,5.6),sharex=True,gridspec_kw={'height_ratios':[2,1]})
title(fig,'典型日供需结构与分时电价','附件1；所有观测按时段左端点对齐，Δ = 1/6 h')
p,l,v=z['one'].T;n=l-v
axs[0].plot(hour,l,c=BLUE,lw=1.5,label='负载 $L_t$');axs[0].plot(hour,v,c=GREEN,lw=1.5,label='光伏 $V_t$')
axs[0].plot(hour,n,c=GOLD,lw=1.5,ls='--',label='净负载功率 $L_t-V_t$')
axs[0].fill_between(hour,n,0,where=n<0,color=YELLOW,alpha=.45,label='光伏富余区间')
axs[0].axhline(0,c=GRAY,lw=.7);axs[0].set_ylabel('功率 / kW');axs[0].legend(ncol=2,loc='upper left',fontsize=8)
bands(axs[1],p);axs[1].step(np.r_[hour,24],np.r_[p,p[-1]],where='post',c=BLUE,lw=1.3)
axs[1].set_ylabel('电价 / (元/kWh)');timeaxis(axs[1]);axs[0].set_xlim(0,24)
foot(fig,bandnote()+'\n光伏富余可用于充电；实际移峰收益还取决于电价差、储能损耗、容量及功率限制。')
datafile('03_typical_day',pd.DataFrame({'hour':hour,'load_kw':l,'pv_kw':v,'net_power_kw':n,'net_energy_kwh':n/6,'price':p}))
save(fig,'03_netload_price','典型日负载、光伏、净负载功率与电价：供需时序错位为储能调配提供条件。','§5.1.1 建模之前','负净负载区域表示光伏富余，并不直接等同可实现套利收益。',['plot_data.npz:one'])

# 04 — four seasonal days, four strategies
panellimit=max(z[f'{variant}_{d}_A'].max() for variant in names for d in days)*1.08
selected=[]
for j,(variant,name) in enumerate(names.items()):
    fig,axs=new_axes(2,2,(9.2,6.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.905,top=.82,bottom=.16,wspace=.43,hspace=.57)
    title(fig,name+'：四个代表日的购电与储电轨迹','左轴为每10分钟合同电量；右轴为电池内部电量，所有面板采用统一范围')
    for k,(ax,d,date,season) in enumerate(zip(axs.ravel(),days,dates,seasons)):
        A=z[f'{variant}_{d}_A'];E=z[f'{variant}_{d}_E'];p=z[f'{variant}_{d}_price']
        bands(ax,p);ax.bar(hour,A,width=1/6,align='edge',color=BLUE,alpha=.8,lw=0,zorder=2)
        twin=ax.twinx();twin.plot(np.arange(145)/6,E,color=GREEN,lw=1.5)
        twin.set(ylim=(0,12000),yticks=[0,6000,12000]);twin.tick_params(axis='y',colors=GREEN,labelsize=8)
        twin.axhline(1200,c=GREEN,lw=.55,ls=':');twin.axhline(10800,c=GREEN,lw=.55,ls=':')
        twin.set_ylabel('电池电量 / kWh',color=GREEN,fontsize=8)
        ax.set_title(f'({chr(97+k)}) {date}  {season}',loc='left',fontsize=9.5,pad=9)
        ax.text(.02,.95,f'合同量 {A.sum():,.0f} kWh',transform=ax.transAxes,ha='left',va='top',fontsize=8,
                bbox=dict(fc='white',alpha=.85,ec='none',pad=2))
        ax.set_ylim(0,panellimit);timeaxis(ax);ax.set_ylabel('合同电量 / kWh',fontsize=8)
        frame=pd.DataFrame({'hour':hour,'contract_kwh':A,'soc_start_kwh':E[:-1],'soc_end_kwh':E[1:],'price':p})
        datafile(f'04_{variant}_{date}',frame)
        row=daily[(daily.variant==variant)&(daily.day==d)].iloc[0]
        selected.append({'strategy':variant,'date':date,**{s:row[s] for s in ['contract_kwh','cost','emergency_kwh','initial_soc','final_soc']}})
    fig.legend(handles=[Patch(fc=BLUE,label='合同电量 $A_t$'),Line2D([0],[0],c=GREEN,label='电池电量 $E_t$'),
                        Patch(fc=PALEBLUE,label='低价格'),Patch(fc=PALEGREEN,label='中价格'),Patch(fc=PALEYELLOW,label='高价格')],
               ncol=5,loc='upper center',bbox_to_anchor=(.5,.91),fontsize=8.5)
    foot(fig,bandnote()+'\n绿色虚线为1200 / 10800 kWh设备边界；价格背景只辅助读图，不参与调度计算。')
    save(fig,f'04{chr(97+j)}_{variant}_seasonal',f'{name}在四个代表日的合同购电量与电池电量轨迹。',f'{name}结果分析，明细表可移附录','双轴因量纲不同而设置；所有策略与日期统一左轴及右轴范围。',['plot_data.npz','daily_metrics.csv'])
datafile('04_selected_summary',pd.DataFrame(selected))

# 05 — rolling window
fig=plt.figure(figsize=(7.2,5.7));ax=fig.add_axes([.07,.19,.86,.65]);ax.set(xlim=(-6,76),ylim=(-.6,3.3));ax.axis('off')
title(fig,'两日规划与跨日状态传递','零点求解288步，仅签订并执行当天合同；次日从真实剩余电量重新求解')
for x in [0,24,48,72]:
    ax.plot([x,x],[-.2,3],c='#DCE5E8',lw=.8);ax.text(x,3.1,f'{x} h',ha='center',fontsize=9)
for i,start in enumerate([0,24]):
    y=2.1-i*1.2
    ax.add_patch(Rectangle((start,y),24,.56,fc=PALEBLUE,ec=BLUE,lw=1));ax.text(start+12,y+.28,'当日144步\n合同执行',ha='center',va='center',fontsize=9)
    ax.add_patch(Rectangle((start+24,y),24,.56,fc=PALEGREEN,ec=GREEN,lw=1,ls='--'));ax.text(start+36,y+.28,'次日144步\n辅助预测',ha='center',va='center',fontsize=9)
    ax.text(start+48,y-.10,r'$-\lambda v_h\bar E_H$',ha='center',va='top',fontsize=10,color=GOLD)
ax.text(-3,2.37,'日 d',ha='right');ax.text(21,1.17,'日 d+1',ha='right')
arrow(ax,(24,2.04),(24,1.54),GREEN);ax.text(26,1.81,r'$E_{d+1,0}=E_{d,144}$',fontsize=10,color=GREEN)
ax.text(36,-.25,'整体优化 → 执行当天 → 传递真实电量 → 窗口前移',ha='center',fontsize=10)
foot(fig,'问题三、四日内更新时：窗口为“当天剩余时段 + 完整次日”，步数随更新时刻缩短。\nvₕ为末四小时预测均价经放电效率折算的估价，不是已知市场边际价值或实际收入。')
save(fig,'05_rolling_horizon','两日滚动规划与跨日储电状态传递；期末电量估价用于评价后续使用价值。','§5.2.3 情景规划附近','日内更新仍以次日24:00为终点，不能将每次更新都画成恒定288步。',['source_model/model.py'])

# 06 — annual and monthly cost comparison
fig,axs=new_axes(2,1,(8.5,6.0),gridspec_kw={'height_ratios':[1.8,1]})
title(fig,'储能策略的全年费用表现','2025年2月1日至12月31日；334天实际账单，保留所有日期')
a=daily[daily.variant=='q2'].set_index('date');b=daily[daily.variant=='q2_no_storage'].set_index('date');x=a.index
axs[0].plot(x,b.cost/1e4,c=GOLD,lw=.9,label='同情景无储能');axs[0].plot(x,a.cost/1e4,c=BLUE,lw=.9,label='问题二策略')
axs[0].fill_between(x,a.cost/1e4,b.cost/1e4,where=b.cost>=a.cost,color=GREEN,alpha=.13)
axs[0].fill_between(x,a.cost/1e4,b.cost/1e4,where=b.cost<a.cost,color=YELLOW,alpha=.5)
axs[0].set_ylabel('日费用 / 万元');axs[0].set_ylim(bottom=0);axs[0].legend(ncol=2);axs[0].xaxis.set_major_locator(mdates.MonthLocator(interval=2));axs[0].xaxis.set_major_formatter(mdates.DateFormatter('%m月'))
comp=pd.DataFrame({'date':x,'q2_cost':a.cost.values,'no_storage_cost':b.cost.values});comp['saving']=comp.no_storage_cost-comp.q2_cost
mon=comp.set_index('date').resample('MS').sum();axs[1].bar(mon.index.month,mon.saving/1e4,color=GREEN,width=.62)
axs[1].set(xlabel='月份',ylabel='月度节省 / 万元',xticks=range(2,13));axs[1].axhline(0,c=GRAY,lw=.7)
foot(fig,f'累计节省 {(b.cost.sum()-a.cost.sum())/1e4:,.2f} 万元（{100*(1-a.cost.sum()/b.cost.sum()):.2f}%）。上图黄色区域表示当日策略费用较高。')
datafile('06a_daily_costs',comp);datafile('06a_monthly_savings',mon.reset_index())
save(fig,'06a_q2_annual_cost','问题二与同情景无储能基准的逐日费用及月度节省。','§5.2.6 全年SOC图后','累计节省为504.26万元；50.51万元为问题二紧急购电费。逐日对照不能证明所有日期都节省。',['daily_metrics.csv'])
fig,axs=new_axes(2,1,(8.5,6.0),gridspec_kw={'height_ratios':[1.8,1]})
title(fig,'波动电价下：预测信息与费用变化','同一334天运行期；“提前已知当天电价”仅作为信息对照，非全局最优下界')
keys=['q4_2','q4_3','q4_3_knownprice'];labels=['历史预测','预报更新','更新 + 已知当天电价']
for key,label,col,ls in zip(keys,labels,[BLUE,GREEN,GOLD],['-','--',':']):
    r=daily[daily.variant==key].set_index('date');axs[0].plot(r.index,r.cost/1e4,c=col,lw=.9,ls=ls,label=label)
axs[0].set(ylabel='日费用 / 万元',ylim=(0,None));axs[0].legend(ncol=3,fontsize=8)
axs[0].xaxis.set_major_locator(mdates.MonthLocator(interval=2));axs[0].xaxis.set_major_formatter(mdates.DateFormatter('%m月'))
tab=daily[daily.variant.isin(keys)].pivot(index='date',columns='variant',values='cost');m=tab.resample('MS').sum();delta=m.q4_2-m.q4_3
axs[1].bar(delta.index.month,delta/1e4,color=np.where(delta>=0,GREEN,GOLD),width=.62);axs[1].axhline(0,c=GRAY,lw=.7)
axs[1].set(xlabel='月份',ylabel='更新策略节省 / 万元',xticks=range(2,13))
foot(fig,'更新相对历史预测净节省2.21万元（0.1546%）；上图为实际账单，未将期末储电估价记为收入。\n提前知价的收益需统一期末储电估值；全年合计较低并不表示逐日均较低。')
datafile('06b_q4_daily',tab.reset_index());datafile('06b_q4_monthly',m.assign(update_saving=delta).reset_index())
save(fig,'06b_q4_annual_cost','波动电价下的逐日费用及预报更新策略的月度净节省。','§5.4.3 费用分析','已知价格只是同一方法的信息对照，不标为理想信息下界。',['daily_metrics.csv','annual_comparison.csv'])

# 07 — forecast accuracy
hist_l=[];hist_v=[]
for d in range(365):
    ids=np.arange(max(0,d-14),d);same=ids[(d-ids)%7==0]
    def avg(key,idx):
        if not len(idx):return np.zeros(144)
        arr=z[key][idx].copy();valid=np.ones_like(arr)
        if 0 in idx: arr[idx==0,0]=0;valid[idx==0,0]=0
        return arr.sum(0)/np.maximum(valid.sum(0),1)
    hist_l.append(avg('load',same if len(same) else ids));hist_v.append(avg('pv',ids))
hist_l=np.asarray(hist_l);hist_v=np.asarray(hist_v)
err_l=np.abs(z['load'][31:]-hist_l[31:]).mean(0);err_v=np.abs(z['pv'][31:]-hist_v[31:]).mean(0)
windows=pd.read_csv(SRC/'january_window_selection.csv')
fig,axs=new_axes(1,2,(8.5,4.5),gridspec_kw={'width_ratios':[1,1.65]})
title(fig,'预测窗口选择与误差的日内分布','窗口筛选使用1月8—31日；分时误差使用2—12月334天，两个统计范围分开报告')
bars=axs[0].bar(range(3),windows.jan_mae_kw,color=[BLUE,GREEN,YELLOW],edgecolor=[BLUE,GREEN,GOLD],width=.58)
axs[0].bar_label(bars,fmt='%.2f',padding=4,fontsize=9);axs[0].set(xticks=range(3),xticklabels=['W=7','W=14','W=28'],ylabel='净负载 MAE / kW',ylim=(0,245));axs[0].set_title('(a) 历史窗口选择',loc='left')
axs[1].plot(hour,err_l,c=BLUE,lw=1.6,label='负载预测');axs[1].plot(hour,err_v,c=GREEN,lw=1.6,ls='--',label='光伏预测')
axs[1].legend();axs[1].set(ylabel='分时 MAE / kW',ylim=(0,None));timeaxis(axs[1]);axs[1].set_title('(b) 日内预测误差',loc='left')
foot(fig,'分时MAE按同一时刻跨日平均计算，不先按日平均；图(b)采用零点历史均值预测，未用未来观测修正。')
datafile('07_forecast_intraday',pd.DataFrame({'hour':hour,'load_mae_kw':err_l,'pv_mae_kw':err_v}));datafile('07_window_selection',windows)
save(fig,'07_forecast_accuracy','历史窗口下的净负载预测MAE与负载、光伏预测误差的日内分布。','§5.2.2 预测方法','193.69/188.40/200.74是净负载MAE；441.42是光伏功率MAE(kW)，不能当作改报收益(元)。',['plot_data.npz','january_window_selection.csv'])

# 08 — contract update timeline
fig=plt.figure(figsize=(8.5,5.7));ax=fig.add_axes([.045,.15,.91,.7]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
title(fig,'日内预报更新与合同调整机制','当天合同以零点原计划 Pₜ 为参照；已执行时段不再参与调整')
arrow(ax,(.04,.82),(.97,.82),BLUE)
for x,h in zip([.09,.31,.53,.75,.94],[0,6,12,18,24]):
    ax.plot(x,.82,'o',color=GREEN if h in [6,12,18] else BLUE,ms=6);ax.text(x,.9,f'{h}:00',ha='center',fontsize=10)
ax.text(.09,.69,'形成原计划\n$P_t$',ha='center',fontsize=9)
for x in [.31,.53,.75]: ax.text(x,.69,'新预报 + 当前观测\n更新实际储电量',ha='center',fontsize=8)
box(ax,.15,.39,.30,.14,'同一新信息下求解\n保持合同 $J^{keep}$',PALEBLUE,BLUE,9)
box(ax,.55,.39,.30,.14,'同一新信息下求解\n允许调整 $J^{new}$',PALEGREEN,GREEN,9)
arrow(ax,(.53,.63),(.3,.54));arrow(ax,(.53,.63),(.7,.54))
box(ax,.25,.13,.50,.15,r'$J^{keep}-J^{new}>10^{-6}$'+'\n满足则改报，否则保持；两者均更新充放电',PALEYELLOW,GOLD,9)
arrow(ax,(.3,.38),(.38,.29));arrow(ax,(.7,.38),(.62,.29))
foot(fig,'结算规则：原计划 pₜPₜ + 增购 1.5pₜ(Aₜ−Pₜ)⁺ + 取消费 0.5pₜ(Pₜ−Aₜ)⁺ + 紧急费 5pₜeₜ。\n主模型取消不退款且允许富余不用，因此取 Aₜ ≥ Pₜ；最终差额只结算一次，不重复累计历次调整。')
save(fig,'08_update_timeline','日内预报更新、同信息方案比较与合同调整判据。','§5.3.1 或§5.3.3','1.5p为追加合同电量的价格，0.5p为取消费，均不是实际使用偏差罚金。',['source_model/model.py','q3_optimization_log.csv'])

# 09 — planned vs amended contract and emergency metrics
d=78;P=z[f'q3_{d}_P'];A=z[f'q3_{d}_A'];p=z[f'q3_{d}_price'];e=z[f'q3_{d}_e']
fig,axs=new_axes(2,1,(7.8,5.8),gridspec_kw={'height_ratios':[2,1]})
title(fig,'2025-03-20：零点原计划与最终合同','合同量 Aₜ 不包含紧急购电 eₜ；上调以最终合同相对零点计划的差额计算')
xx=np.r_[hour,24];pp=np.r_[P,P[-1]];aa=np.r_[A,A[-1]]
axs[0].step(xx,pp,where='post',c=BLUE,lw=1.3,label='零点原计划 $P_t$')
axs[0].step(xx,aa,where='post',c=GREEN,lw=1.2,ls='--',label='最终合同 $A_t$')
axs[0].fill_between(xx,pp,aa,step='post',where=aa>pp+1e-7,color=YELLOW,alpha=.6,label='新增合同电量')
axs[0].set(ylabel='电量 / kWh',ylim=(0,None),xlim=(0,24));axs[0].legend(ncol=3,fontsize=8)
delta=A-P;fee=1.5*p@np.maximum(delta,0)+.5*p@np.maximum(-delta,0)
axs[1].bar(hour,delta,width=1/6,align='edge',color=GOLD,alpha=.8);axs[1].axhline(0,c=GRAY,lw=.65);timeaxis(axs[1]);axs[1].set_ylabel('合同上调量 / kWh')
foot(fig,f'当日合同调整费 {fee:,.2f} 元；紧急购电量 {e.sum():.2f} kWh。主规则下不存在低于原计划的蓝色取消区。\n全年紧急电量降幅88.20%；紧急购电费降幅为{100*(1-ann.loc["q3","emergency_fee"]/ann.loc["q2","emergency_fee"]):.2f}%，二者不可混用。')
datafile('09_contract_revision',pd.DataFrame({'hour':hour,'plan_kwh':P,'contract_kwh':A,'increase_kwh':delta,'price':p,'emergency_kwh':e}))
save(fig,'09_contract_revision','3月20日零点原计划、最终合同及上调电量。','§5.3.4 结果分析','12月21日无合同调整，故改用四个代表日中存在调整的3月20日。A_t不是含紧急量的全部外网供电，全部外网供电为A_t+e_t。',['plot_data.npz','annual_comparison.csv'])

# 10 — exact empirical newsvendor threshold, not a battery optimum
d=265;t=120;ids=np.arange(d-14,d)
res=(z['load'][ids]-z['pv'][ids])-z['pred'][ids,0,:144]
N=(z['pred'][d,0,t]+res[:,t])/6
order=np.sort(N);quant=order[int(np.ceil(.8*len(order)))-1];opt=max(0,quant)
grid=np.unique(np.r_[np.linspace(0,max(N.max()*1.12,opt*1.2,1),400),np.maximum(N,0),opt])
cost=grid+5*np.maximum(N[:,None]-grid,0).mean(0)
fig,axs=new_axes(1,2,(8.3,4.9));fig.subplots_adjust(bottom=.23,wspace=.42)
title(fig,'80%分位数：单时段购电成本权衡','2025-09-23 20:00的14个历史误差情景；无电池单时段示例，不替代完整储能优化')
counts,edges,_=axs[0].hist(N,bins=6,color=PALEGREEN,ec=GREEN,linewidth=1)
axs[0].axvline(opt,c=GOLD,lw=1.6,ls='--',label=f'经验80%分位点\n{opt:.1f} kWh')
axs[0].set(xlabel='情景净需求 N / kWh',ylabel='情景数量');axs[0].legend(fontsize=8)
axs[1].plot(grid,cost,c=BLUE,lw=1.7);axs[1].plot(opt,opt+5*np.maximum(N-opt,0).mean(),'o',c=GOLD,ms=6)
axs[1].axvline(opt,c=GOLD,ls=':',lw=1);axs[1].set(xlabel='计划购电量 P / kWh',ylabel='归一化期望成本 J/p / kWh',xlim=(0,1000),xticks=np.arange(0,1001,200))
axs[1].text(.04,.93,r'$J/p=P+5\,\mathbb{E}(N-P)^+$',transform=axs[1].transAxes,va='top',fontsize=10)
foot(fig,'14个等权离散情景：最优量取排序后第12个需求值（再与0取大），不用插值分位数。\n该结论来自普通购电与五倍紧急购电的边际成本平衡，不涉及1.5倍追加合同与0.5倍取消费。')
datafile('10_scenarios',pd.DataFrame({'historical_day':ids,'net_demand_kwh':N,'residual_kw':res[:,t]}));datafile('10_cost_curve',pd.DataFrame({'P_kwh':grid,'expected_cost_over_price':cost}))
save(fig,'10_quantile_tradeoff','单时段净需求经验分布与期望购电成本：五倍紧急购电价格下的80%分位数解释。','§5.2.4 公式(14)附近','这是无储能单时段成本模型，不是全文采用的机会约束调度；6个等宽直方箱，无平滑。',['plot_data.npz','source_model/model.py'])

# 11 — solve the true LP anew for efficiency, split, capacity, power
data={'one':z['one']};sens=[]
for var,vals in [('eta',np.linspace(.7,1,13)),('loss_share',np.linspace(0,1,11)),('usable_capacity',np.linspace(4800,12000,13)),('power',np.linspace(2000,8000,13))]:
    for val in vals:
        kwargs={var:float(val)} if var!='usable_capacity' else {'emin':6000-val/2,'emax':6000+val/2}
        _,r=solve_q1(data,Config(**kwargs));sens.append({'parameter':var,'value':val,**r})
sens=pd.DataFrame(sens);datafile('11_sensitivity_recomputed',sens)
fig,axs=new_axes(2,2,(8.8,6.5));fig.subplots_adjust(hspace=.62,bottom=.18)
title(fig,'储能参数灵敏度：重新求解问题一线性规划','各曲线只改变一个参数；基准 η=0.9、α=0.5、可用容量9600 kWh、功率5000 kW')
for ax,var,label,col,base,k in zip(axs.ravel(),['eta','loss_share','usable_capacity','power'],
        ['往返效率 η','损耗分配系数 α','可用容量 / kWh','充 / 放电功率上限 / kW'],[BLUE,GREEN,GOLD,BLUE],[.9,.5,9600,5000],range(4)):
    f=sens[sens.parameter==var];ax.plot(f.value,f.cost/1e4,'o-',c=col,lw=1.4,ms=3)
    ax.axvline(base,c=GRAY,lw=.8,ls=':');ax.axhline(q1['cost']/1e4,c=GRAY,lw=.6,ls='--')
    ax.set(xlabel=label,ylabel='单日最优费用 / 万元');ax.set_title(f'({chr(97+k)}) '+('充放电功率上限' if var=='power' else label.split(' / ')[0]),loc='left')
    if var=='loss_share':ax.text(.98,.90,'往返效率固定为0.9',transform=ax.transAxes,fontsize=8,va='top',ha='right')
foot(fig,'虚线：基准费用 / 参数。容量扫描以6000 kWh为中心对称改变上下界，为补充数值试验。\n原文“相对偏差≤1.14%”只对应α=0、0.5、1的损耗分配对照，不能推广到η∈[0.7,1]的效率扫描。')
save(fig,'11_storage_sensitivity','问题一最优费用对往返效率、损耗分配、可用容量及功率上限的响应。','§6.1 与§6.4','新增扫描逐点调用原LP重新求解，记录全部参数和最优性残差；容量变化是补充假设。',['plot_data.npz:one','source_model/model.py','q1_summary.json'])

# 12 — cost components with separate temporal scales
fig,axs=new_axes(1,2,(8.7,4.9),gridspec_kw={'width_ratios':[.85,2.6]});fig.subplots_adjust(wspace=.44,bottom=.22)
title(fig,'费用构成：单日结果与334天结果分别比较','计划购电、合同调整与紧急购电按实际费用分解，避免混合不同统计时长')
bars=axs[0].bar([0],[q1['cost']/1e4],color=BLUE,width=.5);axs[0].bar_label(bars,fmt='%.4f',padding=4,fontsize=9)
axs[0].set(xticks=[0],xticklabels=['问题一'],ylabel='单日费用 / 万元',ylim=(0,4.3));axs[0].set_title('(a) 单日',loc='left')
keys=['q2','q3','q4_2','q4_3'];bottom=np.zeros(4)
for col,label,color,hatch in [('plan_fee','计划费',BLUE,None),('adjust_fee','调整费',GREEN,'///'),('emergency_fee','紧急费',YELLOW,'...')]:
    vals=ann.loc[keys,col].to_numpy()/1e4;axs[1].bar(range(4),vals,bottom=bottom,color=color,edgecolor=INK if hatch else 'white',lw=.3,hatch=hatch,width=.58,label=label);bottom+=vals
for x,y in enumerate(bottom):axs[1].text(x,y+20,f'{y:.2f}',ha='center',fontsize=8.5)
axs[1].set(xticks=range(4),xticklabels=['问题二','问题三','问题四\n历史预测','问题四\n预报更新'],ylabel='334天费用 / 万元',ylim=(0,1650));axs[1].set_title('(b) 相同334天运行期',loc='left');axs[1].legend(ncol=3,loc='upper center',fontsize=8)
foot(fig,'问题二→三：总费用增加636.13元，但紧急购电量下降88.20%；问题四更新相对历史预测节省0.1546%。\n这些差异同时受供需预测、合同机制、电价及状态演化影响，不直接解释为单一“信息缺失成本”。')
datafile('12_cost_components',ann.loc[keys,['plan_fee','adjust_fee','emergency_fee','cost']].reset_index())
save(fig,'12_cost_components','问题一单日费用与问题二至四同运行期的费用构成。','§5.4.3 表12附近','单日与全年结果分轴；只画模型实际收取的费用，不虚构超用惩罚或盈余收入。',['annual_comparison.csv','q1_summary.json'])

# 13 — yearly patterns; shared color scale and explicit missing cell
fig,axs=new_axes(1,2,(8.8,5.0),sharey=True);fig.subplots_adjust(left=.085,right=.88,wspace=.17,bottom=.17,top=.82)
title(fig,'全年负载与光伏出力的时空结构','2025年365天 × 每天144时段；原始观测连续左移对齐，不进行日内平滑')
from matplotlib.colors import LinearSegmentedColormap,Normalize
cmap=plt.get_cmap('YlGnBu').copy()
cmap.set_bad('#D4D9DC');vmax=max(z['load'].max(),z['pv'].max());norm=Normalize(0,vmax)
dt=pd.date_range('2025-01-01','2025-12-31');ticks=[0,59,120,181,243,304,364]
for ax,key,label in zip(axs,['load','pv'],['(a) 小区负载','(b) 光伏出力']):
    arr=z[key].copy();arr[0,0]=np.nan
    im=ax.imshow(arr.T,origin='lower',aspect='auto',extent=(-.5,364.5,0,24),cmap=cmap,norm=norm,interpolation='nearest',rasterized=True)
    ax.set(xticks=ticks,xticklabels=['1月','3月','5月','7月','9月','11月','12末'],yticks=np.arange(0,25,4),xlabel='日期');ax.tick_params(axis='x',labelsize=8)
    ax.set_title(label,loc='left');ax.grid(False)
    export=pd.DataFrame(arr,index=dt,columns=[f'hour_{i/6:.4f}' for i in range(144)]);datafile('13_'+key+'_matrix',export.reset_index(names='date'))
axs[0].set_ylabel('日内时刻 / h');cax=fig.add_axes([.905,.20,.018,.60]);fig.colorbar(im,cax=cax,label='功率 / kW')
foot(fig,'两图共享0至全年观测最大值的色标；灰色表示首日0:00无原始观测，未将启动占位零值当成真实数据。')
save(fig,'13_annual_heatmaps','2025年负载与光伏功率热力图：展示季节变化与日内分布。','§2 或§5.2.1','365天全部观测；首日0:00缺测显示灰色；共享色标，无平滑或截断。',['plot_data.npz:load,pv'])

booklet.close()
(ROOT/'figure_manifest.json').write_text(json.dumps({'palette':{'blue':BLUE,'green':GREEN,'yellow':YELLOW,'gold':GOLD},'font':str(FONT),
 'png_dpi':400,'figures':records,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.iterdir() if p.is_file()},
 'model_sha256':hashlib.sha256((ROOT/'source_model/model.py').read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__},ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'layout_checks.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 图件目录与论文图注','', '13组需求已生成17张图（代表日4张，全年费用2张）。PNG为400 dpi；PDF与SVG用于论文排版。',
       '所有原数据快照保存在source_data，逐图绘图数据保存在plot_data，新增灵敏度试验数据单列。','']
tex=['% 需要 graphicx；相对本目录编译或将figures目录复制至论文目录。']
for r in records:
    lines += [f'## {r["id"]}',f'建议位置：{r["location"]}',f'图注：{r["caption"]}',f'口径说明：{r["notes"]}',f'![{r["caption"]}](previews/{r["id"]}.png)','']
    tex += [r'\begin{figure}[htbp]',r'\centering',r'\includegraphics[width=0.96\linewidth]{figures/'+r['id']+'.pdf}',r'\caption{'+r['caption']+'}',r'\label{fig:'+r['id']+'}',r'\end{figure}','']
(ROOT/'图注与插入位置.md').write_text('\n'.join(lines),encoding='utf-8');(ROOT/'figures_insert.tex').write_text('\n'.join(tex),encoding='utf-8')
# Preview contact sheets: six figures per page, retain full image without cropping.
font=ImageFont.truetype(str(FONT),19)
for offset in range(0,len(records),6):
    subset=records[offset:offset+6];sheet=Image.new('RGB',(1440,3*500),'#eef3f4');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(subset):
        img=Image.open(PRE/(r['id']+'.png')).convert('RGB');img.thumbnail((690,450))
        x=(i%2)*720+(720-img.width)//2;y=(i//2)*500+35
        sheet.paste(img,(x,y));draw.text(((i%2)*720+20,(i//2)*500+7),r['id'],fill=INK,font=font)
    sheet.save(PRE/f'overview_{offset//6+1}.jpg',quality=92)
# Offline gallery with original downloads and full captions.
html=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>光储微网科研图件</title>',
 '<style>body{font:16px "Microsoft YaHei",sans-serif;background:#f1f5f4;color:#213847;margin:32px auto;max-width:1080px}header,article{background:white;padding:28px;margin:24px 0;border-radius:10px}img{width:100%;height:auto}a{color:#2166ac;margin-right:20px}small{color:#607583}h1{color:#21856c}</style>',
 '<header><h1>光储微网 · 绿蓝黄科研图件</h1><p>13组需求 · 17张图 · 400 dpi PNG / PDF / SVG</p><a href="全部图件_科研图册.pdf">下载完整图册</a><a href="图注与插入位置.md">图注与插入说明</a></header>']
for r in records:
    key=r['id'];html += [f'<article><h2>{key}</h2><p>{r["caption"]}</p><img src="previews/{key}.png" alt="{r["caption"]}"><p>'+''.join(f'<a href="figures/{key}.{ext}">{ext.upper()}</a>' for ext in ['pdf','svg','png'])+f'</p><small>{r["notes"]}</small></article>']
(ROOT/'index.html').write_text('\n'.join(html),encoding='utf-8')
print('ALL COMPLETE',len(records),'figures; outside canvas:',[(q['figure'],q['text_outside_canvas']) for q in qa if q['text_outside_canvas']],flush=True)
