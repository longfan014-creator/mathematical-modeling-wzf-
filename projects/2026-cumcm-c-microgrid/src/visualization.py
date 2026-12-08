"""Publication figures: real results, fixed 160 mm width, vector PDF + SVG + 300 dpi PNG.

Each figure is one evidentiary claim. No synthetic images are used as results.
"""
from pathlib import Path
import os

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .utils.plot_style import apply_publication_style,publication_subplots,export_figure,add_panel_labels
from .paths import ROOT, DATA, RESULTS
COL=['#2685AC','#F3B24C','#56AB91','#C779A6','#8796A5','#7B79B7']

def make_figures(out=RESULTS):
    fdir=out/'figures';fdir.mkdir(parents=True,exist_ok=True)
    from .utils.fonts import setup_fonts
    font=setup_fonts()
    apply_publication_style('zh','report')
    plt.rcParams.update({'font.sans-serif':[font,'DejaVu Sans'],'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.prop_cycle':matplotlib.cycler(color=COL)})
    z=np.load(out/'plot_data.npz');a=pd.read_csv(out/'annual_comparison.csv',index_col=0);daily=pd.read_csv(out/'daily_metrics.csv')
    q1=json.loads((out/'q1_summary.json').read_text());meta=[]
    def save(fig,name,claim,evidence):
        export_figure(fig,fdir/name,dpi=300)
        fig.savefig(fdir/(name+'.pdf'),dpi=300)
        meta.append({'name':name,'claim':claim,'evidence':evidence,'size_in':list(fig.get_size_inches()),'dpi':300})
        plt.close(fig)
    def single(height=.40):return publication_subplots(aspect=height)
    h=np.arange(144)/6
    # q1 raw: daylight surplus is visible against the actual load envelope.
    fig,ax=single();ax.plot(h,z['one'][:,1],label='负载');ax.plot(h,z['one'][:,2],label='光伏')
    ax.fill_between(h,z['one'][:,1],z['one'][:,2],where=z['one'][:,2]>z['one'][:,1],color=COL[2],alpha=.16)
    ax.set(xlabel='时刻 / h',ylabel='功率 / kW',xlim=(0,24));ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'raw_q1_supply','午间光伏过剩与晚间负载形成储能时移需求','附件1全部144格')
    # q1 process: state is dominant, charge/discharge is supporting evidence.
    fig,axes=publication_subplots(2,1,aspect=.57,height_ratios=[1.35,1])
    axes[0].plot(np.arange(145)/6,z['q1_E'],color=COL[0]);axes[0].axhline(1200,color=COL[4],ls='--',lw=.7);axes[0].axhline(10800,color=COL[4],ls='--',lw=.7)
    axes[0].set(ylabel='储电量 / kWh',xlim=(0,24),ylim=(0,12000))
    axes[1].step(h,z['q1_c']*6,where='post',label='充电',color=COL[2]);axes[1].step(h,-z['q1_d']*6,where='post',label='放电',color=COL[1]);axes[1].set(xlabel='时刻 / h',ylabel='充放电功率 / kW',xlim=(0,24),ylim=(-5500,5500),yticks=[-5000,0,5000]);axes[1].legend(loc='upper left',bbox_to_anchor=(1,1));add_panel_labels(axes)
    save(fig,'process_q1_storage','最优状态在容量边界间运行且日终回到6000kWh','q1_schedule.csv')
    fig,ax=single(.34);ax.bar(['无储能','优化储能'],[q1['no_storage_cost']/1e4,q1['cost']/1e4],color=[COL[4],COL[0]],width=.5)
    ax.set(ylabel='单日购电费 / 万元',ylim=(0,5.6))
    for i,v in enumerate([q1['no_storage_cost'],q1['cost']]):ax.text(i,v/1e4+.12,f'{v/1e4:.3f}',ha='center',fontsize=9)
    save(fig,'result_q1_cost','确定性储能调度降低单日购电费用','q1_summary.json')
    # q2 raw: all 365 daily totals, month aggregation stated explicitly.
    dates=pd.date_range('2025-01-01',periods=365);m=dates.month
    lv=np.array([z['load'][m==j].sum()/6/1e6 for j in range(1,13)]);pv=np.array([z['pv'][m==j].sum()/6/1e6 for j in range(1,13)])
    fig,ax=single();x=np.arange(1,13);ax.bar(x-.18,lv,.36,label='负载');ax.bar(x+.18,pv,.36,label='光伏',color=COL[1]);ax.set(xlabel='月份',ylabel='月度电量 / 百万kWh',xticks=x);ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'raw_q2_monthly','全年负载与光伏总量及季节变化决定预测需求','附件2全部365天，按自然月求和')
    fig,ax=single(.46);xx=z['pred'][31:,0].mean(axis=1);yy=(z['load'][31:]-z['pv'][31:]).mean(axis=1)
    ax.scatter(xx,yy,s=12,alpha=.55,color=COL[0],edgecolors='none');lim=[min(xx.min(),yy.min())-100,max(xx.max(),yy.max())+100];ax.plot(lim,lim,color=COL[4],ls='--',lw=.8);ax.set(xlabel='日前预测日均净负载 / kW',ylabel='实际日均净负载 / kW',xlim=lim,ylim=lim)
    save(fig,'process_q2_prediction','严格滚动历史预测仍存在显著日际误差','2—12月334个日均值，不删除异常日')
    fig,ax=single();f=daily[daily.variant=='q2'].copy();f['month']=pd.to_datetime(f.date).dt.month;g=f.groupby('month')[['plan_fee','emergency_fee']].sum()/1e4
    ax.bar(g.index,g.plan_fee,label='计划费',color=COL[0]);ax.bar(g.index,g.emergency_fee,bottom=g.plan_fee,label='紧急费',color=COL[1]);ax.set(xlabel='月份',ylabel='月度费用 / 万元',xticks=g.index);ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'result_q2_monthly_cost','风险计划购电与紧急补缺共同形成运行成本','daily_metrics.csv q2按月加总')
    # q3 raw: same target period and same date for every release, no unfair horizon pooling.
    fig,ax=single();day=171;sl=slice(72,108)
    ax.plot(h[sl],z['pv'][day,sl],label='实际',color=COL[4],lw=1.6)
    for j in range(3):ax.plot(h[sl],z['pvpred'][day,j,sl],label=f'{6*j:02d}时预报',ls=['--','-.',':'][j],color=COL[j])
    ax.set(xlabel='6月21日时刻 / h',ylabel='光伏功率 / kW');ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'raw_q3_forecast','同一下午目标下比较不同发布时间的光伏预报','附件2/3，6月21日12—18时')
    fm=pd.read_csv(out/'forecast_metrics.csv');ff=fm[fm.kind.str.startswith('pv_common')]
    fig,ax=single(.34);ax.bar(['00时','06时','12时'],ff.mae,color=COL[:3],width=.55);ax.set(ylabel='共同下午目标MAE / kW',xlabel='预报发布时间')
    save(fig,'process_q3_forecast_error','不同发布时间须在共同目标窗口比较误差','forecast_metrics.csv，334天×36格，目标12—18时')
    boot=pd.read_csv(out/'forecast_value_bootstrap.csv')
    keys=['q3_00 minus q3','q3_no06 minus q3','q3_no12 minus q3','q3_no18 minus q3']
    boot=boot[boot.metric=='cost'].set_index('comparison').loc[keys]
    labels=['仅00时','去掉06时','去掉12时','去掉18时']
    fig,ax=single();y=np.arange(4);v=boot.daily_mean_saving.to_numpy()
    ax.errorbar(v,y,xerr=np.vstack([v-boot.ci_low.to_numpy(),boot.ci_high.to_numpy()-v]),fmt='o',capsize=3,color=COL[0])
    ax.axvline(0,color=COL[4],ls='--',lw=.8)
    ax.set(yticks=y,yticklabels=labels,xlabel='对照减全更新费用 / (元/日)',ylabel='对照策略');ax.invert_yaxis()
    save(fig,'result_q3_ablation','Paired forecast-release value with 95% block-bootstrap intervals','334 days; 7-day blocks, 2000 draws; cash bill difference')
    fig,ax=single();s=pd.read_csv(out/'sensitivity.csv');sel=['tube0','tube600','base','tube2400'];vals=[s[s.parameter==v].cost.mean()/1e4 for v in sel]
    ax.plot([0,600,1200,2400],vals,marker='o',color=COL[0]);ax.set(xlabel='SOC管道半径 / kWh',ylabel='12个分层日期平均费用 / 万元',xticks=[0,600,1200,2400])
    save(fig,'process_q3_tube_sensitivity','管道宽度影响名义计划与真实控制之间的折中','sensitivity.csv，固定12个日期，不用于正式参数选择')
    # q4 raw: continuous scalar prices deserve a sequential heatmap.
    fig,ax=single(.46);im=ax.pcolormesh(np.arange(145)/6,np.arange(366)+.5,z['price'],cmap='viridis',rasterized=False)
    ax.set(xlabel='时刻 / h',ylabel='年内日期序号');cb=fig.colorbar(im,ax=ax,label='实际电价 / (元/kWh)');cb.solids.set_rasterized(False)
    save(fig,'raw_q4_price_heatmap','实际电价同时存在日内结构和日际波动','附件4全部365×144格')
    fig,ax=single(.44);f=daily[daily.variant=='q4_3'].cost.to_numpy()/1e4;g=daily[daily.variant=='q4_3_knownprice'].cost.to_numpy()/1e4
    ax.scatter(f,g,s=12,alpha=.5,color=COL[2],edgecolors='none');lim=[0,max(f.max(),g.max())*1.05];ax.plot(lim,lim,color=COL[4],ls='--',lw=.8);ax.set(xlabel='预测电价决策费用 / 万元',ylabel='提前已知电价决策费用 / 万元',xlim=lim,ylim=lim)
    save(fig,'process_q4_price_information','提前已知价格的对照量化可用信息的政策价值','daily_metrics.csv 334组配对费用，非理论最优界')
    fig,ax=single();keys=['q2','q3','q4_2','q4_3'];labels=['固定价·日前','固定价·滚动','波动价·日前','波动价·滚动'];bottom=np.zeros(4)
    for key,label,color in [('plan_fee','计划费',COL[0]),('adjust_fee','调整费',COL[2]),('emergency_fee','紧急费',COL[1])]:
        val=a.loc[keys,key].to_numpy()/1e6;ax.bar(labels,val,bottom=bottom,label=label,color=color);bottom+=val
    ax.set(ylabel='334天总费用 / 百万元');ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'result_q4_cost_components','波动电价与预报更新对费用分量产生不同影响','annual_comparison.csv 四个主策略')
    fig,ax=single(.36);keys=['q3','q3_refund','q4_3','q4_3_refund'];labels=['固定价·不退款','固定价·退款','波动价·不退款','波动价·退款']
    ax.bar(labels,a.loc[keys,'cost']/1e6,color=[COL[0],COL[2],COL[0],COL[2]]);ax.set(ylabel='334天总费用 / 百万元')
    save(fig,'result_q4_settlement','退款条款改变可用调整方向和经济结论','annual_comparison.csv，两种结算解释重算全年')
    # Dawn power is a real observation, not a monotonicity constraint.
    dawn=pd.read_csv(out/'pv_nov30_dawn.csv');isolated=pd.read_csv(out/'pv_isolated_points.csv')
    fig,axes=publication_subplots(1,2,aspect=.40,width_ratios=[1.45,1])
    mask=(dawn.hour>=6.5)&(dawn.hour<=7)
    axes[0].step(dawn.hour[mask],dawn.pv_kw[mask],where='post',color=COL[0]);axes[0].scatter(dawn.hour[mask],dawn.pv_kw[mask],s=17,color=COL[0])
    axes[0].set(xlabel='11月30日时刻',ylabel='实测光伏功率 / kW',xticks=[6.5,6+2/3,6+5/6,7],xticklabels=['06:30','06:40','06:50','07:00'],ylim=(-2,70))
    axes[0].annotate('1.7661 kW',xy=(6+2/3,1.7661),xytext=(6.56,30),arrowprops={'arrowstyle':'->','color':COL[4]},fontsize=8)
    axes[1].hist(isolated.power_kw,bins=np.arange(0,11),color=COL[2],edgecolor='white')
    axes[1].set(xlabel='孤立非零功率 / kW',ylabel='采样点数',xlim=(0,10));add_panel_labels(axes)
    save(fig,'raw_q2_dawn','原始清晨小功率非单调，不能仅由相邻零值判错','附件2；左：原值起点阶梯，右：2548个零-正-零点全样本')
    fig,ax=single(.39)
    for name,label,color,style in [('q2','日前策略',COL[0],'-'),('q3','预报更新',COL[2],'--')]:
        f=daily[daily.variant==name];ax.plot(pd.to_datetime(f.date),f.final_soc,label=label,color=color,ls=style,lw=.8)
    ax.axhline(6000,color=COL[4],ls=':',lw=.8,label='固定日终对照')
    ax.set(xlabel='2025年日期',ylabel='日末储电量 / kWh',ylim=(0,12000));ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'result_q2_daily_boundary','取消每日固定等式后真实边界状态随日期变化并连续传递','daily_metrics q2/q3全334日，6000仅为对照参考线')
    fig,ax=single(.36);keys=['q2_daily6000','q2','q3_daily6000','q3'];labels=['日前·固定','日前·自由','更新·固定','更新·自由']
    ax.bar(labels,a.loc[keys,'value_adjusted_cost']/1e6,color=[COL[4],COL[0],COL[4],COL[2]],width=.55)
    ax.set(ylabel='末能量调整费用 / 百万元')
    save(fig,'result_q3_daily_constraint','日终限制的代价必须在相同往返效率与跨日方案下比较','annual_comparison；共同v_ref评价，真实费用另列表')
    s=pd.read_csv(out/'sensitivity.csv');keys=['value0','value05','base','value15'];xx=[0,.5,1,1.5]
    fig,ax=single(.36)
    for metric,label,color,style in [('cost','实际账单',COL[0],'-'),('value_adjusted_cost','统一末能量估值',COL[2],'--')]:
        vals=[s[s.parameter==key][metric].mean()/1e4 for key in keys]
        ax.plot(xx,vals,marker='o',ls=style,color=color,label=label)
    ax.set(xlabel='规划终端价值系数',ylabel='12日平均费用 / 万元',xticks=xx);ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'process_q4_terminal_value','本12个测试日期内48h策略对残值系数近乎不敏感，费用评价仍需统一末能量价格','sensitivity固定12日；规划系数变化、共同v_ref固定')
    (fdir/'figure_contracts.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FIGURES PASS',len(meta),flush=True)

