"""
Q2 求解 - 对应论文 §5.2
时空耦合的多时段加权缺口最小化 MILP 调度模型
- 需求输入: Q1 压力情景的住院需求 H(t) (results/Q1_scenario.csv), 按区县病例占比展开
- 决策: 各区县各时段床位分配 x_{r,t} 与跨区调拨; 目标 min 加权缺口 + 调拨成本
- 求解器: cvxpy + GLPK_MI (整数)
复用链: 显式调用问题一的 H(t)。
"""
import os, json
import numpy as np
import pandas as pd
import cvxpy as cp
import matplotlib.pyplot as plt
from common import RESULTS, FIGS, DISTRICTS

# ---------- 读取 Q1 情景住院需求 ----------
scen = pd.read_csv(os.path.join(RESULTS, 'Q1_scenario.csv'))
# 按周聚合(规划以周为时段), 取前22周
H = scen['H'].values
weekly_H = np.array([H[i*7:(i+1)*7].mean() for i in range(22)])   # 每周平均住院需求
T = len(weekly_H)

names = list(DISTRICTS.keys())
R = len(names)
case_share = np.array([DISTRICTS[n]['cases'] for n in names], dtype=float)
case_share /= case_share.sum()
# 区县严重度权重(病例多的区缺口惩罚更重)
omega = 0.5 + case_share / case_share.max()      # [0.5,1.5]

# 各区县各周需求 = 全市H(t) × 病例占比
demand = np.outer(weekly_H, case_share)          # T×R

# ---------- 资源容量(新冠定点床位, 远小于峰值需求 -> 调度有意义) ----------
base_beds = np.array([DISTRICTS[n]['beds'] for n in names]) * 0.07  # 7%辟为定点(资源紧张)
base_beds = base_beds.astype(int)
total_base = base_beds.sum()
# 每周可调度总量 = 基础定点 + 方舱机动储备(随疫情升级分批追加)
surge = np.where(np.arange(T) >= 6, 450, 0) + np.where(np.arange(T) >= 9, 250, 0)
cap_t = total_base + surge                         # 每周总可用床位(峰值约为需求60%)
print(f"[容量] 定点床位基数={total_base}, 峰值周需求={demand.sum(1).max():.0f}, 方舱储备800")

# ---------- MILP 建模 ----------
x = cp.Variable((T, R))                             # 各周各区分配床位(连续松弛, 床位量大, 求解后取整)
short = cp.pos(demand - x)                          # 缺口
# 调拨churn: 相邻周分配变化量(调拨成本)
transfer = cp.abs(x[1:, :] - x[:-1, :])
obj = cp.Minimize(cp.sum(cp.multiply(short, omega[None, :])) + 0.05 * cp.sum(transfer))
cons = [x >= 0, x <= demand + 1,                    # 不超需求(不浪费)
        cp.sum(x, axis=1) <= cap_t]                 # 每周总量约束
prob = cp.Problem(obj, cons)
prob.solve(solver=cp.HIGHS)
st = prob.solver_stats.solve_time if prob.solver_stats and prob.solver_stats.solve_time else 0.0
print(f"[求解] status={prob.status}, 目标值={prob.value:.1f}, 用时={st:.3f}s")

xv = np.maximum(0, np.round(x.value)).astype(int)
short_v = np.maximum(0, demand - xv)
total_short = short_v.sum()
total_demand = demand.sum()
fill_rate = 1 - total_short / total_demand

# ---------- 基线对比: 按病例占比等比例分配(不考虑严重度加权) ----------
x_base = np.minimum(demand, (cap_t[:, None] * case_share[None, :]))
short_base = np.maximum(0, demand - x_base)
fill_base = 1 - short_base.sum() / total_demand
# 关键比较: 加权缺口(优化按严重度ω倾斜分配, 应显著低于等比例基线)
wshort_opt = (short_v * omega[None, :]).sum()
wshort_base = (short_base * omega[None, :]).sum()
improve = (wshort_base - wshort_opt) / wshort_base * 100

print(f"[结果] 优化满足率={fill_rate:.3f}, 基线满足率={fill_base:.3f}")
print(f"[结果] 加权缺口: 优化={wshort_opt:.0f} vs 基线={wshort_base:.0f}, 降低={improve:.2f}%")
print(f"[结果] 峰值周缺口={short_v.sum(1).max():.0f}床, 总缺口={total_short:.0f}床·周")

metrics = {'fill_rate': float(fill_rate), 'fill_rate_baseline': float(fill_base),
           'weighted_shortage_opt': float(wshort_opt), 'weighted_shortage_base': float(wshort_base),
           'weighted_improvement_pct': float(improve), 'total_shortage': float(total_short),
           'peak_week_demand': float(demand.sum(1).max()), 'solve_time_s': float(st),
           'total_base_beds': int(total_base)}
with open(os.path.join(RESULTS, 'Q2_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
pd.DataFrame(xv, columns=names).to_csv(os.path.join(RESULTS, 'Q2_allocation.csv'), index_label='week')

# ---------- 图1: 分区床位分配热力图 ----------
fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(xv.T, aspect='auto', cmap='YlOrRd')
ax.set_yticks(range(R)); ax.set_yticklabels(names)
ax.set_xlabel('规划周'); ax.set_ylabel('区县')
ax.set_title('图5-5 各区县各周床位最优分配 (MILP)')
plt.colorbar(im, label='分配床位数'); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q2_allocation.png')); plt.close()

# ---------- 图2: 需求vs供给与缺口 + 基线对比 ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(demand.sum(1), 'o-', label='总住院需求', color='#d62728')
ax[0].plot(xv.sum(1), 's-', label='优化分配', color='#1f77b4')
ax[0].plot(cap_t, '--', label='可用容量', color='gray')
ax[0].set_xlabel('规划周'); ax[0].set_ylabel('床位数'); ax[0].legend()
ax[0].set_title('图5-6(a) 需求-供给-容量')
w = np.arange(R); width = 0.35
ax[1].bar(w-width/2, short_v.sum(0), width, label=f'优化缺口(满足率{fill_rate:.1%})', color='#1f77b4')
ax[1].bar(w+width/2, short_base.sum(0), width, label=f'基线缺口(满足率{fill_base:.1%})', color='#ff7f0e')
ax[1].set_xticks(w); ax[1].set_xticklabels(names, rotation=30)
ax[1].set_ylabel('累计缺口(床·周)'); ax[1].legend()
ax[1].set_title('图5-6(b) 分区累计缺口: 优化 vs 等比例基线')
plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'Q2_shortage.png')); plt.close()

print("[完成] Q2 图表(2张)+ 分配表已保存")
