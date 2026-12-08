"""
Q3 求解 - 对应论文 §5.3
疫情阶段自适应的动态分组混采—M/M/c 排队联合优化模型
- 阳性率输入: Q1 压力情景 p(t) (results/Q1_scenario.csv)
- Dorfman 群检测: 人均检测次数 g(k)=1/k+[1-(1-p)^k], 对池大小k求整数最优 k*(t)
- 关键创新: 最优混采比 k* 随疫情阶段动态变化 (k*≈1/√p)
- M/M/c 排队: 由检测量定检测点(服务台)数量 c, 保证排队稳定与等待达标
复用链: 显式调用问题一的 p(t)。
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RESULTS, FIGS, N_CHANGSHA

scen = pd.read_csv(os.path.join(RESULTS, 'Q1_scenario.csv'))
p_t = scen['p_t'].values
T = len(p_t)
KMAX = 32                         # 灵敏度约束: 池≤32 (假设A4)


def tests_per_capita(k, p):
    """Dorfman 群检测人均检测次数"""
    return 1.0 / k + (1 - (1 - p) ** k)


def optimal_k(p):
    ks = np.arange(2, KMAX + 1)
    g = tests_per_capita(ks, p)
    return int(ks[np.argmin(g)]), float(g.min())


# ---------- 逐日最优池大小(动态) ----------
k_star = np.zeros(T, dtype=int)
g_dyn = np.zeros(T)
for i, p in enumerate(p_t):
    k_star[i], g_dyn[i] = optimal_k(max(p, 1e-6))

# 理论近似 k≈1/√p 对照
k_approx = np.clip(np.round(1 / np.sqrt(np.clip(p_t, 1e-6, None))), 2, KMAX)

# ---------- 基线: 固定池(k=10) 与 逐人检测(k=1) ----------
g_fixed10 = tests_per_capita(10, p_t)
g_individual = np.ones(T)            # 逐人检测=1次/人

# ---------- 检测量与节约(假设每日筛查人口=全市重点人群) ----------
daily_screen = 2_000_000            # 每日筛查规模(重点区域+常态化)
tests_dyn = g_dyn * daily_screen
tests_fixed = g_fixed10 * daily_screen
tests_indiv = g_individual * daily_screen
save_vs_indiv = (1 - tests_dyn.sum() / tests_indiv.sum()) * 100
save_vs_fixed = (1 - tests_dyn.sum() / tests_fixed.sum()) * 100

print(f"[动态混采] k*范围={k_star.min()}~{k_star.max()}, 峰值期p={p_t.max():.4f}时k*={optimal_k(p_t.max())[0]}")
print(f"[检测节约] 动态 vs 逐人检测: 省{save_vs_indiv:.1f}%; 动态 vs 固定池(k=10): 省{save_vs_fixed:.1f}%")

# ---------- M/M/c 排队: 峰值日所需检测点 ----------
# 到达率 λ=峰值日样本池数(人/池打包后到检测台), 服务率 μ=单台日处理池数
peak_day = int(np.argmax(p_t))
pools_peak = daily_screen / k_star[peak_day]      # 峰值日样本池数
mu_station = 1500                                   # 单检测台日处理池数
lam = pools_peak
c_min = int(np.ceil(lam / mu_station)) + 1          # 稳定需 c>λ/μ, +1冗余


import math
def fact(n): return math.factorial(n)
def erlangC_wait(lam, mu, c):
    a = lam / mu
    if a >= c: return np.inf
    s = sum(a**n / fact(n) for n in range(c))
    pw = a**c / (fact(c) * (1 - a/c))
    p0 = 1/(s+pw)
    Lq = p0*pw*(a/c)/(1-a/c)
    return (Lq/lam)*24                              # 等待(小时)

wait_h = erlangC_wait(lam, mu_station, c_min)
print(f"[排队M/M/c] 峰值日池数={pools_peak:.0f}, 单台{mu_station}池/日 -> 需检测台c={c_min}, 平均等待={wait_h:.2f}h")

metrics = {'k_star_min': int(k_star.min()), 'k_star_max': int(k_star.max()),
           'k_at_peak': int(k_star[peak_day]), 'p_peak': float(p_t.max()),
           'save_vs_individual_pct': float(save_vs_indiv),
           'save_vs_fixed10_pct': float(save_vs_fixed),
           'stations_needed_peak': int(c_min), 'wait_hours_peak': float(wait_h),
           'daily_screen': daily_screen}
with open(os.path.join(RESULTS, 'Q3_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# ---------- 图1: 动态最优池大小 vs 阳性率 ----------
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(k_star, lw=2, color='#1f77b4', label='动态最优池 k*(t)')
ax1.plot(k_approx, '--', color='#2ca02c', lw=1.5, label='理论近似 1/√p')
ax1.axhline(10, ls=':', color='gray', label='固定池基线(k=10)')
ax1.set_xlabel('天数'); ax1.set_ylabel('最优池大小 k*', color='#1f77b4')
ax2 = ax1.twinx()
ax2.plot(p_t, color='#d62728', alpha=0.6, label='阳性率 p(t)')
ax2.set_ylabel('阳性率 p(t)', color='#d62728')
ax1.set_title('图5-7 动态混采最优池大小随疫情阶段自适应')
ax1.legend(loc='upper right'); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q3_dynamic_pool.png')); plt.close()

# ---------- 图2: 三方案人均检测次数对比 ----------
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(g_individual, label='逐人检测 (1.0)', color='gray')
ax.plot(g_fixed10, label=f'固定池k=10 (省{save_vs_fixed:.0f}%)', color='#ff7f0e')
ax.plot(g_dyn, lw=2, label=f'动态混采 (省{save_vs_indiv:.0f}%)', color='#1f77b4')
ax.fill_between(range(T), g_dyn, g_fixed10, alpha=0.2, color='#1f77b4')
ax.set_xlabel('天数'); ax.set_ylabel('人均检测次数 g(k)')
ax.set_title('图5-8 三种检测策略人均检测次数对比')
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q3_test_savings.png')); plt.close()

# ---------- 图3: 群检测代价曲面 g(k) at 不同 p ----------
fig, ax = plt.subplots(figsize=(8, 5))
ks = np.arange(2, KMAX + 1)
for p in [0.0005, 0.001, 0.002, 0.005]:
    g = tests_per_capita(ks, p)
    kopt = ks[np.argmin(g)]
    ax.plot(ks, g, label=f'p={p}, k*={kopt}')
    ax.plot(kopt, g.min(), 'o', ms=7)
ax.set_xlabel('池大小 k'); ax.set_ylabel('人均检测次数 g(k)')
ax.set_title('图5-9 不同阳性率下群检测代价曲线与最优池')
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q3_cost_curve.png')); plt.close()

print("[完成] Q3 图表(3张)+ metrics 已保存")
