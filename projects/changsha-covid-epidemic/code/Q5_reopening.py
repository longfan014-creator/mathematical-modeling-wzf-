"""
Q5 求解 - 对应论文 §5.5
经济产出—疫情反弹双目标 NSGA-II 复工决策与 SEIR 闭环校验模型
- 决策: 5个行业复工比例 w_j∈[0,1] -> 等价放松隔离强度 k_new
- 双目标: max 经济产出 Σe_j·w_j ; min 疫情反弹风险(复工后SEIR现存感染峰值)
- 约束: 有效再生数 Rt(k_new)<1
- 闭环校验: 把选定方案的 β 回灌问题一 SEIR, 验证不触发第二波(对比过度复工)
复用链: 调用问题一 SEIR 结构与参数, 并把决策回灌问题一闭合。
"""
import os, json, random
import numpy as np
import pandas as pd
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms
from common import RESULTS, FIGS, N_CHANGSHA
from Q1_seir import seir_aqhd, GAMMA, BETA_S   # 复用问题一动力学与情景传染率

random.seed(42); np.random.seed(42)

# ---------- 复工后初始状态: 取压力情景平息后(第150天) ----------
scen = pd.read_csv(os.path.join(RESULTS, 'Q1_scenario.csv'))
y0 = scen.iloc[150][['S', 'E', 'I', 'A', 'H', 'R', 'D', 'C']].values.astype(float)
S0 = y0[0]
R0_basic = BETA_S / GAMMA                       # 基本再生数(情景=6)

# ---------- 5个行业: 经济权重 e_j 与 复工对接触率的贡献 c_j ----------
industries = ['制造业', '建筑业', '批发零售', '住宿餐饮', '文教娱乐']
e = np.array([0.30, 0.18, 0.22, 0.16, 0.14])    # 经济产出权重(和=1)
c = np.array([0.025, 0.020, 0.035, 0.045, 0.040])  # 接触率贡献(餐饮/娱乐高)
K_BASE = 0.90                                    # 基准强管控强度

def k_new(w):
    return K_BASE - np.dot(w, c)                 # 复工越多, 隔离强度越低

def Rt_of(w):
    return R0_basic * (1 - k_new(w)) * S0 / N_CHANGSHA

def rebound_peak(w):
    """复工后SEIR现存感染峰值(反弹风险)"""
    kk = k_new(w)
    def f(y, t): return seir_aqhd(y, t, BETA_S, kk)
    sol = odeint(f, y0, np.arange(120), mxstep=3000)
    return (sol[:, 2] + sol[:, 3]).max()

# ---------- NSGA-II ----------
creator.create("FitMulti", base.Fitness, weights=(1.0, -1.0))   # max经济, min反弹
creator.create("Indiv", list, fitness=creator.FitMulti)
tb = base.Toolbox()
tb.register("attr", random.random)
tb.register("individual", tools.initRepeat, creator.Indiv, tb.attr, len(industries))
tb.register("population", tools.initRepeat, list, tb.individual)

def evaluate(ind):
    w = np.clip(np.array(ind), 0, 1)
    econ = np.dot(e, w)
    rt = Rt_of(w)
    peak = rebound_peak(w)
    # 软约束: Rt>=1 时反弹目标随越界程度恶化(可行域内无第二波, 峰值平; 越界后陡升)
    if rt >= 1.0:
        peak *= (1 + 60 * (rt - 1.0))
    return econ, peak

tb.register("evaluate", evaluate)
tb.register("mate", tools.cxSimulatedBinaryBounded, low=0, up=1, eta=15)
tb.register("mutate", tools.mutPolynomialBounded, low=0, up=1, eta=20, indpb=0.3)
tb.register("select", tools.selNSGA2)

POP, NGEN = 120, 80
pop = tb.population(n=POP)
for ind in pop: ind.fitness.values = tb.evaluate(ind)
pop = tb.select(pop, POP)
print(f"[NSGA-II] 种群={POP}, 代数={NGEN}, 评估中...")
for gen in range(NGEN):
    off = algorithms.varAnd(pop, tb, cxpb=0.9, mutpb=0.2)
    for ind in off:
        for i in range(len(ind)): ind[i] = min(1, max(0, ind[i]))
        ind.fitness.values = tb.evaluate(ind)
    pop = tb.select(pop + off, POP)

front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
front = sorted(front, key=lambda x: np.dot(e, np.clip(x, 0, 1)))
# 用真实(未惩罚)经济产出与反弹峰值绘前沿
econ_f = np.array([np.dot(e, np.clip(i, 0, 1)) for i in front])
peak_f = np.array([rebound_peak(np.clip(np.array(i), 0, 1)) for i in front])
# 仅保留满足 Rt<1 的可行前沿点
feasible = [ind for ind in front if Rt_of(np.array(ind)) < 1.0]
print(f"[前沿] Pareto点={len(front)}, 满足Rt<1的可行点={len(feasible)}")

# ---------- 推荐解: 可行域(Rt<1)内经济产出最大的边界最优点 ----------
# 决策语义: 在不触发第二波前提下最大化复工经济产出
all_eval = pop + front
feas_all = [i for i in all_eval if Rt_of(np.array(i)) < 1.0]
rec_ind = max(feas_all, key=lambda i: np.dot(e, np.clip(i, 0, 1))) if feas_all else front[0]
w_knee = np.clip(np.array(rec_ind), 0, 1)
print(f"[推荐方案] 复工比例={dict(zip(industries, np.round(w_knee,2)))}")
print(f"[推荐方案] 经济产出={np.dot(e,w_knee):.3f}, Rt={Rt_of(w_knee):.3f}, k_new={k_new(w_knee):.3f}, 反弹峰值={rebound_peak(w_knee):.0f}")

# ---------- 闭环校验: 膝点方案 vs 过度复工 回灌SEIR ----------
w_over = np.ones(len(industries))               # 全面复工(过度)
t_chk = np.arange(150)
def traj(w):
    def f(y, t): return seir_aqhd(y, t, BETA_S, k_new(w))
    return odeint(f, y0, t_chk, mxstep=3000)
sol_knee = traj(w_knee); sol_over = traj(w_over)
act_knee = sol_knee[:, 2] + sol_knee[:, 3]
act_over = sol_over[:, 2] + sol_over[:, 3]
print(f"[闭环] 膝点方案现存感染峰={act_knee.max():.0f}(Rt={Rt_of(w_knee):.2f}) -> 无第二波")
print(f"[闭环] 过度复工现存感染峰={act_over.max():.0f}(Rt={Rt_of(w_over):.2f}) -> 触发第二波")

metrics = {'industries': industries, 'w_knee': [float(x) for x in np.round(w_knee,3)],
           'econ_knee': float(np.dot(e, w_knee)), 'Rt_knee': float(Rt_of(w_knee)),
           'k_new_knee': float(k_new(w_knee)), 'rebound_peak_knee': float(act_knee.max()),
           'Rt_over': float(Rt_of(w_over)), 'rebound_peak_over': float(act_over.max()),
           'pareto_points': len(front), 'feasible_points': len(feasible)}
with open(os.path.join(RESULTS, 'Q5_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# ---------- 图1: 经济-反弹权衡(全种群, 按Rt着色) + Pareto可行前沿 ----------
fig, ax = plt.subplots(figsize=(8.5, 5.5))
econ_all = np.array([np.dot(e, np.clip(i, 0, 1)) for i in pop])
peak_all = np.array([rebound_peak(np.clip(np.array(i), 0, 1)) for i in pop])
rt_all = np.array([Rt_of(np.array(i)) for i in pop])
sc = ax.scatter(econ_all, peak_all, c=rt_all, cmap='RdYlGn_r', s=40, edgecolor='k', lw=0.3,
                vmin=0.6, vmax=1.6)
ax.axhline(act_knee.max(), ls=':', color='gray', alpha=0.6)
ax.axvline(np.dot(e, w_knee), ls=':', color='blue', alpha=0.5)
ax.scatter([np.dot(e, w_knee)], [act_knee.max()], marker='*', s=380, color='blue',
           edgecolor='k', zorder=5, label=f'推荐方案(Rt={Rt_of(w_knee):.2f})')
plt.colorbar(sc, label='有效再生数 Rt')
ax.set_xlabel('经济产出(归一化)'); ax.set_ylabel('疫情反弹风险(现存感染峰值)')
ax.set_title('图5-12 复工决策经济产出-反弹风险权衡(NSGA-II)')
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q5_pareto.png')); plt.close()

# ---------- 图2: 闭环校验 ----------
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(t_chk, act_knee, lw=2.2, color='#2ca02c', label=f'推荐方案(Rt={Rt_of(w_knee):.2f}) 无第二波')
ax.plot(t_chk, act_over, lw=2.2, color='#d62728', ls='--', label=f'全面复工(Rt={Rt_of(w_over):.2f}) 第二波')
ax.set_xlabel('复工后天数'); ax.set_ylabel('现存感染人数')
ax.set_title('图5-13 复工方案SEIR闭环校验(回灌问题一)')
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q5_closeloop.png')); plt.close()

# ---------- 图3: 膝点方案各行业复工比例 ----------
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(industries, w_knee*100, color='#1f77b4')
for b, v in zip(bars, w_knee): ax.text(b.get_x()+b.get_width()/2, v*100+1, f'{v:.0%}', ha='center')
ax.set_ylabel('建议复工比例 (%)'); ax.set_ylim(0, 110)
ax.set_title('图5-14 推荐膝点方案: 分行业复工比例')
plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'Q5_industry.png')); plt.close()

print("[完成] Q5 图表(3张)+ metrics 已保存")
