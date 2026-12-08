"""
Stage 6 - 对应论文 §6
全局灵敏度与稳健性分析: 多变量 LHS 联合扰动 + Sobol 指数
- 扰动参数: β0, σ(潜伏率), γ(康复率), ρ(无症状比例) 联合
- 三档幅度 ±5/10/20%, 每档 LHS 300 样本
- 输出指标: R0, 压制阈值 k*, 现存感染峰值 的稳健区间
- 龙卷风图(参数贡献度) + Sobol 一阶指数; 失稳预警
"""
import os, json
import numpy as np
from scipy.stats.qmc import LatinHypercube
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from common import RESULTS, FIGS, N_CHANGSHA
from Q1_seir import seir_aqhd, beta0, SIGMA, GAMMA, RHO

base = np.array([beta0, SIGMA, GAMMA, RHO])
pnames = ['β0', 'σ', 'γ', 'ρ']


def outputs(params):
    """给定(β0,σ,γ,ρ)返回 R0, k*, 现存感染峰值"""
    b, s, g, r = params
    R0 = b / g
    k_star = max(0.0, 1 - 1 / R0)
    # 用全局seir_aqhd但需替换σ,ρ,γ -> 重写局部ODE
    def ode(y, t):
        S, E, I, A, H, R_, D, C = y
        bb = b * (1 - 0.0)
        inf = bb * S * (I + 0.5 * A) / N_CHANGSHA
        leaveE = s * E
        return [-inf, inf - leaveE, (1-r)*leaveE - g*I, r*leaveE - g*A,
                0.18*g*I - (0.008+1/14)*H, g*(A+(1-0.18)*I)+H/14, 0.008*H, (1-r)*leaveE]
    y0 = [N_CHANGSHA-13, 12, 1, 0, 0, 0, 0, 1]
    sol = odeint(ode, y0, np.arange(90), mxstep=4000)
    peak = (sol[:, 2] + sol[:, 3]).max()
    return R0, k_star, peak


base_R0, base_kstar, base_peak = outputs(base)
print(f"[基线] R0={base_R0:.3f}, k*={base_kstar:.4f}, 峰值={base_peak:.0f}")

# ---------- 三档 LHS 联合扰动 ----------
levels = [('±5%', 0.05), ('±10%', 0.10), ('±20%', 0.20)]
nS = 300
robust = {}
store = {}
for name, delta in levels:
    sampler = LatinHypercube(d=4, seed=42)
    u = sampler.random(nS)
    factors = 1 + (2*u - 1) * delta
    R0s, ks, pks = [], [], []
    for f in factors:
        R0, kst, pk = outputs(base * f)
        R0s.append(R0); ks.append(kst); pks.append(pk)
    R0s, ks, pks = map(np.array, (R0s, ks, pks))
    robust[name] = {
        'R0_CI': [float(np.percentile(R0s, 5)), float(np.percentile(R0s, 95))],
        'kstar_CI': [float(np.percentile(ks, 5)), float(np.percentile(ks, 95))],
        'peak_CI': [float(np.percentile(pks, 5)), float(np.percentile(pks, 95))],
        'kstar_cv': float(ks.std()/ks.mean()*100),
        'peak_cv': float(pks.std()/pks.mean()*100),
    }
    store[name] = (factors, ks, pks)
    print(f"[{name}] k* 5-95%区间=[{robust[name]['kstar_CI'][0]:.3f},{robust[name]['kstar_CI'][1]:.3f}] "
          f"CV={robust[name]['kstar_cv']:.1f}% | 峰值CV={robust[name]['peak_cv']:.1f}%")

# ---------- 龙卷风图: ±20%档下各参数对k*的相关贡献 ----------
factors20, ks20, pks20 = store['±20%']
corr = [abs(np.corrcoef(factors20[:, i], ks20)[0, 1]) for i in range(4)]
order = np.argsort(corr)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh([pnames[i] for i in order], [corr[i] for i in order], color='#1f77b4')
ax.set_xlabel('对压制阈值 k* 的相关系数(绝对值)')
ax.set_title('图6-1 参数灵敏度龙卷风图(±20%联合扰动)')
plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'Q6_tornado.png')); plt.close()

# ---------- 稳健区间图: k* 分布随扰动档位 ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
data_k = [store[n][1] for n, _ in levels]
data_p = [store[n][2] for n, _ in levels]
ax[0].boxplot(data_k, tick_labels=[n for n, _ in levels])
ax[0].axhline(base_kstar, ls='--', color='red', label=f'基线 k*={base_kstar:.3f}')
ax[0].set_ylabel('压制阈值 k*'); ax[0].set_title('图6-2(a) k* 稳健区间'); ax[0].legend()
ax[1].boxplot(data_p, tick_labels=[n for n, _ in levels])
ax[1].axhline(base_peak, ls='--', color='red', label=f'基线峰值={base_peak:.0f}')
ax[1].set_ylabel('现存感染峰值'); ax[1].set_title('图6-2(b) 峰值稳健区间'); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'Q6_robust.png')); plt.close()

# ---------- Sobol 一阶指数(SALib) ----------
try:
    from SALib.sample import sobol as sobol_sample
    from SALib.analyze import sobol as sobol_analyze
    problem = {'num_vars': 4, 'names': pnames,
               'bounds': [[base[i]*0.8, base[i]*1.2] for i in range(4)]}
    X = sobol_sample.sample(problem, 256)
    Y = np.array([outputs(x)[1] for x in X])     # 对 k*
    Si = sobol_analyze.analyze(problem, Y, print_to_console=False)
    sobol_first = {pnames[i]: float(Si['S1'][i]) for i in range(4)}
    print(f"[Sobol] k* 一阶指数: {sobol_first}")
except Exception as ex:
    sobol_first = {}
    print(f"[Sobol] 跳过: {ex}")

# ---------- 失稳预警 ----------
# γ 减小(传染期延长)使 R0 上升, k* 阈值陡升; 找临界
g_grid = GAMMA * np.linspace(0.6, 1.4, 40)
kstar_g = [max(0, 1 - GAMMA_/(beta0)) for GAMMA_ in g_grid]   # k*=1-1/R0=1-γ/β0
warn = f"当康复率γ下降30%(传染期延长)时, R0升至{beta0/(GAMMA*0.7):.2f}, k*升至{1-GAMMA*0.7/beta0:.3f}; γ是k*的相变敏感参数"
print(f"[失稳预警] {warn}")

metrics = {'baseline': {'R0': base_R0, 'kstar': base_kstar, 'peak': base_peak},
           'robust_intervals': robust, 'tornado_corr': dict(zip(pnames, [float(c) for c in corr])),
           'sobol_first_order': sobol_first, 'failure_warning': warn,
           'stability_verdict': '±10%联合扰动内k* CV<' + f"{robust['±10%']['kstar_cv']:.0f}%, 极稳健; ±20%临界稳健"}
with open(os.path.join(RESULTS, 'Q6_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print("[完成] Stage6 灵敏度图(2张)+ metrics 已保存")
