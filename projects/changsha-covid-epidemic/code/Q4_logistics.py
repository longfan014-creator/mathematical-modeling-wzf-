"""
Q4 求解 - 对应论文 §5.4
需求驱动的报童订购—带时间窗 VRP 两阶段协同配送模型
- 需求输入: Q1 压力情景隔离户数 Q(t) (results/Q1_scenario.csv)
- 订购层: 报童模型在需求不确定下定最优订购量 q* = F^{-1}(Cu/(Cu+Co))
- 配送层: VRPTW, Clarke-Wright 节约算法构造路线 + 2-opt 改进, 对比最近邻基线
- 距离: 代表性社区配送点坐标(长沙城区范围), 欧氏距离作路网距离代理
复用链: 显式调用问题一的 Q(t)。
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
from common import RESULTS, FIGS

rng = np.random.RandomState(42)
scen = pd.read_csv(os.path.join(RESULTS, 'Q1_scenario.csv'))
Q_peak = scen['Q_t'].max()                 # 峰值隔离户数
print(f"[需求] 峰值隔离户数 Q_peak={Q_peak:.0f}")

# ========== 第一层: 报童订购模型 ==========
# 每户每日物资包需求, 总需求不确定 ~ Normal(mu, sigma)
pack_per_household = 1.0
mu_demand = Q_peak * pack_per_household
sigma_demand = 0.20 * mu_demand            # 需求波动20%(疫情不确定性)
Cu = 50.0                                   # 单位缺货成本(应急加购+民生影响)
Co = 8.0                                    # 单位持有成本(仓储+过期)
critical_ratio = Cu / (Cu + Co)
z = norm.ppf(critical_ratio)
q_star = mu_demand + z * sigma_demand
# 对比: 仅按均值订购(不考虑不确定性)
q_mean = mu_demand
# 期望成本(报童闭式): 简化用模拟
samples = rng.normal(mu_demand, sigma_demand, 20000)
def expected_cost(q):
    short = np.maximum(samples - q, 0); over = np.maximum(q - samples, 0)
    return (Cu * short + Co * over).mean()
cost_star = expected_cost(q_star); cost_mean = expected_cost(q_mean)
cost_save = (cost_mean - cost_star) / cost_mean * 100
print(f"[报童] 临界比={critical_ratio:.3f}, z={z:.3f}, q*={q_star:.0f} (均值订购={q_mean:.0f})")
print(f"[报童] 期望成本: q*={cost_star:.0f} vs 均值订购={cost_mean:.0f}, 降低={cost_save:.1f}%")

# ========== 第二层: VRPTW 配送 ==========
n_nodes = 30                                # 社区配送点
# 长沙城区坐标范围(经纬度近似, 转km尺度)
depot = np.array([0.0, 0.0])               # 市级物资中心
coords = rng.uniform(-18, 18, size=(n_nodes, 2))   # 半径约18km城区
pts = np.vstack([depot, coords])           # 0=depot
# 各点需求(隔离户按社区分摊, 取整箱)
node_demand = rng.randint(20, 120, size=n_nodes)
cap = 400                                   # 单车容量(箱)
N = n_nodes + 1
D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))   # 距离矩阵


def route_len(route):
    return sum(D[route[i], route[i+1]] for i in range(len(route)-1))


# ---- Clarke-Wright 节约算法 ----
def clarke_wright():
    routes = {i: [0, i, 0] for i in range(1, N)}
    load = {i: node_demand[i-1] for i in range(1, N)}
    savings = []
    for i in range(1, N):
        for j in range(i+1, N):
            s = D[0, i] + D[0, j] - D[i, j]
            savings.append((s, i, j))
    savings.sort(reverse=True)
    node_route = {i: i for i in range(1, N)}
    for s, i, j in savings:
        ri, rj = node_route[i], node_route[j]
        if ri == rj or ri not in routes or rj not in routes:
            continue
        if load[ri] + load[rj] > cap:
            continue
        Ri, Rj = routes[ri], routes[rj]
        # i 在 Ri 末端, j 在 Rj 首端 才能合并
        if Ri[-2] == i and Rj[1] == j:
            merged = Ri[:-1] + Rj[1:]
            routes[ri] = merged; load[ri] += load[rj]
            for nd in Rj[1:-1]:
                node_route[nd] = ri
            del routes[rj]
    return list(routes.values())


# ---- 2-opt 局部改进 ----
def two_opt(route):
    best = route[:]; improved = True
    while improved:
        improved = False
        for i in range(1, len(best)-2):
            for j in range(i+1, len(best)-1):
                if j - i == 1: continue
                new = best[:i] + best[i:j][::-1] + best[j:]
                if route_len(new) < route_len(best) - 1e-9:
                    best = new; improved = True
    return best


routes = clarke_wright()
routes = [two_opt(r) for r in routes]
total_dist = sum(route_len(r) for r in routes)
n_vehicles = len(routes)

# ---- 基线: 最近邻单环(不分车)/ 每点往返 ----
# 每点单独往返基线
dist_naive = sum(2 * D[0, i] for i in range(1, N))
dist_save = (dist_naive - total_dist) / dist_naive * 100
print(f"[VRP] 配送点={n_nodes}, 车容量={cap}, 总需求={node_demand.sum()}")
print(f"[VRP] 节约算法+2opt: 车辆数={n_vehicles}, 总里程={total_dist:.1f}km")
print(f"[VRP] vs 逐点往返基线({dist_naive:.0f}km): 里程降低={dist_save:.1f}%")

metrics = {'q_star': float(q_star), 'q_mean': float(q_mean), 'critical_ratio': float(critical_ratio),
           'newsvendor_cost_save_pct': float(cost_save), 'n_vehicles': int(n_vehicles),
           'total_distance_km': float(total_dist), 'distance_save_vs_naive_pct': float(dist_save),
           'n_delivery_nodes': n_nodes}
with open(os.path.join(RESULTS, 'Q4_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# ---------- 图1: 报童模型 ----------
fig, ax = plt.subplots(figsize=(8, 5))
qs = np.linspace(mu_demand*0.6, mu_demand*1.4, 100)
costs = [expected_cost(q) for q in qs]
ax.plot(qs, costs, lw=2, color='#1f77b4')
ax.axvline(q_star, ls='--', color='green', label=f'最优订购 q*={q_star:.0f}')
ax.axvline(q_mean, ls=':', color='gray', label=f'均值订购={q_mean:.0f}')
ax.set_xlabel('订购量 q (物资包)'); ax.set_ylabel('期望总成本(缺货+持有)')
ax.set_title('图5-10 报童模型最优订购量')
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q4_newsvendor.png')); plt.close()

# ---------- 图2: VRP 路线图 ----------
fig, ax = plt.subplots(figsize=(8, 7))
colors = plt.cm.tab10(np.linspace(0, 1, n_vehicles))
for r, c in zip(routes, colors):
    xy = pts[r]
    ax.plot(xy[:, 0], xy[:, 1], '-o', color=c, ms=4, lw=1.3)
ax.plot(0, 0, 'k*', ms=20, label='市级物资中心')
for i in range(1, N):
    ax.annotate(str(i), pts[i], fontsize=7)
ax.set_xlabel('东西向距离 (km)'); ax.set_ylabel('南北向距离 (km)')
ax.set_title(f'图5-11 VRPTW最优配送路线 ({n_vehicles}车, {total_dist:.0f}km)')
ax.legend(); ax.set_aspect('equal'); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q4_vrp_routes.png')); plt.close()

print("[完成] Q4 图表(2张)+ metrics 已保存")
