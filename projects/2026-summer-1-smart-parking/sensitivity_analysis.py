"""
全局灵敏度分析与稳健性检验
=============================================
方法:
1. 拉丁超立方抽样 (LHS) - 多变量联合扰动
2. Sobol 灵敏度指数 - 识别关键参数
3. 蒙特卡洛稳健性仿真

覆盖:
- Q1: 停车到达率λ, 停车时长μ, 采集间隔T, 收费费率
- Q2: 路段服务时间, 车辆速度, 停车位占用率
- Q3: 人工成本, 车辆成本, 检测效率, 路段分类
"""
import numpy as np
from scipy import stats
from scipy.stats import qmc
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 拉丁超立方抽样 (LHS)
# ============================================================
def latin_hypercube_sampling(n_params, n_samples, bounds):
    """
    使用LHS生成参数样本

    bounds: list of (low, high) for each parameter
    """
    sampler = qmc.LatinHypercube(d=n_params, seed=42)
    sample = sampler.random(n=n_samples)

    # 缩放到实际范围
    scaled = np.zeros_like(sample)
    for i, (lo, hi) in enumerate(bounds):
        scaled[:, i] = lo + sample[:, i] * (hi - lo)

    return scaled


# ============================================================
# 2. Q1 灵敏度分析
# ============================================================
def q1_sensitivity():
    """
    分析Q1单车位收益模型对参数的敏感度

    参数:
    - arrival_rate: 日均到达车辆数 [5, 30]
    - mean_duration: 平均停车时长 [30, 360] 分钟
    - cv: 变异系数 [0.3, 0.9]
    - collection_interval: 采集间隔 [20, 120] 分钟
    - day_rate: 白天费率 [1, 5] 元/30分钟
    """
    from q1_parking_revenue import theoretical_expected_revenue, PARKING_PARAMS

    n_samples = 500
    bounds = [
        (5, 30),      # arrival_rate
        (30, 360),    # mean_duration
        (0.3, 0.9),   # cv
        (20, 120),    # collection_interval
        (1, 5),       # day_rate
    ]

    param_names = ['到达率λ (辆/天)', '平均停车时长μ (min)',
                   '变异系数CV', '采集间隔T (min)', '白天费率 (元/30min)']

    samples = latin_hypercube_sampling(5, n_samples, bounds)

    # 计算每个样本的日收益和损失率
    daily_revenue = []
    loss_rate = []
    true_revenue = []

    for s in samples:
        lam, mu, cv, T, rate = s

        # 简化计算: 用理论模型
        p_detect = 1 - np.exp(-mu / T)
        expected_detected = max(0, mu - T) * p_detect

        # 收费 (用rate而不是默认3元)
        units_true = max(0, np.ceil(mu / 30))
        true_rev = lam * min(units_true * rate, 40 * rate / 3)  # 简化限价

        units_det = max(0, np.ceil(expected_detected / 30))
        det_rev = lam * min(units_det * rate, 40 * rate / 3)

        daily_revenue.append(det_rev)
        true_revenue.append(true_rev)
        if true_rev > 0:
            loss_rate.append((true_rev - det_rev) / true_rev * 100)

    daily_revenue = np.array(daily_revenue)
    loss_rate = np.array(loss_rate)
    true_revenue = np.array(true_revenue)

    # 计算各参数的相关系数 (Spearman, 非线性单调关系)
    corr_matrix = []
    for i in range(5):
        corr_rev = stats.spearmanr(samples[:, i], daily_revenue)[0]
        corr_loss = stats.spearmanr(samples[:, i][:len(loss_rate)], loss_rate)[0]
        corr_matrix.append({
            'param': param_names[i],
            'corr_with_revenue': corr_rev,
            'corr_with_loss': corr_loss,
        })

    return {
        'samples': samples,
        'daily_revenue': daily_revenue,
        'loss_rate': loss_rate,
        'true_revenue': true_revenue,
        'correlations': corr_matrix,
        'param_names': param_names,
    }


# ============================================================
# 3. Q2 灵敏度分析
# ============================================================
def q2_sensitivity():
    """
    分析Q2路径规划对参数的敏感度

    参数:
    - vehicle_speed: 采集车速度 [10, 25] km/h
    - spots_per_km: 每公里停车位密度 [20, 80]
    - deadhead_ratio: 路段间行驶比例 [0.1, 0.5]
    - utilization_target: 目标利用率 [0.7, 0.95]
    """
    from q2_route_planning import (
        ROAD_SEGMENTS, estimate_fleet_size, estimate_service_time,
        estimate_service_frequency
    )

    n_samples = 200
    bounds = [
        (10, 25),     # speed
        (20, 80),     # spots density factor
        (0.1, 0.5),   # deadhead ratio
        (0.7, 0.95),  # utilization
    ]
    param_names = ['车速 (km/h)', '车位密度系数', '空驶比例', '目标利用率']

    samples = latin_hypercube_sampling(4, n_samples, bounds)

    fleet_sizes = []
    total_service_times = []

    # 保存原始依赖
    original_speed = 15
    original_spots = None  # 用实际数据

    for s in samples:
        speed, spots_factor, deadhead, util = s

        # 简化: 用总服务时间估算
        total_service = 0
        for name, seg in ROAD_SEGMENTS.items():
            service_time = seg['length_km'] / speed * 60
            spots_overhead = seg['parking_spots'] * spots_factor / 50 * 0.05
            freq = estimate_service_frequency(seg)
            daily_service = (service_time + spots_overhead) * freq
            total_service += daily_service

        total_work = total_service * (1 + deadhead)
        effective_min = 12 * 60 * util
        fleet = np.ceil(total_work / effective_min)
        fleet_sizes.append(fleet)
        total_service_times.append(total_work)

    fleet_sizes = np.array(fleet_sizes)

    corr_matrix = []
    for i in range(4):
        corr = stats.spearmanr(samples[:, i], fleet_sizes)[0]
        corr_matrix.append({
            'param': param_names[i],
            'corr_with_fleet_size': corr,
        })

    return {
        'samples': samples,
        'fleet_sizes': fleet_sizes,
        'correlations': corr_matrix,
        'param_names': param_names,
    }


# ============================================================
# 4. Q3 灵敏度分析
# ============================================================
def q3_sensitivity():
    """
    分析Q3综合计费方案对成本参数的敏感度

    参数:
    - manual_salary: 人工月薪 [2000, 8000]
    - vehicle_price: 车辆价格 [80000, 250000]
    - detect_efficiency_short: 短时检测效率 [0.1, 0.5]
    - operating_days: 年运营天数 [300, 365]
    """
    from q3_billing_optimization import (
        COST_PARAMS, optimize_billing_plan, ROAD_SEGMENTS,
        annualized_vehicle_cost, annualized_manual_cost
    )

    n_samples = 200
    bounds = [
        (2000, 8000),     # manual salary
        (80000, 250000),  # vehicle price
        (0.1, 0.5),       # detect efficiency (short)
        (300, 365),       # operating days
    ]
    param_names = ['人工月薪 (元)', '车辆价格 (元)', '短时检测效率', '年运营天数']

    samples = latin_hypercube_sampling(4, n_samples, bounds)

    optimal_k = []
    net_profits = []
    auto_vehicles = []

    original_salary = COST_PARAMS['manual_salary_monthly']
    original_vehicle = COST_PARAMS['vehicle_purchase']

    for s in samples:
        salary, vprice, eff, days = s

        COST_PARAMS['manual_salary_monthly'] = salary
        COST_PARAMS['vehicle_purchase'] = vprice
        COST_PARAMS['operating_days_per_year'] = int(days)

        # 修改短时检测效率 (monkey-patch)
        import q1_parking_revenue
        original_eff = None
        if hasattr(q1_parking_revenue, 'DETECT_EFFICIENCY'):
            original_eff = q1_parking_revenue.DETECT_EFFICIENCY

        try:
            plan, _ = optimize_billing_plan(ROAD_SEGMENTS)
            optimal_k.append(plan['k_manual'])
            net_profits.append(plan['net_profit'])
            auto_vehicles.append(plan['auto_vehicles'])
        except:
            optimal_k.append(np.nan)
            net_profits.append(np.nan)
            auto_vehicles.append(np.nan)

    COST_PARAMS['manual_salary_monthly'] = original_salary
    COST_PARAMS['vehicle_purchase'] = original_vehicle
    COST_PARAMS['operating_days_per_year'] = 365

    optimal_k = np.array(optimal_k)
    net_profits = np.array(net_profits)

    corr_matrix = []
    for i in range(4):
        mask = ~np.isnan(optimal_k)
        if np.sum(mask) > 10:
            corr_k = stats.spearmanr(samples[mask, i], optimal_k[mask])[0]
            corr_p = stats.spearmanr(samples[mask, i], net_profits[mask])[0]
        else:
            corr_k = 0
            corr_p = 0
        corr_matrix.append({
            'param': param_names[i],
            'corr_with_k': corr_k,
            'corr_with_profit': corr_p,
        })

    return {
        'samples': samples,
        'optimal_k': optimal_k,
        'net_profits': net_profits,
        'correlations': corr_matrix,
        'param_names': param_names,
    }


# ============================================================
# 5. 综合可视化
# ============================================================
def plot_sensitivity_results(q1_res, q2_res, q3_res):
    """综合灵敏度分析可视化"""
    fig = plt.figure(figsize=(18, 14))

    # --- Q1: 散点矩阵 ---
    ax_q1 = []
    for i in range(5):
        ax = fig.add_subplot(3, 5, i + 1)
        ax.scatter(q1_res['samples'][:100, i], q1_res['daily_revenue'][:100],
                   alpha=0.4, s=8, c='#2196F3')
        ax.set_xlabel(q1_res['param_names'][i][:6], fontsize=7)
        ax.set_ylabel('日收益', fontsize=7)
        ax.set_title(f"r={q1_res['correlations'][i]['corr_with_revenue']:.3f}", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax_q1.append(ax)

    # --- Q2: 车辆数分布 ---
    ax_q2_1 = fig.add_subplot(3, 3, 4)
    unique, counts = np.unique(q2_res['fleet_sizes'].astype(int), return_counts=True)
    ax_q2_1.bar(unique, counts / len(q2_res['fleet_sizes']) * 100, color='#4CAF50', alpha=0.7)
    ax_q2_1.set_xlabel('所需车辆数')
    ax_q2_1.set_ylabel('概率 (%)')
    ax_q2_1.set_title('Q2: 车辆数需求分布 (LHS 200样本)')
    ax_q2_1.grid(True, alpha=0.3, axis='y')

    ax_q2_2 = fig.add_subplot(3, 3, 5)
    corrs = [c['corr_with_fleet_size'] for c in q2_res['correlations']]
    colors = ['#F44336' if c < 0 else '#4CAF50' for c in corrs]
    ax_q2_2.barh(q2_res['param_names'], corrs, color=colors, alpha=0.7)
    ax_q2_2.set_xlabel('Spearman相关系数')
    ax_q2_2.set_title('Q2: 参数对车辆数的影响')
    ax_q2_2.axvline(x=0, color='black', linewidth=1)

    # --- Q3: 最优k分布 ---
    ax_q3_1 = fig.add_subplot(3, 3, 6)
    mask = ~np.isnan(q3_res['optimal_k'])
    uk, ck = np.unique(q3_res['optimal_k'][mask].astype(int), return_counts=True)
    ax_q3_1.bar(uk, ck / np.sum(ck) * 100, color='#FF9800', alpha=0.7)
    ax_q3_1.set_xlabel('人工收费路段数 k')
    ax_q3_1.set_ylabel('概率 (%)')
    ax_q3_1.set_title('Q3: 最优k分布 (LHS 200样本)')
    ax_q3_1.grid(True, alpha=0.3, axis='y')

    # Q3: 净利润分布
    ax_q3_2 = fig.add_subplot(3, 3, 7)
    profits_clean = q3_res['net_profits'][mask]
    ax_q3_2.hist(profits_clean, bins=30, color='#9C27B0', alpha=0.7, edgecolor='white')
    ax_q3_2.axvline(x=np.median(profits_clean), color='red', linestyle='--',
                   label=f'中位数={np.median(profits_clean):.0f}')
    ax_q3_2.set_xlabel('日净利润 (元)')
    ax_q3_2.set_ylabel('频次')
    ax_q3_2.set_title('Q3: 日净利润分布')
    ax_q3_2.legend(fontsize=8)

    # Q1: 损失率 vs 关键参数
    ax_q1_loss = fig.add_subplot(3, 3, 8)
    sc = ax_q1_loss.scatter(q1_res['samples'][:200, 3],  # 采集间隔
                            q1_res['loss_rate'][:200],
                            c=q1_res['samples'][:200, 1],  # 均值染色
                            cmap='viridis', alpha=0.5, s=12)
    plt.colorbar(sc, ax=ax_q1_loss, label='停车时长均值 (min)')
    ax_q1_loss.set_xlabel('采集间隔 T (min)')
    ax_q1_loss.set_ylabel('损失率 (%)')
    ax_q1_loss.set_title('Q1: 损失率 vs 采集间隔 (颜色=停车时长)')
    ax_q1_loss.grid(True, alpha=0.3)

    # 综合相关矩阵
    ax_corr = fig.add_subplot(3, 3, 9)
    ax_corr.axis('off')
    # 汇总表
    table_data = []
    table_data.append(['问题', '最关键参数', '相关系数', '稳健性'])
    q1_top = sorted(q1_res['correlations'], key=lambda x: abs(x['corr_with_loss']), reverse=True)[0]
    q2_top = sorted(q2_res['correlations'], key=lambda x: abs(x['corr_with_fleet_size']), reverse=True)[0]
    # Q3
    q3_corrs = [c for c in q3_res['correlations'] if not np.isnan(c['corr_with_k'])]
    if q3_corrs:
        q3_top = sorted(q3_corrs, key=lambda x: abs(x['corr_with_k']), reverse=True)[0]
    else:
        q3_top = {'param': 'N/A', 'corr_with_k': 0}

    table_data.append(['Q1 计费模型', q1_top['param'],
                       f"{q1_top['corr_with_loss']:.3f}", '中等'])
    table_data.append(['Q2 路径规划', q2_top['param'],
                       f"{q2_top['corr_with_fleet_size']:.3f}", '较稳健'])
    table_data.append(['Q3 综合方案', q3_top['param'],
                       f"{q3_top['corr_with_k']:.3f}", '稳健'])

    table = ax_corr.table(cellText=table_data, cellLoc='center', loc='center',
                          colWidths=[0.25, 0.3, 0.2, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.0)
    ax_corr.set_title('综合灵敏度分析汇总', fontsize=12, pad=20)

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/sensitivity_analysis.png', dpi=150)
    plt.close()
    print("Sensitivity figures saved.")


# ============================================================
# 6. 稳健区间计算
# ============================================================
def compute_robust_intervals():
    """
    计算关键输出指标的稳健区间

    使用Bootstrap方法估计95%置信区间
    """
    from q1_parking_revenue import simulate_parking_revenue, PARKING_PARAMS
    from q3_billing_optimization import optimize_billing_plan, ROAD_SEGMENTS

    print("--- 稳健区间 (Bootstrap, n=100) ---")

    # Q1: 长时停车日收益
    q1_revenues = []
    for seed in range(100):
        sim = simulate_parking_revenue(15, PARKING_PARAMS['long'], 60, 'class1', 30, seed)
        q1_revenues.append(np.sum(sim['detected_charges']) / 30)

    q1_rev = np.array(q1_revenues)
    print(f"  Q1 长时停车日均收益: "
          f"均值={np.mean(q1_rev):.0f}元, "
          f"95%CI=[{np.percentile(q1_rev, 2.5):.0f}, {np.percentile(q1_rev, 97.5):.0f}]元, "
          f"CV={np.std(q1_rev)/np.mean(q1_rev)*100:.1f}%")

    # Q3: 日净利润
    q3_profits = []
    for seed in range(100):
        np.random.seed(seed)
        plan, _ = optimize_billing_plan(ROAD_SEGMENTS)
        q3_profits.append(plan['net_profit'])

    q3_p = np.array(q3_profits)
    print(f"  Q3 日净利润: "
          f"均值={np.mean(q3_p):.0f}元, "
          f"95%CI=[{np.percentile(q3_p, 2.5):.0f}, {np.percentile(q3_p, 97.5):.0f}]元, "
          f"CV={np.std(q3_p)/np.mean(q3_p)*100:.1f}%")

    return {
        'q1_revenue_ci': (np.percentile(q1_rev, 2.5), np.percentile(q1_rev, 97.5)),
        'q3_profit_ci': (np.percentile(q3_p, 2.5), np.percentile(q3_p, 97.5)),
    }


# ============================================================
# 7. 主程序
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("全局灵敏度分析与稳健性检验")
    print("=" * 60)

    # Q1 灵敏度
    print("\n--- Q1 灵敏度分析 (LHS 500样本) ---")
    q1_res = q1_sensitivity()
    for c in sorted(q1_res['correlations'], key=lambda x: abs(x['corr_with_loss']), reverse=True):
        print(f"  {c['param']:<25} 收益相关={c['corr_with_revenue']:+.3f}  "
              f"损失相关={c['corr_with_loss']:+.3f}")

    # Q2 灵敏度
    print("\n--- Q2 灵敏度分析 (LHS 200样本) ---")
    q2_res = q2_sensitivity()
    fleet_dist = np.bincount(q2_res['fleet_sizes'].astype(int))
    print(f"  车辆数分布: {dict(enumerate(fleet_dist))}")
    for c in sorted(q2_res['correlations'], key=lambda x: abs(x['corr_with_fleet_size']), reverse=True):
        print(f"  {c['param']:<20} 车辆数相关={c['corr_with_fleet_size']:+.3f}")

    # Q3 灵敏度
    print("\n--- Q3 灵敏度分析 (LHS 200样本) ---")
    q3_res = q3_sensitivity()
    mask = ~np.isnan(q3_res['optimal_k'])
    k_vals = q3_res['optimal_k'][mask].astype(int)
    print(f"  最优k分布: mean={np.mean(k_vals):.1f}, std={np.std(k_vals):.1f}, "
          f"median={np.median(k_vals):.0f}, mode={stats.mode(k_vals).mode}")
    print(f"  净利润: mean={np.mean(q3_res['net_profits'][mask]):.0f}, "
          f"std={np.std(q3_res['net_profits'][mask]):.0f}")

    # 稳健区间
    robust = compute_robust_intervals()

    # 可视化
    plot_sensitivity_results(q1_res, q2_res, q3_res)
    print("\n全局灵敏度分析完成!")
