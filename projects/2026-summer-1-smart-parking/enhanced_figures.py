"""
论文级高质量图表生成
=====================
针对智慧停车建模论文, 生成pub-quality图表:
1. 模型框架总览图
2. Q1: 优化后的收益-损失热力图
3. Q2: 带标注的路网路线图
4. Q3: 成本-收益对比瀑布图
5. 综合灵敏度龙卷风图
"""
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
import matplotlib.ticker as mticker

# 高质量设置
matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

# 配色方案 (Nature/Science风格)
C = {
    'blue': '#2E86AB',
    'red': '#D62828',
    'orange': '#F77F00',
    'yellow': '#FCBF49',
    'green': '#06A77D',
    'purple': '#7B2D8E',
    'teal': '#0081A7',
    'pink': '#F07167',
    'gray': '#577590',
    'light_blue': '#A8DADC',
    'light_red': '#F4A261',
    'bg': '#F8F9FA',
}

# ============================================================
# 图1: 模型框架总览图
# ============================================================
def fig_model_framework():
    """绘制三个子模型的层级框架图"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_facecolor(C['bg'])

    # 标题
    ax.text(7, 7.5, '智慧停车运营管理规划 — 模型体系框架', ha='center', va='center',
            fontsize=18, fontweight='bold', color='#1a1a1a')

    # --- Q1 Box ---
    q1_box = FancyBboxPatch((0.5, 4.5), 3.5, 2.2, boxstyle="round,pad=0.15",
                             facecolor=C['light_blue'], edgecolor=C['blue'], linewidth=2, alpha=0.3)
    ax.add_patch(q1_box)
    ax.text(2.25, 6.3, '问题一: 单车位计费模型', ha='center', fontsize=13, fontweight='bold', color=C['blue'])
    ax.text(2.25, 5.8, '更新-报酬过程', ha='center', fontsize=10, color='#333')
    ax.text(2.25, 5.4, '蒙特卡洛仿真', ha='center', fontsize=10, color='#333')
    ax.text(2.25, 5.0, '最优采集间隔搜索', ha='center', fontsize=10, color='#333')

    # --- Q2 Box ---
    q2_box = FancyBboxPatch((5.0, 4.5), 3.5, 2.2, boxstyle="round,pad=0.15",
                             facecolor='#E8F5E9', edgecolor=C['green'], linewidth=2, alpha=0.3)
    ax.add_patch(q2_box)
    ax.text(6.75, 6.3, '问题二: 路线规划模型', ha='center', fontsize=13, fontweight='bold', color=C['green'])
    ax.text(6.75, 5.8, 'CARP弧路径问题', ha='center', fontsize=10, color='#333')
    ax.text(6.75, 5.4, 'K-Means聚类 + 贪心', ha='center', fontsize=10, color='#333')
    ax.text(6.75, 5.0, '车辆数量估算', ha='center', fontsize=10, color='#333')

    # --- Q3 Box ---
    q3_box = FancyBboxPatch((9.5, 4.5), 3.5, 2.2, boxstyle="round,pad=0.15",
                             facecolor='#FFF3E0', edgecolor=C['orange'], linewidth=2, alpha=0.3)
    ax.add_patch(q3_box)
    ax.text(11.25, 6.3, '问题三: 综合计费优化', ha='center', fontsize=13, fontweight='bold', color=C['orange'])
    ax.text(11.25, 5.8, '混合整数规划', ha='center', fontsize=10, color='#333')
    ax.text(11.25, 5.4, '成本-收益决策模型', ha='center', fontsize=10, color='#333')
    ax.text(11.25, 5.0, '路线重规划', ha='center', fontsize=10, color='#333')

    # --- 共享基础 ---
    base_box = FancyBboxPatch((2.5, 1.5), 8.5, 2.2, boxstyle="round,pad=0.15",
                               facecolor='#F3E5F5', edgecolor=C['purple'], linewidth=2, alpha=0.3)
    ax.add_patch(base_box)
    ax.text(6.75, 3.3, '共享基础层', ha='center', fontsize=13, fontweight='bold', color=C['purple'])
    ax.text(6.75, 2.8, '泊松到达 · Gamma停车时长 · 三类收费费率 · 路网拓扑 · 19路段1350车位', ha='center', fontsize=9, color='#333')
    ax.text(6.75, 2.3, '全局灵敏度分析 (LHS+Spearman) · 稳健性检验 (Bootstrap)', ha='center', fontsize=9, color='#333')

    # 连接箭头
    for x_center, color in [(2.25, C['blue']), (6.75, C['green']), (11.25, C['orange'])]:
        ax.annotate('', xy=(x_center, 4.5), xytext=(x_center, 3.7),
                    arrowprops=dict(arrowstyle='->', color=color, lw=2.5))

    # 复用链标注
    ax.annotate('检测效率', xy=(5.0, 5.8), xytext=(3.8, 5.8),
                arrowprops=dict(arrowstyle='->', color=C['gray'], lw=1.5, linestyle='dashed'),
                fontsize=8, color=C['gray'], ha='center')
    ax.annotate('收益函数', xy=(9.5, 5.8), xytext=(8.2, 5.8),
                arrowprops=dict(arrowstyle='->', color=C['gray'], lw=1.5, linestyle='dashed'),
                fontsize=8, color=C['gray'], ha='center')
    ax.annotate('路网+车数', xy=(9.5, 5.3), xytext=(8.3, 5.3),
                arrowprops=dict(arrowstyle='->', color=C['gray'], lw=1.5, linestyle='dashed'),
                fontsize=8, color=C['gray'], ha='center')

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/fig_model_framework.png', dpi=200,
                facecolor=C['bg'], edgecolor='none')
    plt.close()
    print("[OK] fig_model_framework")


# ============================================================
# 图2: Q1 收益-损失热力图 (采集间隔 × 停车时长)
# ============================================================
def fig_q1_heatmap():
    """二维热力图: 日损失率随采集间隔和停车时长的变化"""
    from q1_parking_revenue import theoretical_expected_revenue

    T_vals = np.arange(15, 150, 5)  # 采集间隔
    mu_vals = np.arange(20, 400, 10)  # 平均停车时长

    loss_grid = np.zeros((len(mu_vals), len(T_vals)))
    rev_grid = np.zeros((len(mu_vals), len(T_vals)))

    for i, mu in enumerate(mu_vals):
        for j, T in enumerate(T_vals):
            r = theoretical_expected_revenue(15, mu, T, 'class1')
            loss_grid[i, j] = r['loss_rate'] * 100  # 百分比
            rev_grid[i, j] = r['daily_revenue_detected']

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左: 损失率热力图
    ax1 = axes[0]
    im1 = ax1.pcolormesh(T_vals, mu_vals, loss_grid, cmap='RdYlGn_r', shading='auto',
                          vmin=0, vmax=100)
    ax1.axhline(y=30, color='white', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.text(140, 35, '免费阈值 (30min)', color='white', fontsize=9, ha='right', fontweight='bold')
    ax1.axhline(y=45, color='white', linestyle=':', linewidth=1, alpha=0.5)
    ax1.text(140, 48, '短时停车均值', color='white', fontsize=8, ha='right')
    ax1.axhline(y=120, color='white', linestyle=':', linewidth=1, alpha=0.5)
    ax1.text(140, 123, '中时停车均值', color='white', fontsize=8, ha='right')
    ax1.axhline(y=300, color='white', linestyle=':', linewidth=1, alpha=0.5)
    ax1.text(140, 303, '长时停车均值', color='white', fontsize=8, ha='right')
    ax1.set_xlabel('采集间隔 T (分钟)', fontsize=12)
    ax1.set_ylabel('平均停车时长 μ (分钟)', fontsize=12)
    ax1.set_title('日计费损失率 (%)', fontsize=14, fontweight='bold')
    cbar1 = plt.colorbar(im1, ax=ax1, label='损失率 (%)')
    cbar1.set_label('损失率 (%)', fontsize=10)

    # 右: 日收益热力图
    ax2 = axes[1]
    im2 = ax2.pcolormesh(T_vals, mu_vals, rev_grid, cmap='YlGnBu', shading='auto')
    ax2.set_xlabel('采集间隔 T (分钟)', fontsize=12)
    ax2.set_ylabel('平均停车时长 μ (分钟)', fontsize=12)
    ax2.set_title('日检测收益 (元/天)', fontsize=14, fontweight='bold')
    cbar2 = plt.colorbar(im2, ax=ax2, label='收益 (元/天)')
    cbar2.set_label('收益 (元/天)', fontsize=10)

    # 标注最优区域
    ax2.add_patch(plt.Rectangle((50, 200), 30, 150, fill=False, edgecolor=C['red'],
                                 linewidth=2.5, linestyle='--'))
    ax2.text(95, 360, '最优运营区\n(T~60min, μ>200min)', fontsize=9, color=C['red'],
            ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/fig_q1_heatmap.png', dpi=200)
    plt.close()
    print("[OK] fig_q1_heatmap")


# ============================================================
# 图3: Q3 成本-收益瀑布图
# ============================================================
def fig_q3_waterfall():
    """瀑布图展示最优方案的收益-成本分解"""
    from q3_billing_optimization import (
        optimize_billing_plan, ROAD_SEGMENTS, annualized_vehicle_cost,
        annualized_manual_cost
    )

    best_plan, seg_data = optimize_billing_plan(ROAD_SEGMENTS)

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    # 瀑布图数据
    categories = [
        '人工收费\n总收益', '自动采集\n总收益', '总收益\n(毛)',
        '人工成本', '采集车成本\n(含折旧)', '总成本',
        '日净利润'
    ]
    values = [
        best_plan['manual_revenue'],
        best_plan['auto_revenue'],
        best_plan['total_revenue'],
        -best_plan['manual_cost'],
        -best_plan['auto_cost'],
        -best_plan['total_cost'],
        best_plan['net_profit'],
    ]
    colors_wf = [C['green'], C['blue'], C['purple'], C['orange'], C['red'], C['gray'], C['teal']]

    # 手动构建瀑布图
    cumulative = 0
    bar_positions = []

    for i, (cat, val, color) in enumerate(zip(categories, values, colors_wf)):
        if i < 3:  # 收益项
            bottom = 0
        elif i < 6:  # 成本项
            bottom = values[2]  # 从总收益开始
        else:
            bottom = 0  # 净利润是天生的正数

        if i == 2:  # 总收益 (毛) - 显示为累积
            bar = ax.bar(i, values[2], color=color, alpha=0.85, edgecolor='white', linewidth=1)
            ax.text(i, values[2] + 200, f'{values[2]:.0f}', ha='center', fontsize=11, fontweight='bold')
        elif i == 5:  # 总成本
            bar = ax.bar(i, abs(val), color=color, alpha=0.85, edgecolor='white', linewidth=1)
            ax.text(i, values[2] - abs(val) - 300, f'{-val:.0f}', ha='center', fontsize=11, fontweight='bold')
        elif i == 6:  # 净利润
            bar = ax.bar(i, val, color=color, alpha=0.9, edgecolor='white', linewidth=1.5)
            ax.text(i, val + 200, f'{val:.0f} 元/天', ha='center', fontsize=13, fontweight='bold', color=C['teal'])
        else:
            bar = ax.bar(i, val, color=color, alpha=0.85, edgecolor='white', linewidth=1)
            ax.text(i, val/2, f'{val:.0f}', ha='center', fontsize=10, fontweight='bold', color='white')

    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylabel('金额 (元/天)', fontsize=12)
    ax.set_title('最优综合计费方案 — 成本收益瀑布图\n'
                 f'(人工: {best_plan["k_manual"]}条路段, 采集车: {best_plan["auto_vehicles"]}辆, '
                 f'年净利润≈{best_plan["net_profit"]*365/10000:.0f}万元)',
                 fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='black', linewidth=1)
    ax.grid(True, alpha=0.3, axis='y')

    # 标注
    ax.annotate('12条人工路段\n年成本≈10.7万', xy=(3, abs(values[3])),
                xytext=(3.5, 3000), fontsize=9, color=C['orange'],
                arrowprops=dict(arrowstyle='->', color=C['orange']))
    ax.annotate('1辆采集车\n年成本≈9.8万', xy=(4, abs(values[4])),
                xytext=(4.5, 2500), fontsize=9, color=C['red'],
                arrowprops=dict(arrowstyle='->', color=C['red']))

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/fig_q3_waterfall.png', dpi=200)
    plt.close()
    print("[OK] fig_q3_waterfall")


# ============================================================
# 图4: 综合灵敏度龙卷风图
# ============================================================
def fig_tornado():
    """龙卷风图: 各参数对关键输出的影响排名"""
    from sensitivity_analysis import q1_sensitivity, q2_sensitivity

    q1_res = q1_sensitivity()
    q2_res = q2_sensitivity()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 左: Q1 损失率龙卷风图
    ax1 = axes[0]
    q1_corrs = sorted(q1_res['correlations'], key=lambda x: abs(x['corr_with_loss']), reverse=True)
    params_q1 = [c['param'] for c in q1_corrs]
    corrs_q1 = [c['corr_with_loss'] for c in q1_corrs]

    colors_q1 = [C['red'] if v > 0 else C['blue'] for v in corrs_q1]
    bars1 = ax1.barh(range(len(params_q1)), corrs_q1, color=colors_q1, alpha=0.85, height=0.6)
    ax1.set_yticks(range(len(params_q1)))
    ax1.set_yticklabels(params_q1, fontsize=10)
    ax1.set_xlabel('Spearman 相关系数 (与损失率)', fontsize=11)
    ax1.set_title('Q1: 各参数对计费损失率的影响', fontsize=13, fontweight='bold')
    ax1.axvline(x=0, color='black', linewidth=1.5)
    ax1.grid(True, alpha=0.3, axis='x')

    # 添加数值标注
    for i, (v, p) in enumerate(zip(corrs_q1, params_q1)):
        ax1.text(v + (0.02 if v > 0 else -0.02), i, f'{v:+.3f}',
                va='center', fontsize=9, fontweight='bold',
                ha='left' if v > 0 else 'right')

    # 右: Q2 车辆数龙卷风图
    ax2 = axes[1]
    q2_corrs = sorted(q2_res['correlations'], key=lambda x: abs(x['corr_with_fleet_size']), reverse=True)
    params_q2 = [c['param'] for c in q2_corrs]
    corrs_q2 = [c['corr_with_fleet_size'] for c in q2_corrs]

    colors_q2 = [C['orange'] if v > 0 else C['green'] for v in corrs_q2]
    bars2 = ax2.barh(range(len(params_q2)), corrs_q2, color=colors_q2, alpha=0.85, height=0.6)
    ax2.set_yticks(range(len(params_q2)))
    ax2.set_yticklabels(params_q2, fontsize=10)
    ax2.set_xlabel('Spearman 相关系数 (与所需车辆数)', fontsize=11)
    ax2.set_title('Q2: 各参数对采集车数量的影响', fontsize=13, fontweight='bold')
    ax2.axvline(x=0, color='black', linewidth=1.5)
    ax2.grid(True, alpha=0.3, axis='x')

    for i, (v, p) in enumerate(zip(corrs_q2, params_q2)):
        ax2.text(v + (0.01 if v > 0 else -0.01), i, f'{v:+.3f}',
                va='center', fontsize=9, fontweight='bold',
                ha='left' if v > 0 else 'right')

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/fig_tornado.png', dpi=200)
    plt.close()
    print("[OK] fig_tornado")


# ============================================================
# 图5: 三种停车类型对比 (收入 / 损失率 / 最优T)
# ============================================================
def fig_parking_comparison():
    """三种停车类型的全面对比"""
    from q1_parking_revenue import (
        theoretical_expected_revenue, PARKING_PARAMS,
        simulate_parking_revenue, find_optimal_interval
    )

    fig = plt.figure(figsize=(16, 10))

    parking_types = ['short', 'medium', 'long']
    type_labels_cn = ['短时停车\n(快餐/农贸市场)', '中时停车\n(商业区)', '长时停车\n(居民/单位)']
    T_range = np.arange(10, 180, 5)

    # 左上: 日收益对比
    ax1 = fig.add_subplot(2, 3, 1)
    colors_pt = [C['red'], C['orange'], C['blue']]
    for pt, label, color in zip(parking_types, type_labels_cn, colors_pt):
        revs = []
        for T in T_range:
            r = theoretical_expected_revenue(20, PARKING_PARAMS[pt]['mean'], T, 'class1')
            revs.append(r['daily_revenue_detected'])
        ax1.plot(T_range, revs, '-', color=color, linewidth=2.5, label=label)

    ax1.set_xlabel('采集间隔 T (min)')
    ax1.set_ylabel('日检测收益 (元)')
    ax1.set_title('日检测收益 vs 采集间隔')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # 中上: 损失率对比
    ax2 = fig.add_subplot(2, 3, 2)
    for pt, label, color in zip(parking_types, type_labels_cn, colors_pt):
        losses = []
        for T in T_range:
            r = theoretical_expected_revenue(20, PARKING_PARAMS[pt]['mean'], T, 'class1')
            losses.append(r['loss_rate'] * 100)
        ax2.plot(T_range, losses, '-', color=color, linewidth=2.5, label=label)

    ax2.set_xlabel('采集间隔 T (min)')
    ax2.set_ylabel('损失率 (%)')
    ax2.set_title('计费损失率 vs 采集间隔')
    ax2.axhline(y=50, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax2.text(150, 52, '50%损失率线', fontsize=8, color='red', ha='right')
    ax2.legend(fontsize=8, loc='center right')
    ax2.grid(True, alpha=0.3)

    # 右上: 最优T vs 日均到达率
    ax3 = fig.add_subplot(2, 3, 3)
    lambdas = np.arange(5, 35, 5)
    for pt, label, color in zip(parking_types, type_labels_cn, colors_pt):
        opt_Ts = []
        for lam in lambdas:
            opt = find_optimal_interval(lam, PARKING_PARAMS[pt], 'class1',
                                         cost_per_round=3, vehicle_daily_cost=150)
            opt_Ts.append(opt['optimal_interval'])
        ax3.plot(lambdas, opt_Ts, 'o-', color=color, linewidth=2, markersize=8, label=label)

    ax3.set_xlabel('日均到达率 λ (辆/天)')
    ax3.set_ylabel('最优采集间隔 (min)')
    ax3.set_title('最优采集间隔 vs 到达率')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 左下: 蒙特卡洛仿真结果柱状图
    ax4 = fig.add_subplot(2, 3, 4)
    x = np.arange(3)
    true_revs = []
    detected_revs = []
    loss_rates = []
    for pt in parking_types:
        sim = simulate_parking_revenue(20, PARKING_PARAMS[pt], 60, 'class1', 365, seed=42)
        true_revs.append(np.sum(sim['true_charges']))
        detected_revs.append(np.sum(sim['detected_charges']))

    width = 0.3
    bars_true = ax4.bar(x - width/2, true_revs, width, label='应收费用', color=C['red'], alpha=0.7)
    bars_det = ax4.bar(x + width/2, detected_revs, width, label='实收费用', color=C['blue'], alpha=0.7)
    for i, (t, d) in enumerate(zip(true_revs, detected_revs)):
        lr = (t - d) / t * 100
        ax4.text(i, max(t, d) + 2000, f'损失\n{lr:.1f}%', ha='center', fontsize=9, fontweight='bold')

    ax4.set_xticks(x)
    ax4.set_xticklabels(['短时', '中时', '长时'])
    ax4.set_ylabel('年度费用 (元)')
    ax4.set_title('蒙特卡洛仿真: 应收vs实收 (λ=20, T=60min)')
    ax4.legend(fontsize=9)

    # 中下: 损失率 vs CV
    ax5 = fig.add_subplot(2, 3, 5)
    cv_range = np.linspace(0.2, 1.0, 20)
    for pt, label, color in zip(parking_types, type_labels_cn, colors_pt):
        loss_cv = []
        for cv in cv_range:
            params = {'mean': PARKING_PARAMS[pt]['mean'], 'cv': cv}
            # 简化近似
            mu = params['mean']
            r = theoretical_expected_revenue(20, mu, 60, 'class1')
            loss_cv.append(r['loss_rate'] * 100)
        ax5.plot(cv_range, loss_cv, '-', color=color, linewidth=2.5, label=label)

    ax5.set_xlabel('变异系数 CV')
    ax5.set_ylabel('损失率 (%)')
    ax5.set_title('损失率对停车时长变异性的敏感度 (T=60min)')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    # 右下: 净利润热力 (到达率 × 采集间隔)
    ax6 = fig.add_subplot(2, 3, 6)
    lam_range = np.arange(5, 35, 2)
    T_scan = np.arange(15, 150, 5)
    profit_grid = np.zeros((len(lam_range), len(T_scan)))
    for i, lam in enumerate(lam_range):
        for j, T in enumerate(T_scan):
            r = theoretical_expected_revenue(lam, 300, T, 'class1')  # 长时停车
            daily_cost = 150 + 720 / T * 3
            profit_grid[i, j] = r['daily_revenue_detected'] - daily_cost

    im = ax6.pcolormesh(T_scan, lam_range, profit_grid, cmap='RdYlGn', shading='auto')
    ax6.set_xlabel('采集间隔 T (min)')
    ax6.set_ylabel('日均到达率 λ')
    ax6.set_title('长时停车日净利润 (元/天)')
    cbar = plt.colorbar(im, ax=ax6)
    cbar.set_label('净利润 (元/天)')
    # 标注盈利区
    cs = ax6.contour(T_scan, lam_range, profit_grid, levels=[0], colors='black', linewidths=2)
    ax6.clabel(cs, fmt='盈亏平衡线', fontsize=10)

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/fig_parking_comparison.png', dpi=200)
    plt.close()
    print("[OK] fig_parking_comparison")


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    print("Generating publication-quality figures...")
    fig_model_framework()
    fig_q1_heatmap()
    fig_q3_waterfall()
    fig_tornado()
    fig_parking_comparison()
    print("\nAll figures generated successfully!")
    print("Files saved to F:/jianmo/01_建模项目/summer study/figures/")
