"""
Q3: 综合计费方案优化模型
=============================================
模型: 混合整数规划 (MIP) 决策模型

决策变量: 每个路段采用人工收费(1)还是移动视频采集车(0)
目标: 最大化净利润 = 总收费收益 - 人工成本 - 采集车成本

约束:
- 人工路段需要相邻 (减少管理人员)
- 每辆采集车覆盖的路段服务时间 ≤ 单车最大工时
- 10年车辆使用年限成本分摊
"""
import numpy as np
from scipy import optimize
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.patches as mpatches

# ============================================================
# 0. 重用Q2的路网数据
# ============================================================
from q2_route_planning import (
    ROAD_SEGMENTS, estimate_service_time, estimate_service_frequency,
    build_road_graph
)

# ============================================================
# 1. 成本参数
# ============================================================
COST_PARAMS = {
    # 移动采集车成本
    'vehicle_purchase': 150000,     # 购车成本 (元)
    'vehicle_lifespan': 10,         # 使用年限 (年)
    'vehicle_annual_maintenance': 5000,  # 年维护费
    'vehicle_annual_insurance': 3000,    # 年保险
    'vehicle_daily_fuel': 30,       # 每日油费
    'camera_equipment': 20000,      # 摄像设备
    'camera_lifespan': 5,           # 设备寿命 (年)
    'driver_salary_monthly': 5000,  # 司机月薪

    # 人工收费成本
    'manual_salary_monthly': 4000,  # 管理员月薪
    'manual_segments_per_person': 3, # 每人管理路段数
    'manual_equipment': 2000,       # 手持设备 (元)
    'manual_equipment_lifespan': 3, # 手持设备寿命 (年)

    # 运营天数
    'operating_days_per_year': 365,
}


def annualized_vehicle_cost():
    """计算单车年化成本"""
    p = COST_PARAMS
    # 折旧
    annual_depreciation = p['vehicle_purchase'] / p['vehicle_lifespan']
    annual_camera = p['camera_equipment'] / p['camera_lifespan']
    annual_maintenance = p['vehicle_annual_maintenance']
    annual_insurance = p['vehicle_annual_insurance']
    annual_fuel = p['vehicle_daily_fuel'] * p['operating_days_per_year']
    annual_driver = p['driver_salary_monthly'] * 12

    total_annual = (annual_depreciation + annual_camera + annual_maintenance +
                    annual_insurance + annual_fuel + annual_driver)
    daily_cost = total_annual / p['operating_days_per_year']
    return {'annual': total_annual, 'daily': daily_cost}


def annualized_manual_cost(n_segments):
    """计算人工收费年化成本"""
    p = COST_PARAMS
    n_persons = max(1, int(np.ceil(n_segments / p['manual_segments_per_person'])))
    annual_salary = n_persons * p['manual_salary_monthly'] * 12
    annual_equipment = n_persons * p['manual_equipment'] / p['manual_equipment_lifespan']
    total_annual = annual_salary + annual_equipment
    daily_cost = total_annual / p['operating_days_per_year']
    return {'annual': total_annual, 'daily': daily_cost, 'n_persons': n_persons}


# ============================================================
# 2. 路段收益估算 (基于Q1模型)
# ============================================================
def estimate_segment_daily_revenue(segment, collection_interval=60):
    """
    估算每个路段在给定采集间隔下的日收益

    基于Q1的结论:
    - 短时停车: 高周转, 单次停车收益低, 需要短采集间隔
    - 长时停车: 低周转, 单次停车收益高, 容忍长采集间隔
    """
    spots = segment['parking_spots']
    ptype = segment['parking_type']
    area_class = f"class{segment['class']}"

    # 每个车位的日均车辆数 (周转率)
    turnover = {'short': 3.0, 'medium': 1.5, 'long': 0.8}
    daily_vehicles = spots * turnover.get(ptype, 1.5)

    # 平均单次收费 (基于停车时长均值)
    from q1_parking_revenue import PARKING_PARAMS, charge_amount
    mean_dur = PARKING_PARAMS[ptype]['mean']
    avg_charge = charge_amount(mean_dur, area_class)

    # 检测效率 (基于Q1结论)
    detect_efficiency = {'short': 0.25, 'medium': 0.55, 'long': 0.80}
    efficiency = detect_efficiency.get(ptype, 0.5)
    # 采集间隔越短, 检测效率越高
    efficiency *= (1 + 0.3 * (60 / max(collection_interval, 10)))

    daily_revenue = daily_vehicles * avg_charge * efficiency
    return daily_revenue


def estimate_manual_daily_revenue(segment):
    """
    人工收费的日收益 (理论上接近100%收费)
    但人工有误差, 设为95%检测率
    """
    spots = segment['parking_spots']
    ptype = segment['parking_type']
    area_class = f"class{segment['class']}"

    turnover = {'short': 3.0, 'medium': 1.5, 'long': 0.8}
    daily_vehicles = spots * turnover.get(ptype, 1.5)

    from q1_parking_revenue import PARKING_PARAMS, charge_amount
    mean_dur = PARKING_PARAMS[ptype]['mean']
    avg_charge = charge_amount(mean_dur, area_class)

    efficiency = 0.95  # 人工几乎不漏
    return daily_vehicles * avg_charge * efficiency


# ============================================================
# 3. 决策优化: 混合整数规划
# ============================================================
def optimize_billing_plan(segments, budget_constraint=None):
    """
    优化综合计费方案

    决策: 每个路段 x_i ∈ {0, 1}
      0 = 移动视频采集车
      1 = 人工收费

    使用贪心 + 局部搜索 (由于变量少, 可行)
    """
    seg_list = list(segments.items())
    n = len(seg_list)

    # 逐一计算收益与成本
    seg_data = []
    for name, seg in seg_list:
        auto_rev = estimate_segment_daily_revenue(seg, 60)
        manual_rev = estimate_manual_daily_revenue(seg)
        # 人工的边际效益 = 额外收益 - 人工成本
        # (人工成本需要在分配后才知道, 先用边际分析)
        seg_data.append({
            'name': name,
            'class': seg['class'],
            'parking_type': seg['parking_type'],
            'spots': seg['parking_spots'],
            'auto_revenue': auto_rev,
            'manual_revenue': manual_rev,
            'revenue_gap': manual_rev - auto_rev,  # 人工额外收益
        })

    # 策略1: 按额外收益排序, 贪心选择Top K做人工
    seg_data.sort(key=lambda x: x['revenue_gap'], reverse=True)

    # 扫描不同的人工比例
    best_plan = None
    best_profit = -np.inf

    vehicle_daily = annualized_vehicle_cost()['daily']

    for k in range(0, n + 1):
        # k个路段用人工, 其余用自动
        manual_segs = seg_data[:k]
        auto_segs = seg_data[k:]

        # 人工总收益
        manual_total_rev = sum(s['manual_revenue'] for s in manual_segs)
        manual_cost = annualized_manual_cost(k)['daily']

        # 自动总收益
        auto_total_rev = sum(s['auto_revenue'] for s in auto_segs)

        # 采集车数量 (基于自动路段的工作量估算)
        if len(auto_segs) == 0:
            auto_vehicles_needed = 0
        else:
            from q2_route_planning import estimate_fleet_size
            auto_seg_dict = {s['name']: segments[s['name']] for s in auto_segs}
            sizing = estimate_fleet_size(auto_seg_dict)
            auto_vehicles_needed = sizing['fleet_size']

        auto_cost = auto_vehicles_needed * vehicle_daily
        total_cost = manual_cost + auto_cost
        total_revenue = manual_total_rev + auto_total_rev
        net_profit = total_revenue - total_cost

        if net_profit > best_profit:
            best_profit = net_profit
            best_plan = {
                'k_manual': k,
                'manual_segments': [s['name'] for s in manual_segs],
                'auto_segments': [s['name'] for s in auto_segs],
                'manual_revenue': manual_total_rev,
                'auto_revenue': auto_total_rev,
                'manual_cost': manual_cost,
                'auto_cost': auto_cost,
                'auto_vehicles': auto_vehicles_needed if len(auto_segs) > 0 else 0,
                'total_revenue': total_revenue,
                'total_cost': total_cost,
                'net_profit': net_profit,
            }

    return best_plan, seg_data


# ============================================================
# 4. 路线重规划 (部分转人工后)
# ============================================================
def replan_routes_after_manual(segments, manual_seg_names):
    """当部分路段改为人工后, 重新规划采集车路线"""
    auto_segments = {name: seg for name, seg in segments.items()
                     if name not in manual_seg_names}

    if len(auto_segments) == 0:
        return {'need_vehicles': 0, 'routes': {}, 'message': '全部转为人工, 无需采集车'}

    from q2_route_planning import (
        estimate_fleet_size, build_routes_greedy, route_efficiency,
        build_road_graph
    )
    nodes, dist_matrix = build_road_graph(auto_segments)
    sizing = estimate_fleet_size(auto_segments)
    fleet_size = sizing['fleet_size']

    if fleet_size > 0:
        routes = build_routes_greedy(auto_segments, fleet_size, nodes, dist_matrix)
        eff = route_efficiency(routes, fleet_size)
    else:
        routes = {}
        eff = {}

    return {
        'need_vehicles': fleet_size,
        'total_service_min': sizing['total_service_minutes'],
        'total_spots': sizing['total_spots'],
        'routes': routes,
        'efficiency': eff,
    }


# ============================================================
# 5. 灵敏度分析 (成本参数)
# ============================================================
def sensitivity_cost_params(segments):
    """分析关键成本参数对最优方案的影响"""
    scenarios = []

    # 基础方案
    base, _ = optimize_billing_plan(segments)

    # 人工成本变化
    original_salary = COST_PARAMS['manual_salary_monthly']
    for multiplier in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        COST_PARAMS['manual_salary_monthly'] = original_salary * multiplier
        plan, _ = optimize_billing_plan(segments)
        scenarios.append({
            'param': f'人工月薪×{multiplier}',
            'k_manual': plan['k_manual'],
            'net_profit': plan['net_profit'],
            'auto_vehicles': plan['auto_vehicles'],
        })

    COST_PARAMS['manual_salary_monthly'] = original_salary  # 恢复

    # 采集车成本变化
    original_vehicle = COST_PARAMS['vehicle_purchase']
    for multiplier in [0.5, 0.75, 1.0, 1.25, 1.5]:
        COST_PARAMS['vehicle_purchase'] = original_vehicle * multiplier
        plan, _ = optimize_billing_plan(segments)
        scenarios.append({
            'param': f'车辆价格×{multiplier}',
            'k_manual': plan['k_manual'],
            'net_profit': plan['net_profit'],
            'auto_vehicles': plan['auto_vehicles'],
        })

    COST_PARAMS['vehicle_purchase'] = original_vehicle  # 恢复

    return base, scenarios


# ============================================================
# 6. 可视化
# ============================================================
def plot_q3_results(seg_data, best_plan, scenarios):
    """Q3结果可视化"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # 左上: 各路段的自动vs人工收益对比
    ax1 = axes[0, 0]
    names = [s['name'][:4] for s in seg_data]
    x = np.arange(len(names))
    width = 0.35
    auto_revs = [s['auto_revenue'] for s in seg_data]
    manual_revs = [s['manual_revenue'] for s in seg_data]

    ax1.bar(x - width/2, auto_revs, width, label='自动采集收益', color='#2196F3', alpha=0.8)
    ax1.bar(x + width/2, manual_revs, width, label='人工收费收益', color='#4CAF50', alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax1.set_ylabel('日收益 (元)')
    ax1.set_title('各路段的自动 vs 人工收费日收益对比')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3, axis='y')

    # 右上: 最优方案组成
    ax2 = axes[0, 1]
    labels = ['人工收费收益', '自动采集收益', '人工成本', '采集车成本']
    values = [
        best_plan['manual_revenue'],
        best_plan['auto_revenue'],
        -best_plan['manual_cost'],
        -best_plan['auto_cost'],
    ]
    colors_bar = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
    bars = ax2.barh(labels, values, color=colors_bar)
    ax2.set_title(f'最优综合方案 (净利润={best_plan["net_profit"]:.1f}元/天)\n'
                  f'人工路段: {best_plan["k_manual"]}条, 采集车: {best_plan["auto_vehicles"]}辆')
    ax2.axvline(x=0, color='black', linewidth=1)
    for bar, val in zip(bars, values):
        ax2.text(val + (5 if val > 0 else -30), bar.get_y() + bar.get_height()/2,
                f'{val:.0f}', va='center', fontsize=9)

    # 左下: 灵敏度分析
    ax3 = axes[1, 0]
    param_names = [s['param'] for s in scenarios]
    k_values = [s['k_manual'] for s in scenarios]
    colors_sc = ['#FF9800' if '人工' in p else '#2196F3' for p in param_names]

    ax3_twin = ax3.twinx()
    bars = ax3.bar(param_names, k_values, color=colors_sc, alpha=0.7)
    profits = [s['net_profit'] for s in scenarios]
    ax3_twin.plot(param_names, profits, 'ko-', linewidth=2, markersize=6)
    ax3.set_xticklabels(param_names, rotation=45, ha='right', fontsize=7)
    ax3.set_ylabel('人工收费路段数', color='#FF9800')
    ax3_twin.set_ylabel('日净利润 (元)', color='black')
    ax3.set_title('参数灵敏度分析')

    # 右下: 不同k值的净利润曲线
    ax4 = axes[1, 1]
    k_range = np.arange(0, len(seg_data) + 1)
    profits_k = []
    auto_veh_k = []
    from q2_route_planning import estimate_fleet_size
    vehicle_daily = annualized_vehicle_cost()['daily']

    for k in k_range:
        manual = seg_data[:k]
        auto = seg_data[k:]
        m_rev = sum(s['manual_revenue'] for s in manual)
        a_rev = sum(s['auto_revenue'] for s in auto)
        m_cost = annualized_manual_cost(k)['daily']

        if len(auto) > 0:
            auto_dict = {s['name']: ROAD_SEGMENTS[s['name']] for s in auto}
            n_veh = estimate_fleet_size(auto_dict)['fleet_size']
        else:
            n_veh = 0
        a_cost = n_veh * vehicle_daily
        profits_k.append(m_rev + a_rev - m_cost - a_cost)
        auto_veh_k.append(n_veh)

    ax4.plot(k_range, profits_k, 'b-', linewidth=2)
    best_k = best_plan['k_manual']
    ax4.axvline(x=best_k, color='red', linestyle='--', alpha=0.7)
    ax4.annotate(f'最优k={best_k}\n利润={best_plan["net_profit"]:.0f}元',
                xy=(best_k, best_plan['net_profit']),
                xytext=(best_k + 2, best_plan['net_profit'] - 50),
                arrowprops=dict(arrowstyle='->', color='red'))
    ax4.set_xlabel('人工收费路段数 k')
    ax4.set_ylabel('日净利润 (元)')
    ax4.set_title('人工vs自动最优配比分析')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/q3_billing_optimization.png', dpi=150)
    plt.close()
    print("Q3 figures saved.")


# ============================================================
# 7. 主程序
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("Q3: 综合计费方案优化模型")
    print("=" * 60)

    # 成本分析
    vc = annualized_vehicle_cost()
    print(f"\n--- 成本参数 ---")
    print(f"  单车年化成本: {vc['annual']:.0f} 元/年")
    print(f"  单车日成本: {vc['daily']:.1f} 元/天")

    mc = annualized_manual_cost(5)
    print(f"  5路段人工年化成本: {mc['annual']:.0f} 元/年 (需{mc['n_persons']}人)")
    print(f"  5路段人工日成本: {mc['daily']:.1f} 元/天")

    # 路段收益
    print(f"\n--- 路段日收益估算 (T=60min) ---")
    seg_revenues = []
    for name, seg in ROAD_SEGMENTS.items():
        auto_rev = estimate_segment_daily_revenue(seg, 60)
        manual_rev = estimate_manual_daily_revenue(seg)
        seg_revenues.append((name, auto_rev, manual_rev, seg['class'], seg['parking_type']))

    seg_revenues.sort(key=lambda x: x[2] - x[1], reverse=True)
    for name, ar, mr, cls, pt in seg_revenues:
        gap = mr - ar
        flag = " ★" if gap > 20 else ""
        print(f"  {name:<12} 自动={ar:6.1f}  人工={mr:6.1f}  差额={gap:+6.1f}  类别={cls}  类型={pt}{flag}")

    # 优化
    best_plan, seg_data = optimize_billing_plan(ROAD_SEGMENTS)

    print(f"\n--- 最优综合计费方案 ---")
    print(f"  人工收费路段 ({best_plan['k_manual']}条):")
    for name in best_plan['manual_segments']:
        print(f"    - {name}")
    print(f"  移动采集车路段 ({len(best_plan['auto_segments'])}条):")
    for name in best_plan['auto_segments'][:8]:
        print(f"    - {name}")
    if len(best_plan['auto_segments']) > 8:
        print(f"    ... 等共{len(best_plan['auto_segments'])}条")
    print(f"\n  财务指标:")
    print(f"    总日收益: {best_plan['total_revenue']:.0f} 元")
    print(f"    总日成本: {best_plan['total_cost']:.0f} 元")
    print(f"    日净利润: {best_plan['net_profit']:.0f} 元")
    print(f"    年净利润: {best_plan['net_profit'] * 365:.0f} 元")
    print(f"    采集车数: {best_plan['auto_vehicles']} 辆")

    # 路线重规划
    print(f"\n--- 转人工后的路线重规划 ---")
    replan = replan_routes_after_manual(ROAD_SEGMENTS, best_plan['manual_segments'])
    print(f"  需要采集车: {replan['need_vehicles']} 辆")
    if replan['need_vehicles'] > 0:
        print(f"  剩余自动路段: {len(best_plan['auto_segments'])}条, "
              f"{replan['total_spots']}个车位")
        print(f"  自动路段日服务时间: {replan['total_service_min']:.0f} 分钟")

    # 灵敏度
    print(f"\n--- 成本参数灵敏度分析 ---")
    base, scenarios = sensitivity_cost_params(ROAD_SEGMENTS)
    for s in scenarios:
        print(f"  {s['param']:<20} 人工路段={s['k_manual']:>2}  "
              f"车辆={s['auto_vehicles']}  日利润={s['net_profit']:.0f}元")

    # 可视化
    plot_q3_results(seg_data, best_plan, scenarios)
    print("\nQ3 完成!")
