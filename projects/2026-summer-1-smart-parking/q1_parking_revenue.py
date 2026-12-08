"""
Q1: 单车位移动视频采集车计费模型
=============================================
模型: 基于更新-报酬过程的随机停车检测与计费模型

核心思想:
- 车辆到达服从泊松过程 (参数λ)
- 停车时长服从Gamma分布 (不同区域参数不同)
- 采集车以固定周期T经过车位
- 检测时间戳量化导致计费误差
- 收益损失 = 应收费用 - 实收费用 (因检测周期粒度和漏检)
"""
import numpy as np
from scipy import stats, optimize
from scipy.special import gamma as gamma_func
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 参数设置 (基于题目表1)
# ============================================================
# 收费参数
RATES = {
    'class1_day': 3.0,    # 一类地区白天 元/30分钟
    'class1_night': 0,     # 一类地区夜间 免费
    'class1_day_cap': 40,  # 一类地区白天最高限价
    'class2_day': 2.0,
    'class2_day_cap': 25,
    'class3_day': 1.0,
    'class3_day_cap': 10,
}

# 停车时长参数 (不同区域类型, 单位: 分钟)
# 短时停车 (快餐店/农贸市场): mean=45min, std=30min
# 中时停车 (商业区): mean=120min, std=60min
# 长时停车 (居民/单位): mean=300min, std=180min
PARKING_PARAMS = {
    'short':  {'mean': 45,  'cv': 0.7},   # 变异系数
    'medium': {'mean': 120, 'cv': 0.5},
    'long':   {'mean': 300, 'cv': 0.6},
}

# ============================================================
# 2. 计费核心函数
# ============================================================
def charge_amount(parking_minutes, area_class='class1', is_night_entry=False):
    """
    计算实际应收费金额
    规则:
    - ≤30分钟免费
    - >30分钟按开始时间计费
    - 不足30分钟按30分钟计 (向上取整到30分钟)
    - 白天7:00-19:00计时收费, 夜间19:00-7:00计次免费
    - 白天有最高限价
    """
    if parking_minutes <= 30:
        return 0.0

    # 简化: 假设都在白天停放 (最保守估计)
    # 向上取整到最近的30分钟
    units = int(np.ceil(parking_minutes / 30))
    rate = RATES[f'{area_class}_day']
    cap = RATES[f'{area_class}_day_cap']

    charge = min(units * rate, cap)
    return charge


def detected_duration(true_arrival, true_departure, collection_interval):
    """
    模拟采集车检测到的停车时长

    采集车在时间点 t = 0, T, 2T, 3T, ... 经过车位
    检测到车牌 → 记录时间戳
    第一次检测到的时刻 ≥ true_arrival
    最后一次检测到的时刻 ≤ true_departure

    如果只检测到一次 → 停车时长记为0
    """
    # 找到第一次和最后一次采集时刻
    first_detect = np.ceil(true_arrival / collection_interval) * collection_interval
    last_detect = np.floor(true_departure / collection_interval) * collection_interval

    if last_detect <= first_detect:
        # 只采集到一次或零次 → 停车时长记为0
        return 0.0

    detected = last_detect - first_detect
    return detected


def single_vehicle_revenue(true_arrival, true_departure, collection_interval, area_class='class1'):
    """单辆车在采集车检测下的实收费用"""
    true_duration = true_departure - true_arrival
    true_charge = charge_amount(true_duration, area_class)
    detected_dur = detected_duration(true_arrival, true_departure, collection_interval)
    detected_charge = charge_amount(detected_dur, area_class)
    return true_charge, detected_charge


# ============================================================
# 3. 蒙特卡洛仿真
# ============================================================
def simulate_parking_revenue(arrival_rate, parking_params, collection_interval,
                              area_class='class1', sim_days=365, seed=42):
    """
    仿真单车位在sim_days天内的收益与损失

    参数:
    - arrival_rate: 日均到达车辆数 (泊松参数 λ)
    - parking_params: dict with 'mean' and 'cv' (变异系数)
    - collection_interval: 采集车经过间隔 (分钟)
    - sim_days: 仿真天数
    """
    np.random.seed(seed)

    # 每天分钟数 (只考虑白天12小时 = 720分钟)
    day_minutes = 720
    total_minutes = sim_days * day_minutes
    total_vehicles = np.random.poisson(arrival_rate * sim_days)

    results = {
        'true_charges': [],
        'detected_charges': [],
        'true_durations': [],
        'detected_durations': [],
        'missed_vehicles': 0,
        'zero_duration_detected': 0,
    }

    for _ in range(total_vehicles):
        # 随机到达时间 (均匀分布在白天)
        arrival = np.random.uniform(0, day_minutes)

        # 停车时长 (Gamma分布: shape*k = mean^2/var, scale*θ = var/mean)
        mean_dur = parking_params['mean']
        cv = parking_params['cv']
        std_dur = mean_dur * cv
        if cv > 0:
            shape = (mean_dur / std_dur) ** 2
            scale = std_dur ** 2 / mean_dur
            duration = np.random.gamma(shape, scale)
        else:
            duration = mean_dur

        # 截断: 停车时长不超过白天剩余时间
        duration = min(duration, day_minutes - arrival)
        duration = max(duration, 1)  # 至少1分钟

        departure = arrival + duration

        true_c, detected_c = single_vehicle_revenue(
            arrival, departure, collection_interval, area_class
        )

        results['true_charges'].append(true_c)
        results['detected_charges'].append(detected_c)
        results['true_durations'].append(duration)
        detected_dur = detected_duration(arrival, departure, collection_interval)
        results['detected_durations'].append(detected_dur)

        if detected_dur == 0 and duration > 30:
            results['missed_vehicles'] += 1
        if detected_dur == 0:
            results['zero_duration_detected'] += 1

    return results


# ============================================================
# 4. 理论分析: 期望收益公式
# ============================================================
def theoretical_expected_revenue(arrival_rate, mean_duration, collection_interval,
                                  area_class='class1'):
    """
    理论期望收益 (基于更新过程近似)

    假设:
    - 车辆到达率 λ (辆/天)
    - 停车时长均值 μ (分钟)
    - 采集间隔 T (分钟)
    - 被检测到的概率 ≈ 1 - exp(-T/μ) 对于长时停车
    - 检测误差 ≈ T/2 (平均)

    简化理论模型:
    每天期望收益 ≈ λ × [P(检测到且时长>30) × 期望收费 | 检测到]
    """
    lam = arrival_rate
    mu = mean_duration
    T = collection_interval

    # 检测到至少两次的概率 (停车时长 > T)
    p_detect_twice = 1 - np.exp(-mu / T)  # 指数近似

    # 如果检测到, 期望检测时长 ≈ 真实时长 - T (平均误差为T)
    expected_detected_dur = max(0, mu - T)

    # 30分钟以内免费的比例
    p_free = stats.gamma.cdf(30, a=(mu/30)**2/2, scale=30/(mu/30)) if mu > 0 else 1.0

    expected_true_charge = charge_amount(mu, area_class)
    expected_detected_charge = charge_amount(expected_detected_dur, area_class)

    daily_revenue_true = lam * expected_true_charge
    daily_revenue_detected = lam * p_detect_twice * expected_detected_charge
    daily_loss = daily_revenue_true - daily_revenue_detected

    return {
        'daily_revenue_true': daily_revenue_true,
        'daily_revenue_detected': daily_revenue_detected,
        'daily_loss': daily_loss,
        'loss_rate': daily_loss / max(daily_revenue_true, 0.01),
        'p_detect_twice': p_detect_twice,
    }


# ============================================================
# 5. 参数敏感性分析 (Q1内)
# ============================================================
def parameter_sweep():
    """对采集间隔和到达率做参数扫描"""
    collection_intervals = np.arange(10, 180, 10)  # 10-180分钟
    arrival_rates = [5, 10, 15, 20, 30]  # 日均车辆数
    parking_types = ['short', 'medium', 'long']
    area_classes = ['class1', 'class2', 'class3']

    results = []
    for ptype in parking_types:
        pparams = PARKING_PARAMS[ptype]
        for aclass in area_classes:
            for lam in arrival_rates:
                for T in collection_intervals:
                    r = theoretical_expected_revenue(lam, pparams['mean'], T, aclass)
                    r['parking_type'] = ptype
                    r['area_class'] = aclass
                    r['arrival_rate'] = lam
                    r['collection_interval'] = T
                    results.append(r)

    return results


# ============================================================
# 6. 可视化
# ============================================================
def plot_q1_results():
    """生成Q1的结果图表"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    parking_types = ['short', 'medium', 'long']
    type_labels = ['短时停车 (快餐/农贸)', '中时停车 (商业区)', '长时停车 (居民/单位)']
    arrival_rates = [5, 10, 20]
    collection_intervals = np.arange(10, 180, 10)

    colors = ['#2196F3', '#4CAF50', '#FF9800']

    for i, (ptype, plabel) in enumerate(zip(parking_types, type_labels)):
        pparams = PARKING_PARAMS[ptype]

        # 上图: 日收益 vs 采集间隔
        ax1 = axes[0, i]
        for j, lam in enumerate(arrival_rates):
            daily_rev = []
            for T in collection_intervals:
                r = theoretical_expected_revenue(lam, pparams['mean'], T, 'class1')
                daily_rev.append(r['daily_revenue_detected'])
            # 日收益真值
            true_rev = lam * charge_amount(pparams['mean'], 'class1')
            ax1.axhline(y=true_rev, color=colors[j], linestyle='--', alpha=0.5)
            ax1.plot(collection_intervals, daily_rev, 'o-', color=colors[j],
                    label=f'λ={lam}辆/天', markersize=3)

        ax1.set_xlabel('采集间隔 T (分钟)')
        ax1.set_ylabel('日检测收益 (元)')
        ax1.set_title(f'{plabel} - 日收益')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 下图: 损失率 vs 采集间隔
        ax2 = axes[1, i]
        for j, lam in enumerate(arrival_rates):
            loss_rates = []
            for T in collection_intervals:
                r = theoretical_expected_revenue(lam, pparams['mean'], T, 'class1')
                loss_rates.append(r['loss_rate'] * 100)
            ax2.plot(collection_intervals, loss_rates, 's-', color=colors[j],
                    label=f'λ={lam}辆/天', markersize=3)

        ax2.set_xlabel('采集间隔 T (分钟)')
        ax2.set_ylabel('损失率 (%)')
        ax2.set_title(f'{plabel} - 损失率')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/q1_revenue_analysis.png', dpi=150)
    plt.close()
    print("Q1 figures saved.")


# ============================================================
# 7. 最优采集间隔
# ============================================================
def find_optimal_interval(arrival_rate, parking_params, area_class='class1',
                           cost_per_round=5.0, vehicle_daily_cost=200.0):
    """
    找到最优采集间隔, 最大化净利润

    净利润 = 检测收益 - 采集成本
    采集成本 = 每天采集轮数 × 每轮成本
    每天轮数 = 白天时长 / 采集间隔 = 720 / T

    vehicle_daily_cost: 车辆日均固定成本 (折旧+维护+人工)
    cost_per_round: 每轮油费等变动成本
    """
    def net_profit(T):
        T = max(T, 10)  # 最小间隔10分钟
        r = theoretical_expected_revenue(arrival_rate, parking_params['mean'], T, area_class)
        daily_rev = r['daily_revenue_detected']
        rounds_per_day = 720 / T
        daily_cost = vehicle_daily_cost + rounds_per_day * cost_per_round
        return -(daily_rev - daily_cost)  # 负值给minimize

    # 搜索最优T
    result = optimize.minimize_scalar(net_profit, bounds=(10, 180), method='bounded')
    opt_T = result.x
    opt_profit = -result.fun

    return {
        'optimal_interval': opt_T,
        'max_daily_profit': opt_profit,
        'rounds_per_day': 720 / opt_T,
    }


# ============================================================
# 8. 主程序
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("Q1: 单车位移视频采集车计费收益与损失模型")
    print("=" * 60)

    # 理论分析
    print("\n--- 理论期望收益分析 ---")
    for ptype, plabel in [('short', '短时'), ('medium', '中时'), ('long', '长时')]:
        pparams = PARKING_PARAMS[ptype]
        for T in [30, 60, 90, 120]:
            r = theoretical_expected_revenue(15, pparams['mean'], T, 'class1')
            print(f"  {plabel}停车 | T={T}min | "
                  f"日检出收益={r['daily_revenue_detected']:.1f}元 | "
                  f"损失率={r['loss_rate']*100:.1f}% | "
                  f"检测率={r['p_detect_twice']:.3f}")

    # 蒙特卡洛验证
    print("\n--- 蒙特卡洛仿真验证 (λ=15, T=60min, 365天) ---")
    for ptype in ['short', 'medium', 'long']:
        sim = simulate_parking_revenue(15, PARKING_PARAMS[ptype], 60, 'class1', 365)
        true_total = np.sum(sim['true_charges'])
        detected_total = np.sum(sim['detected_charges'])
        loss_rate = (true_total - detected_total) / true_total * 100
        print(f"  {ptype}: 应收={true_total:.0f}元 | 实收={detected_total:.0f}元 | "
              f"损失率={loss_rate:.1f}% | 漏检={sim['missed_vehicles']}辆")

    # 最优间隔搜索
    print("\n--- 最优采集间隔搜索 (一类地区) ---")
    for ptype in ['short', 'medium', 'long']:
        opt = find_optimal_interval(15, PARKING_PARAMS[ptype], 'class1',
                                     cost_per_round=3.0, vehicle_daily_cost=150.0)
        print(f"  {ptype}: 最优T={opt['optimal_interval']:.1f}min | "
              f"日净利润={opt['max_daily_profit']:.1f}元 | "
              f"日轮数={opt['rounds_per_day']:.1f}")

    # 生成图表
    plot_q1_results()
    print("\nQ1 完成!")
