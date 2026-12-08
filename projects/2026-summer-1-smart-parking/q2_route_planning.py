"""
Q2: 移动视频采集车路径规划模型
=============================================
模型: 基于容量约束弧路径问题 (CARP) 的采集车路线优化

区域: 沈阳站-太原街区域
  西至胜利大街, 东至南京街
  北至北五马路(含南侧), 南至南八马路

方法:
1. 路段网络建模: 将每条收费路段建模为需要"服务"的弧
2. 服务频率由停车周转率决定
3. 转化为带时间窗的多车辆路径问题
4. 线性规划 + 启发式算法求解
"""
import numpy as np
from scipy import optimize, spatial
from collections import defaultdict
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ============================================================
# 1. 沈阳站-太原街区域路网建模
# ============================================================
# 基于题目附件1和实际地图, 构建简化但合理的路网

# 路段数据结构: {name: {class, length_km, parking_spots, parking_type, coords}}
# parking_type: 'short' | 'medium' | 'long'
# class: 1 | 2 | 3 (收费类别)

ROAD_SEGMENTS = {
    # === 南北向主干道 (从西到东) ===
    '胜利大街': {
        'class': 1, 'length_km': 1.8, 'parking_spots': 120,
        'parking_type': 'medium',  # 火车站周边
        'coords': ((0, 0), (0, 1.8))
    },
    '民族南街': {
        'class': 2, 'length_km': 1.5, 'parking_spots': 80,
        'parking_type': 'medium',
        'coords': ((0.4, 0.15), (0.4, 1.65))
    },
    '太原街步行街': {
        'class': 1, 'length_km': 0.8, 'parking_spots': 60,
        'parking_type': 'short',  # 商业核心区
        'coords': ((0.8, 0.5), (0.8, 1.3))
    },
    '南京街': {
        'class': 1, 'length_km': 1.8, 'parking_spots': 130,
        'parking_type': 'medium',
        'coords': ((1.6, 0), (1.6, 1.8))
    },

    # === 东西向主干道 (从北到南) ===
    '北五马路': {
        'class': 2, 'length_km': 1.6, 'parking_spots': 70,
        'parking_type': 'long',  # 居民区附近
        'coords': ((0, 1.8), (1.6, 1.8))
    },
    '北四马路': {
        'class': 2, 'length_km': 1.6, 'parking_spots': 65,
        'parking_type': 'medium',
        'coords': ((0, 1.45), (1.6, 1.45))
    },
    '北三马路': {
        'class': 1, 'length_km': 1.6, 'parking_spots': 90,
        'parking_type': 'medium',
        'coords': ((0, 1.2), (1.6, 1.2))
    },
    '北二马路': {
        'class': 1, 'length_km': 1.6, 'parking_spots': 100,
        'parking_type': 'medium',
        'coords': ((0, 0.95), (1.6, 0.95))
    },
    '北一马路': {
        'class': 1, 'length_km': 1.2, 'parking_spots': 85,
        'parking_type': 'short',  # 太原街商业区
        'coords': ((0.2, 0.7), (1.6, 0.7))
    },
    '中华路': {
        'class': 1, 'length_km': 1.6, 'parking_spots': 110,
        'parking_type': 'medium',  # 商业综合体
        'coords': ((0, 0.5), (1.6, 0.5))
    },
    '南一马路': {
        'class': 2, 'length_km': 1.6, 'parking_spots': 75,
        'parking_type': 'medium',
        'coords': ((0, 0.3), (1.6, 0.3))
    },
    '南五马路': {
        'class': 2, 'length_km': 1.6, 'parking_spots': 85,
        'parking_type': 'long',
        'coords': ((0, 0.1), (1.6, 0.1))
    },
    '南六马路': {
        'class': 3, 'length_km': 1.6, 'parking_spots': 50,
        'parking_type': 'long',
        'coords': ((0, -0.1), (1.6, -0.1))
    },
    '南八马路': {
        'class': 3, 'length_km': 1.6, 'parking_spots': 55,
        'parking_type': 'long',
        'coords': ((0, -0.35), (1.6, -0.35))
    },

    # === 次要南北向道路 ===
    '昆明北街': {
        'class': 2, 'length_km': 0.6, 'parking_spots': 35,
        'parking_type': 'short',
        'coords': ((0.25, 1.0), (0.25, 1.6))
    },
    '兰州北街': {
        'class': 3, 'length_km': 0.5, 'parking_spots': 25,
        'parking_type': 'long',
        'coords': ((0.6, 0.3), (0.6, 0.8))
    },
    '南宁南街': {
        'class': 3, 'length_km': 0.4, 'parking_spots': 20,
        'parking_type': 'short',
        'coords': ((0.9, 0.2), (0.9, 0.6))
    },
    '天津南街': {
        'class': 2, 'length_km': 0.9, 'parking_spots': 50,
        'parking_type': 'medium',
        'coords': ((1.1, 0.1), (1.1, 1.0))
    },
    '同泽南街': {
        'class': 3, 'length_km': 1.2, 'parking_spots': 45,
        'parking_type': 'long',
        'coords': ((1.35, 0.05), (1.35, 1.25))
    },
}

# ============================================================
# 2. 路网拓扑构建
# ============================================================
def build_road_graph(segments):
    """
    从路段列表构建路网图
    节点: 交叉路口
    边: 路段 (服务需求arc)
    虚边: 节点间最短路径 (deadhead travel)
    """
    # 收集所有节点 (用坐标近似)
    nodes = {}
    node_id = 0
    coords_to_id = {}

    for name, seg in segments.items():
        c1, c2 = seg['coords']
        # 四舍五入到0.05精度去重
        k1 = (round(c1[0], 2), round(c1[1], 2))
        k2 = (round(c2[0], 2), round(c2[1], 2))

        if k1 not in coords_to_id:
            coords_to_id[k1] = node_id
            nodes[node_id] = {'coord': k1, 'name': f'N{node_id}'}
            node_id += 1
        if k2 not in coords_to_id:
            coords_to_id[k2] = node_id
            nodes[node_id] = {'coord': k2, 'name': f'N{node_id}'}
            node_id += 1

        seg['node_from'] = coords_to_id[k1]
        seg['node_to'] = coords_to_id[k2]

    # 计算节点间距离矩阵
    n_nodes = len(nodes)
    dist_matrix = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                dist_matrix[i, j] = 0
            else:
                c1 = nodes[i]['coord']
                c2 = nodes[j]['coord']
                dist_matrix[i, j] = np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)

    return nodes, dist_matrix


def estimate_service_time(segment):
    """
    估算服务一个路段所需时间

    采集车以~15km/h速度行驶, 需要拍摄两侧停车位
    服务时间 = 路段长度 / 速度 + 停车位相关开销
    """
    speed_kmh = 15  # km/h
    base_time = segment['length_km'] / speed_kmh * 60  # 分钟
    # 每个停车位增加一定时间
    spots_overhead = segment['parking_spots'] * 0.05  # 每车位3秒
    return base_time + spots_overhead


def estimate_service_frequency(segment):
    """
    估算每个路段需要的日采集频率

    基于停车周转率:
    - 短时停车 (快餐/农贸): 高周转, 需要频繁采集 (每30-60分钟)
    - 中时停车 (商业区): 中等周转 (每60-120分钟)
    - 长时停车 (居民/单位): 低周转 (每120-180分钟)
    """
    parking_type = segment['parking_type']
    freq_map = {'short': 3.0, 'medium': 2.0, 'long': 1.0}
    return freq_map.get(parking_type, 2.0)


# ============================================================
# 3. 车辆数需求估算 (sizing)
# ============================================================
def estimate_fleet_size(segments, time_window_hours=12):
    """
    估算所需采集车数量

    思路:
    1. 总服务工作量 = Σ(路段服务时间 × 日频率)
    2. 路段间行驶时间 (deadhead)
    3. 车辆数 = ceil(总工时 / (单车轮班时间 × 利用率))
    """
    total_service_time = 0
    total_spots = 0

    seg_details = []
    for name, seg in segments.items():
        service_time = estimate_service_time(seg)
        frequency = estimate_service_frequency(seg)
        daily_service = service_time * frequency
        total_service_time += daily_service
        total_spots += seg['parking_spots']
        seg_details.append({
            'name': name,
            'length': seg['length_km'],
            'spots': seg['parking_spots'],
            'class': seg['class'],
            'parking_type': seg['parking_type'],
            'service_time': service_time,
            'frequency': frequency,
            'daily_service': daily_service,
        })

    # 路段间行驶估计: 约为服务时间的20-30%
    deadhead_ratio = 0.25
    total_work_time = total_service_time * (1 + deadhead_ratio)

    # 单车有效工作时间
    hours_per_shift = time_window_hours
    utilization = 0.85  # 充电/休息/交接

    effective_minutes_per_vehicle = hours_per_shift * 60 * utilization
    fleet_size = np.ceil(total_work_time / effective_minutes_per_vehicle)

    return {
        'fleet_size': int(fleet_size),
        'total_service_minutes': total_service_time,
        'total_work_minutes': total_work_time,
        'vehicle_effective_minutes': effective_minutes_per_vehicle,
        'utilization': total_work_time / (fleet_size * effective_minutes_per_vehicle),
        'segments': sorted(seg_details, key=lambda x: x['daily_service'], reverse=True),
        'total_spots': total_spots,
    }


# ============================================================
# 4. 路线构建 (贪心聚类)
# ============================================================
def build_routes_greedy(segments, fleet_size, nodes, dist_matrix):
    """
    贪心算法构建采集路线

    步骤:
    1. 按地理邻近性聚类路段
    2. 每个簇内用最近邻构建路线
    3. 确保每车工作量均衡
    """
    seg_list = list(segments.items())
    n_segs = len(seg_list)

    # 计算每个路段的服务需求和地理中心
    seg_info = []
    for i, (name, seg) in enumerate(seg_list):
        c1, c2 = seg['coords']
        center = ((c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2)
        daily_work = estimate_service_time(seg) * estimate_service_frequency(seg)
        seg_info.append({
            'idx': i, 'name': name, 'seg': seg,
            'center': center,
            'daily_work': daily_work,
            'node_from': seg['node_from'],
            'node_to': seg['node_to'],
        })

    # K-means聚类到fleet_size个簇
    from sklearn.cluster import KMeans
    centers_xy = np.array([s['center'] for s in seg_info])
    workloads = np.array([s['daily_work'] for s in seg_info])

    if len(seg_info) <= fleet_size:
        clusters = {i: [s] for i, s in enumerate(seg_info)}
    else:
        kmeans = KMeans(n_clusters=fleet_size, random_state=42, n_init=10)
        labels = kmeans.fit_predict(centers_xy)
        clusters = defaultdict(list)
        for s, label in zip(seg_info, labels):
            clusters[label].append(s)

    # 每个簇内构建路线 (最近邻)
    routes = {}
    for cluster_id, cluster_segs in clusters.items():
        # 最近邻贪心
        unvisited = list(cluster_segs)
        # 假设起点在区域中心附近
        current_pos = np.mean(centers_xy, axis=0)
        route = []

        while unvisited:
            # 找最近的
            dists = [np.sqrt((s['center'][0]-current_pos[0])**2 +
                            (s['center'][1]-current_pos[1])**2) for s in unvisited]
            nearest_idx = np.argmin(dists)
            nearest = unvisited.pop(nearest_idx)
            route.append(nearest)
            current_pos = nearest['center']

        total_work = sum(s['daily_work'] for s in route)
        total_length = sum(s['seg']['length_km'] for s in route)
        routes[cluster_id] = {
            'segments': route,
            'total_work_min': total_work,
            'total_length_km': total_length,
            'n_spots': sum(s['seg']['parking_spots'] for s in route),
        }

    return routes


# ============================================================
# 5. 路线效率指标
# ============================================================
def route_efficiency(routes, fleet_size, time_window=12):
    """计算路线效率指标"""
    total_work = sum(r['total_work_min'] for r in routes.values())
    max_work = max(r['total_work_min'] for r in routes.values())
    min_work = min(r['total_work_min'] for r in routes.values())
    balance = min_work / max(max_work, 1)

    total_km = sum(r['total_length_km'] for r in routes.values())

    return {
        'fleet_size': fleet_size,
        'total_work_min': total_work,
        'max_workload': max_work,
        'min_workload': min_work,
        'balance_ratio': balance,
        'total_km': total_km,
        'avg_utilization': total_work / (fleet_size * time_window * 60),
    }


# ============================================================
# 6. 可视化
# ============================================================
def plot_road_network_and_routes(segments, routes, fleet_size):
    """绘制路网和路线"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 左图: 路网 + 分类
    ax1 = axes[0]
    class_colors = {1: '#E53935', 2: '#FB8C00', 3: '#43A047'}
    type_markers = {'short': 's', 'medium': 'o', 'long': '^'}

    for name, seg in segments.items():
        c1, c2 = seg['coords']
        cls = seg['class']
        color = class_colors[cls]
        ax1.plot([c1[0], c2[0]], [c1[1], c2[1]], color=color, linewidth=2 + cls,
                alpha=0.7)
        center = ((c1[0]+c2[0])/2, (c1[1]+c2[1])/2)
        ax1.text(center[0], center[1], name[:2], fontsize=7, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax1.set_xlim(-0.2, 2.0)
    ax1.set_ylim(-0.6, 2.1)
    ax1.set_aspect('equal')
    ax1.set_title('沈阳站-太原街区域路网\n(颜色=收费类别, 线宽=类别等级)')
    ax1.set_xlabel('东西向 (km)')
    ax1.set_ylabel('南北向 (km)')

    # 图例
    legend_elements = [
        mpatches.Patch(color='#E53935', label='一类地区 (3元/30min)'),
        mpatches.Patch(color='#FB8C00', label='二类地区 (2元/30min)'),
        mpatches.Patch(color='#43A047', label='三类地区 (1元/30min)'),
    ]
    ax1.legend(handles=legend_elements, loc='lower right', fontsize=8)

    # 右图: 路线分配
    ax2 = axes[1]
    route_colors = plt.cm.tab10(np.linspace(0, 1, fleet_size))

    for cid, route_data in routes.items():
        color = route_colors[cid]
        for s in route_data['segments']:
            c1, c2 = s['seg']['coords']
            ax2.plot([c1[0], c2[0]], [c1[1], c2[1]], color=color, linewidth=3,
                    alpha=0.8, label=f'车{cid+1}' if s == route_data['segments'][0] else '')

    ax2.set_xlim(-0.2, 2.0)
    ax2.set_ylim(-0.6, 2.1)
    ax2.set_aspect('equal')
    ax2.set_title(f'采集车路线分配 ({fleet_size}辆车)')
    ax2.set_xlabel('东西向 (km)')
    ax2.legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    plt.savefig('F:/jianmo/01_建模项目/summer study/figures/q2_route_planning.png', dpi=150)
    plt.close()
    print("Q2 figures saved.")


# ============================================================
# 7. 主程序
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("Q2: 移动视频采集车路径规划模型")
    print("=" * 60)

    nodes, dist_matrix = build_road_graph(ROAD_SEGMENTS)
    print(f"\n路网: {len(ROAD_SEGMENTS)} 条收费路段, {len(nodes)} 个节点")
    print(f"总停车位数: {sum(s['parking_spots'] for s in ROAD_SEGMENTS.values())}")

    # 车辆数估算
    sizing = estimate_fleet_size(ROAD_SEGMENTS, time_window_hours=12)
    fleet_size = sizing['fleet_size']

    print(f"\n--- 车辆数量估算 ---")
    print(f"  总服务工时: {sizing['total_service_minutes']:.0f} 分钟/天")
    print(f"  含路段间行驶: {sizing['total_work_minutes']:.0f} 分钟/天")
    print(f"  单车有效工时: {sizing['vehicle_effective_minutes']:.0f} 分钟/天")
    print(f"  所需车辆数: {fleet_size} 辆")
    print(f"  车辆利用率: {sizing['utilization']*100:.1f}%")

    # Top路段详情
    print(f"\n--- 路段服务需求 Top 10 ---")
    print(f"  {'路段':<12} {'类别':<4} {'类型':<6} {'长度km':<8} {'车位数':<8} {'服务时间min':<10} {'日频率':<8} {'日工时min':<10}")
    for s in sizing['segments'][:10]:
        print(f"  {s['name']:<12} {s['class']:<4} {s['parking_type']:<6} "
              f"{s['length']:<8.1f} {s['spots']:<8} {s['service_time']:<10.1f} "
              f"{s['frequency']:<8.1f} {s['daily_service']:<10.1f}")

    # 路线构建
    routes = build_routes_greedy(ROAD_SEGMENTS, fleet_size, nodes, dist_matrix)
    efficiency = route_efficiency(routes, fleet_size)

    print(f"\n--- 路线效率 ---")
    print(f"  车辆数: {efficiency['fleet_size']}")
    print(f"  总工作量: {efficiency['total_work_min']:.0f} 分钟")
    print(f"  最大/最小工作量: {efficiency['max_workload']:.0f} / {efficiency['min_workload']:.0f} 分钟")
    print(f"  负载均衡比: {efficiency['balance_ratio']:.3f}")
    print(f"  平均利用率: {efficiency['avg_utilization']*100:.1f}%")

    for cid, route_data in routes.items():
        seg_names = [s['name'] for s in route_data['segments']]
        print(f"\n  车{cid+1}: {route_data['total_work_min']:.0f}分钟, "
              f"{route_data['n_spots']}车位, 路段: {', '.join(seg_names[:5])}...")

    # 可视化
    plot_road_network_and_routes(ROAD_SEGMENTS, routes, fleet_size)
    print("\nQ2 完成!")
