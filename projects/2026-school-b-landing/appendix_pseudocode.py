"""
===============================================================================
附录：三道问题的核心算法伪代码（统一去重版，约 200 行）
===============================================================================
说明：三个 _numerical.py 中存在大量重复代码（大气模型、ODE 右端、RK4 积分器），
      此处将其合并为一次定义，再分别给出各问题的独特算法逻辑。
===============================================================================
"""

# ======================== 共享物理模型（仅定义一次）========================
"""
参数常量:
  m    = 3000.0       kg    -- 返回舱质量
  g    = 9.8          m/s²  -- 重力加速度
  ρ₀   = 1.225        kg/m³ -- 海平面大气密度
  Hₛ   = 7640.0       m     -- 大气标高
  H₀   = 10000.0      m     -- 开伞高度
  w₀   = 15.0         m/s   -- 地表风速（问题三中变为 U(12,18)）
  A_max               m²    -- 主伞额定有效阻力面积
  τ                   s     -- 充气时间常数
  (x₀,y₀,vx₀,vy₀) = (0,H₀,30,-177.5)  -- 开伞初态
"""

# ---- 大气密度（指数模型）----
def ρ(y):
    return ρ₀ · exp(−max(y,0) / Hₛ)

# ---- 水平风剖面（线性递减至地面 w₀）----
def wind(y, w₀):
    ŷ = clamp(y, 0, H₀)
    return w₀ · (1 − ŷ / H₀)

# ---- 降落伞充气面积（一阶充气模型）----
def A(t, τ):
    return A_max · (1 − exp(−t / τ))

# ---- 二维(x-y) ODE 右端 ----
def state_deriv(t, s, τ, A_max, w₀):
    x, y, vx, vy = s
    vrx = vx − wind(y, w₀)          # 相对风速(水平)
    vry = vy                         # 相对风速(垂直)
    vrel = √(vrx² + vry²)
    A_eff = A(t, τ)
    # 气动阻力系数: Fd/m = ½ ρ A vrel / m, ax,ay 取其矢量分量
    coeff = ½·ρ(y)·A_eff·vrel / m
    ax = −coeff · vrx
    ay = −coeff · vry − g
    return [vx, vy, ax, ay]


# ---- 共享子例程: 变步长 RK4 + 触地事件插值 ----
def rk4_landing(τ, A_max, w₀, x_offset, h_fast, h_slow, t_switch, t_end):
    """
    输入: 降落伞参数 τ,A_max,w₀; 开伞 x 偏移 x_offset
    步长: 前 t_switch 秒用 h_fast (开伞冲击段精度要求高),
          之后用 h_slow (准稳态段可大步长加速)
    触地判据: y < 0 时线性插值定位精确着陆时刻
    返回: (x_land, t_land, v_land 等关键量, 或完整轨迹数组)
    """
    s ← [x_offset, H₀, vx₀, vy₀]
    t ← 0
    轨迹缓冲区 ← []

    while t < t_end:
        h ← (h_fast if t < t_switch else h_slow)

        # ---- 经典四级四阶 Runge-Kutta ----
        k₁ ← state_deriv(t,       s,               τ,A_max,w₀)
        k₂ ← state_deriv(t + h/2, s + h·k₁/2,      τ,A_max,w₀)
        k₃ ← state_deriv(t + h/2, s + h·k₂/2,      τ,A_max,w₀)
        k₄ ← state_deriv(t + h,   s + h·k₃,        τ,A_max,w₀)
        s_new ← s + (h/6)·(k₁ + 2k₂ + 2k₃ + k₄)

        # ---- 触地事件检测（线性插值）----
        if s_new.y < 0:
            α ← s.y / (s.y − s_new.y)      # 插值系数
            t_land ← t + h·α
            s_land ← s + α·(s_new − s)
            return (t_land, s_land.x, s_land.y, s_land.vx, s_land.vy)

        记录(t, s)到轨迹
        s ← s_new;  t ← t + h

    return 未触地警告


# =============================================================================
#                                问题一
#  目标: 标称工况全过程仿真, 验证模型, 输出关键阶段特征
#  步长: h=0.01 (全段等步长), t_end=2000
# =============================================================================
def problem_one():
    τ, A_max, w₀ ← 2.0, 1200, 15.0

    # (1) 运行 RK4 仿真, 获取完整轨迹 T,X,Y,VX,VY
    (T,X,Y,VX,VY) ← rk4_full_trajectory(τ, A_max, w₀, x_offset=0)

    # (2) 提取着陆指标
    t_land, x_land ← T[−1], X[−1]
    vx_land, vy_land ← VX[−1], VY[−1]
    v_land ← √(vx_land² + vy_land²)

    # (3) 事后计算全程加速度, 提取最大过载
    for each (tᵢ, xᵢ, yᵢ, vxᵢ, vyᵢ) in 轨迹:
        d ← state_deriv(tᵢ, [xᵢ,yᵢ,vxᵢ,vyᵢ], τ, A_max, w₀)
        accᵢ ← √(d.ax² + d.ay²)
    max_g ← max(acc) / g

    # (4) 与公开试验数据对比 (前 30 s 高度)
    t_exp  ← [0, 10, 20, 30]
    y_exp  ← [10000, 9725, 9478, 9258]
    y_sim  ← 线性插值(轨迹, t_exp)
    RMSE   ← √(mean((y_sim − y_exp)²))

    # (5) 三阶段特征节点
    找出 |vy| 首次降至 {50, 20, 8} m/s 的时刻和高度
    找出 vx 首次达到 0.99·w₀ 的时刻 (风裹挟完成)

    return (t_land, x_land, v_land, max_g, RMSE, 阶段节点)


# =============================================================================
#                                问题二
#  目标: 一维网格扫描优化 τ
#  约束: 稳定下降段 |vy|_max ≤ 8 m/s
#  优化: min |x_land|; 若多解取 min |v_land|
#  方法: τ ∈ [0.5, 5.0], Δτ=0.05, 共 91 个候选点
#  步长: h_fast=0.02(前30s), h_slow=0.5(后段)
# =============================================================================
def problem_two():
    A_max ← 1200.0          # 固定
    τ_grid ← [0.5, 0.55, 0.60, ..., 5.0]   # 91 个点

    for each τ in τ_grid:
        # (1) 运行变步长 RK4
        (T,X,Y,VX,VY,ACC) ← rk4_full_trajectory(τ, A_max, w₀=15.0)

        # (2) 提取指标
        t_land, x_land ← T[−1], X[−1]
        v_land ← √(VX[−1]² + VY[−1]²)

        # 稳定下降段（着陆前最后 30 s）
        mask ← T ≥ (t_land − 30)
        vy_stable_max ← max(|VY[mask]|)

        max_g ← max(ACC) / g
        结果表.append{τ, t_land, x_land, v_land, vy_stable_max, max_g}

    # (3) 筛选可行解 & 最优解
    可行解 ← filter(vy_stable_max ≤ 8.0)
    if 可行解非空:
        τ* ← argmin (|x_land|, |v_land|)  # 字典序
    else:
        报告: 全部 τ 均满足约束, 取 |x_land| 最小者

    # (4) 灵敏度分析: τ=0.5 vs τ=5.0 极端值对比各指标变化方向
    return (τ*, 最优指标, 灵敏度表)


# =============================================================================
#                                问题三
#  目标: 不确定性下联合优化降落伞参数与搜救点部署
#  不确定性: 开伞点 (x,y) ∼ N(0,σ²=200²); w₀ ∼ U(12,18); A_max ±5%
#  决策变量: A_max ∈ [800,1600]; 3 搜救点坐标 ∈ [−15,15]×[−15,15] km
#  主目标: min P(min{T₁,T₂,T₃} > 300s); 次目标: min T_avg
#  算法: 外层网格扫描(5点) + 内层 MC(N=200) + K-means(k=3)
# =============================================================================
def problem_three():
    τ ← 2.0               # 基于问题二结论固定
    A_grid ← [800, 1000, 1200, 1400, 1600]   # 5 个候选值
    N_MC  ← 200            # 内层蒙特卡洛样本数
    v_r   ← 30.0           # 搜救速度 m/s
    T_th  ← 300.0          # 失败阈值 s
    R_cov ← T_th · v_r     # 覆盖半径 9000 m

    for each A_max in A_grid:
        # ---- (1) 蒙特卡洛抽样 N 个落点 ----
        for i = 1 to N_MC:
            dx₀ ∼ N(0, 200²)       # 开伞点 x 偏差
            dy₀ ∼ N(0, 200²)       # 开伞点 y 偏差
            w₀ ∼ U(12, 18)         # 地表风速
            Aᵢ = A_max · U(0.95, 1.05)  # 主伞面积
            x_flight ← rk4_landing(τ, Aᵢ, w₀, x_offset=0).x_land
            (xs[i], ys[i]) ← (x_flight + dx₀, dy₀)

        # ---- (2) K-means 聚类得 3 个搜救点 ----
        rescue_pts ← KMeans(k=3).fit(落点云).cluster_centers

        # ---- (3) 静态部署评估 ----
        for each 落点 (xᵢ, yᵢ):
            for each 搜救点 pⱼ:
                dⱼ ← √((pⱼ.x−xᵢ)² + (pⱼ.y−yᵢ)²)
            Tₘᵢₙ[i] ← min(d₁, d₂, d₃) / v_r

        P_fail ← mean(Tₘᵢₙ > T_th)
        T_avg  ← mean(Tₘᵢₙ)
        结果表.append(A_max, P_fail, T_avg, rescue_pts)

    # ---- (4) 选最优 ----
    best ← argmin(P_fail, T_avg)   # 字典序

    # ---- (5) 大样本验证 (N=1500) ----
    (xs_b, ys_b) ← MC(best.A_max, τ, N=1500)
    rescue_b ← KMeans(3).fit(xs_b, ys_b).cluster_centers
    输出: P_fail, T_avg, T_max, 搜救点坐标, 落点云统计

    # ---- (6) 与未优化基线对比 ----
    rp_naive ← [(−10,−10), (−10,10), (10,0)] × 1000 m
    计算 rp_naive 的 P_fail, T_avg → 对比改善幅度

    # ---- (7) 动态部署评估 ----
    # 原理: 搜救单位在 t=0 收到实测开伞位置, 利用 ~1149s 下降时间
    #        提前向预测落点移动, 着陆瞬间已接近目标
    for each 落点 (xᵢ, yᵢ):
        # 预测落点 = 标称飞行落点 + 开伞偏差
        x_pred ← x_nominal + dx₀[i];  y_pred ← dy₀[i]
        d_to ← √(各搜救站点到预测点距离)
        t_to_pred ← d_to / v_r
        # 着陆后到达时间 = max(0, t_to_pred − t_land_nom) + 残差距离/v
        Tᵢ ← max(0, t_to_pred − 1149) + |预测落点−实际落点| / v_r
        T_arrive[i] ← min(Tᵢ across rescue units)

    P_fail_dyn ← mean(T_arrive > T_th)
    T_avg_dyn  ← mean(T_arrive)
    输出 静态 vs 动态 四种方案对比表

    return (best.A_max, rescue_b, P_fail, T_avg, P_fail_dyn, T_avg_dyn)


# =============================================================================
#                          算法总览（论文框图用）
# =============================================================================
#
#   输入: 标称参数 (m,g,H₀,w₀,初速)
#    │
#    ├── 问题一 ──────────────────────────────────────
#    │   τ=2.0, A_max=1200 ──→ 等步长 RK4 ──→ 全程轨迹
#    │      ├── 着陆指标 (t,x,v) + 最大过载
#    │      ├── 试验对比 (RMSE)
#    │      └── 三阶段特征时间节点
#    │
#    ├── 问题二 ──────────────────────────────────────
#    │   A_max=1200 (固定)
#    │   τ ∈ [0.5,5.0], Δτ=0.05
#    │      └──→ for each τ: 变步长 RK4 ──→ 指标
#    │           └──→ 筛选可行解(vy_stable_max ≤ 8) ──→ τ*
#    │
#    └── 问题三 ──────────────────────────────────────
#        τ=2.0, A_max ∈ {800,1000,1200,1400,1600}
#           └──→ for each A_max:
#                ├── MC抽样(N=200): dx₀~N(0,200²), dy₀~N(0,200²),
#                │                   w₀~U(12,18), A_i~A_max·U(0.95,1.05)
#                ├── K-means(k=3) 聚类 → 搜救点
#                ├── 静态评估: min{dⱼ}/v_r → P_fail, T_avg
#                └── 动态评估: 利用下降时间提前移动 → 增益
#           └──→ argmin(P_fail,T_avg) → 最优方案
