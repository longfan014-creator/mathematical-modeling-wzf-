<div align="center">

# 📐 Mathematical Modeling Portfolio

**数学建模竞赛核心代码、数值仿真可视化与七大类算法方法手册精选展示库**

[![MCM/ICM](https://img.shields.io/badge/MCM%2FICM%202026-Meritorious%20Winner-0052D9?style=flat-square)](#竞赛荣誉背景)
[![CUMCM](https://img.shields.io/badge/CUMCM%202026-Provincial%201st%20Prize-2EA44F?style=flat-square)](#一代表性建模项目与核心代码)
[![Projects](https://img.shields.io/badge/Featured%20Projects-6%20Full%20Pipelines-7B61FF?style=flat-square)](#一代表性建模项目与核心代码)
[![Handbooks](https://img.shields.io/badge/Algorithm%20Handbooks-7%20Categories-FF6A00?style=flat-square)](#二七大类数学建模算法手册)
[![Python](https://img.shields.io/badge/Stack-Python%20%7C%20SciPy%20%7C%20NumPy%20%7C%20Matplotlib-0EA5E9?style=flat-square)](#目录结构)

[代表性项目](#一代表性建模项目与核心代码) · [算法手册](#二七大类数学建模算法手册) · [代表性可视化](#三代表性可视化结果) · [目录结构](#目录结构)

</div>

---

> [!NOTE]
> 本仓库为个人数学建模作品集公开展示版，精选自历次数学建模竞赛与集训中可复现的 **Python 求解代码、可视化科研图表** 以及系统整理的 **7 册数学建模算法详解手册**（已去除课程第三方课件、原始竞赛大体积中间数据及个人隐私信息）。

## 竞赛荣誉背景

- **美国大学生数学建模竞赛（MCM/ICM 2026）** — Meritorious Winner（M 奖）
- **全国大学生数学建模竞赛（CUMCM 2026）** — 省级一等奖
- **“正大杯”第十六届全国大学生市场调查与分析大赛** — 省级一等奖

---

## 一、代表性建模项目与核心代码

| 项目 | 赛题 / 场景 | 核心数学模型与算法 | 代码与图件入口 |
| --- | --- | --- | --- |
| **微网购电调控优化** | 2026 国赛 C 题（省一） | 稀疏矩阵线性规划（`scipy.optimize.linprog`）、储能往返效率拆分、滚动时域仿真、光伏/负荷时序预测 | [`projects/2026-cumcm-c-microgrid/`](projects/2026-cumcm-c-microgrid/) |
| **商圈低碳交通疏导** | 2026 校赛 A 题 | 宏观路网交通流仿真、碳排放插值评估、AHP 层次分析法、四阶段枚举与束搜索（Beam Search） | [`projects/2026-school-t1-traffic/`](projects/2026-school-t1-traffic/) |
| **返回舱着陆与搜救部署** | 2026 校赛 B 题 | 常微分方程（ODE）动力学数值积分、开伞参数敏感性扫描、随机风场蒙特卡洛落点仿真、搜救聚类部署优化 | [`projects/2026-school-b-landing/`](projects/2026-school-b-landing/) |
| **智慧停车运营与动态计费** | 2026 暑期集训一 | 泊位周转与收益仿真、巡检采集车路径规划（VRP/弧路径）、分时计费优化与龙卷风敏感性分析 | [`projects/2026-summer-1-smart-parking/`](projects/2026-summer-1-smart-parking/) |
| **大规模阅卷筛选与校准** | 2026 暑期集训二 | 答卷保护集构建、名额分配优化、阅卷严宽效应稳健估计与偏差校准、蒙特卡洛风险检验 | [`projects/2026-summer-2-grading/`](projects/2026-summer-2-grading/) |
| **城市疫情防控与资源调度** | 综合专题建模 | 扩展 SEIR-AQHD 传染病动力学、床位动态分配、分组混采优化、报童库存与 VRP 配送、复工多目标权衡 | [`projects/changsha-covid-epidemic/`](projects/changsha-covid-epidemic/) |

---

## 二、七大类数学建模算法手册

位于 [`handbooks/`](handbooks/)，系统梳理从经典运筹优化到机器学习的建模原理、适用边界与工程实现要点：

1. **[优化算法说明](handbooks/01-%E4%BC%98%E5%8C%96%E7%AE%97%E6%B3%95%E8%AF%B4%E6%98%8E.md)** — LP / MILP / 动态规划 / 遗传算法 / 粒子群 / 模拟退火 / 蚁群算法 / 多目标与鲁棒优化
2. **[预测类算法说明](handbooks/02-%E9%A2%84%E6%B5%8B%E7%B1%BB%E7%AE%97%E6%B3%95%E8%AF%B4%E6%98%8E.md)** — 回归分析 / ARIMA / 灰色预测 GM(1,1) / 微分方程建模 / 马尔可夫链
3. **[评价类算法说明](handbooks/03-%E8%AF%84%E4%BB%B7%E7%B1%BB%E7%AE%97%E6%B3%95%E8%AF%B4%E6%98%8E.md)** — AHP / 熵权法 / TOPSIS / 模糊综合评价 / 灰色关联 / DEA / 秩和比
4. **[图论与网络分析算法说明](handbooks/04-%E5%9B%BE%E8%AE%BA%E4%B8%8E%E7%BD%91%E7%BB%9C%E5%88%86%E6%9E%90%E7%AE%97%E6%B3%95%E8%AF%B4%E6%98%8E.md)** — 最短路 / 最小生成树 / 网络流 / TSP & VRP / 复杂网络分析
5. **[统计分析与数据处理算法说明](handbooks/05-%E7%BB%9F%E8%AE%A1%E5%88%86%E6%9E%90%E4%B8%8E%E6%95%B0%E6%8D%AE%E5%A4%84%E7%90%86%E7%AE%97%E6%B3%95%E8%AF%B4%E6%98%8E.md)** — 异常值与插值 / 假设检验 / 方差分析 / PCA 与因子分析 / 聚类
6. **[综合类算法说明](handbooks/06-%E7%BB%BC%E5%90%88%E7%B1%BB%E7%AE%97%E6%B3%95%E8%AF%B4%E6%98%8E.md)** — 蒙特卡洛仿真 / 排队论 / 元胞自动机 / 博弈论 / 系统动力学
7. **[机器学习算法说明](handbooks/07-%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E7%AE%97%E6%B3%95%E8%AF%B4%E6%98%8E.md)** — 树模型与集成学习 / SVM / 神经网络 / 时间序列深度学习 / SHAP 可解释性

---

## 三、代表性可视化结果

<table>
  <tr>
    <td align="center" width="50%">
      <img src="projects/2026-cumcm-c-microgrid/figures/02_energy_flow.png" alt="微网能量流调度" width="100%" /><br/>
      <sub><b>微网购电调控（CUMCM C题）</b>：光伏、储能与购电能量流优化</sub>
    </td>
    <td align="center" width="50%">
      <img src="projects/2026-school-t1-traffic/figures/01_congestion_heatmap.png" alt="商圈交通拥堵热力图" width="100%" /><br/>
      <sub><b>低碳交通疏导</b>：商圈路网时空拥堵演化热力图</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="projects/2026-school-b-landing/figures/q3_landing_dist.png" alt="返回舱随机风场落点分布" width="100%" /><br/>
      <sub><b>返回舱着陆与搜救</b>：蒙特卡洛随机风场落点与搜救覆盖</sub>
    </td>
    <td align="center" width="50%">
      <img src="projects/changsha-covid-epidemic/figures/Q1_compartments.png" alt="SEIR-AQHD 动力学演化" width="100%" /><br/>
      <sub><b>城市疫情防控建模</b>：扩展 SEIR-AQHD 仓室动力学演化</sub>
    </td>
  </tr>
</table>

---

## 目录结构

```text
mathematical-modeling-wzf-/
├── README.md                                  # 项目作品集总览（本文件）
├── projects/
│   ├── 2026-cumcm-c-microgrid/                # 2026 国赛 C 题：微网购电调控（LP + 滚动仿真 + 科研绘图）
│   ├── 2026-school-t1-traffic/                # 2026 校赛 A 题：商圈低碳交通疏导（交通流 + AHP + Beam Search）
│   ├── 2026-school-b-landing/                 # 2026 校赛 B 题：返回舱着陆动力学与搜救部署（ODE + MC + 聚类）
│   ├── 2026-summer-1-smart-parking/           # 智慧停车运营与分时计费/巡检路径优化
│   ├── 2026-summer-2-grading/                 # 大规模阅卷筛选与严宽偏差稳健校准
│   └── changsha-covid-epidemic/               # 扩展 SEIR-AQHD 动力学、床位调度与 VRP 配送
├── handbooks/                                 # 七大类数学建模算法详解手册（Markdown）
└── utils/
    └── plot_style.py                          # 统一科研绘图配色与字体样式工具
```
