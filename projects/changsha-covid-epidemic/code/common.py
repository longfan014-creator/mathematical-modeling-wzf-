"""公共配置 - 字体/路径/随机种子。对应论文全篇图表样式。"""
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.dpi'] = 110
matplotlib.rcParams['savefig.dpi'] = 300
matplotlib.rcParams['font.size'] = 11

np.random.seed(42)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
FIGS = os.path.join(ROOT, 'figures')
os.makedirs(FIGS, exist_ok=True)

# 长沙市基本参数（长沙统计年鉴口径，约值）
N_CHANGSHA = 10_050_000
# 五区人口/床位权重（用于 Q2 分区县展开；按2020-03-15累计病例分布近似）
DISTRICTS = {
    '芙蓉区': {'cases': 71, 'pop': 0.62e6, 'beds': 2600},
    '开福区': {'cases': 50, 'pop': 0.83e6, 'beds': 2400},
    '岳麓区': {'cases': 46, 'pop': 1.05e6, 'beds': 2200},
    '雨花区': {'cases': 36, 'pop': 1.13e6, 'beds': 2300},
    '天心区': {'cases': 24, 'pop': 0.56e6, 'beds': 1500},
    '望城区': {'cases': 15, 'pop': 0.62e6, 'beds': 1200},
}
