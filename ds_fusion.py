# ds_fusion.py
# -*- coding: utf-8 -*-
"""
模块功能：
--------
基于熵权法-Dempster-Shafer (D-S) 证据理论的多特征健康指数计算与分析工具。

使用方法：
1. ``python ds_fusion.py --sf_param "{\"features_path\": \"../features.npy\"}"``
2. 直接在其他脚本中 ``from ds_fusion import run_ds_fusion_workflow`` 调用。

核心流程：
    (1) 读入特征矩阵 → (2) 依据熵权法计算各特征权重
    (3) 逐样本构造基本概率分配(BPA)并进行加权 D-S 融合 → (4) 得到健康指数
    (5) 归一化并保存/可视化 → (6) (可选) 样条曲线平滑分析

与旧版本相比的改动：
    * 统一了函数/模块中文 docstring 与注释风格，参照 ``run_arima_workflow`` / ``run_akf_workflow``。
    * 关键算法控制参数全部通过 ``sf_param`` 字典注入，支持命令行 JSON 传参。
    * 默认所有输入/输出路径均可由用户配置，且均有合理默认值。
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

# ------------------------------ Matplotlib 全局中文显示 ------------------------------
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========================== 熵权、BPA 与 D-S 融合：基础函数 ===========================

def calculate_entropy(X: np.ndarray) -> np.ndarray:
    """计算特征信息熵

    参数
    ------
    X : np.ndarray, shape=(n_samples, n_features)
        特征矩阵，行-样本，列-特征。

    返回
    ------
    entropy : np.ndarray, shape=(n_features,)
        每个特征列的信息熵。NaN 或 Inf 会被自动忽略，空列熵记为 0。
    """
    entropy: List[float] = []
    for col in range(X.shape[1]):
        x = X[:, col]
        x = x[~np.isnan(x)]           # 移除 NaN
        x = x[np.isfinite(x)]        # 移除 inf
        if len(x) == 0:
            entropy.append(0.0)
            continue
        p = np.histogram(x, bins=10, density=True)[0]
        p = p[p > 0]
        H = -np.sum(p * np.log2(p)) if len(p) > 0 else 0.0
        entropy.append(float(H))
    return np.array(entropy)


def calculate_weights(entropy: np.ndarray) -> np.ndarray:
    """依据信息熵反算特征权重 (熵值越小, 权重越大)"""
    H_min, H_max = float(np.min(entropy)), float(np.max(entropy))
    weight = (H_max - entropy) / (H_max - H_min + 1e-6)  # 加 epsilon 防止除零
    return weight / np.sum(weight)


def calculate_bpa(sample: np.ndarray) -> np.ndarray:
    """为单条样本构造 BPA

    此处示例中，将 ``特征均值`` 视为"正常"概率，``1-均值`` 视为"故障"概率。
    实际业务可替换为更加严谨的 BPA 生成策略。
    """
    normal_prob: float = float(np.mean(sample))
    fault_prob: float = 1.0 - normal_prob
    return np.array([normal_prob, fault_prob])


def ds_fusion(bpa_list: List[np.ndarray], weight: np.ndarray) -> np.ndarray:
    """简易加权 D-S 融合 (可扩展为标准 D-S 组合)"""
    fused = np.zeros_like(bpa_list[0], dtype=float)
    for bpa, w in zip(bpa_list, weight):
        fused += bpa * w
    return fused

# =============================== 主流程封装函数 ====================================

def run_ds_fusion_workflow(sf_param: Dict[str, Union[str, int, float, bool, list, np.ndarray]]) -> Dict[str, Union[float, np.ndarray]]:
    """熵权-D-S 健康指数计算完整工作流

    sf_param 关键字段说明
    --------------------------------------
    features_path : str  |  ndarray/list
        特征矩阵路径 (npy) 或直接传入 ndarray/list。
    max_min_file   : str, 归一化参数保存/读取文件。若不存在则自动新建。
    result_csv_path: str, 健康指数 CSV 输出路径。
    plot_save_path : str, 健康指数曲线图保存路径。
    show_plot      : bool, 是否弹出绘图窗口 (服务器环境可关闭)。
    spline_analysis: bool, 是否执行样条曲线平滑分析环节。
    segment_size   : int, 样条分析的分段大小。
    """

    # ---------- 1. 解析输入特征矩阵 ----------
    features_input = sf_param.get('features_path') or sf_param.get('features')
    if features_input is None:
        raise ValueError("必须提供 features_path 或 features 数组！")

    if isinstance(features_input, str):
        if not os.path.isfile(features_input):
            raise FileNotFoundError(f"未找到特征文件: {features_input}")
        features = np.load(features_input)
        print(f"[Info] 已加载特征矩阵: {features_input}, shape={features.shape}")
    else:
        features = np.asarray(features_input, dtype=float)
        print(f"[Info] 已使用直接传入的特征矩阵, shape={features.shape}")

    # ---------- 2. 读取/写入归一化参数 ----------
    max_min_file = sf_param.get('max_min_file', os.path.join(os.path.dirname(__file__), 'ds_params.txt'))
    if os.path.isfile(max_min_file):
        with open(max_min_file, 'r', encoding='utf-8') as f:
            max_val = float(f.readline().split(':')[1].strip())
            min_val = float(f.readline().split(':')[1].strip())
        print(f"[Info] 已从 {max_min_file} 读取归一化参数")
    else:
        max_val = min_val = None  # 稍后自动计算并保存

    # ---------- 3. 熵权计算 ----------
    entropy = calculate_entropy(features)
    weights = calculate_weights(entropy)

    # ---------- 4. 逐样本 BPA → D-S 融合 ----------
    feature_indices: List[float] = []
    for idx in range(features.shape[0]):
        sample = features[idx]
        bpa_list = [calculate_bpa(sample) for _ in range(features.shape[1])]
        fused_bpa = ds_fusion(bpa_list, weights)
        feature_indices.append(float(fused_bpa[0]))  # 取"正常"概率

    feature_indices = np.array(feature_indices)

    # ---------- 5. 归一化 ----------
    if max_val is None or min_val is None:
        max_val, min_val = float(np.max(feature_indices)), float(np.min(feature_indices))
        with open(max_min_file, 'w', encoding='utf-8') as f:
            f.write(f'max_val:{max_val}\n')
            f.write(f'min_val:{min_val}\n')
        print(f"[Info] 已保存归一化参数至 {max_min_file}")

    normalized_indices = 1.0 - (feature_indices - min_val) / (max_val - min_val + 1e-6)

    # ---------- 6. 结果保存 ----------
    result_csv_path = sf_param.get('result_csv_path', os.path.join(os.path.dirname(__file__), 'ds_result.csv'))
    pd.DataFrame({'Health_Index': normalized_indices}).to_csv(result_csv_path, index=False, encoding='utf-8-sig')
    print(f"[Info] 健康指数已保存至 {result_csv_path}")

    # ---------- 7. 可视化 ----------
    plot_save_path = sf_param.get('plot_save_path', os.path.join(os.path.dirname(__file__), 'ds_plt.png'))
    _draw_health_index_curve(normalized_indices, plot_save_path)

    # ---------- 8. (可选) 样条曲线平滑分析 ----------
    if sf_param.get('spline_analysis', False):
        segment_size = int(sf_param.get('segment_size', 30))
        _spline_smoothing_analysis(normalized_indices, plot_path='spline_fit.png', segment_size=segment_size,
                                   show_plot=sf_param.get('show_plot', True))

    # ---------- 9. 返回结果 ----------
    return {
        'normalized_indices': normalized_indices,
        'max_val': max_val,
        'min_val': min_val
    }

# =============================== 可视化辅助函数 ====================================

def _draw_health_index_curve(indices: np.ndarray, save_path: str, show_plot: bool = True):
    """绘制健康指数曲线"""
    plt.figure(figsize=(10, 5))
    plt.plot(indices, marker='o', linestyle='-', label='健康指数')
    plt.xlabel('样本编号')
    plt.ylabel('归一化健康指数')
    plt.title('归一化健康指数曲线')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"[Info] 健康指数曲线图已保存至 {save_path}")
    if show_plot:
        plt.show()
    else:
        plt.close()


def _spline_smoothing_analysis(indices: np.ndarray, plot_path: str = 'spline_fit.png', segment_size: int = 30,
                               show_plot: bool = True):
    """健康指数样条曲线平滑分析"""
    # 分段平均
    num_segments = len(indices) // segment_size
    x_seg = np.arange(num_segments) * segment_size + segment_size // 2
    y_seg = np.array([np.mean(indices[i * segment_size:(i + 1) * segment_size]) for i in range(num_segments)])
    y_seg = np.sort(y_seg)[::-1]  # 简单模拟劣化趋势，对实际数据可按时间顺序

    # 样条拟合
    cs = CubicSpline(x_seg, y_seg)
    x_smooth = np.linspace(x_seg.min(), x_seg.max(), 200)
    y_smooth = cs(x_smooth)

    # 绘图
    plt.figure(figsize=(10, 6))
    # 分级色带
    colors = ['red', 'orange', 'yellow', 'green', 'blue']
    for i in range(5):
        plt.axhspan(i / 5, (i + 1) / 5, color=colors[i], alpha=0.1)
    plt.plot(x_seg, y_seg, 'o', label='分段均值')
    plt.plot(x_smooth, y_smooth, label='样条拟合曲线')
    plt.xlabel('样本索引')
    plt.ylabel('健康指数')
    plt.title('健康指数样条曲线平滑分析')
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    print(f"[Info] 样条平滑图已保存至 {plot_path}")
    if show_plot:
        plt.show()
    else:
        plt.close()

# =================================== CLI 入口 =====================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='熵权-D-S 健康指数计算工具')
    parser.add_argument('--sf_param', type=json.loads, default=None, required=False,
                        help='算法参数 JSON 字符串，示例: "{\"features_path\": \"../features.npy\", \"spline_analysis\": true}"')
    parser.add_argument('--show_plot', action='store_true', help='是否弹出绘图窗口')
    args = parser.parse_args()

    sf_param = args.sf_param or {}
    sf_param['show_plot'] = args.show_plot

    try:
        results = run_ds_fusion_workflow(sf_param)
        print("[Info] 运行完毕，结果摘要: ", {k: (v if not isinstance(v, np.ndarray) else f'array(shape={v.shape})') for k, v in results.items()})
    except Exception as err:
        print(f"[Error] 运行失败: {err}")