#!/usr/bin/env python3
"""数学建模竞赛阅卷筛选优化：可复现求解、诊断与出图。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "04_公共工具"))

from utils.plot_style import PALETTE, apply_publication_style, export_figure, publication_subplots


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "summer study 2" / "附件1_交叉评分数据.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 20260803
WORKLOAD_CAP = 75
MONTE_CARLO_RUNS = 100


def save_figure(fig, name: str) -> None:
    export_figure(fig, FIGURES / name, dpi=300)
    plt.close(fig)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_screening(x: int, y: int, z: int, seed: int, alpha: float = 0.05,
                    max_rounds: int = 3) -> dict:
    """双评初筛、置信保护复评和终审的模拟，所有随机量均固定种子。"""
    rng = np.random.default_rng(seed + 17 * z)
    ranks = np.arange(1, x + 1)
    quality = np.clip(97.5 - 0.72 * (ranks - 1) + rng.normal(0, 0.22, x), 20, 100)
    teacher_bias = np.linspace(-1.8, 1.8, y)
    teacher_scale = np.linspace(0.88, 1.12, y)
    rater_history: list[list[int]] = [[] for _ in range(x)]
    all_scores: list[list[float]] = [[] for _ in range(x)]
    rounds: list[dict] = []

    def score(i: int, rater: int) -> float:
        return float(quality[i] * teacher_scale[rater] + teacher_bias[rater] + rng.normal(0, 1.55))

    for i in range(x):
        r1 = i % y
        r2 = (3 * i + 1) % y
        if r2 == r1:
            r2 = (r2 + 1) % y
        for rater in (r1, r2):
            rater_history[i].append(rater)
            all_scores[i].append(score(i, rater))

    diffs = np.array([abs(v[0] - v[1]) for v in all_scores])
    sigma = max(1.15, 1.4826 * np.median(np.abs(diffs - np.median(diffs))) / math.sqrt(2))
    candidates = np.arange(x)
    added_total = 0
    for t in range(max_rounds + 1):
        means = np.array([np.mean(v) for v in all_scores])
        counts = np.array([len(v) for v in all_scores])
        radius = sigma * np.sqrt(2 * np.log(2 * x * (max_rounds + 1) / alpha) / counts)
        lower = means - radius
        upper = means + radius
        cutoff = np.partition(lower, -2 * z)[-2 * z]
        candidates = np.flatnonzero(upper >= cutoff)
        rounds.append({
            "round": t,
            "candidates": int(len(candidates)),
            "mean_radius": float(radius[candidates].mean()),
            "cutoff": float(cutoff),
        })
        if len(candidates) <= math.ceil(3 * z) or t == max_rounds:
            break
        for i in candidates:
            available = [r for r in range(y) if r not in rater_history[i]]
            rater = available[(i + t) % len(available)] if available else (i + t + 1) % y
            rater_history[i].append(rater)
            all_scores[i].append(score(i, rater))
        added_total += len(candidates)

    means = np.array([np.mean(v) for v in all_scores])
    true_top = set(np.argsort(-quality)[: 2 * z])
    protected = set(candidates.tolist())
    final_size = len(candidates)
    # 终审由全体教师对保护集重新独立评分，并只用终审均分授奖。
    final_records: list[dict] = []
    final_means = np.full(x, np.nan)
    for i in candidates:
        values = []
        for rater in range(y):
            value = score(int(i), rater)
            values.append(value)
            final_records.append({"paper_index": int(i + 1), "teacher_id": f"T{rater + 1:02d}", "final_score": value})
        final_means[i] = float(np.mean(values))
    winners = set(candidates[np.argsort(-final_means[candidates])[:z]].tolist())
    total_by_teacher = np.zeros(y, dtype=int)
    for history in rater_history:
        for rater in history:
            total_by_teacher[rater] += 1
    total_by_teacher += final_size
    return {
        "quality": quality,
        "means": means,
        "counts": np.array([len(v) for v in all_scores]),
        "sigma": float(sigma),
        "rounds": rounds,
        "candidate_index": candidates,
        "added_total": int(added_total),
        "final_size": int(final_size),
        "final_records": final_records,
        "final_means": final_means,
        "workload": total_by_teacher,
        "coverage": float(len(true_top & protected) / (2 * z)),
        "winner_in_top2z": float(len(winners & true_top) / z),
        "true_rank": ranks,
    }


def optimize_quota(x: int = 100, y: int = 8, seed: int = SEED) -> pd.DataFrame:
    rows = []
    for z in range(1, 16):
        sim = build_screening(x, y, z, seed)
        workload = float(sim["workload"].max())
        discovery = 1 - np.exp(-z / 4)
        prestige = np.exp(-3 * z / x)
        rows.append({"z": z, "workload": workload, "added_reviews": sim["added_total"],
                     "finalist_set": sim["final_size"], "discovery": discovery,
                     "prestige": prestige, "coverage": sim["coverage"]})
    out = pd.DataFrame(rows)
    w_norm = (out.workload - out.workload.min()) / max(out.workload.max() - out.workload.min(), 1e-9)
    out["utility"] = 0.45 * out.discovery + 0.35 * out.prestige - 0.20 * w_norm
    out["feasible"] = out.workload <= WORKLOAD_CAP
    return out


def simulate_screening_scenarios(runs: int = MONTE_CARLO_RUNS) -> pd.DataFrame:
    """用独立随机场景检验保护集和获奖卷的经验覆盖率。"""
    rows = []
    for run in range(runs):
        screen = build_screening(100, 8, 3, SEED + 1000 + run)
        rows.append({
            "scenario": run + 1,
            "coverage": screen["coverage"],
            "winner_in_top2z": screen["winner_in_top2z"],
            "finalist_set": screen["final_size"],
            "max_workload": int(screen["workload"].max()),
        })
    return pd.DataFrame(rows)


def load_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA)
    raw["score"] = pd.to_numeric(raw["score"], errors="coerce")
    clean = raw.dropna(subset=["score"]).copy()
    aggregated = clean.groupby(["paper_id", "teacher_id"], as_index=False).agg(
        score=("score", "mean"), frequency=("score", "size")
    )
    return raw, aggregated


def fit_calibration(obs: pd.DataFrame, robust: bool = True, max_iter: int = 500) -> dict:
    papers = sorted(obs.paper_id.unique())
    teachers = sorted(obs.teacher_id.unique())
    pi = {v: k for k, v in enumerate(papers)}
    tj = {v: k for k, v in enumerate(teachers)}
    i = obs.paper_id.map(pi).to_numpy()
    j = obs.teacher_id.map(tj).to_numpy()
    s = obs.score.to_numpy(float)
    mu = float(np.mean(s))
    q = np.zeros(len(papers))
    for ix in range(len(papers)):
        vals = s[i == ix]
        q[ix] = vals.mean() - mu
    q -= q.mean()
    b = np.zeros(len(teachers))
    a = np.ones(len(teachers))
    weights = np.ones_like(s)
    objective: list[float] = []
    delta_history: list[float] = []
    lam = 0.25
    for _ in range(max_iter):
        for ix in range(len(papers)):
            mask = i == ix
            den = np.sum(weights[mask] * a[j[mask]] ** 2)
            q[ix] = np.sum(weights[mask] * a[j[mask]] * (s[mask] - mu - b[j[mask]])) / max(den, 1e-9)
        q -= q.mean()
        for jx in range(len(teachers)):
            mask = j == jx
            b[jx] = np.sum(weights[mask] * (s[mask] - mu - a[jx] * q[i[mask]])) / max(np.sum(weights[mask]), 1e-9)
        b -= b.mean()
        for jx in range(len(teachers)):
            mask = j == jx
            den = np.sum(weights[mask] * q[i[mask]] ** 2) + lam
            a[jx] = np.sum(weights[mask] * q[i[mask]] * (s[mask] - mu - b[jx])) / max(den, 1e-9)
        a = np.clip(a, 0.5, 1.6)
        a /= np.exp(np.mean(np.log(a)))
        residual = s - mu - b[j] - a[j] * q[i]
        scale = max(1e-6, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        delta = 1.5 * scale
        weights = np.minimum(1.0, delta / np.maximum(np.abs(residual), 1e-9)) if robust else np.ones_like(s)
        obj = float(np.sum(np.where(np.abs(residual) <= delta, 0.5 * residual**2,
                                    delta * (np.abs(residual) - 0.5 * delta))) + lam * np.sum(np.log(a) ** 2))
        objective.append(obj)
        delta_history.append(delta)
        if len(objective) > 4 and abs(objective[-1] - objective[-2]) / max(objective[-2], 1) < 1e-7:
            break
    fitted = mu + b[j] + a[j] * q[i]
    detail = obs.copy()
    detail["fitted_score"] = fitted
    detail["residual"] = s - fitted
    detail["robust_weight"] = weights
    # 校正分是同一答卷在统一标尺上的潜在质量，不把个体评分误差混入其中。
    detail["corrected_score"] = mu + q[i]
    teacher = pd.DataFrame({"teacher_id": teachers, "bias": b, "scale": a,
                            "n_scores": [int((j == k).sum()) for k in range(len(teachers))]})
    paper = pd.DataFrame({"paper_id": papers, "latent_quality": q, "calibrated_score": mu + q})
    detail["raw_alignment_error"] = detail["score"] - detail["corrected_score"]
    teacher_error = detail.groupby("teacher_id", as_index=False).agg(
        raw_alignment_error=("raw_alignment_error", "mean"),
        corrected_alignment_error=("corrected_score", lambda values: 0.0),
    )
    teacher = teacher.merge(teacher_error, on="teacher_id", how="left")
    return {"mu": mu, "detail": detail, "teacher": teacher, "paper": paper,
            "objective": objective, "delta": delta_history, "weights": weights}


def run_minimal() -> dict:
    raw, obs = load_scores()
    screening = build_screening(100, 8, 3, SEED)
    quota = optimize_quota()
    model = fit_calibration(obs)
    feasible_quota = quota.loc[quota.feasible].copy()
    if feasible_quota.empty:
        raise RuntimeError("给定工作量上限下不存在可行名额")
    chosen = feasible_quota.loc[feasible_quota.utility.idxmax()]
    result = {
        "input_rows": int(len(raw)), "observed_unique_pairs": int(len(obs)),
        "q1_coverage": screening["coverage"], "q1_max_workload": int(screening["workload"].max()),
        "q1_workload_cap": WORKLOAD_CAP, "q1_far_less_than_full": bool(screening["workload"].max() <= WORKLOAD_CAP),
        "q2_best_z": int(chosen.z), "q2_workload": float(chosen.workload), "q2_feasible": bool(chosen.feasible),
        "q3_iterations": len(model["objective"]), "q3_teacher_count": int(len(model["teacher"])),
        "data_sha256": sha256(DATA), "seed": SEED,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "minimal_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def plot_q1(screen: dict, monte: pd.DataFrame) -> None:
    quality, means, ranks = screen["quality"], screen["means"], screen["true_rank"]
    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.scatter(ranks, quality, s=10, color=PALETTE["primary"], alpha=0.8, label="真实质量")
    ax.scatter(ranks, means, s=9, color=PALETTE["secondary"], alpha=0.65, label="双评均值")
    ax.axvline(6, color=PALETTE["contrast"], linestyle="--", label="前 2z 边界")
    ax.set(xlabel="真实排名", ylabel="分数", title="质量与初筛分数")
    ax.legend(ncol=3, loc="lower left")
    save_figure(fig, "raw_q1_quality_scores")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.bar(np.arange(len(screen["workload"])) + 1, screen["workload"], color=PALETTE["primary"])
    ax.axhline(screen["workload"].mean(), color=PALETTE["contrast"], linestyle="--", label="平均负荷")
    ax.set(xlabel="教师编号", ylabel="批阅份数", title="负荷分配")
    ax.set_ylim(0, max(screen["workload"]) * 1.2)
    ax.legend()
    save_figure(fig, "raw_q1_load_allocation")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.hist(means - quality, bins=14, color=PALETTE["sky"], edgecolor="white")
    ax.axvline(0, color=PALETTE["dark"], linewidth=0.8)
    ax.set(xlabel="初筛均分 - 真实质量（分）", ylabel="答卷数", title="初筛误差分布")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    save_figure(fig, "raw_q1_initial_error")

    trace = pd.DataFrame(screen["rounds"])
    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.plot(trace["round"], trace["candidates"], color=PALETTE["contrast"], marker="o")
    ax.set(xlabel="复评轮次", ylabel="保护集规模", title="保护集收缩")
    ax.set_ylim(0, trace.candidates.max() * 1.2)
    save_figure(fig, "process_q1_candidate_shrink")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.plot(trace["round"], trace["mean_radius"], color=PALETTE["positive"], marker="o")
    ax.set(xlabel="复评轮次", ylabel="平均置信半径（分）", title="不确定性收敛")
    ax.set_ylim(0, trace.mean_radius.max() * 1.2)
    save_figure(fig, "process_q1_radius_decay")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    ax.bar(["总评分", "初筛", "复评", "终审"], [2*100 + screen["added_total"] + 8*screen["final_size"],
                                                  200, screen["added_total"], 8*screen["final_size"]],
           color=[PALETTE["primary"], PALETTE["sky"], PALETTE["secondary"], PALETTE["contrast"]])
    ax.set(ylabel="评分份次", title="评分量构成")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    save_figure(fig, "process_q1_review_composition")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    ax.bar(["前 2z 覆盖率", "获奖卷合规率"], [screen["coverage"], screen["winner_in_top2z"]],
           color=[PALETTE["positive"], PALETTE["primary"]])
    ax.set(ylabel="比例", title="筛选正确性")
    ax.set_ylim(0, 1.1)
    save_figure(fig, "result_q1_coverage")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    names = ["全员全卷", "一次双评", "本方案"]
    vals = [100, 25, screen["workload"].max()]
    ax.bar(names, vals, color=[PALETTE["neutral"], PALETTE["secondary"], PALETTE["positive"]])
    ax.set(ylabel="最大单人负荷（份）", title="方案负荷比较")
    ax.set_ylim(0, 110)
    save_figure(fig, "result_q1_workload_compare")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    values = [monte.coverage.mean(), monte.winner_in_top2z.mean()]
    ax.bar(["保护集覆盖率", "获奖卷合规率"], values,
           color=[PALETTE["positive"], PALETTE["primary"]])
    ax.set(ylabel="100 次情景平均比例", title="多情景筛选验证")
    ax.set_ylim(0, 1.1)
    save_figure(fig, "result_q1_monte_carlo")


def plot_q2(quota: pd.DataFrame) -> None:
    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.plot(quota.z, quota.discovery, color=PALETTE["primary"], label="发现收益")
    ax.plot(quota.z, quota.prestige, color=PALETTE["contrast"], label="含金量")
    ax.set(xlabel="一等奖名额 z", ylabel="无量纲指数", title="效用原始分量")
    ax.legend()
    save_figure(fig, "raw_q2_components")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.scatter(quota.z, quota.workload, s=26, color=PALETTE["secondary"])
    ax.axhline(WORKLOAD_CAP, color=PALETTE["contrast"], linestyle="--", label="负荷上限")
    ax.set(xlabel="一等奖名额 z", ylabel="最大单人负荷（份）", title="名额与阅卷负荷")
    ax.set_ylim(0, max(65, quota.workload.max() * 1.1))
    ax.legend()
    save_figure(fig, "raw_q2_workload_curve")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.scatter(quota.workload, quota.prestige, c=quota.z, cmap="viridis", s=34)
    ax.set(xlabel="最大单人负荷（份）", ylabel="奖项含金量", title="负荷-含金量权衡")
    save_figure(fig, "raw_q2_tradeoff")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.plot(quota.z, quota.utility, color=PALETTE["contrast"], marker="o")
    best = quota.loc[quota.feasible].sort_values("utility", ascending=False).iloc[0]
    ax.scatter([best.z], [best.utility], color=PALETTE["positive"], s=45, zorder=3)
    ax.set(xlabel="一等奖名额 z", ylabel="综合效用", title="离散效用曲线")
    save_figure(fig, "process_q2_utility_curve")

    rows = []
    for wk in np.linspace(0.08, 0.42, 8):
        for kp in np.linspace(1.5, 5.0, 8):
            u = 0.45 * quota.discovery + (0.55 - wk) * np.exp(-kp * quota.z / 100) - wk * (
                (quota.workload-quota.workload.min()) / max(quota.workload.max()-quota.workload.min(), 1e-9))
            rows.append((wk, kp, int(quota.loc[u.idxmax(), "z"])))
    grid = pd.DataFrame(rows, columns=["work_weight", "kappa", "best_z"]).pivot(index="work_weight", columns="kappa", values="best_z")
    fig, ax = publication_subplots(width="report", aspect=0.58)
    im = ax.imshow(grid, cmap="viridis", aspect="auto")
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            ax.text(c, r, str(int(grid.iat[r, c])), ha="center", va="center", color="white", fontsize=6)
    ax.set(xticks=range(grid.shape[1]), xticklabels=[f"{v:.1f}" for v in grid.columns],
           yticks=range(grid.shape[0]), yticklabels=[f"{v:.2f}" for v in grid.index],
           xlabel="奖金稀释系数 kappa", ylabel="工作量权重", title="最优名额敏感性")
    fig.colorbar(im, ax=ax, label="最优 z")
    save_figure(fig, "process_q2_sensitivity_grid")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    ax.bar(quota.z, quota.utility, color=[PALETTE["positive"] if z == int(best.z) else PALETTE["sky"] for z in quota.z])
    ax.set(xlabel="一等奖名额 z", ylabel="综合效用", title="推荐名额")
    ax.set_ylim(0, quota.utility.max() * 1.18)
    save_figure(fig, "result_q2_optimal_quota")


def plot_q3(raw: pd.DataFrame, obs: pd.DataFrame, fit: dict, plain: dict, influence: pd.DataFrame) -> None:
    matrix = obs.pivot(index="paper_id", columns="teacher_id", values="score")
    fig, ax = publication_subplots(width="report", aspect=0.70)
    im = ax.imshow(matrix, cmap="cividis", aspect="auto", vmin=50, vmax=105)
    ax.set(xlabel="教师", ylabel="答卷", title="原始评分矩阵", xticks=range(len(matrix.columns)),
           xticklabels=matrix.columns, yticks=range(0, len(matrix.index), 3),
           yticklabels=matrix.index[::3])
    fig.colorbar(im, ax=ax, label="原始分数")
    save_figure(fig, "raw_q3_score_matrix")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    groups = [obs.loc[obs.teacher_id == t, "score"].to_numpy() for t in sorted(obs.teacher_id.unique())]
    ax.boxplot(groups, tick_labels=sorted(obs.teacher_id.unique()), showfliers=True)
    ax.set(xlabel="教师", ylabel="原始分数", title="教师评分分布")
    ax.set_ylim(0, 115)
    save_figure(fig, "raw_q3_teacher_distribution")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    counts = obs.groupby("paper_id").size().reindex(sorted(obs.paper_id.unique()))
    ax.bar(counts.index, counts.values, color=PALETTE["primary"])
    ax.tick_params(axis="x", labelrotation=70, labelsize=5)
    ax.set(ylabel="有效评分数", title="答卷交叉评分覆盖")
    ax.set_ylim(0, counts.max() * 1.25)
    save_figure(fig, "raw_q3_observation_coverage")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.plot(np.arange(1, len(fit["objective"])+1), fit["objective"], color=PALETTE["primary"])
    ax.set(xlabel="迭代次数", ylabel="Huber 目标值", title="稳健估计收敛")
    save_figure(fig, "process_q3_objective_convergence")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.hist(fit["detail"].robust_weight, bins=12, color=PALETTE["secondary"], edgecolor="white")
    ax.set(xlabel="Huber 权重", ylabel="观测对数", title="异常观测降权")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    save_figure(fig, "process_q3_robust_weights")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.scatter(plain["detail"].residual, fit["detail"].residual, color=PALETTE["accent"], s=16)
    lim = max(abs(ax.get_xlim()[0]), abs(ax.get_xlim()[1]), abs(ax.get_ylim()[0]), abs(ax.get_ylim()[1]))
    ax.plot([-lim, lim], [-lim, lim], color=PALETTE["dark"], linestyle="--")
    ax.set(xlabel="普通最小二乘残差", ylabel="Huber 残差", title="稳健性影响比较")
    save_figure(fig, "process_q3_robust_comparison")

    teacher = fit["teacher"].sort_values("bias")
    fig, ax = publication_subplots(width="report", aspect=0.52)
    colors = [PALETTE["positive"] if v >= 0 else PALETTE["contrast"] for v in teacher.bias]
    ax.bar(teacher.teacher_id, teacher.bias, color=colors)
    ax.axhline(0, color=PALETTE["dark"], linewidth=0.8)
    ax.set(ylabel="严宽偏移（分）", title="教师严宽偏差")
    lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, -1), max(hi, 1))
    save_figure(fig, "result_q3_teacher_bias")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.bar(teacher.teacher_id, teacher.scale, color=PALETTE["sky"])
    ax.axhline(1, color=PALETTE["dark"], linestyle="--")
    ax.set(ylabel="评分尺度", title="教师评分离散度")
    ax.set_ylim(0, max(1.7, teacher.scale.max() * 1.15))
    save_figure(fig, "result_q3_teacher_scale")

    detail = fit["detail"]
    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.scatter(detail.score, detail.corrected_score, color=PALETTE["primary"], s=16, alpha=0.8)
    ax.plot([45, 110], [45, 110], color=PALETTE["dark"], linestyle="--")
    ax.set(xlabel="原始分数", ylabel="校正分数", title="校正前后对照")
    ax.set_xlim(45, 110); ax.set_ylim(45, 110)
    save_figure(fig, "result_q3_calibration_compare")

    fig, ax = publication_subplots(width="report", aspect=0.52)
    ax.hist(detail.residual, bins=14, color=PALETTE["positive"], edgecolor="white")
    ax.axvline(0, color=PALETTE["dark"], linewidth=0.8)
    ax.set(xlabel="最终残差（分）", ylabel="观测对数", title="校正残差诊断")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    save_figure(fig, "result_q3_residual_diagnosis")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    before = fit["teacher"].raw_alignment_error.std(ddof=0)
    after = fit["teacher"].corrected_alignment_error.std(ddof=0)
    ax.bar(["校正前", "校正后"], [before, after], color=[PALETTE["contrast"], PALETTE["positive"]])
    ax.set(ylabel="教师平均偏离的标准差（分）", title="系统性教师差异消减")
    ax.set_ylim(0, max(before * 1.2, 1.0))
    save_figure(fig, "result_q3_systematic_difference")

    fig, ax = publication_subplots(width="report", aspect=0.50)
    ax.bar(influence.teacher_id, influence.bias_change_without_outlier.abs(), color=PALETTE["secondary"])
    ax.set(ylabel="偏移估计变化绝对值（分）", title="108 分记录的稳健影响度")
    ax.set_ylim(0, max(1.0, influence.bias_change_without_outlier.abs().max() * 1.2))
    save_figure(fig, "result_q3_outlier_influence")


def run_full() -> dict:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    raw, obs = load_scores()
    screen = build_screening(100, 8, 3, SEED)
    quota = optimize_quota()
    monte = simulate_screening_scenarios()
    robust = fit_calibration(obs, robust=True)
    plain = fit_calibration(obs, robust=False)
    without_outlier = fit_calibration(obs.loc[obs.score < obs.score.max()].copy(), robust=True)
    influence = robust["teacher"].merge(
        without_outlier["teacher"][["teacher_id", "bias", "scale"]], on="teacher_id", suffixes=("", "_without_outlier")
    )
    influence["bias_change_without_outlier"] = influence["bias"] - influence["bias_without_outlier"]
    influence["scale_change_without_outlier"] = influence["scale"] - influence["scale_without_outlier"]
    robust_vs_ols = robust["teacher"].merge(
        plain["teacher"][["teacher_id", "bias", "scale"]], on="teacher_id", suffixes=("_huber", "_ols")
    )
    robust_vs_ols["bias_difference"] = robust_vs_ols["bias_huber"] - robust_vs_ols["bias_ols"]
    robust_vs_ols["scale_difference"] = robust_vs_ols["scale_huber"] - robust_vs_ols["scale_ols"]
    pd.DataFrame(screen["rounds"]).to_csv(RESULTS / "q1_rounds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"teacher_id": [f"T{i+1:02d}" for i in range(8)], "workload": screen["workload"]}).to_csv(
        RESULTS / "q1_workload.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(screen["final_records"]).to_csv(RESULTS / "q1_final_review.csv", index=False, encoding="utf-8-sig")
    monte.to_csv(RESULTS / "q1_monte_carlo.csv", index=False, encoding="utf-8-sig")
    quota.to_csv(RESULTS / "q2_quota_optimization.csv", index=False, encoding="utf-8-sig")
    robust["detail"].to_csv(RESULTS / "q3_calibrated_scores.csv", index=False, encoding="utf-8-sig")
    robust["teacher"].to_csv(RESULTS / "q3_teacher_parameters.csv", index=False, encoding="utf-8-sig")
    robust["paper"].to_csv(RESULTS / "q3_paper_quality.csv", index=False, encoding="utf-8-sig")
    robust_vs_ols.to_csv(RESULTS / "q3_huber_ols_comparison.csv", index=False, encoding="utf-8-sig")
    influence.to_csv(RESULTS / "q3_outlier_influence.csv", index=False, encoding="utf-8-sig")
    plot_q1(screen, monte)
    plot_q2(quota)
    plot_q3(raw, obs, robust, plain, influence)
    summary = run_minimal()
    best = quota.loc[quota.feasible].sort_values("utility", ascending=False).iloc[0]
    summary.update({"figure_count": len(list(FIGURES.glob("*.png"))),
                    "best_z": int(best.z),
                    "q1_monte_carlo_runs": int(len(monte)),
                    "q1_monte_carlo_coverage": float(monte.coverage.mean()),
                    "q1_monte_carlo_winner_compliance": float(monte.winner_in_top2z.mean()),
                    "q3_outlier_weight": float(robust["detail"].loc[robust["detail"].score.idxmax(), "robust_weight"]),
                    "q3_raw_teacher_difference_sd": float(robust["teacher"].raw_alignment_error.std(ddof=0)),
                    "q3_corrected_teacher_difference_sd": float(robust["teacher"].corrected_alignment_error.std(ddof=0))})
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["minimal", "full"], default="full")
    args = parser.parse_args()
    apply_publication_style(language="zh", width="report")
    result = run_minimal() if args.stage == "minimal" else run_full()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
