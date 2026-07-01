#!/usr/bin/env python3
"""Run all 6 analyses on merged MASEF/MAST data. Produces plots, tables, summary.md."""

import json
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = Path(__file__).resolve().parent
PLOTS = ANALYSIS / "plots"
TABLES = ANALYSIS / "tables"
SCORED_DIR = ROOT / "evaluation_output" / "mmlu_batch_results"

PLOTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

PRIMARY_METRICS = [
    "mas_consistency",
    "mas_conclusion_groundedness",
    "mas_pvi_mean",
    "mas_infogain_mean",
    "mas_inter_agent_coherence",
    "mas_information_flow",
]

COMPOSITE_METRICS = ["mas_combined_score", "mas_reasoning_quality_score"]

MAST_CODES = [
    "1.1", "1.2", "1.3", "1.4", "1.5",
    "2.1", "2.2", "2.3", "2.4", "2.5", "2.6",
    "3.1", "3.2", "3.3",
]

MAST_COLS = [f"mast_{c.replace('.', '_')}" for c in MAST_CODES]

METRIC_LABELS = {
    "mas_consistency": "Consistency",
    "mas_conclusion_groundedness": "Conclusion\nGroundedness",
    "mas_pvi_mean": "PVI (Mean)",
    "mas_infogain_mean": "InfoGain (Mean)",
    "mas_inter_agent_coherence": "Inter-Agent\nCoherence",
    "mas_information_flow": "Information\nFlow",
    "mas_combined_score": "Combined\nScore",
    "mas_reasoning_quality_score": "RQS",
}

COLORS = {
    "present": "#d62728",
    "absent": "#1f77b4",
    "neutral": "#7f7f7f",
    "accent": "#2ca02c",
}

SUMMARY = {}


def _short(metric):
    return METRIC_LABELS.get(metric, metric.replace("mas_", "").replace("_", " ").title())


def _save(fig, name):
    fig.savefig(PLOTS / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def cohens_d(g1, g2):
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan
    s1, s2 = g1.std(ddof=1), g2.std(ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled == 0:
        return 0.0
    return (g1.mean() - g2.mean()) / pooled


# ─── Analysis 1 ──────────────────────────────────────────────────────────────

def analysis_1_distributions(df):
    print("Analysis 1: Distributions")
    all_metrics = PRIMARY_METRICS + COMPOSITE_METRICS
    rows = []

    for m in all_metrics:
        vals = df[m].dropna()
        if len(vals) == 0:
            continue

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(vals, bins=30, color=COLORS["absent"], edgecolor="white", alpha=0.85)
        ax.axvline(vals.mean(), color=COLORS["present"], ls="--", lw=1.5, label=f"Mean={vals.mean():.3f}")
        ax.axvline(vals.median(), color=COLORS["accent"], ls=":", lw=1.5, label=f"Median={vals.median():.3f}")
        ax.set_title(f"{_short(m)}  (N={len(vals)}, σ={vals.std():.3f})", fontsize=12)
        ax.set_xlabel("Score")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        _save(fig, f"dist_{m}")

        cv = vals.std() / vals.mean() if vals.mean() != 0 else np.nan
        rows.append({
            "metric": m,
            "n": len(vals),
            "mean": round(vals.mean(), 4),
            "std": round(vals.std(), 4),
            "min": round(vals.min(), 4),
            "q25": round(vals.quantile(0.25), 4),
            "median": round(vals.median(), 4),
            "q75": round(vals.quantile(0.75), 4),
            "max": round(vals.max(), 4),
            "cv": round(cv, 4) if not np.isnan(cv) else None,
        })

    dist_df = pd.DataFrame(rows)
    dist_df.to_csv(TABLES / "distribution_summary.csv", index=False)
    SUMMARY["distributions"] = dist_df.to_dict("records")
    print(f"  Saved {len(rows)} metric distributions")
    return dist_df


# ─── Analysis 2 ──────────────────────────────────────────────────────────────

def analysis_2_discrimination(df):
    print("Analysis 2: Discrimination")
    disc_rows = []

    for mc, mast_col in zip(MAST_CODES, MAST_COLS):
        if mast_col not in df.columns:
            continue
        for m in PRIMARY_METRICS:
            g1 = df.loc[df[mast_col] == 1, m].dropna()
            g0 = df.loc[df[mast_col] == 0, m].dropna()
            n1, n0 = len(g1), len(g0)

            if n1 < 3 or n0 < 3:
                disc_rows.append({
                    "mast_code": mc, "metric": m,
                    "n1": n1, "n0": n0,
                    "mean1": None, "mean0": None,
                    "std1": None, "std0": None,
                    "cohens_d": None, "p_value": None, "significant": None,
                })
                continue

            d = cohens_d(g1, g0)
            _, p = stats.ttest_ind(g1, g0, equal_var=False)
            disc_rows.append({
                "mast_code": mc, "metric": m,
                "n1": n1, "n0": n0,
                "mean1": round(g1.mean(), 4), "mean0": round(g0.mean(), 4),
                "std1": round(g1.std(), 4), "std0": round(g0.std(), 4),
                "cohens_d": round(d, 4), "p_value": round(p, 6),
                "significant": p < 0.05,
            })

    disc_df = pd.DataFrame(disc_rows)
    disc_df.to_csv(TABLES / "mast_vs_masef_summary.csv", index=False)

    # Effect size heatmap
    valid_codes = [mc for mc in MAST_CODES if mc in disc_df["mast_code"].values]
    pivot = disc_df.pivot(index="mast_code", columns="metric", values="cohens_d")
    pivot = pivot.reindex(index=valid_codes, columns=PRIMARY_METRICS)

    fig, ax = plt.subplots(figsize=(10, 8))
    data = pivot.values.astype(float)
    vmax = max(abs(np.nanmin(data)), abs(np.nanmax(data)), 0.5)
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(PRIMARY_METRICS)))
    ax.set_xticklabels([_short(m) for m in PRIMARY_METRICS], fontsize=9, rotation=45, ha="right")
    ax.set_yticks(range(len(valid_codes)))
    ax.set_yticklabels(valid_codes, fontsize=10)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > vmax * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Cohen's d", shrink=0.8)
    ax.set_title("Effect Size: MAST Code × MASEF Metric", fontsize=13)
    ax.set_xlabel("MASEF Metric")
    ax.set_ylabel("MAST Code")
    _save(fig, "effect_size_heatmap")

    # Per-metric boxplots
    for m in PRIMARY_METRICS:
        fig, ax = plt.subplots(figsize=(14, 5))
        positions = []
        labels = []
        box_data = []
        box_colors = []
        pos = 0
        for mc, mast_col in zip(MAST_CODES, MAST_COLS):
            if mast_col not in df.columns:
                continue
            g1 = df.loc[df[mast_col] == 1, m].dropna()
            g0 = df.loc[df[mast_col] == 0, m].dropna()
            if len(g1) < 3 or len(g0) < 3:
                continue
            box_data.append(g0.values)
            box_colors.append(COLORS["absent"])
            positions.append(pos)
            box_data.append(g1.values)
            box_colors.append(COLORS["present"])
            positions.append(pos + 0.35)
            labels.append(mc)
            pos += 1

        if not box_data:
            plt.close(fig)
            continue

        bp = ax.boxplot(box_data, positions=positions, widths=0.3, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.5))
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        tick_pos = [i + 0.175 for i in range(len(labels))]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_title(f"{_short(m)} by MAST Code (Blue=Absent, Red=Present)", fontsize=12)
        ax.set_ylabel(_short(m))
        ax.set_xlabel("MAST Code")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, f"mast_code_boxplots_{m}")

    # Within-group spread: same MAST label set, different metrics
    pair_rows = []
    for label_set, group in df.groupby("mast_label_set"):
        if len(group) < 2:
            continue
        ids = group["trace_id"].tolist()
        for i, j in combinations(range(len(ids)), 2):
            r1 = group.iloc[i]
            r2 = group.iloc[j]
            diffs = {}
            max_diff = 0
            max_metric = None
            for m in PRIMARY_METRICS:
                v1, v2 = r1[m], r2[m]
                if pd.isna(v1) or pd.isna(v2):
                    continue
                d = abs(v1 - v2)
                diffs[m] = round(d, 4)
                if d > max_diff:
                    max_diff = d
                    max_metric = m
            pair_rows.append({
                "trace_a": r1["trace_id"],
                "trace_b": r2["trace_id"],
                "mast_label_set": label_set,
                "max_metric": max_metric,
                "max_metric_diff": round(max_diff, 4),
                "sum_diffs": round(sum(diffs.values()), 4),
                **{f"diff_{m}": diffs.get(m) for m in PRIMARY_METRICS},
            })

    pairs_df = pd.DataFrame(pair_rows).sort_values("max_metric_diff", ascending=False).head(20)
    pairs_df.to_csv(TABLES / "same_label_different_scores.csv", index=False)

    SUMMARY["discrimination"] = {
        "total_comparisons": len(disc_rows),
        "significant_count": disc_df["significant"].sum() if "significant" in disc_df.columns else 0,
        "top_effects": disc_df.dropna(subset=["cohens_d"]).nlargest(5, "cohens_d")[
            ["mast_code", "metric", "cohens_d", "p_value"]
        ].to_dict("records"),
        "n_pairs_same_label": len(pair_rows),
    }
    print(f"  {len(disc_rows)} comparisons, {len(pair_rows)} same-label pairs found")
    return disc_df


# ─── Analysis 3 ──────────────────────────────────────────────────────────────

def analysis_3_localization(df_trace, df_agent):
    print("Analysis 3: Localization")

    # Weakest agent frequency
    wa = df_trace["weakest_agent"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    wa.plot.bar(ax=ax, color=COLORS["absent"], edgecolor="white")
    ax.set_title("Frequency of Weakest Agent Across Traces", fontsize=12)
    ax.set_ylabel("Number of Traces")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(wa.values):
        ax.text(i, v + 0.5, str(v), ha="center", fontsize=10)
    plt.xticks(rotation=30, ha="right")
    _save(fig, "weakest_agent_frequency")

    # Weakest component frequency
    wc = df_trace["weakest_component"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    wc.plot.bar(ax=ax, color=COLORS["present"], edgecolor="white")
    ax.set_title("Frequency of Weakest Component Across Traces", fontsize=12)
    ax.set_ylabel("Number of Traces")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(wc.values):
        ax.text(i, v + 0.5, str(v), ha="center", fontsize=10)
    plt.xticks(rotation=30, ha="right")
    _save(fig, "weakest_component_frequency")

    # Agent × metric heatmap
    agent_metrics = ["agent_reasoning_score", "consistency", "compliance",
                     "conclusion_groundedness", "alignment", "non_contradiction"]
    available = [c for c in agent_metrics if c in df_agent.columns]
    agent_means = df_agent.groupby("agent_name")[available].mean()

    fig, ax = plt.subplots(figsize=(9, 4))
    data = agent_means.values
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(available)))
    ax.set_xticklabels([c.replace("_", "\n") for c in available], fontsize=9)
    ax.set_yticks(range(len(agent_means.index)))
    ax.set_yticklabels(agent_means.index, fontsize=10)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if data[i, j] < 0.4 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Mean Agent × Metric Scores Across All Traces", fontsize=12)
    _save(fig, "agent_metric_heatmap")

    # Diagnostic table
    diag_cols = ["trace_id", "mast_label_set", "weakest_agent", "weakest_agent_score",
                 "weakest_component", "weakest_component_score", "weakest_component_agent"]
    diag_available = [c for c in diag_cols if c in df_trace.columns]
    df_trace[diag_available].to_csv(TABLES / "localization_diagnostic.csv", index=False)

    SUMMARY["localization"] = {
        "weakest_agent": wa.to_dict(),
        "weakest_component": wc.to_dict(),
    }
    print(f"  Weakest agents: {dict(wa)}")
    print(f"  Weakest components: {dict(wc)}")


# ─── Analysis 4 ──────────────────────────────────────────────────────────────

def analysis_4_correlation(df):
    print("Analysis 4: Correlation")
    corr_rows = []

    # Point-biserial: MAST × primary
    pb_matrix = np.full((len(MAST_CODES), len(PRIMARY_METRICS)), np.nan)
    for i, (mc, mast_col) in enumerate(zip(MAST_CODES, MAST_COLS)):
        if mast_col not in df.columns:
            continue
        binary = df[mast_col].dropna()
        if binary.nunique() < 2:
            continue
        for j, m in enumerate(PRIMARY_METRICS):
            valid = df[[mast_col, m]].dropna()
            if len(valid) < 5:
                continue
            r_result = stats.pointbiserialr(valid[mast_col], valid[m])
            r = float(np.asarray(r_result.statistic).flat[0]) if hasattr(r_result, 'statistic') else float(r_result[0])
            p = float(np.asarray(r_result.pvalue).flat[0]) if hasattr(r_result, 'pvalue') else float(r_result[1])
            pb_matrix[i, j] = r
            corr_rows.append({
                "var_a": mc, "var_b": m,
                "r": round(r, 4), "p": round(p, 6),
                "type": "point_biserial",
            })

    # Heatmap: MAST × MASEF
    fig, ax = plt.subplots(figsize=(10, 8))
    vmax = max(abs(np.nanmin(pb_matrix)), abs(np.nanmax(pb_matrix)), 0.3)
    im = ax.imshow(pb_matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(PRIMARY_METRICS)))
    ax.set_xticklabels([_short(m) for m in PRIMARY_METRICS], fontsize=9, rotation=45, ha="right")
    ax.set_yticks(range(len(MAST_CODES)))
    ax.set_yticklabels(MAST_CODES, fontsize=10)
    for i in range(pb_matrix.shape[0]):
        for j in range(pb_matrix.shape[1]):
            v = pb_matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > vmax * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Point-Biserial r", shrink=0.8)
    ax.set_title("Point-Biserial Correlation: MAST Code × MASEF Metric", fontsize=13)
    _save(fig, "correlation_heatmap_mast_masef")

    # Pearson: MASEF internal
    pearson_matrix = np.full((len(PRIMARY_METRICS), len(PRIMARY_METRICS)), np.nan)
    for i, m1 in enumerate(PRIMARY_METRICS):
        for j, m2 in enumerate(PRIMARY_METRICS):
            valid = df[[m1, m2]].dropna()
            if len(valid) < 5:
                continue
            r_result = stats.pearsonr(valid[m1], valid[m2])
            r = float(np.asarray(r_result.statistic).flat[0]) if hasattr(r_result, 'statistic') else float(r_result[0])
            p = float(np.asarray(r_result.pvalue).flat[0]) if hasattr(r_result, 'pvalue') else float(r_result[1])
            pearson_matrix[i, j] = r
            if i < j:
                corr_rows.append({
                    "var_a": m1, "var_b": m2,
                    "r": round(r, 4), "p": round(p, 6),
                    "type": "pearson",
                })

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(pearson_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(PRIMARY_METRICS)))
    ax.set_xticklabels([_short(m) for m in PRIMARY_METRICS], fontsize=9, rotation=45, ha="right")
    ax.set_yticks(range(len(PRIMARY_METRICS)))
    ax.set_yticklabels([_short(m) for m in PRIMARY_METRICS], fontsize=9)
    for i in range(pearson_matrix.shape[0]):
        for j in range(pearson_matrix.shape[1]):
            v = pearson_matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Pearson r", shrink=0.8)
    ax.set_title("Inter-Metric Correlation (Pearson)", fontsize=13)
    _save(fig, "correlation_heatmap_masef_internal")

    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(TABLES / "correlation_table.csv", index=False)

    SUMMARY["correlation"] = {
        "n_comparisons": len(corr_rows),
        "top_pb": corr_df[corr_df["type"] == "point_biserial"].reindex(
            corr_df[corr_df["type"] == "point_biserial"]["r"].abs().nlargest(5).index
        )[["var_a", "var_b", "r", "p"]].to_dict("records"),
        "max_internal_r": float(corr_df[corr_df["type"] == "pearson"]["r"].abs().max())
        if len(corr_df[corr_df["type"] == "pearson"]) > 0 else None,
    }
    print(f"  {len(corr_rows)} correlation pairs computed")
    return corr_df


# ─── Analysis 5 ──────────────────────────────────────────────────────────────

def analysis_5_informativeness(disc_df, dist_df, corr_df):
    print("Analysis 5: Metric informativeness")
    rows = []

    for m in PRIMARY_METRICS:
        sub = disc_df[(disc_df["metric"] == m) & disc_df["cohens_d"].notna()]
        mean_abs_d = sub["cohens_d"].abs().mean() if len(sub) > 0 else 0

        cv_row = dist_df[dist_df["metric"] == m]
        cv = float(cv_row["cv"].iloc[0]) if len(cv_row) > 0 and cv_row["cv"].iloc[0] is not None else None

        pb_sub = corr_df[(corr_df["type"] == "point_biserial") & (corr_df["var_b"] == m)]
        top_codes = pb_sub.reindex(pb_sub["r"].abs().nlargest(3).index)["var_a"].tolist() if len(pb_sub) > 0 else []

        rows.append({
            "metric": m,
            "mean_abs_d": round(mean_abs_d, 4),
            "cv": round(cv, 4) if cv is not None else None,
            "top_codes": "|".join(top_codes),
        })

    info_df = pd.DataFrame(rows).sort_values("mean_abs_d", ascending=False)
    info_df.to_csv(TABLES / "metric_informativeness.csv", index=False)

    # Bar chart: mean |d|
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(info_df["metric"].apply(_short), info_df["mean_abs_d"], color=COLORS["absent"], edgecolor="white")
    ax.set_xlabel("Mean |Cohen's d|")
    ax.set_title("Metric Informativeness: Mean Discriminative Power Across MAST Codes", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(info_df["mean_abs_d"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    _save(fig, "metric_informativeness_rank")

    # Bar chart: CV
    fig, ax = plt.subplots(figsize=(8, 5))
    cv_vals = info_df["cv"].fillna(0)
    ax.barh(info_df["metric"].apply(_short), cv_vals, color=COLORS["accent"], edgecolor="white")
    ax.set_xlabel("Coefficient of Variation (σ/μ)")
    ax.set_title("Metric Variance Comparison", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(cv_vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    _save(fig, "metric_variance_comparison")

    SUMMARY["informativeness"] = info_df.to_dict("records")
    print(f"  Ranked {len(rows)} metrics")
    return info_df


# ─── Analysis 6 ──────────────────────────────────────────────────────────────

def analysis_6_case_studies(df_trace, df_agent):
    print("Analysis 6: Case studies")
    cases = []

    # Case 1: Same MAST labels, largest metric profile difference
    best_pair = None
    best_sum_diff = 0
    for label_set, group in df_trace.groupby("mast_label_set"):
        if len(group) < 2:
            continue
        for i, j in combinations(group.index, 2):
            r1, r2 = group.loc[i], group.loc[j]
            total = 0
            for m in PRIMARY_METRICS:
                v1, v2 = r1[m], r2[m]
                if pd.notna(v1) and pd.notna(v2):
                    total += abs(v1 - v2)
            if total > best_sum_diff:
                best_sum_diff = total
                best_pair = (r1, r2, label_set)

    if best_pair:
        r1, r2, ls = best_pair
        cases.append({
            "case": "same_labels_different_profiles",
            "trace_ids": f"{r1['trace_id']} vs {r2['trace_id']}",
            "mast_label_set": ls,
            "sum_metric_diff": round(best_sum_diff, 4),
        })

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(PRIMARY_METRICS))
        w = 0.35
        v1 = [r1[m] if pd.notna(r1[m]) else 0 for m in PRIMARY_METRICS]
        v2 = [r2[m] if pd.notna(r2[m]) else 0 for m in PRIMARY_METRICS]
        ax.bar(x - w / 2, v1, w, label=r1["trace_id"], color=COLORS["absent"])
        ax.bar(x + w / 2, v2, w, label=r2["trace_id"], color=COLORS["present"])
        ax.set_xticks(x)
        ax.set_xticklabels([_short(m) for m in PRIMARY_METRICS], fontsize=9, rotation=30, ha="right")
        ax.set_title(f"Case 1: Same MAST Labels ({ls}), Different Metric Profiles", fontsize=11)
        ax.set_ylabel("Score")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "case_study_1")

    # Case 2: Metric disagreement — largest gap between any two primary metrics
    df_trace["_metric_range"] = df_trace[PRIMARY_METRICS].apply(
        lambda r: r.dropna().max() - r.dropna().min() if r.dropna().shape[0] >= 2 else 0, axis=1
    )
    idx2 = df_trace["_metric_range"].idxmax()
    row2 = df_trace.loc[idx2]
    cases.append({
        "case": "metric_disagreement",
        "trace_ids": row2["trace_id"],
        "mast_label_set": row2["mast_label_set"],
        "metric_range": round(row2["_metric_range"], 4),
    })

    fig, ax = plt.subplots(figsize=(8, 5))
    vals = [row2[m] if pd.notna(row2[m]) else 0 for m in PRIMARY_METRICS]
    colors = [COLORS["present"] if v == min(v2 for v2 in vals if v2 > 0) or v == max(vals) else COLORS["absent"] for v in vals]
    ax.bar(range(len(PRIMARY_METRICS)), vals, color=colors, edgecolor="white")
    ax.set_xticks(range(len(PRIMARY_METRICS)))
    ax.set_xticklabels([_short(m) for m in PRIMARY_METRICS], fontsize=9, rotation=30, ha="right")
    ax.set_title(f"Case 2: Metric Disagreement ({row2['trace_id']})", fontsize=11)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "case_study_2")
    df_trace.drop(columns=["_metric_range"], inplace=True)

    # Case 3: Strong metrics + multiple MAST failures
    multi_mast = df_trace[df_trace["mast_label_count"] >= 3].copy()
    if len(multi_mast) > 0:
        multi_mast["_mean_primary"] = multi_mast[PRIMARY_METRICS].mean(axis=1)
        idx3 = multi_mast["_mean_primary"].idxmax()
        row3 = multi_mast.loc[idx3]
        cases.append({
            "case": "strong_metrics_mast_failure",
            "trace_ids": row3["trace_id"],
            "mast_label_set": row3["mast_label_set"],
            "mean_primary": round(row3["_mean_primary"], 4),
            "mast_label_count": int(row3["mast_label_count"]),
        })

        fig, ax = plt.subplots(figsize=(8, 5))
        vals = [row3[m] if pd.notna(row3[m]) else 0 for m in PRIMARY_METRICS]
        ax.bar(range(len(PRIMARY_METRICS)), vals, color=COLORS["accent"], edgecolor="white")
        ax.set_xticks(range(len(PRIMARY_METRICS)))
        ax.set_xticklabels([_short(m) for m in PRIMARY_METRICS], fontsize=9, rotation=30, ha="right")
        ax.set_title(f"Case 3: Strong Metrics + {int(row3['mast_label_count'])} MAST Failures ({row3['trace_id']})", fontsize=11)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "case_study_3")

    # Load fact tables for case study traces
    case_traces = set()
    for c in cases:
        for tid in c["trace_ids"].split(" vs "):
            case_traces.add(tid.strip())

    fact_summaries = {}
    for tid in case_traces:
        fact_path = SCORED_DIR / tid / "fact_table.json"
        if fact_path.exists():
            ft = json.loads(fact_path.read_text())
            summary = ft.get("summary", {})
            fact_summaries[tid] = {
                "total_facts": summary.get("final_count", summary.get("total_facts", 0)),
                "agent_facts": summary.get("agent_facts_count", 0),
                "tool_facts": summary.get("tool_facts_count", 0),
            }

    cases_df = pd.DataFrame(cases)
    cases_df.to_csv(TABLES / "case_studies.csv", index=False)

    SUMMARY["case_studies"] = {"cases": cases, "fact_summaries": fact_summaries}
    print(f"  {len(cases)} case studies selected")
    return cases


# ─── Supplementary tables ────────────────────────────────────────────────────

def supplementary_tables(df_trace, df_agent):
    print("Supplementary tables")
    all_metrics = PRIMARY_METRICS + COMPOSITE_METRICS

    # By MAST code
    rows = []
    for mc, mast_col in zip(MAST_CODES, MAST_COLS):
        if mast_col not in df_trace.columns:
            continue
        sub = df_trace[df_trace[mast_col] == 1]
        row = {"mast_code": mc, "n_traces": len(sub)}
        for m in all_metrics:
            row[f"mean_{m}"] = round(sub[m].mean(), 4) if len(sub) > 0 else None
        rows.append(row)
    pd.DataFrame(rows).to_csv(TABLES / "summary_by_mast_code.csv", index=False)

    # By agent
    agent_cols = ["agent_reasoning_score", "consistency", "compliance",
                  "conclusion_groundedness", "alignment", "non_contradiction"]
    available = [c for c in agent_cols if c in df_agent.columns]
    agent_summary = df_agent.groupby("agent_name")[available].mean().round(4)
    agent_summary.to_csv(TABLES / "summary_by_agent.csv")

    # By score band
    bins = [0, 0.25, 0.5, 0.75, 1.0]
    labels_band = ["0.00-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00"]
    df_trace["score_band"] = pd.cut(df_trace["mas_combined_score"], bins=bins, labels=labels_band, include_lowest=True)
    band_rows = []
    for band in labels_band:
        sub = df_trace[df_trace["score_band"] == band]
        row = {"score_band": band, "count": len(sub)}
        for m in PRIMARY_METRICS:
            row[f"mean_{m}"] = round(sub[m].mean(), 4) if len(sub) > 0 else None
        row["mean_mast_label_count"] = round(sub["mast_label_count"].mean(), 2) if len(sub) > 0 else None
        band_rows.append(row)
    pd.DataFrame(band_rows).to_csv(TABLES / "summary_by_score_band.csv", index=False)
    df_trace.drop(columns=["score_band"], inplace=True)

    print("  Saved summary_by_mast_code, summary_by_agent, summary_by_score_band")


# ─── Summary generation ─────────────────────────────────────────────────────

def write_summary(df_trace):
    print("Writing summary.md")
    lines = ["# MASEF vs MAST — Experiment Results Summary\n"]

    # 1. Dataset overview
    n = len(df_trace)
    lines.append(f"## 1. Dataset Overview\n")
    lines.append(f"- **Traces processed:** {n}")
    mast_dist = df_trace["mast_label_set"].value_counts().head(5)
    lines.append(f"- **Top 5 MAST label sets:**")
    for ls, cnt in mast_dist.items():
        lines.append(f"  - `{ls}`: {cnt} traces")
    lines.append("")

    # 2. Distributions
    lines.append("## 2. Score Distributions\n")
    if "distributions" in SUMMARY:
        for d in SUMMARY["distributions"]:
            m = d["metric"]
            lines.append(
                f"- **{_short(m).replace(chr(10), ' ')}**: "
                f"mean={d['mean']:.4f} ± {d['std']:.4f}, "
                f"range=[{d['min']:.4f}, {d['max']:.4f}], "
                f"CV={d.get('cv', 'N/A')}"
            )
    lines.append("")

    # 3. Discrimination
    lines.append("## 3. Discrimination Results\n")
    if "discrimination" in SUMMARY:
        disc = SUMMARY["discrimination"]
        lines.append(f"- **Total comparisons:** {disc['total_comparisons']}")
        lines.append(f"- **Significant (p<0.05):** {disc['significant_count']}")
        lines.append(f"- **Same-label trace pairs found:** {disc['n_pairs_same_label']}")
        if disc["top_effects"]:
            lines.append("- **Top 5 effect sizes (Cohen's d):**")
            for e in disc["top_effects"]:
                lines.append(f"  - MAST {e['mast_code']} × {_short(e['metric']).replace(chr(10), ' ')}: "
                           f"d={e['cohens_d']:.3f}, p={e['p_value']:.4f}")
    lines.append("")

    # 4. Localization
    lines.append("## 4. Localization Results\n")
    if "localization" in SUMMARY:
        loc = SUMMARY["localization"]
        lines.append("- **Weakest agent frequency:**")
        for agent, cnt in loc["weakest_agent"].items():
            pct = cnt / n * 100
            lines.append(f"  - {agent}: {cnt} traces ({pct:.1f}%)")
        lines.append("- **Weakest component frequency:**")
        for comp, cnt in loc["weakest_component"].items():
            pct = cnt / n * 100
            lines.append(f"  - {comp}: {cnt} traces ({pct:.1f}%)")
    lines.append("")

    # 5. Correlation
    lines.append("## 5. Correlation Results\n")
    if "correlation" in SUMMARY:
        corr = SUMMARY["correlation"]
        lines.append(f"- **Total correlation pairs:** {corr['n_comparisons']}")
        if corr.get("max_internal_r") is not None:
            lines.append(f"- **Max inter-metric |r|:** {corr['max_internal_r']:.3f}")
        if corr.get("top_pb"):
            lines.append("- **Top 5 point-biserial correlations (|r|):**")
            for c in corr["top_pb"]:
                lines.append(f"  - MAST {c['var_a']} × {_short(c['var_b']).replace(chr(10), ' ')}: "
                           f"r={c['r']:.3f}, p={c['p']:.4f}")
    lines.append("")

    # 6. Informativeness
    lines.append("## 6. Metric Informativeness Ranking\n")
    if "informativeness" in SUMMARY:
        lines.append("| Rank | Metric | Mean |d| | CV | Top MAST Codes |")
        lines.append("|------|--------|---------|-----|----------------|")
        for i, d in enumerate(SUMMARY["informativeness"], 1):
            lines.append(
                f"| {i} | {_short(d['metric']).replace(chr(10), ' ')} | "
                f"{d['mean_abs_d']:.3f} | {d.get('cv', 'N/A')} | {d.get('top_codes', '')} |"
            )
    lines.append("")

    # 7. Case studies
    lines.append("## 7. Case Studies\n")
    if "case_studies" in SUMMARY:
        for c in SUMMARY["case_studies"]["cases"]:
            lines.append(f"### {c['case'].replace('_', ' ').title()}")
            lines.append(f"- **Traces:** {c['trace_ids']}")
            lines.append(f"- **MAST labels:** `{c['mast_label_set']}`")
            for k, v in c.items():
                if k not in ("case", "trace_ids", "mast_label_set"):
                    lines.append(f"- **{k}:** {v}")
            # Fact summaries
            for tid in c["trace_ids"].split(" vs "):
                tid = tid.strip()
                fs = SUMMARY["case_studies"]["fact_summaries"].get(tid)
                if fs:
                    lines.append(f"- **{tid} facts:** {fs['total_facts']} total "
                               f"({fs['agent_facts']} agent, {fs['tool_facts']} tool)")
            lines.append("")

    # 8. Caveats
    lines.append("## 8. Caveats\n")
    if "distributions" in SUMMARY:
        low_cv = [d for d in SUMMARY["distributions"] if d.get("cv") is not None and d["cv"] < 0.05]
        if low_cv:
            lines.append("- **Low variance metrics (CV < 0.05):**")
            for d in low_cv:
                lines.append(f"  - {_short(d['metric']).replace(chr(10), ' ')}: CV={d['cv']}")
        else:
            lines.append("- All metrics show meaningful variance (CV ≥ 0.05).")

    skipped_codes = []
    for mc, mast_col in zip(MAST_CODES, MAST_COLS):
        if mast_col in df_trace.columns:
            n1 = (df_trace[mast_col] == 1).sum()
            if n1 < 3:
                skipped_codes.append(f"{mc} (n={n1})")
    if skipped_codes:
        lines.append(f"- **MAST codes with <3 traces (excluded from effect size):** {', '.join(skipped_codes)}")

    skipped_traces = 100 - n
    if skipped_traces > 0:
        lines.append(f"- **{skipped_traces} traces** were not available during this analysis run.")
    else:
        lines.append("- **All 100 traces** were successfully processed.")
    lines.append("- **No ground truth correctness** is available — all analyses are reference-free.")
    lines.append("")

    summary_path = ANALYSIS / "summary.md"
    summary_path.write_text("\n".join(lines))
    print(f"  Saved {summary_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    df_trace = pd.read_csv(TABLES / "trace_level.csv")
    df_agent = pd.read_csv(TABLES / "agent_level.csv")
    print(f"Loaded {len(df_trace)} traces, {len(df_agent)} agent rows\n")

    dist_df = analysis_1_distributions(df_trace)
    print()
    disc_df = analysis_2_discrimination(df_trace)
    print()
    analysis_3_localization(df_trace, df_agent)
    print()
    corr_df = analysis_4_correlation(df_trace)
    print()
    analysis_5_informativeness(disc_df, dist_df, corr_df)
    print()
    analysis_6_case_studies(df_trace, df_agent)
    print()
    supplementary_tables(df_trace, df_agent)
    print()
    write_summary(df_trace)
    print("\nDone. All outputs in analysis/plots/ and analysis/tables/")


if __name__ == "__main__":
    main()
