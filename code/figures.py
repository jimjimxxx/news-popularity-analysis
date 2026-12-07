# -*- coding: utf-8 -*-
"""
資料概述用的敘述統計圖表
執行：python code/figures.py
輸出：output_v2/figures_ppt/*.png、output_v2/ppt_desc.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output_v2"
FIG = OUT / "figures_ppt"
FIG.mkdir(parents=True, exist_ok=True)

POP_CUT = 1400
# 配色
BAR, BOX, MED, WHISK, ORANGE = "#1F3B63", "#BFD0E6", "#E07B24", "#1F3B63", "#E07B24"
INK, GRID = "#1F2733", "#E3E8EF"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei"], "axes.unicode_minus": False,
    "font.size": 8.5, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.7, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9AA5B4",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": BAR,
    "savefig.dpi": 300,
})
PAIR = (3.84, 2.74)  # 與模板左右兩張圖的實際顯示尺寸相同，圖內字級即投影片字級

# ---------- 清理（與 analysis.py 相同的排除條件） ----------
df = pd.read_csv(ROOT / "data" / "OnlineNewsPopularity.csv")
df.columns = df.columns.str.strip()
df = df[df.n_tokens_content > 0]
df = df[df.n_unique_tokens <= 1].copy()
N = len(df)
CH_MAP = {"lifestyle": "生活", "entertainment": "娛樂", "bus": "商業",
          "socmed": "社群媒體", "tech": "科技", "world": "國際"}
df["channel"] = "其他"
for k, v in CH_MAP.items():
    df.loc[df[f"data_channel_is_{k}"] == 1, "channel"] = v
WD_MAP = {"monday": "週一", "tuesday": "週二", "wednesday": "週三", "thursday": "週四",
          "friday": "週五", "saturday": "週六", "sunday": "週日"}
for k, v in WD_MAP.items():
    df.loc[df[f"weekday_is_{k}"] == 1, "weekday"] = v
df["weekend"] = df.is_weekend.astype(int)
df["popular"] = (df.shares >= POP_CUT).astype(int)
df["ln_shares"] = np.log(df.shares)
for c, s in (("ln_content", "n_tokens_content"), ("ln_imgs", "num_imgs"), ("ln_videos", "num_videos"),
             ("ln_hrefs", "num_hrefs"), ("ln_self_hrefs", "num_self_hrefs")):
    df[c] = np.log1p(df[s])

D = {"N": N}


def five(s):
    """盒形圖摘要：Min、Q1、Median、Q3、Q1-1.5IQR、Q3+1.5IQR、Max、Mean"""
    q1, med, q3 = s.quantile(.25), s.median(), s.quantile(.75)
    iqr = q3 - q1
    return {"min": float(s.min()), "q1": float(q1), "median": float(med), "q3": float(q3),
            "lo": float(q1 - 1.5 * iqr), "hi": float(q3 + 1.5 * iqr),
            "max": float(s.max()), "mean": float(s.mean()), "n": int(len(s)), "skew": float(s.skew())}


def comma(x, _=None):
    return f"{x:,.0f}"


def style_box(ax):
    ax.tick_params(length=2.5, width=0.6)


def style_hist(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)
    ax.yaxis.set_major_formatter(FuncFormatter(comma))


def draw_box(ax, data, title, ylabel, log=False, labels=None, fliers=True):
    data = data if isinstance(data, list) else [data]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=fliers,
                    medianprops=dict(color=MED, lw=2.0),
                    boxprops=dict(facecolor=BOX, edgecolor=WHISK, lw=0.7),
                    whiskerprops=dict(color=WHISK, lw=0.8),
                    capprops=dict(color=WHISK, lw=0.8),
                    flierprops=dict(marker="o", ms=1.6, mec="#7D8FA9", mfc="none", mew=0.35))
    if log:
        ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(comma))
    ax.set_title(title, pad=5)
    ax.set_ylabel(ylabel)
    if labels:
        ax.set_xticks(range(1, len(labels) + 1), labels)
    else:
        ax.set_xticks([])
    style_box(ax)
    return bp


def save(fig, name):
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def pair(x, name, label, unit, log=False, cap=None, bins=40):
    """資料概述：左盒形圖、右直方圖（log=True 時以對數刻度呈現，單位仍是原始次數）"""
    fig, ax = plt.subplots(figsize=PAIR)
    draw_box(ax, x, f"{label}盒形圖" + ("（對數刻度）" if log else ""), f"{label}（{unit}）", log=log)
    save(fig, f"{name}_box")
    fig, ax = plt.subplots(figsize=PAIR)
    if log:
        ax.hist(x, bins=np.geomspace(max(x.min(), 1), x.max(), bins), color=BAR, edgecolor="white", linewidth=0.25)
        ax.set_xscale("log")
        ticks = [10 ** k for k in range(7) if x.min() * 0.5 <= 10 ** k <= x.max() * 2]
        ax.set_xticks(ticks[::2] if len(ticks) > 4 else ticks)
        ax.minorticks_off()
        ax.xaxis.set_major_formatter(FuncFormatter(comma))
        ax.set_title(f"{label}直方圖（對數刻度）", pad=5)
        ax.set_xlabel(f"{label}（{unit}）")
    else:
        y = x.clip(upper=cap) if cap else x
        ax.hist(y, bins=bins, color=BAR, edgecolor="white", linewidth=0.25)
        ax.set_title(f"{label}直方圖", pad=5)
        over = int((x > cap).sum()) if cap else 0
        ax.set_xlabel(f"{label}（{unit}）" + (f"；超過 {cap:,} 的 {over:,} 篇併入最右欄" if cap else ""))
        ax.xaxis.set_major_formatter(FuncFormatter(comma))
        ax.locator_params(axis="x", nbins=6)
        if cap:
            D[f"{name}_over"] = over
    ax.set_ylabel("文章數（篇）")
    style_hist(ax)
    save(fig, f"{name}_hist")
    D[name] = five(x)


def rate_bar(g, order, name, title, xlabel, size=PAIR, top=90, hl=()):
    rate = g.popular.mean().reindex(order) * 100
    cnt = g.popular.size().reindex(order)
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(len(order))
    ax.bar(x, rate, width=0.62, color=[ORANGE if o in hl else BAR for o in order])
    for i, r in enumerate(rate):
        ax.text(i, r + 1.2, f"{r:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{o}\n(n={cnt[o]:,})" for o in order])
    ax.set_ylim(0, top)
    ax.set_ylabel("熱門比例（%）")
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=5)
    style_hist(ax)
    save(fig, name)


# ---------- 子議題一：週末 ----------
pair(df.shares, "shares_raw", "分享數", "次", cap=20000)
pair(df.shares, "shares_log", "分享數", "次", log=True)
pair(df.loc[df.weekend == 1, "shares"], "shares_weekend", "週末分享數", "次", log=True)
pair(df.loc[df.weekend == 0, "shares"], "shares_weekday", "平日分享數", "次", log=True)
D["ln_shares"] = five(df.ln_shares)
WD = list(WD_MAP.values())
rate_bar(df.groupby("weekday"), WD, "rate_weekday", "各發文星期的熱門比例", "發文星期", size=(6.6, 3.15), hl=("週六", "週日"))
ct = pd.crosstab(df.weekend, df.popular)
D["q1_table"] = {"weekend_pop": int(ct.loc[1, 1]), "weekend_non": int(ct.loc[1, 0]),
                 "weekday_pop": int(ct.loc[0, 1]), "weekday_non": int(ct.loc[0, 0])}
D["n_popular"] = int(df.popular.sum())
df["_wk"] = df.weekend.map({1: "週末", 0: "平日"})
rate_bar(df.groupby("_wk"), ["週末", "平日"], "rate_weekend", "週末與平日的熱門比例", "發文時間", size=(3.3, 2.5), hl=("週末",))
D["by_weekday"] = {w: {"n": int((df.weekday == w).sum()), "rate": float(df.loc[df.weekday == w, "popular"].mean())} for w in WD}
wk_ch = df.groupby("channel").weekend.mean()
D["weekend_share_by_channel"] = {k: float(v) for k, v in wk_ch.items()}

# ---------- 子議題二：頻道 ----------
order = df.groupby("channel").shares.median().sort_values(ascending=False, kind="stable").index.tolist()
fig, ax = plt.subplots(figsize=(6.6, 3.3))
draw_box(ax, [df.loc[df.channel == c, "shares"] for c in order], "各頻道分享數盒形圖（對數刻度）", "分享數（次）", log=True,
         labels=[f"{c}\n(n={(df.channel == c).sum():,})" for c in order])
ax.set_xlabel("頻道（依中位數由高到低排列）")
save(fig, "channel_box")
D["channel_order"] = order
D["by_channel"] = {c: five(df.loc[df.channel == c, "shares"]) for c in order}
ct2 = pd.crosstab(df.channel, df.popular)
for c in order:
    D["by_channel"][c].update(pop=int(ct2.loc[c, 1]), non=int(ct2.loc[c, 0]), rate=float(ct2.loc[c, 1] / ct2.loc[c].sum()))
rate_bar(df.groupby("channel"), order, "rate_channel", "各頻道的熱門比例", "頻道", size=(4.75, 2.9))

# ---------- 子議題三：預測熱門 ----------
fig, ax = plt.subplots(figsize=(3.84, 3.0))
vals = [D["n_popular"], N - D["n_popular"]]
ax.bar([0, 1], vals, width=0.58, color=[ORANGE, BAR])
for i, v in enumerate(vals):
    ax.text(i, v + 300, f"{v:,}\n({v / N * 100:.1f}%)", ha="center", fontsize=8)
ax.set_xticks([0, 1], ["熱門（≧1,400 次）", "非熱門（<1,400 次）"])
ax.set_ylim(0, 25000); ax.set_ylabel("文章數（篇）"); ax.set_title("熱門與非熱門文章數", pad=5)
style_hist(ax)
save(fig, "popular_bar")
D["pop_compare"] = {}
for k in ["num_hrefs", "num_imgs", "num_videos", "n_tokens_content", "global_subjectivity", "global_sentiment_polarity"]:
    D["pop_compare"][k] = {"pop": five(df.loc[df.popular == 1, k]), "non": five(df.loc[df.popular == 0, k])}

# ---------- 子議題四：PCA ----------
P = {"n_tokens_title": "標題字數", "ln_content": "內文字數(ln)", "n_unique_tokens": "不重複字比例",
     "n_non_stop_unique_tokens": "不重複非停用字比例", "ln_hrefs": "連結數(ln)", "ln_self_hrefs": "站內連結數(ln)",
     "ln_imgs": "圖片數(ln)", "ln_videos": "影片數(ln)", "average_token_length": "平均字長", "num_keywords": "關鍵字數",
     "global_subjectivity": "內文主觀性", "global_sentiment_polarity": "內文情緒極性",
     "global_rate_positive_words": "正面字比率", "global_rate_negative_words": "負面字比率",
     "rate_positive_words": "非中性字中正面比例", "rate_negative_words": "非中性字中負面比例",
     "avg_positive_polarity": "正面字平均極性", "min_positive_polarity": "正面字最小極性",
     "max_positive_polarity": "正面字最大極性", "avg_negative_polarity": "負面字平均極性",
     "min_negative_polarity": "負面字最小極性", "max_negative_polarity": "負面字最大極性",
     "title_subjectivity": "標題主觀性", "title_sentiment_polarity": "標題情緒極性",
     "abs_title_subjectivity": "標題主觀性距中性", "abs_title_sentiment_polarity": "標題情緒強度"}
cm = matplotlib.colors.LinearSegmentedColormap.from_list("bo", [ORANGE, "#ffffff", BAR])
R5 = df[list(P)].corr().values
fig, ax = plt.subplots(figsize=(5.1, 4.1))
im = ax.imshow(R5, cmap=cm, vmin=-1, vmax=1, aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(P)), list(P.values()), rotation=90, fontsize=5.4)
ax.set_yticks(range(len(P)), list(P.values()), fontsize=5.4)
ax.tick_params(length=0)
ax.set_title("26 個內容特徵之相關矩陣", pad=4, fontsize=9.5)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6.5, length=2)
save(fig, "corr_q5")
iu = np.triu_indices(len(P), 1)
D["corr_q5"] = {"n_vars": len(P), "n_pairs": int(len(iu[0])),
                "n_ge_05": int((np.abs(R5[iu]) >= .5).sum()), "n_ge_07": int((np.abs(R5[iu]) >= .7).sum())}
names = list(P.values())
top = np.argsort(-np.abs(R5[iu]))[:3]
D["corr_q5"]["top"] = [{"a": names[iu[0][t]], "b": names[iu[1][t]], "r": float(R5[iu][t])} for t in top]

(OUT / "ppt_desc.json").write_text(json.dumps(D, ensure_ascii=False, indent=1), encoding="utf-8")
print("done", N, "figures:", len(list(FIG.glob("*.png"))))
