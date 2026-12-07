# -*- coding: utf-8 -*-
"""
線上新聞分享數之影響因素分析：主分析程式
資料：UCI Online News Popularity (Fernandes et al., 2015)
執行：python code/analysis.py            → 圖表存到 output_v2/figures
      python code/analysis.py --slides   → 簡報版圖表存到 output_v2/figures_slides
輸出：output_v2/results.json、output_v2/tables/*.csv、圖表 png
（結果檔中的 q1、q2、q4、q5 依序對應第一到第四子議題）
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.diagnostic import lilliefors
from statsmodels.stats.outliers_influence import variance_inflation_factor
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "OnlineNewsPopularity.csv"
OUT = ROOT / "output_v2"
SLIDE = "--slides" in sys.argv  # 簡報版：依投影片實際顯示尺寸出圖（圖內字級 ≥ 24px）
FIG = OUT / ("figures_slides" if SLIDE else "figures")
TAB = OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
POP_CUT = 1400  # 熱門門檻：分享數的樣本中位數

# ---------- 圖表樣式 ----------
BLUE, ORANGE, INK, MUTED, GRID = "#1F3B63", "#E07B24", "#1F2733", "#6B7585", "#E3E8EF"
LIGHT_BLUE = "#BFD0E6"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei"],
    "axes.unicode_minus": False,
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.edgecolor": "#9AA5B4", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
if SLIDE:
    plt.rcParams.update({"font.size": 19, "axes.titlesize": 19, "axes.labelsize": 19,
                         "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18})
FIGSIZE = (8.6, 6.2) if SLIDE else (7.2, 5.2)


def FS(x):
    """圖內文字字級：簡報版放大"""
    return max(18, round(x * 1.4)) if SLIDE else x


def SZ(report, slide):
    """圖尺寸：書面報告版 / 簡報版"""
    return slide if SLIDE else report


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def note(ax, text, offset=50):
    if SLIDE:  # 簡報版的樣本數與註解改放在投影片頁尾
        return
    ax.annotate(text, xy=(1.0, 0), xycoords="axes fraction", xytext=(0, -offset),
                textcoords="offset points", ha="right", va="top", fontsize=FS(11), color=MUTED)


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def fmt_p(p):
    return "< .001" if p < .001 else f"= {p:.3f}".replace("0.", ".", 1)


R = {}  # 所有關鍵數字，供報告與核對使用

# =====================================================================
# 1. 讀取與檢查
# =====================================================================
raw = pd.read_csv(DATA)
raw.columns = raw.columns.str.strip()
R["raw"] = {
    "n_rows": int(raw.shape[0]), "n_cols": int(raw.shape[1]),
    "n_missing": int(raw.isna().sum().sum()),
    "n_duplicated_rows": int(raw.duplicated().sum()),
    "n_duplicated_url": int(raw.url.duplicated().sum()),
    "dtypes": raw.dtypes.astype(str).value_counts().to_dict(),
    "date_min": raw.url.str.extract(r"/(\d{4}/\d{2}/\d{2})/")[0].min(),
    "date_max": raw.url.str.extract(r"/(\d{4}/\d{2}/\d{2})/")[0].max(),
    "n_zero_content": int((raw.n_tokens_content == 0).sum()),
    "n_unique_tokens_gt1": int((raw.n_unique_tokens > 1).sum()),
    "kw_min_min_neg1": int((raw.kw_min_min == -1).sum()),
    "kw_avg_min_neg1": int((raw.kw_avg_min == -1).sum()),
    "kw_min_max_zero": int((raw.kw_min_max == 0).sum()),
    "shares_raw_median": float(raw.shares.median()),
}
zero = raw.n_tokens_content == 0
R["raw"]["zero_content_all_text_zero"] = bool(
    (raw.loc[zero, ["global_subjectivity", "rate_positive_words", "rate_negative_words",
                    "n_unique_tokens"]] == 0).all(axis=1).all())
R["raw"]["zero_content_median_hrefs"] = float(raw.loc[zero, "num_hrefs"].median())
R["raw"]["zero_content_median_videos"] = float(raw.loc[zero, "num_videos"].median())

# =====================================================================
# 2. 資料清理（每一步記錄剩餘筆數）
# =====================================================================
log = [{"步驟": "0. 原始資料", "排除筆數": 0, "剩餘筆數": len(raw),
        "理由": "UCI 原始檔 OnlineNewsPopularity.csv"}]
df = raw.copy()
n0 = len(df)
df = df.drop_duplicates()
log.append({"步驟": "1. 重複列與缺值檢查", "排除筆數": n0 - len(df), "剩餘筆數": len(df),
            "理由": "無完全重複列、無缺值、URL 皆唯一"})
n0 = len(df)
df = df[df.n_tokens_content > 0]
log.append({"步驟": "2. 排除內文字數為 0", "排除筆數": n0 - len(df), "剩餘筆數": len(df),
            "理由": "所有文字與情緒特徵同時為 0、連結數為 0，判斷為內文擷取失敗"})
n0 = len(df)
df = df[df.n_unique_tokens <= 1]
log.append({"步驟": "3. 排除比例欄位超出範圍", "排除筆數": n0 - len(df), "剩餘筆數": len(df),
            "理由": "不重複字比例 = 701（應介於 0–1），為資料錯誤"})
log.append({"步驟": "4. 分享數極端值", "排除筆數": 0, "剩餘筆數": len(df),
            "理由": "不刪除；改以 ln(分享數) 分析，降低極端值影響"})
log.append({"步驟": "5. 欄位排除", "排除筆數": 0, "剩餘筆數": len(df),
            "理由": "url、timedelta 非預測變數；kw_*（大量 -1/0 代碼、可能洩漏）與 self_reference_*（於資料擷取日量測）不納入模型"})
pd.DataFrame(log).to_csv(TAB / "t01_cleaning_log.csv", index=False, encoding="utf-8-sig")
R["cleaning"] = log
N = len(df)
R["n_clean"] = N
# 研究限制：發文到擷取的時間差（新文章分享數可能尚未累積完）
new_ = df.timedelta <= 120
R["timedelta_check"] = {"min": float(df.timedelta.min()), "max": float(df.timedelta.max()),
                        "n_le120": int(new_.sum()), "median_le120": float(df.loc[new_, "shares"].median()),
                        "n_gt120": int((~new_).sum()), "median_gt120": float(df.loc[~new_, "shares"].median())}

# 衍生變數
CH_MAP = {"lifestyle": "生活", "entertainment": "娛樂", "bus": "商業",
          "socmed": "社群媒體", "tech": "科技", "world": "國際"}
ch_cols = [f"data_channel_is_{k}" for k in CH_MAP]
df["channel"] = "其他"
for k, v in CH_MAP.items():
    df.loc[df[f"data_channel_is_{k}"] == 1, "channel"] = v
assert (df[ch_cols].sum(axis=1) <= 1).all()
WD_MAP = {"monday": "週一", "tuesday": "週二", "wednesday": "週三", "thursday": "週四",
          "friday": "週五", "saturday": "週六", "sunday": "週日"}
for k, v in WD_MAP.items():
    df.loc[df[f"weekday_is_{k}"] == 1, "weekday"] = v
assert df.weekday.notna().all()
df["weekend"] = df.is_weekend.astype(int)
df["ln_shares"] = np.log(df.shares)
df["popular"] = (df.shares >= POP_CUT).astype(int)
df["ln_content"] = np.log1p(df.n_tokens_content)
df["ln_imgs"] = np.log1p(df.num_imgs)
df["ln_videos"] = np.log1p(df.num_videos)
df["ln_hrefs"] = np.log1p(df.num_hrefs)
df["ln_self_hrefs"] = np.log1p(df.num_self_hrefs)

# =====================================================================
# 3. 敘述統計
# =====================================================================
NUM_VARS = {
    "shares": ("分享數", "次"),
    "n_tokens_title": ("標題字數", "字"),
    "n_tokens_content": ("內文字數", "字"),
    "num_imgs": ("圖片數", "張"),
    "num_videos": ("影片數", "部"),
    "num_hrefs": ("連結數", "個"),
    "num_self_hrefs": ("站內連結數", "個"),
    "average_token_length": ("平均字長", "字元"),
    "global_subjectivity": ("內文主觀性", "0–1"),
    "global_sentiment_polarity": ("內文情緒極性", "−1–1"),
    "title_subjectivity": ("標題主觀性", "0–1"),
    "title_sentiment_polarity": ("標題情緒極性", "−1–1"),
}
rows = []
for c, (name, unit) in NUM_VARS.items():
    s = df[c]
    rows.append({"變數": name, "單位": unit, "平均數": s.mean(), "標準差": s.std(),
                 "最小值": s.min(), "Q1": s.quantile(.25), "中位數": s.median(),
                 "Q3": s.quantile(.75), "最大值": s.max(), "偏態": s.skew()})
desc = pd.DataFrame(rows)
desc.to_csv(TAB / "t02_numeric_desc.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
R["desc_numeric"] = desc.set_index("變數").round(4).to_dict(orient="index")
R["ln_shares_skew"] = float(df.ln_shares.skew())
R["shares_pct"] = {f"p{int(q*100)}": float(df.shares.quantile(q)) for q in (.1, .25, .5, .75, .9, .99)}

def freq(col, order):
    t = df[col].value_counts().reindex(order)
    return pd.DataFrame({"類別": order, "次數": t.values, "百分比": (t / N * 100).values})

CH_ORDER = ["國際", "科技", "娛樂", "商業", "其他", "社群媒體", "生活"]
WD_ORDER = list(WD_MAP.values())
f_ch = freq("channel", CH_ORDER); f_ch.insert(0, "變數", "頻道")
f_wd = freq("weekday", WD_ORDER); f_wd.insert(0, "變數", "發文星期")
f_pop = pd.DataFrame({"變數": "熱門與否", "類別": ["熱門（≥1,400）", "非熱門（<1,400）"],
                      "次數": [df.popular.sum(), N - df.popular.sum()]})
f_pop["百分比"] = f_pop.次數 / N * 100
cat = pd.concat([f_ch, f_wd, f_pop], ignore_index=True)
cat.to_csv(TAB / "t03_categorical_freq.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
R["freq"] = {r.變數 + "|" + r.類別: {"n": int(r.次數), "pct": round(float(r.百分比), 2)}
             for r in cat.itertuples()}
R["popular_rate"] = float(df.popular.mean())

grp_ch = df.groupby("channel").agg(n=("shares", "size"), median=("shares", "median"),
                                   mean=("shares", "mean"), pop_rate=("popular", "mean"))
grp_wd = df.groupby("weekday").agg(n=("shares", "size"), median=("shares", "median"),
                                   mean=("shares", "mean"), pop_rate=("popular", "mean"))
grp_ch.to_csv(TAB / "t04_by_channel.csv", encoding="utf-8-sig", float_format="%.6f")
grp_wd.reindex(WD_ORDER).to_csv(TAB / "t05_by_weekday.csv", encoding="utf-8-sig", float_format="%.6f")
R["by_channel"] = grp_ch.round(6).to_dict(orient="index")
R["by_weekday"] = grp_wd.round(6).to_dict(orient="index")

# --- 圖 1：分享數分布（原始 vs 取 ln） ---
fig, axes = plt.subplots(1, 2, figsize=SZ((10, 4.6), (16.6, 4.8)))
cap = 20000
axes[0].hist(df.shares.clip(upper=cap), bins=50, color=BLUE, edgecolor="white", linewidth=0.6)
axes[0].set_xlabel("分享數（次）"); axes[0].set_ylabel("文章數（篇）")
axes[0].set_title(f"原始尺度（偏態 = {df.shares.skew():.1f}）", color=INK)
axes[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
axes[1].hist(df.ln_shares, bins=50, color=BLUE, edgecolor="white", linewidth=0.6)
axes[1].axvline(np.log(POP_CUT), color=ORANGE, lw=2)
axes[1].text(np.log(POP_CUT) + 1.0, axes[1].get_ylim()[1] * 0.92, "← 熱門門檻\n    1,400 次",
             color=ORANGE, fontsize=FS(12), va="top")
axes[1].set_xlabel("ln(分享數)"); axes[1].set_ylabel("文章數（篇）")
axes[1].set_title(f"取自然對數後（偏態 = {df.ln_shares.skew():.2f}）", color=INK)
axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
n_cap = int((df.shares > cap).sum())
note(axes[1], f"n = {N:,}；左圖 >{cap:,} 次者（{n_cap:,} 篇）併入最右欄")
fig.tight_layout()
save(fig, "fig01_shares_distribution")
R["n_shares_gt_20000"] = n_cap

# --- 圖 2：清理漏斗 ---
fig, ax = plt.subplots(figsize=SZ((8, 3.8), (12, 4.8)))
steps = ["原始資料", "排除內文 0 字", "排除比例異常值"]
vals = [log[0]["剩餘筆數"], log[2]["剩餘筆數"], log[3]["剩餘筆數"]]
ax.barh(steps[::-1], vals[::-1], color=[ORANGE, BLUE, BLUE], height=0.55)
for i, v in enumerate(vals[::-1]):
    ax.text(v - 500, i, f"{v:,} 篇", va="center", ha="right", color="white", fontsize=FS(14),
            fontweight="bold")
ax.set_xlim(0, 42000); ax.set_xlabel("剩餘文章數（篇）"); ax.grid(axis="y", visible=False)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
save(fig, "fig02_cleaning_funnel")


def prop_ci(k, n, z=1.96):
    """比例的 score 95% 信賴區間（即 Wilson 區間）"""
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def rate_bar(groups, order, fname, xlabel, highlight=()):
    g = df.groupby(groups).popular.agg(["sum", "size"]).reindex(order)
    rate = g["sum"] / g["size"] * 100
    lo, hi = zip(*[prop_ci(k, n) for k, n in zip(g["sum"], g["size"])])
    lo, hi = np.array(lo) * 100, np.array(hi) * 100
    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = np.arange(len(order))
    cols = [ORANGE if o in highlight else BLUE for o in order]
    ax.bar(x, rate, width=0.6, color=cols)
    ax.errorbar(x, rate, yerr=[rate - lo, hi - rate], fmt="none", ecolor=INK, capsize=4, lw=1.2)
    ax.axhline(df.popular.mean() * 100, color=MUTED, lw=1)
    ax.text(len(order) - 0.5, df.popular.mean() * 100 + 1, f"整體 {df.popular.mean()*100:.1f}%",
            ha="right", color=MUTED, fontsize=FS(12))
    for i, (r, n) in enumerate(zip(rate, g["size"])):
        ax.text(i, hi[i] + 1.2, f"{r:.1f}%", ha="center", fontsize=FS(12))
    ax.set_xticks(x, [f"{o}\n{n:,}" if SLIDE else f"{o}\nn={n:,}" for o, n in zip(order, g["size"])],
                  fontsize=FS(11.5))
    ax.set_ylim(0, 85); ax.set_ylabel("熱門文章比例（%）")
    ax.set_xlabel(f"{xlabel}（下排為篇數）" if SLIDE else xlabel)
    ax.grid(axis="x", visible=False)
    note(ax, f"熱門 = 分享數達 {POP_CUT:,} 次以上；誤差線為 score 95% 信賴區間；n = {N:,}")
    save(fig, fname)

rate_bar("weekday", WD_ORDER, "fig03_poprate_weekday", "發文星期", highlight=("週六", "週日"))

# --- 圖 4：各頻道 ln(分享數) 盒形圖 ---
ch_sorted = grp_ch.sort_values("median", ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=FIGSIZE)
data_ch = [df.loc[df.channel == c, "ln_shares"] for c in ch_sorted]
bp = ax.boxplot(data_ch, widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color=ORANGE, lw=2.5),
                boxprops=dict(facecolor=LIGHT_BLUE, edgecolor=BLUE),
                whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
yt = [500, 1000, 2000, 5000, 10000, 20000, 50000]
ax.set_yticks(np.log(yt), [f"{v:,}" for v in yt])
ax.set_ylabel("分享數（次，對數刻度）")
ax.set_xticks(range(1, len(ch_sorted) + 1),
              [f"{c}\n{grp_ch.loc[c,'n']:,.0f}" if SLIDE else f"{c}\nn={grp_ch.loc[c,'n']:,.0f}"
               for c in ch_sorted], fontsize=FS(11.5))
if SLIDE:
    ax.set_xlabel("頻道（下排為篇數）")
for i, c in enumerate(ch_sorted, 1):
    ax.text(i, np.log(grp_ch.loc[c, "median"]) + 0.08, f"{grp_ch.loc[c,'median']:,.0f}",
            ha="center", va="bottom", fontsize=FS(11), color=INK)
ax.grid(axis="x", visible=False)
note(ax, f"橘線 = 中位數；盒 = Q1–Q3；鬚 = 1.5 IQR；未畫離群點；n = {N:,}")
save(fig, "fig04_channel_box")

rate_bar("channel", ch_sorted, "fig05_poprate_channel", "頻道", highlight=("社群媒體",))

# --- 圖 6：內容特徵與分享數的 Spearman 相關 ---
corr_vars = {k: v[0] for k, v in NUM_VARS.items() if k != "shares"}
sp = {v: stats.spearmanr(df[k], df.shares) for k, v in corr_vars.items()}
sp_df = pd.DataFrame({"變數": list(sp), "rho": [s.statistic for s in sp.values()],
                      "p": [s.pvalue for s in sp.values()]}).sort_values("rho")
sp_df.to_csv(TAB / "t06_spearman.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
R["spearman"] = sp_df.set_index("變數").round(5).to_dict(orient="index")
fig, ax = plt.subplots(figsize=FIGSIZE)
cols = [BLUE if r > 0 else ORANGE for r in sp_df.rho]
ax.barh(sp_df.變數, sp_df.rho, color=cols, height=0.6)
for i, (r, p) in enumerate(zip(sp_df.rho, sp_df.p)):
    s = stars(p)
    ax.text(r + (0.004 if r >= 0 else -0.004), i, f"{r:.3f}{'' if s=='n.s.' else s}",
            va="center", ha="left" if r >= 0 else "right", fontsize=FS(11))
ax.axvline(0, color=INK, lw=0.8); ax.set_xlim(-0.13, 0.13)
ax.set_xlabel("Spearman 等級相關係數 ρ（與分享數）"); ax.grid(axis="y", visible=False)
note(ax, f"n = {N:,}；* p<.05  ** p<.01  *** p<.001")
save(fig, "fig06_spearman")


# =====================================================================
# 第一子議題：週末效應：常態性檢查 → Mann-Whitney U 檢定；卡方獨立性檢定
# =====================================================================
we = df.loc[df.weekend == 1, "shares"]
wd = df.loc[df.weekend == 0, "shares"]
n1, n2 = len(we), len(wd)
# 常態性：Lilliefors 檢定（估計參數的 Kolmogorov 檢定；n 大，Shapiro-Wilk 不適用）
lil = {f"{g}_{t}": lilliefors(np.log(x) if t == "ln" else x, dist="norm", pvalmethod="approx")
       for g, x in (("weekend", we), ("weekday", wd)) for t in ("raw", "ln")}
# Mann-Whitney U（大樣本常態近似，含同分校正）
mw = stats.mannwhitneyu(we, wd, alternative="two-sided", method="asymptotic")
allv = np.r_[we.values, wd.values]
_, tcnt = np.unique(allv, return_counts=True)
Nn = n1 + n2
var_u = n1 * n2 / 12 * ((Nn + 1) - (tcnt ** 3 - tcnt).sum() / (Nn * (Nn - 1)))
z_u = (mw.statistic - n1 * n2 / 2) / np.sqrt(var_u)
ct = pd.crosstab(df.weekend, df.popular)
chi = stats.chi2_contingency(ct, correction=False)
a, b, c_, d_ = ct.loc[1, 1], ct.loc[1, 0], ct.loc[0, 1], ct.loc[0, 0]
or_q1 = (a * d_) / (b * c_)
se_lor = np.sqrt(1 / a + 1 / b + 1 / c_ + 1 / d_)
rr = (a / (a + b)) / (c_ / (c_ + d_))
R["q1"] = {
    "n_weekend": n1, "n_weekday": n2,
    "median_weekend": float(we.median()), "median_weekday": float(wd.median()),
    "iqr_weekend": [float(we.quantile(.25)), float(we.quantile(.75))],
    "iqr_weekday": [float(wd.quantile(.25)), float(wd.quantile(.75))],
    "lilliefors": {k: {"D": float(v[0]), "p": float(v[1])} for k, v in lil.items()},
    "U": float(mw.statistic), "z": float(z_u), "U_p": float(mw.pvalue),
    "prob_superiority": float(mw.statistic / (n1 * n2)),
    "pop_rate_weekend": float(a / (a + b)), "pop_rate_weekday": float(c_ / (c_ + d_)),
    "chi2": float(chi.statistic), "chi2_df": int(chi.dof), "chi2_p": float(chi.pvalue),
    "min_expected": float(chi.expected_freq.min()), "cramers_v": float(np.sqrt(chi.statistic / N)),
    "odds_ratio": float(or_q1),
    "odds_ratio_ci": [float(np.exp(np.log(or_q1) - 1.96 * se_lor)), float(np.exp(np.log(or_q1) + 1.96 * se_lor))],
    "relative_risk": float(rr),
}

# 圖 7：週末 vs 平日 盒形圖
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.boxplot([np.log(wd), np.log(we)], widths=0.45, patch_artist=True, showfliers=False,
           medianprops=dict(color=ORANGE, lw=2.5), boxprops=dict(facecolor=LIGHT_BLUE, edgecolor=BLUE),
           whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
yt = [500, 1000, 2000, 5000, 10000, 20000, 50000]
ax.set_yticks(np.log(yt), [f"{v:,}" for v in yt]); ax.set_ylabel("分享數（次，對數刻度）")
ax.set_xticks([1, 2], [f"平日（週一至週五）\nn={n2:,}", f"週末（週六、日）\nn={n1:,}"])
for i, m in enumerate([wd.median(), we.median()], 1):
    ax.text(i + 0.26, np.log(m), f"中位數\n{m:,.0f}", va="center", fontsize=FS(12), color=INK)
ax.set_xlim(0.5, 2.85); ax.grid(axis="x", visible=False)
note(ax, f"Mann-Whitney U 檢定 z = {z_u:.2f}，p {fmt_p(mw.pvalue)}")
save(fig, "fig07_q1_box")

# 圖 8：週末 vs 平日 熱門比例
fig, ax = plt.subplots(figsize=FIGSIZE)
rates = [R["q1"]["pop_rate_weekday"] * 100, R["q1"]["pop_rate_weekend"] * 100]
cis = [prop_ci(k, n) for k, n in zip([c_, a], [n2, n1])]
ax.bar([0, 1], rates, width=0.5, color=[BLUE, ORANGE])
ax.errorbar([0, 1], rates, yerr=[[r - ci[0] * 100 for r, ci in zip(rates, cis)], [ci[1] * 100 - r for r, ci in zip(rates, cis)]],
            fmt="none", ecolor=INK, capsize=5, lw=1.2)
for i, r in enumerate(rates):
    ax.text(i, r + 3, f"{r:.1f}%", ha="center", fontsize=FS(16), fontweight="bold")
ax.set_xticks([0, 1], [f"平日\nn={n2:,}", f"週末\nn={n1:,}"])
ax.set_ylim(0, 85); ax.set_ylabel("熱門文章比例（%）"); ax.grid(axis="x", visible=False)
note(ax, f"χ²(1) = {chi.statistic:.1f}，p {fmt_p(chi.pvalue)}；Cramér's V = {R['q1']['cramers_v']:.3f}；OR = {or_q1:.2f}")
save(fig, "fig08_q1_poprate")

# --- Q1 補充：控制頻道後的分層分析（三維列聯表：週末 × 熱門 × 頻道） ---
strata, srows = [], []
for chn in ch_sorted:
    g = df[df.channel == chn]
    t = pd.crosstab(g.weekend, g.popular).reindex(index=[1, 0], columns=[1, 0]).to_numpy()
    strata.append(t)
    a_, b_, c2, d2 = t.ravel()
    or_k = a_ * d2 / (b_ * c2)
    se_k = np.sqrt(1 / a_ + 1 / b_ + 1 / c2 + 1 / d2)
    srows.append({"頻道": chn, "週末篇數": int(a_ + b_), "平日篇數": int(c2 + d2),
                  "週末熱門比例": a_ / (a_ + b_), "平日熱門比例": c2 / (c2 + d2), "OR": or_k,
                  "OR_lo": np.exp(np.log(or_k) - 1.96 * se_k), "OR_hi": np.exp(np.log(or_k) + 1.96 * se_k)})
strat = pd.DataFrame(srows)
strat.to_csv(TAB / "t06b_q1_strata.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
st = StratifiedTable(strata)
cmh = st.test_null_odds(correction=False)
m_h0 = smf.logit("popular ~ C(channel) + weekend", data=df).fit(disp=0)
m_h1 = smf.logit("popular ~ C(channel) * weekend", data=df).fit(disp=0)
lr_hom = 2 * (m_h1.llf - m_h0.llf)
df_hom = int(m_h1.df_model - m_h0.df_model)
R["q1"]["strata"] = strat.set_index("頻道").to_dict(orient="index")
R["q1"]["cmh"] = float(cmh.statistic); R["q1"]["cmh_p"] = float(cmh.pvalue)
R["q1"]["mh_or"] = float(st.oddsratio_pooled)
R["q1"]["mh_or_ci"] = [float(x) for x in st.oddsratio_pooled_confint()]
R["q1"]["homog_lr"] = float(lr_hom); R["q1"]["homog_df"] = df_hom
R["q1"]["homog_p"] = float(stats.chi2.sf(lr_hom, df_hom))

fig, ax = plt.subplots(figsize=FIGSIZE)
sp_ = strat.iloc[::-1].reset_index(drop=True)
for i, r_ in sp_.iterrows():
    ax.plot([r_.OR_lo, r_.OR_hi], [i, i], color=BLUE, lw=2.5, solid_capstyle="round")
    ax.plot(r_.OR, i, "o", ms=10, color=BLUE, zorder=3)
    ax.text(r_.OR_hi * 1.06, i, f"{r_.OR:.2f}", va="center", fontsize=FS(11))
yy = len(sp_) + 0.6
mh, (mlo, mhi) = R["q1"]["mh_or"], R["q1"]["mh_or_ci"]
ax.plot([mlo, mhi], [yy, yy], color=ORANGE, lw=3)
ax.plot(mh, yy, "D", ms=11, color=ORANGE, zorder=3)
ax.text(mhi * 1.06, yy, f"{mh:.2f}", va="center", fontsize=FS(11), color=ORANGE, fontweight="bold")
ax.axvline(1, color=INK, lw=1)
ax.set_yticks(list(range(len(sp_))) + [yy], [f"{c}（週末 {n:,}）" for c, n in zip(sp_.頻道, sp_.週末篇數)] + ["合併（Mantel-Haenszel）"])
ax.set_xscale("log")
ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 1.5, 2, 3, 4, 6]))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(0.9, 9); ax.set_xlabel("週末 vs 平日的勝算比（對數刻度）"); ax.grid(axis="y", visible=False)
note(ax, f"線 = 95% 信賴區間；CMH χ²(1) = {cmh.statistic:.1f}，p {fmt_p(cmh.pvalue)}；n = {N:,}")
save(fig, "fig08b_q1_strata")

# =====================================================================
# 第二子議題：頻道差異：卡方齊一性檢定＋調整後殘差；兩兩 Mann-Whitney（Bonferroni）
# =====================================================================
k = len(CH_ORDER)
ct2 = pd.crosstab(df.channel, df.popular).reindex(CH_ORDER)
chi2_ch = stats.chi2_contingency(ct2, correction=False)
exp2 = chi2_ch.expected_freq
nr, nc_, nt = ct2.sum(1).values[:, None], ct2.sum(0).values[None, :], ct2.values.sum()
adj_res = (ct2.values - exp2) / np.sqrt(exp2 * (1 - nr / nt) * (1 - nc_ / nt))
adj = pd.DataFrame({"頻道": CH_ORDER, "熱門篇數": ct2[1].values, "期望篇數": exp2[:, 1],
                    "熱門比例": ct2[1].values / ct2.sum(1).values, "調整後殘差": adj_res[:, 1]})
adj.to_csv(TAB / "t07_q2_adjres.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
n_pairs = k * (k - 1) // 2
pairs = []
for i in range(k):
    for j in range(i + 1, k):
        gi, gj = CH_ORDER[i], CH_ORDER[j]
        xi, xj = df.loc[df.channel == gi, "shares"], df.loc[df.channel == gj, "shares"]
        m_ = stats.mannwhitneyu(xi, xj, alternative="two-sided", method="asymptotic")
        pairs.append({"組1": gi, "組2": gj, "中位數1": xi.median(), "中位數2": xj.median(), "U": m_.statistic,
                      "P(組1>組2)": m_.statistic / (len(xi) * len(xj)), "p": m_.pvalue})
mwp = pd.DataFrame(pairs)
mwp["p_bonf"] = np.minimum(mwp.p * n_pairs, 1.0)
mwp["顯著"] = mwp.p_bonf < .05
mwp.to_csv(TAB / "t08_q2_pairwise.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
R["q2"] = {
    "k": k, "chi2": float(chi2_ch.statistic), "df": int(chi2_ch.dof), "p": float(chi2_ch.pvalue),
    "min_expected": float(exp2.min()), "cramers_v": float(np.sqrt(chi2_ch.statistic / (N * (min(ct2.shape) - 1)))),
    "adj_res": adj.set_index("頻道")["調整後殘差"].to_dict(),
    "n_pairs": n_pairs, "alpha_bonf": .05 / n_pairs, "n_sig_pairs": int(mwp.顯著.sum()),
    "nonsig_pairs": mwp.loc[~mwp.顯著, ["組1", "組2", "p_bonf"]].values.tolist(),
}

# 圖 9：各頻道調整後殘差
fig, ax = plt.subplots(figsize=FIGSIZE)
ad = adj.sort_values("調整後殘差")
ax.barh(ad.頻道, ad.調整後殘差, color=[BLUE if v > 0 else ORANGE for v in ad.調整後殘差], height=0.6)
for i, (v, r_) in enumerate(zip(ad.調整後殘差, ad.熱門比例)):
    ax.text((v + 0.8) if v >= 0 else 2.6, i, f"{v:+.1f}（{r_*100:.1f}%）", va="center", ha="left", fontsize=FS(11.5))
for xv in (-1.96, 1.96):
    ax.axvline(xv, color=MUTED, lw=1, ls="--")
ax.axvline(0, color=INK, lw=0.8); ax.set_xlim(-38, 38)
ax.set_xlabel("「熱門」格的調整後殘差（|值| > 1.96 表示顯著偏離）"); ax.grid(axis="y", visible=False)
note(ax, f"χ²({chi2_ch.dof}) = {chi2_ch.statistic:,.1f}，p {fmt_p(chi2_ch.pvalue)}；Cramér's V = {R['q2']['cramers_v']:.3f}；括號為熱門比例")
save(fig, "fig09_q2_adjres")

# 圖 10：兩兩 Mann-Whitney（Bonferroni 校正）矩陣
order = ch_sorted
M = np.full((k, k), np.nan); Pm = np.full((k, k), np.nan)
for r_ in mwp.itertuples():
    i, j = order.index(r_.組1), order.index(r_.組2)
    a_, b_ = max(i, j), min(i, j)
    Pm[a_, b_] = r_.p_bonf; M[a_, b_] = 1 if r_.p_bonf < .05 else 0
fig, ax = plt.subplots(figsize=SZ((7.4, 6.0), (8.6, 6.2)))
ax.imshow(np.ma.masked_invalid(M), cmap=ListedColormap(["#EEF1F5", BLUE]), vmin=0, vmax=1)
for i in range(k):
    for j in range(k):
        if not np.isnan(Pm[i, j]):
            p = Pm[i, j]
            txt = "<.001" if p < .001 else ("1" if p >= 1 else f"{p:.3f}".replace("0.", ".", 1))
            ax.text(j, i, txt, ha="center", va="center", fontsize=FS(11), color="white" if M[i, j] == 1 else INK)
ax.set_xticks(range(k), [f"{c}\n{grp_ch.loc[c,'median']:,.0f}" for c in order], fontsize=FS(11))
ax.set_yticks(range(k), [f"{c}（{grp_ch.loc[c,'median']:,.0f}）" for c in order], fontsize=FS(11))
ax.set_xlim(-0.5, k - 1.5); ax.set_ylim(k - 0.5, 0.5)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
note(ax, "格內為 Bonferroni 校正後 p 值（原始 p × 21）；藍 = 顯著，灰 = 不顯著；括號為中位數")
save(fig, "fig10_q2_pairwise")

# =====================================================================
# 第三、四子議題共用的變數與函式
# =====================================================================
STRUCT_VARS = {"n_tokens_title": "標題字數", "ln_content": "內文字數(ln)", "ln_imgs": "圖片數(ln)",
               "ln_videos": "影片數(ln)", "ln_hrefs": "連結數(ln)", "ln_self_hrefs": "站內連結數(ln)",
               "average_token_length": "平均字長"}
SENT_VARS = {"global_subjectivity": "內文主觀性", "global_sentiment_polarity": "內文情緒極性",
             "title_subjectivity": "標題主觀性", "title_sentiment_polarity": "標題情緒極性"}
CONTENT_X = {**STRUCT_VARS, **SENT_VARS}
REF_CH = "國際"  # 頻道的參照組
ch_term = f"C(channel, Treatment(reference='{REF_CH}'))"


def label_term(t):
    if t in CONTENT_X:
        return CONTENT_X[t]
    if t == "weekend":
        return "週末發文"
    if t.startswith("C(channel"):
        return "頻道：" + t.split("[T.")[1].rstrip("]")
    return t


def forest(dfp, xcol, locol, hicol, ref, xlabel, fname, nt, logx=False):
    dfp = dfp.sort_values(xcol)
    fig, ax = plt.subplots(figsize=SZ((7.4, 0.42 * len(dfp) + 1.6), (8.6, 6.2)))
    y = np.arange(len(dfp))
    for yi, r_ in zip(y, dfp.itertuples()):
        sig = r_.p < .05
        ax.plot([getattr(r_, locol), getattr(r_, hicol)], [yi, yi], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(getattr(r_, xcol), yi, "o", ms=9, mec=BLUE, mew=2, mfc=BLUE if sig else "white", zorder=3)
    ax.axvline(ref, color=INK, lw=1)
    ax.set_yticks(y, [f"{v} {stars(p) if p < .05 else ''}" for v, p in zip(dfp.變數, dfp.p)])
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 2.5, 3]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(xlabel); ax.grid(axis="y", visible=False)
    note(ax, nt)
    save(fig, fname)


# =====================================================================
# 第三子議題：預測熱門：羅吉斯迴歸（70／30 分層切分）
# =====================================================================
LDA = {f"LDA_0{i}": f"LDA 主題 {i}" for i in range(4)}  # LDA_04 為參照（五者和為 1）
Q4_X = {**CONTENT_X, **LDA}
train, test = train_test_split(df, test_size=0.3, stratify=df.popular, random_state=SEED)
train, test = train.copy(), test.copy()
mu, sd = train[list(Q4_X)].mean(), train[list(Q4_X)].std()
for d_ in (train, test):
    d_[list(Q4_X)] = (d_[list(Q4_X)] - mu) / sd
f4 = f"popular ~ {ch_term} + weekend + " + " + ".join(Q4_X)
lg = smf.logit(f4, data=train).fit(disp=0)
lg_red = smf.logit(f"popular ~ {ch_term} + weekend + " + " + ".join(LDA), data=train).fit(disp=0)
lr_block = 2 * (lg.llf - lg_red.llf)
df_block = int(lg.df_model - lg_red.df_model)
p_te = lg.predict(test)
auc_te = roc_auc_score(test.popular, p_te)
auc_tr = roc_auc_score(train.popular, lg.predict(train))
pred = (p_te >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(test.popular, pred).ravel()
corr_te = float(np.corrcoef(test.popular, p_te)[0, 1])
# 標準化 Pearson 殘差（訓練集）
p_tr = lg.predict(train).values
Xl = lg.model.exog
W = p_tr * (1 - p_tr)
XtWX_inv = np.linalg.inv(Xl.T @ (Xl * W[:, None]))
h_l = np.einsum("ij,jk,ik->i", Xl * np.sqrt(W)[:, None], XtWX_inv, Xl * np.sqrt(W)[:, None])
r_std = (train.popular.values - p_tr) / np.sqrt(W * (1 - h_l))
Xd_tr = pd.DataFrame(lg.model.exog, columns=lg.model.exog_names)
vif4 = [variance_inflation_factor(Xd_tr.values, i) for i in range(1, Xd_tr.shape[1])]
# 十分位分組：預測機率 vs 實際比例（描述性比較）
dec = pd.qcut(p_te, 10, labels=False)
calib = pd.DataFrame({"y": test.popular.values, "p": p_te.values, "g": dec}).groupby("g").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))


def label4(t):
    return LDA.get(t, label_term(t))

orr = pd.DataFrame({"term": lg.params.index, "b": lg.params.values, "se": lg.bse.values, "z": lg.tvalues.values,
                    "p": lg.pvalues.values, "lo": lg.conf_int()[0].values, "hi": lg.conf_int()[1].values})
orr = orr[orr.term != "Intercept"].copy()
orr["變數"] = orr.term.map(label4)
orr["OR"], orr["OR_lo"], orr["OR_hi"] = np.exp(orr.b), np.exp(orr.lo), np.exp(orr.hi)
orr.to_csv(TAB / "t11_q4_or.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
R["q4"] = {
    "n_train": len(train), "n_test": len(test), "pop_rate_test": float(test.popular.mean()),
    "deviance": float(-2 * lg.llf), "null_deviance": float(-2 * lg.llnull), "llr": float(lg.llr),
    "llr_df": float(lg.df_model), "llr_p": float(lg.llr_pvalue), "aic": float(lg.aic),
    "lr_content_sent": float(lr_block), "lr_content_sent_df": df_block, "lr_content_sent_p": float(stats.chi2.sf(lr_block, df_block)),
    "auc_test": float(auc_te), "auc_train": float(auc_tr), "corr_test": corr_te,
    "acc_test": float((pred == test.popular).mean()), "sensitivity": float(tp / (tp + fn)),
    "specificity": float(tn / (tn + fp)), "precision": float(tp / (tp + fp)),
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "max_vif": float(max(vif4)), "max_vif_var": label4(Xd_tr.columns[1:][int(np.argmax(vif4))]),
    "rstd_gt2_share": float((np.abs(r_std) > 2).mean()), "rstd_gt3_share": float((np.abs(r_std) > 3).mean()),
    "calib": calib.reset_index().to_dict(orient="records"),
    "or": orr.set_index("變數")[["OR", "OR_lo", "OR_hi", "z", "p"]].to_dict(orient="index"),
    "n_sig_terms": int((orr.p < .05).sum()), "n_terms": len(orr),
}


def forest_two(dfp, xlabel, fname):
    grp_a = dfp.term.str.startswith(("C(channel", "weekend", "LDA"))
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.4), sharex=True)
    for ax, d, ttl in [(axes[0], dfp[grp_a], "頻道、發文時間與主題"), (axes[1], dfp[~grp_a], "內容與情緒特徵")]:
        d = d.sort_values("OR")
        y = np.arange(len(d))
        for yi, r_ in zip(y, d.itertuples()):
            ax.plot([r_.OR_lo, r_.OR_hi], [yi, yi], color=BLUE, lw=2.5, solid_capstyle="round")
            ax.plot(r_.OR, yi, "o", ms=11, mec=BLUE, mew=2.5, mfc=BLUE if r_.p < .05 else "white", zorder=3)
        ax.axvline(1, color=INK, lw=1)
        ax.set_yticks(y, [f"{v} {stars(p) if p < .05 else ''}" for v, p in zip(d.變數, d.p)])
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.67, 1, 1.5, 2, 3]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(ttl, loc="left", fontsize=FS(14), fontweight="bold")
        ax.set_xlabel(xlabel); ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=3)
    save(fig, fname)

if SLIDE:
    forest_two(orr, "勝算比 OR（對數刻度）", "fig16_q4_forest")
else:
    forest(orr.rename(columns={"OR": "x"}), "x", "OR_lo", "OR_hi", 1, "勝算比 OR（對數刻度；連續變數為每 1 SD）", "fig16_q4_forest",
           f"實心 = p<.05（Wald 檢定），空心 = 不顯著；參照組 = 國際頻道、平日、LDA 主題 4\n訓練集 n = {len(train):,}", logx=True)

# 圖 17：ROC
fig, ax = plt.subplots(figsize=SZ((6.4, 5.6), (5.4, 5.4)))
fpr, tpr, _ = roc_curve(test.popular, p_te)
ax.fill_between(fpr, tpr, color=LIGHT_BLUE, alpha=0.5)
ax.plot(fpr, tpr, color=BLUE, lw=2.5, label=f"羅吉斯迴歸 AUC = {auc_te:.3f}")
ax.plot([0, 1], [0, 1], color=MUTED, lw=1, label="無鑑別力 AUC = 0.5")
ax.set_xlabel("偽陽性率（1 - 特異度）"); ax.set_ylabel("真陽性率（敏感度）")
ax.set_aspect("equal"); ax.legend(loc="lower right", frameon=False)
note(ax, f"測試集 n = {len(test):,}（30% 分層抽樣）")
save(fig, "fig17_q4_roc")

# 圖 18：分類表
fig, ax = plt.subplots(figsize=SZ((6.2, 5.2), (5.4, 5.4)))
cm_ = np.array([[tn, fp], [fn, tp]])
ax.imshow(cm_, cmap=ListedColormap(["#EEF1F5", LIGHT_BLUE, BLUE]), norm=matplotlib.colors.BoundaryNorm([0, 1500, 3000, 1e9], 3))
for i in range(2):
    for j in range(2):
        v = cm_[i, j]
        ax.text(j, i, f"{v:,}\n({v/cm_.sum()*100:.1f}%)", ha="center", va="center", fontsize=FS(15), color="white" if v >= 3000 else INK)
ax.set_xticks([0, 1], ["預測：非熱門", "預測：熱門"]); ax.set_yticks([0, 1], ["實際：非熱門", "實際：熱門"])
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
note(ax, f"門檻 0.5；正確率 {R['q4']['acc_test']*100:.1f}%；敏感度 {R['q4']['sensitivity']*100:.1f}%；特異度 {R['q4']['specificity']*100:.1f}%")
save(fig, "fig18_q4_classification")

# 圖 19：十分位分組比較
fig, ax = plt.subplots(figsize=SZ((6.2, 5.6), (5.4, 5.4)))
ax.plot([0, 1], [0, 1], color=MUTED, lw=1)
ax.plot(calib.pred, calib.obs, "o-", color=BLUE, lw=2, ms=8, mec="white", mew=2)
ax.set_xlim(0.2, 0.85); ax.set_ylim(0.2, 0.85); ax.set_aspect("equal")
ax.set_xlabel("平均預測機率（十分位組）"); ax.set_ylabel("實際熱門比例")
note(ax, f"測試集 n = {len(test):,}；點越接近對角線，預測機率越準")
save(fig, "fig19_q4_calibration")

# =====================================================================
# 第四子議題：主成分分析（PCA）：文章內容與情緒特徵
# =====================================================================
PCA_VARS = {
    "n_tokens_title": "標題字數", "ln_content": "內文字數(ln)", "n_unique_tokens": "不重複字比例",
    "n_non_stop_unique_tokens": "不重複非停用字比例", "ln_hrefs": "連結數(ln)", "ln_self_hrefs": "站內連結數(ln)",
    "ln_imgs": "圖片數(ln)", "ln_videos": "影片數(ln)", "average_token_length": "平均字長", "num_keywords": "關鍵字數",
    "global_subjectivity": "內文主觀性", "global_sentiment_polarity": "內文情緒極性",
    "global_rate_positive_words": "正面字比率", "global_rate_negative_words": "負面字比率",
    "rate_positive_words": "非中性字中正面比例", "rate_negative_words": "非中性字中負面比例",
    "avg_positive_polarity": "正面字平均極性", "min_positive_polarity": "正面字最小極性",
    "max_positive_polarity": "正面字最大極性", "avg_negative_polarity": "負面字平均極性",
    "min_negative_polarity": "負面字最小極性", "max_negative_polarity": "負面字最大極性",
    "title_subjectivity": "標題主觀性", "title_sentiment_polarity": "標題情緒極性",
    "abs_title_subjectivity": "標題主觀性距中性", "abs_title_sentiment_polarity": "標題情緒強度",
}
R["pca_dropped_constant"] = {"n_non_stop_words_sd": float(df.n_non_stop_words.std())}  # 幾乎全為 1，不納入
Xp = df[list(PCA_VARS)].copy()
Zp = (Xp - Xp.mean()) / Xp.std()
Rm = np.corrcoef(Zp.values, rowvar=False)
eigval, eigvec = np.linalg.eigh(Rm)
order_ = np.argsort(eigval)[::-1]
eigval, eigvec = eigval[order_], eigvec[:, order_]
for j in range(eigvec.shape[1]):  # 方向一致：負荷量絕對值最大者為正
    if eigvec[np.argmax(np.abs(eigvec[:, j])), j] < 0:
        eigvec[:, j] *= -1
expl = eigval / eigval.sum()
n_kaiser = int((eigval > 1).sum())
n_80 = int(np.searchsorted(np.cumsum(expl), 0.80) + 1)
KEEP = 4  # 依陡坡圖轉折保留 4 個（Kaiser 準則建議 8 個，但 PC5–PC8 負荷量分散、難以解釋）
loadings = eigvec[:, :KEEP] * np.sqrt(eigval[:KEEP])  # 負荷量 = 變數與主成分的相關
scores = Zp.values @ eigvec[:, :KEEP]
PCN = [f"PC{i+1}" for i in range(KEEP)]
# 依負荷量命名（見 t12_pca_loadings.csv）
PC_NAMES = {"PC1": "負面情緒", "PC2": "內容份量", "PC3": "主觀與情緒強度", "PC4": "標題中性程度"}
load_df = pd.DataFrame(loadings, columns=PCN, index=list(PCA_VARS.values()))
load_df.to_csv(TAB / "t12_pca_loadings.csv", encoding="utf-8-sig", float_format="%.6f")
eig_df = pd.DataFrame({"主成分": [f"PC{i+1}" for i in range(len(eigval))], "特徵值": eigval, "解釋變異": expl,
                       "累積解釋變異": np.cumsum(expl)})
eig_df.to_csv(TAB / "t13_pca_eigen.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
for i, pc in enumerate(PCN):
    df[pc] = scores[:, i]
# 主成分與分享數：Spearman 相關；迴歸 ln(分享數) ~ 主成分分數＋頻道＋週末；羅吉斯迴歸 AUC
sp_pc = {pc: stats.spearmanr(df[pc], df.shares) for pc in PCN}
Zs = df.copy()
for pc in PCN:
    Zs[pc] = (Zs[pc] - Zs[pc].mean()) / Zs[pc].std()
m_pc = smf.ols(f"ln_shares ~ {ch_term} + weekend + " + " + ".join(PCN), data=Zs).fit()
m_ctrl = smf.ols(f"ln_shares ~ {ch_term} + weekend", data=Zs).fit()
q_pc = len(PCN)
F_pc = ((m_ctrl.ssr - m_pc.ssr) / q_pc) / (m_pc.ssr / m_pc.df_resid)
tr_pc, te_pc = Zs.loc[train.index], Zs.loc[test.index]
lg_pc = smf.logit(f"popular ~ {ch_term} + weekend + " + " + ".join(PCN), data=tr_pc).fit(disp=0)
auc_pc = roc_auc_score(te_pc.popular, lg_pc.predict(te_pc))
pc_means = df.groupby("channel")[PCN].mean().reindex(ch_sorted)
pc_means.to_csv(TAB / "t14_pca_channel_means.csv", encoding="utf-8-sig", float_format="%.6f")
R["q5"] = {
    "n_vars": len(PCA_VARS), "eigval": eigval.tolist(), "expl": expl.tolist(), "cum": np.cumsum(expl).tolist(),
    "n_kaiser": n_kaiser, "n_80": n_80, "keep": KEEP, "cum_keep": float(np.cumsum(expl)[KEEP - 1]),
    "loadings": load_df.to_dict(orient="index"),
    "spearman": {pc: {"rho": float(v.statistic), "p": float(v.pvalue)} for pc, v in sp_pc.items()},
    "reg_r2": float(m_pc.rsquared), "reg_ctrl_r2": float(m_ctrl.rsquared), "reg_delta_r2": float(m_pc.rsquared - m_ctrl.rsquared),
    "reg_F": float(F_pc), "reg_F_df": [q_pc, float(m_pc.df_resid)], "reg_F_p": float(stats.f.sf(F_pc, q_pc, m_pc.df_resid)),
    "reg_coef": {pc: {"pct": float((np.exp(m_pc.params[pc]) - 1) * 100), "p": float(m_pc.pvalues[pc]),
                      "lo": float((np.exp(m_pc.conf_int().loc[pc, 0]) - 1) * 100),
                      "hi": float((np.exp(m_pc.conf_int().loc[pc, 1]) - 1) * 100)} for pc in PCN},
    "auc_pc": float(auc_pc), "channel_means": pc_means.to_dict(orient="index"), "names": PC_NAMES,
}

# 圖 20：陡坡圖
fig, ax = plt.subplots(figsize=FIGSIZE)
xs = np.arange(1, len(eigval) + 1)
ax.plot(xs, eigval, "o-", color=BLUE, lw=2, ms=7)
ax.plot(xs[:KEEP], eigval[:KEEP], "o", color=ORANGE, ms=10)
ax.axhline(1, color=MUTED, lw=1, ls="--")
ax.text(len(eigval), 1.08, "Kaiser 準則 λ = 1", ha="right", fontsize=FS(11), color=MUTED)
for i in range(KEEP):
    ax.text(xs[i] + 0.3, eigval[i] + 0.05, f"{eigval[i]:.2f}（累積 {np.cumsum(expl)[i]*100:.0f}%）", fontsize=FS(10), va="bottom")
ax.set_xlabel("主成分編號"); ax.set_ylabel("特徵值 λ"); ax.set_xticks(xs[::2])
ax.grid(axis="x", visible=False)
note(ax, f"{len(PCA_VARS)} 個變數，相關矩陣；橘點 = 保留的 {KEEP} 個主成分；n = {N:,}")
save(fig, "fig20_q5_scree")

# 圖 21：負荷量熱圖
fig, ax = plt.subplots(figsize=SZ((7.6, 9.0), (8.6, 6.2)))
L = load_df.values
show = np.abs(L).max(axis=1) >= (0.0 if not SLIDE else 0.4)  # 簡報版只顯示至少一個 |負荷量| ≥ 0.4 的變數
Ls = L[show]; labs_ = np.array(load_df.index)[show]
ax.imshow(Ls, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("bo", [ORANGE, "#ffffff", BLUE]),
          vmin=-1, vmax=1, aspect="auto")
for i in range(Ls.shape[0]):
    for j in range(Ls.shape[1]):
        v = Ls[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FS(9.5) if not SLIDE else 15,
                color="white" if abs(v) >= 0.6 else INK, fontweight="bold" if abs(v) >= 0.4 else "normal")
ax.set_xticks(range(KEEP), [f"{pc}\n{PC_NAMES[pc]}" for pc in PCN], fontsize=FS(11) if not SLIDE else 15); ax.set_yticks(range(len(labs_)), labs_, fontsize=FS(10) if not SLIDE else 15)
ax.xaxis.tick_top(); ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
note(ax, "藍 = 正負荷量，橘 = 負負荷量；|負荷量| 達 0.4 以上以粗體標示", offset=20)
save(fig, "fig21_q5_loadings")

# 圖 22：主成分分數與分享數（迴歸係數）
pcc = pd.DataFrame([{"變數": f"{pc} {PC_NAMES[pc]}", "pct": v["pct"], "pct_lo": v["lo"], "pct_hi": v["hi"], "p": v["p"]} for pc, v in R["q5"]["reg_coef"].items()])
forest(pcc, "pct", "pct_lo", "pct_hi", 0, "主成分分數每增加 1 個標準差，分享數的變化（%）", "fig22_q5_reg",
       f"ln(分享數) ~ 主成分分數＋頻道＋週末；R² = {m_pc.rsquared:.3f}；n = {N:,}")

# =====================================================================
# 輸出
# =====================================================================
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o

(OUT / "results.json").write_text(json.dumps(_clean(R), ensure_ascii=False, indent=2), encoding="utf-8")
print("done", "slide" if SLIDE else "report", "| PCA keep", KEEP, "| 第三子議題 AUC", round(auc_te, 4))
