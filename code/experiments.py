# -*- coding: utf-8 -*-
"""
第三子議題的預測實驗：只使用羅吉斯迴歸，比較熱門門檻、資料切分、分組方式、特徵組合對預測力（AUC）的影響
執行：python code/experiments.py
輸出：output_v2/experiments/*.csv、*.png、exp_results.json；簡報版圖在 output_v2/experiments/slides/
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output_v2" / "experiments"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

BLUE, ORANGE, INK, MUTED, GRID, LIGHT_BLUE = "#1F3B63", "#E07B24", "#1F2733", "#6B7585", "#E3E8EF", "#BFD0E6"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei"], "axes.unicode_minus": False, "font.size": 14,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "axes.edgecolor": "#9AA5B4",
    "text.color": INK, "axes.labelcolor": INK, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def note(ax, text, offset=50):
    ax.annotate(text, xy=(1.0, 0), xycoords="axes fraction", xytext=(0, -offset),
                textcoords="offset points", ha="right", va="top", fontsize=11, color=MUTED)


# ---------------- 資料（與 analysis.py 相同的清理規則） ----------------
df = pd.read_csv(ROOT / "data" / "OnlineNewsPopularity.csv")
df.columns = df.columns.str.strip()
df = df[(df.n_tokens_content > 0) & (df.n_unique_tokens <= 1)].reset_index(drop=True)
df["date"] = pd.to_datetime(df.url.str.extract(r"/(\d{4}/\d{2}/\d{2})/")[0])
for c, s in [("ln_content", "n_tokens_content"), ("ln_imgs", "num_imgs"), ("ln_videos", "num_videos"),
             ("ln_hrefs", "num_hrefs"), ("ln_self_hrefs", "num_self_hrefs")]:
    df[c] = np.log1p(df[s])
N = len(df)
CH = ["lifestyle", "entertainment", "bus", "socmed", "tech", "world"]
CH_ZH = dict(zip(CH, ["生活", "娛樂", "商業", "社群媒體", "科技", "國際"]))
df["channel"] = "other"
for c in CH:
    df.loc[df[f"data_channel_is_{c}"] == 1, "channel"] = c

# 基本 22 項 = 第三子議題主模型的特徵；國際頻道、LDA 主題 4 為參照
BASE = (["n_tokens_title", "ln_content", "ln_imgs", "ln_videos", "ln_hrefs", "ln_self_hrefs",
         "average_token_length", "global_subjectivity", "global_sentiment_polarity",
         "title_subjectivity", "title_sentiment_polarity", "LDA_00", "LDA_01", "LDA_02", "LDA_03",
         "is_weekend"] + [f"data_channel_is_{c}" for c in CH if c != "world"] + ["other_ch"])
df["other_ch"] = (df.channel == "other").astype(int)
KW = [c for c in df.columns if c.startswith("kw_")]
SELF = [c for c in df.columns if c.startswith("self_reference_")]
# 完整內容：原始特徵扣除關鍵字、引用文章、時間差；並移除完全共線或常數的欄位
REDUNDANT = {"is_weekend", "weekday_is_sunday", "LDA_04", "n_non_stop_words", "data_channel_is_world"}
EXCL = {"url", "timedelta", "shares", "date", "channel", "ln_content", "ln_imgs", "ln_videos",
        "ln_hrefs", "ln_self_hrefs", "other_ch"} | REDUNDANT
FULL = [c for c in df.columns if c not in EXCL and c not in KW and c not in SELF] + ["other_ch"]
ALL = FULL + KW + SELF
FEATS = {f"基本（{len(BASE)} 項）": BASE, f"完整內容（{len(FULL)} 項）": FULL,
         f"＋關鍵字與引用（{len(ALL)} 項）": ALL}


def logit():
    # 不加懲罰的羅吉斯迴歸（與 statsmodels 的最大概似估計相同）；先標準化以利數值收斂
    return make_pipeline(StandardScaler(), LogisticRegression(penalty=None, max_iter=5000))


def evaluate(cols, y, test_size=0.3, seed=SEED, cutoff=0.5, idx=None):
    """70/30 分層切分；回傳測試集 AUC 與分類表指標"""
    data = df if idx is None else df.loc[idx]
    yy = y if idx is None else y[idx]
    Xtr, Xte, ytr, yte = train_test_split(data[cols], yy, test_size=test_size, stratify=yy, random_state=seed)
    m = logit().fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    cut = ytr.mean() if cutoff == "prop" else cutoff
    yhat = (p >= cut).astype(int)
    tp = int(((yhat == 1) & (yte == 1)).sum()); fn = int(((yhat == 0) & (yte == 1)).sum())
    tn = int(((yhat == 0) & (yte == 0)).sum()); fp = int(((yhat == 1) & (yte == 0)).sum())
    return {"AUC": roc_auc_score(yte, p), "正確率": accuracy_score(yte, yhat), "敏感度": tp / (tp + fn),
            "特異度": tn / (tn + fp), "精確率": tp / (tp + fp) if tp + fp else 0.0, "熱門比例": float(yte.mean()),
            "門檻": float(cut), "n_test": len(yte)}


R = {"n": N}
y_med = (df.shares >= 1400).astype(int)

# =====================================================================
# 實驗 1：熱門門檻；類別不平衡時比較分類門檻 0.5 與「訓練集熱門比例」
# =====================================================================
cuts = {"中位數 1,400（前 53%）": 1400, "Q3 2,700（前 25%）": 2700, "P90 6,100（前 10%）": 6100,
        f"P95 {df.shares.quantile(.95):,.0f}（前 5%）": float(df.shares.quantile(.95))}
rows = []
for name, cut in cuts.items():
    y = (df.shares >= cut).astype(int)
    for cname, cval in [("0.5", 0.5), ("熱門比例", "prop")]:
        rows.append({"熱門門檻": name, "分類門檻": cname, **evaluate(BASE, y, cutoff=cval)})
e1 = pd.DataFrame(rows)
e1.to_csv(OUT / "e1_threshold.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
R["e1"] = e1.to_dict(orient="records")

# =====================================================================
# 實驗 2：資料切分（比例、隨機 vs 依時間）
# =====================================================================
rows = []
for ts in (0.4, 0.3, 0.2, 0.1):
    for s in range(10):
        rows.append({"切分": f"{int(round((1-ts)*100))}/{int(round(ts*100))}", "seed": s, "AUC": evaluate(BASE, y_med, test_size=ts, seed=s)["AUC"]})
e2a = pd.DataFrame(rows).groupby("切分").AUC.agg(["mean", "std", "min", "max"]).reindex(["60/40", "70/30", "80/20", "90/10"]).reset_index()
e2a.to_csv(OUT / "e2a_split_ratio.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
order = df.date.rank(method="first")
tr_t = order <= int(N * 0.7)
cut_date = df.loc[tr_t, "date"].max()
mt = logit().fit(df.loc[tr_t, BASE], y_med[tr_t])
p_time = mt.predict_proba(df.loc[~tr_t, BASE])[:, 1]
e2b = {"random_auc": evaluate(BASE, y_med)["AUC"], "time_auc": float(roc_auc_score(y_med[~tr_t], p_time)),
       "time_acc": float(accuracy_score(y_med[~tr_t], (p_time >= .5).astype(int))),
       "cut_date": str(cut_date.date()), "pop_train": float(y_med[tr_t].mean()), "pop_test": float(y_med[~tr_t].mean()),
       "n_train": int(tr_t.sum()), "n_test": int((~tr_t).sum())}
R["e2"] = {"split_ratio": e2a.to_dict(orient="records"), "time": e2b}

# =====================================================================
# 實驗 3：分組方式
# =====================================================================
q1_, q3_ = df.shares.quantile(.25), df.shares.quantile(.75)
ext = df.index[(df.shares <= q1_) | (df.shares >= q3_)]
y_ext = (df.shares >= q3_).astype(int)
r_ext = evaluate(BASE, y_ext, idx=ext)
# 三分類：baseline-category logit
t1, t2 = df.shares.quantile([1 / 3, 2 / 3])
y3 = pd.Series(np.digitize(df.shares, [t1, t2]), index=df.index)
Xtr, Xte, ytr, yte = train_test_split(df[BASE], y3, test_size=0.3, stratify=y3, random_state=SEED)
mm = logit().fit(Xtr, ytr)
acc3 = accuracy_score(yte, mm.predict(Xte))
base3 = float(yte.value_counts(normalize=True).max())
# 各頻道分開建模 vs 合併模型（同一組 70/30 切分，在各頻道的測試資料上比較 AUC）
tr_i, te_i = train_test_split(df.index, test_size=0.3, stratify=y_med, random_state=SEED)
pool = logit().fit(df.loc[tr_i, BASE], y_med[tr_i])
within = [c for c in BASE if not c.startswith("data_channel_is_") and c != "other_ch"]
rows = []
for chn in CH + ["other"]:
    tr_c = [i for i in tr_i if df.at[i, "channel"] == chn]
    te_c = [i for i in te_i if df.at[i, "channel"] == chn]
    sep = logit().fit(df.loc[tr_c, within], y_med[tr_c])
    rows.append({"頻道": CH_ZH.get(chn, "其他"), "n_test": len(te_c),
                 "合併建模AUC": roc_auc_score(y_med[te_c], pool.predict_proba(df.loc[te_c, BASE])[:, 1]),
                 "分開建模AUC": roc_auc_score(y_med[te_c], sep.predict_proba(df.loc[te_c, within])[:, 1])})
e3c = pd.DataFrame(rows)
e3c.to_csv(OUT / "e3_by_channel.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
R["e3"] = {"pooled_auc": evaluate(BASE, y_med)["AUC"], "extremes": r_ext, "extremes_n": len(ext),
           "q1": float(q1_), "q3": float(q3_), "three_class_acc": float(acc3), "three_class_base": base3,
           "three_cuts": [float(t1), float(t2)], "by_channel": e3c.to_dict(orient="records"),
           "n_sep_worse": int((e3c.分開建模AUC < e3c.合併建模AUC).sum())}

# =====================================================================
# 實驗 4：特徵組合
# =====================================================================
rows = [{"特徵組合": k, **evaluate(v, y_med)} for k, v in FEATS.items()]
e4 = pd.DataFrame(rows)
e4.to_csv(OUT / "e4_features.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
R["e4"] = e4.to_dict(orient="records")

# =====================================================================
# 圖（書面報告版＋簡報版）
# =====================================================================
SLIDE_RC = {"font.size": 19, "axes.labelsize": 19, "xtick.labelsize": 18, "ytick.labelsize": 18,
            "legend.fontsize": 18, "axes.titlesize": 19}


def draw(slide):
    out = OUT / "slides" if slide else OUT
    out.mkdir(exist_ok=True)
    FS = (lambda x: max(18, round(x * 1.4))) if slide else (lambda x: x)
    wide = (16.6, 4.8) if slide else (12, 4.8)
    nt = (lambda ax, t: None) if slide else note

    # E1：門檻 → AUC；分類門檻對敏感度的影響
    fig, axes = plt.subplots(1, 2, figsize=wide)
    names = list(cuts)
    a05 = e1[e1.分類門檻 == "0.5"].set_index("熱門門檻").reindex(names)
    apr = e1[e1.分類門檻 == "熱門比例"].set_index("熱門門檻").reindex(names)
    xl = [n.replace("（", "\n（") for n in names]
    axes[0].plot(range(4), a05.AUC, "o-", color=BLUE, lw=2.5, ms=9)
    for i, v in enumerate(a05.AUC):
        axes[0].text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=FS(11))
    axes[0].set_ylim(0.5, 0.8); axes[0].set_xticks(range(4), xl, fontsize=FS(11)); axes[0].set_ylabel("測試集 AUC")
    w = 0.36
    axes[1].bar(np.arange(4) - w / 2, a05.敏感度 * 100, w, color=ORANGE, label="分類門檻 0.5")
    axes[1].bar(np.arange(4) + w / 2, apr.敏感度 * 100, w, color=BLUE, label="分類門檻 = 熱門比例")
    for i, (u, v) in enumerate(zip(a05.敏感度, apr.敏感度)):
        axes[1].text(i - w / 2, u * 100 + 1.5, f"{u*100:.0f}%", ha="center", fontsize=FS(10.5))
        axes[1].text(i + w / 2, v * 100 + 1.5, f"{v*100:.0f}%", ha="center", fontsize=FS(10.5))
    axes[1].set_xticks(range(4), xl, fontsize=FS(11)); axes[1].set_ylabel("敏感度（抓到熱門的比例，%）")
    axes[1].set_ylim(0, 105); axes[1].legend(frameon=False, fontsize=FS(11), loc="upper right")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    nt(axes[1], f"羅吉斯迴歸，基本 22 項特徵；70/30 分層切分；n = {N:,}")
    fig.tight_layout(); fig.savefig(out / "figE1_threshold.png"); plt.close(fig)

    # E2：切分比例與依時間切分
    fig, axes = plt.subplots(1, 2, figsize=wide)
    axes[0].errorbar(range(4), e2a["mean"], yerr=e2a["std"] * 1.96, fmt="o", color=BLUE, ms=9, capsize=5, lw=1.5)
    axes[0].set_xticks(range(4), e2a.切分); axes[0].set_xlabel("訓練/測試比例")
    axes[0].set_ylabel("測試集 AUC（10 次平均 ± 1.96 SD）" if not slide else "AUC（10 次平均 ± 1.96 SD）")
    axes[0].grid(axis="x", visible=False)
    vals = [e2b["random_auc"], e2b["time_auc"]]
    axes[1].bar([0, 1], vals, 0.5, color=[BLUE, ORANGE])
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=FS(14), fontweight="bold")
    axes[1].set_xticks([0, 1], ["隨機切分", "依時間切分"]); axes[1].set_ylim(0.5, 0.8)
    axes[1].set_ylabel("測試集 AUC"); axes[1].grid(axis="x", visible=False)
    nt(axes[1], f"時間切分：{df.date.min().date()}–{e2b['cut_date']} 訓練，之後測試")
    fig.tight_layout(); fig.savefig(out / "figE2_split.png"); plt.close(fig)

    # E3：分組
    fig, axes = plt.subplots(1, 2, figsize=wide, gridspec_kw={"width_ratios": [1, 1.6]})
    labs = ["全部資料\n二分類", "只比後 25%\nvs 前 25%"]
    vals = [R["e3"]["pooled_auc"], r_ext["AUC"]]
    axes[0].bar([0, 1], vals, 0.5, color=[BLUE, ORANGE])
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=FS(13))
    axes[0].set_xticks([0, 1], labs, fontsize=FS(11)); axes[0].set_ylim(0.5, 0.85); axes[0].set_ylabel("測試集 AUC")
    axes[0].grid(axis="x", visible=False)
    w = 0.38
    xs = np.arange(len(e3c))
    axes[1].bar(xs - w / 2, e3c.合併建模AUC, w, color=BLUE, label="合併建模")
    axes[1].bar(xs + w / 2, e3c.分開建模AUC, w, color=ORANGE, label="各頻道分開建模")
    axes[1].set_xticks(xs, [f"{c}\n{n:,}" for c, n in zip(e3c.頻道, e3c.n_test)], fontsize=FS(11))
    axes[1].set_ylim(0.5, 0.8); axes[1].set_ylabel("頻道內測試集 AUC"); axes[1].set_xlabel("頻道（下排為測試集篇數）")
    axes[1].legend(frameon=False, fontsize=FS(12), ncol=2, loc="upper left"); axes[1].grid(axis="x", visible=False)
    nt(axes[1], f"門檻 = 中位數 1,400；去除中間組後 n = {len(ext):,}")
    fig.tight_layout(); fig.savefig(out / "figE3_grouping.png"); plt.close(fig)

    # E4：特徵組合
    fig, ax = plt.subplots(figsize=(8.6, 6.2) if slide else (8, 4.8))
    names4 = list(FEATS)
    vals = e4.set_index("特徵組合").reindex(names4).AUC
    ax.bar(range(3), vals, 0.5, color=[BLUE, BLUE, ORANGE])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=FS(14), fontweight="bold")
    ax.set_xticks(range(3), [f.replace("（", "\n（") for f in names4]); ax.set_ylim(0.5, 0.8)
    ax.set_ylabel("測試集 AUC"); ax.grid(axis="x", visible=False)
    nt(ax, f"羅吉斯迴歸；門檻 = 中位數 1,400；n = {N:,}")
    fig.savefig(out / "figE4_features.png"); plt.close(fig)


draw(False)
with plt.rc_context(SLIDE_RC):
    draw(True)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o

(OUT / "exp_results.json").write_text(json.dumps(_clean(R), ensure_ascii=False, indent=2), encoding="utf-8")
print("done")
