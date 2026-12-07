# 線上新聞分享數之影響因素分析

以 UCI Online News Popularity（Mashable 新聞，清理後 38,462 篇）分析什麼樣的文章比較容易被分享。
「熱門」定義為分享數達 1,400 次（樣本中位數）以上。

## 研究問題與主要結果

| 子議題 | 方法 | 主要結果 |
|---|---|---|
| 一、週末發文 | Mann-Whitney U、卡方、CMH | 週末熱門比例 71.6%，平日 50.4%；控制頻道後勝算比 2.53 |
| 二、新聞頻道 | 卡方、調整後殘差、兩兩比較（Bonferroni） | 頻道間差異顯著（Cramér's V = 0.25），21 對中 20 對不同 |
| 三、預測熱門 | 羅吉斯迴歸 | 測試集 AUC = 0.685 |
| 四、內容特徵 | 主成分分析、主成分分數迴歸 | 4 個主成分解釋 49.7% 變異；對分享數的額外解釋力 0.88% |

## 程式

| 檔案 | 內容 |
|---|---|
| `code/analysis.py` | 資料清理、四個子議題的檢定與模型、結果圖 |
| `code/experiments.py` | 第三子議題的預測實驗（門檻、切分、分組、特徵組合） |
| `code/figures.py` | 資料概述的敘述統計圖 |

## 重現

1. 依 [data/README.md](data/README.md) 下載資料。
2. `pip install -r requirements.txt`
3. 依序執行：

```
python code/analysis.py
python code/analysis.py --slides
python code/experiments.py
python code/figures.py
```

圖中的中文字型使用 Microsoft JhengHei（Windows 內建）。

## 資料來源

Fernandes, K., Vinagre, P., Cortez, P., & Sernadela, P. (2015). *Online news popularity* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5NS3V
