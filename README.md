# Customer Segmentation and Business Intelligence System

Groups online-retail customers by buying behaviour using **RFM analysis, K-Means clustering and PCA**, and presents the results in an interactive **Streamlit dashboard**.

Tech4Youth ML/AI Engineering Track, Capstone Project 3 (Unsupervised Machine Learning).

**Live dashboard:** _https://customer-segmentation-spvib896ym8ix4fuabb8cd.streamlit.app/_

## The problem
A retailer that treats every customer the same wastes marketing spend on people who will not return and under-rewards its best customers. This project discovers natural customer groups, with no predefined labels, so each group can be handled differently.

## Dataset
[Online Retail (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/352/online+retail): 541,909 transactions from a UK online gift retailer, 1 Dec 2010 to 9 Dec 2011.
After cleaning: **391,150 transactions from 4,334 customers**.

## Method
1. **Clean**: drop rows with no CustomerID, duplicates, cancellations, zero/negative quantity or price, and non-product codes (postage, bank charges).
2. **Engineer RFM features** per customer: Recency (days since last order), Frequency (number of orders), Monetary (total spend).
3. **Scale**: `log1p` to tame heavy skew, then `StandardScaler`.
4. **Choose k** with the Elbow Method and Silhouette Score.
5. **Cluster** with K-Means (k = 4).
6. **Visualise** with PCA (2 components explain 94% of the variance).
7. **Interpret** each cluster and turn it into a business recommendation.

## Results
| Segment | Customers | Share of revenue | Typical customer |
|---|---|---|---|
| Champions | 686 (16%) | **64%** | ordered 8 days ago, 10 orders, £3,715 |
| Loyal Regulars | 1,182 (27%) | 24% | 52 days ago, 4 orders, £1,358 |
| New / Occasional | 820 (19%) | 5% | 17 days ago, 2 orders, £467 |
| At Risk / Lapsed | 1,646 (38%) | 6% | 173 days ago, 1 order, £297 |

Silhouette score at k = 4 is 0.337. k = 2 scores higher (0.434) but only separates active from inactive customers, which is too coarse to act on. See the notebook for the full reasoning.

Figures are in `reports/figures/`. The business write-up is in [`reports/REPORT.md`](reports/REPORT.md).

## Project structure
```
app.py                          Streamlit dashboard
customer_segmentation.ipynb     Full analysis: EDA, elbow, silhouette, PCA, interpretation
train.py                        Re-trains everything from the raw data file
src/segmentation.py             Cleaning, RFM, segment naming, prediction helper
models/                         Trained scaler + K-Means model + cluster names
data/                           Small processed files used by the dashboard
reports/                        Figures, metrics and the business report
```

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The dashboard only needs the small files already in `data/` and `models/`.

To retrain from scratch, download `Online Retail.xlsx` from the UCI link above into `data/`, then:
```bash
python train.py "data/Online Retail.xlsx"
```

## Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub.
2. At share.streamlit.io choose **Create app**, select the repo and branch `main`, and set **Main file path** to `app.py`.
3. Deploy. No secrets are needed.

`scikit-learn` is pinned in `requirements.txt` to the version the model was trained with, because saved models can fail to load under a different version.

## Limitations
- Cancelled orders are removed, but the original purchase is kept, so a few customers look larger than they really were.
- One year of data, so Christmas seasonality affects Recency and Frequency.
- K-Means assumes roughly round, similar-sized clusters; other algorithms could be compared.
