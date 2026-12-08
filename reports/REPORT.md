# Customer Segmentation: Business Report

## Summary
We analysed 391,150 cleaned transactions from 4,334 customers of an online gift retailer (Dec 2010 to Dec 2011) and grouped the customers into four segments based on how recently, how often and how much they buy.

**The headline finding: 16% of customers (the Champions) generate 64% of revenue, while the 38% who are lapsed generate only 6.5%.** The average Champion spent about £8,150 over the year, roughly 23 times the £350 spent by the average lapsed customer. Retaining a small group of customers matters far more than spreading effort evenly.

## The four segments
| Segment | Customers | % of customers | % of revenue | Median days since last order | Median orders | Median spend |
|---|---|---|---|---|---|---|
| Champions | 686 | 15.8% | 64.0% | 8 | 10 | £3,715 |
| Loyal Regulars | 1,182 | 27.3% | 24.4% | 52 | 4 | £1,358 |
| New / Occasional | 820 | 18.9% | 5.1% | 17 | 2 | £467 |
| At Risk / Lapsed | 1,646 | 38.0% | 6.5% | 173 | 1 | £297 |

Total revenue in the cleaned data: £8.74 million.

## Recommendations
**Champions: protect them.** Losing even a few would hurt revenue noticeably. Offer early access to new stock, a loyalty or VIP scheme, personal service for the largest accounts, and ask for referrals.

**Loyal Regulars: grow them.** They already buy steadily but spend far less than Champions (median £1,358 versus £3,715). Bundles, volume discounts and cross-selling can lift their basket size. They are the pool from which future Champions come.

**New / Occasional: build the habit.** They ordered recently but only about twice. A welcome series and a timely second-purchase offer, sent before they drift away, can move them into Loyal Regulars.

**At Risk / Lapsed: win back selectively.** This is the biggest group but the least valuable per head. Run a low-cost reactivation email with a time-limited offer, measure the response, and stop spending on those who do not react.

## How the segments were built
1. Cleaning removed rows with no customer ID, duplicates, cancellations, invalid quantities and prices, and non-product lines such as postage (541,909 rows reduced to 391,150).
2. Each customer was summarised with Recency, Frequency and Monetary value (RFM).
3. The features were log-transformed and standardised so that a few very large buyers did not dominate.
4. K-Means clustering was run for 2 to 10 clusters. The silhouette score is highest at 2 clusters (0.43), but that only separates active from inactive customers. Four clusters (silhouette 0.34) give groups a marketing team can act on, so k = 4 was chosen deliberately.
5. PCA reduced the three features to two for plotting; the two components keep 94% of the information, so the 2-D chart is a reliable picture of the clusters.

## Limitations
- Cancelled orders were removed but the original purchases were kept, so a few customers appear larger than they were. Netting cancellations against orders would be more accurate.
- The data covers a single year, so seasonality (the Christmas peak) influences Recency and Frequency.
- Segments are a snapshot. They should be recalculated regularly as customers' behaviour changes.
- The analysis shows who buys, not why. Surveys or product-category data would add the reasons.

## Possible next steps
Add product-category and basket-size features, compare K-Means with Gaussian Mixture Models, and track how customers move between segments month to month.
