# Data Dictionary

**Source:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle, CC BY-NC-SA 4.0). Raw files are in `data/raw/`, unmodified.
**Unit of analysis:** one delivered order (96,470 orders; 77,176 in the training set).
**Built by:** `src/features.py` (fixed cleaning rules and features) and `src/preprocessing.py` (steps learned from training data).

Missing values and ranges below are measured on the **training set**.

## 1. Target

| Name | Type | Definition |
|---|---|---|
| `is_late` | binary (0/1) | 1 if the order was delivered on a calendar day **after** the estimated delivery day. 6.77% of training orders are late |

## 2. Model input features (23 built, 22 used)

All are known **at checkout**. "Main item" is the most expensive item in the order, which stands for the order's product and seller.

| Feature | Type | Meaning | Built from | Missing | Range or values | Preprocessing |
|---|---|---|---|---|---|---|
| `purchase_month` | integer | Month of purchase (1–12) | orders | 0 | 1–12 | **not used by the models** (Step 5, E15): it only helps under random cross-validation |
| `purchase_weekday` | integer | Day of week (0 = Monday) | orders | 0 | 0–6 | impute, scale |
| `purchase_hour` | integer | Hour of purchase | orders | 0 | 0–23 | impute, scale |
| `promised_days` | integer | Days from purchase to the delivery date promised to the customer | orders | 0 | 3–156 (median 24) | impute, scale |
| `handling_days` | float | Days the seller has to hand the order to the carrier (latest item deadline) | order items | 0 | 2–60 (median 6.0); clipped at 60 | impute, scale |
| `n_items` | integer | Number of items | order items | 0 | 1–20 | impute, scale |
| `n_products` | integer | Number of distinct products | order items | 0 | 1–8 | impute, scale |
| `n_sellers` | integer | Number of distinct sellers | order items | 0 | 1–5 | impute, scale |
| `price_total` | float (BRL) | Total price of the items | order items | 0 | 0.85–13,440 (median 87) | impute, log1p, scale |
| `freight_total` | float (BRL) | Total shipping cost | order items | 0 | 0–1,795 (median 17) | impute, log1p, scale |
| `freight_ratio` | float | Shipping cost ÷ price | order items | 0 | 0–21.4 (median 0.22) | impute, log1p, scale |
| `weight_total_g` | float (g) | Total weight of the items | order items, products | 21 (0.03%) | 2–154,200 (median 750) | impute, log1p, scale |
| `volume_total_cm3` | float (cm³) | Total package volume (length × height × width) | order items, products | 16 (0.02%) | 168–1,476,000 | impute, log1p, scale |
| `category` | categorical | Main item's category (English name) | products, translation | 0 (`unknown` for 1.4%) | 74 categories | impute, one-hot; < 0.5% → infrequent |
| `product_photos_qty` | integer | Photos of the main item | products | 1,088 (1.41%) | 1–19 | impute, scale |
| `product_description_length` | integer | Characters in the main item's description | products | 1,088 (1.41%) | 4–3,992 | impute, log1p, scale |
| `seller_id` | identifier | Main item's seller; used **only** through the two seller features below | order items | 0 | 2,847 sellers | see section 3 |
| `customer_state` | categorical | Customer's state | customers | 0 | 27 states | one-hot; < 0.5% → infrequent |
| `seller_state` | categorical | Main seller's state | sellers | 0 | 22 states | one-hot; < 0.5% → infrequent |
| `same_state` | binary | 1 if customer and main seller are in the same state | customers, sellers | 0 | 0/1 (36% same) | impute, scale |
| `distance_km` | float (km) | Straight-line distance from the main seller to the customer, between zip-prefix centres | geolocation | 380 (0.49%) | 0–3,400 (median 434) | impute, log1p, scale |
| `payment_type` | categorical | Method of the largest payment | payments | 1 | credit_card, boleto, voucher, debit_card | impute, one-hot |
| `payment_installments` | integer | Highest number of instalments | payments | 1 | 1–24 | impute, scale |

## 3. Features learned inside the pipeline

| Feature | Meaning | How it is learned |
|---|---|---|
| `seller_late_rate` | The seller's historical late rate, smoothed toward the overall rate for sellers with few orders | `TargetEncoder`, fitted on training folds only. During fitting it is cross-fitted (5 internal folds), so an order's own label never enters its own value. Unseen sellers get the overall rate. Standardised when the pipeline scales (fix in Step 7, experiment log E26) |
| `seller_order_count` | How many training orders the seller had | Counted on the training folds; unseen sellers get 0; then log1p and scaled |

After preprocessing, the model sees **80 columns**: 17 numeric, 61 one-hot columns (category 28, customer state 19, seller state 9, payment type 5; each count includes one "infrequent" column for the grouped rare values), and 2 seller features. (With `purchase_month`, used only in the Step 4 and 5 experiments, there are 81.)

## 4. Fixed cleaning rules

These are applied in `src/features.py`. They learn nothing from the data, so they cannot leak.

| Rule | Reason (EDA §2.3) |
|---|---|
| Product weight of 0 g → missing | 4 products; nothing weighs 0 g |
| 0 payment instalments → 1 | 2 payments; at least one instalment is always paid |
| Payment type `not_defined` → missing | 3 payments |
| `handling_days` clipped at 60 | 12 items had deadlines more than 60 days away, up to 1,052 |
| Geolocation points outside Brazil discarded; remaining points averaged per zip prefix | 42 points outside Brazil; 26% duplicate rows |
| Missing category → `unknown`; untranslated category → Portuguese name | 610 products without a category; 2 categories without a translation |

## 5. Columns that are not features

| Column | Why not |
|---|---|
| `order_id` | Identifier |
| `order_purchase_timestamp` | Kept for the time-based evaluation; weekday and hour are features (the month was dropped in Step 5) |
| Delivery dates, carrier date, approval time, order status | Known only after checkout: **leakage** (problem statement §7). Adding the carrier pickup date raises validation PR-AUC from 0.17 to 0.32 (`notebooks/02_preprocessing.ipynb`) |
| Review score and comments | Written after delivery: **leakage** |
| Customer and seller city, zip prefix | Represented through state and distance; zip prefixes are too fine-grained |
| `customer_unique_id` | Only 2,997 repeat customers; too few for customer-history features |
