# 📦 Supply Chain Delivery Cost Prediction — Regression Model Showdown

An interactive Streamlit dashboard that generates synthetic supply chain data to demonstrate **why Lasso outperforms Ridge, which outperforms plain Linear Regression** when operational metrics are sparse and multicollinear. Decision Tree family algorithms are benchmarked alongside.

---

## 🎯 Thesis

> In a logistics dataset with **200+ tracked operational metrics** but only **5 true cost drivers**, Lasso (L1 regularisation) will outperform Ridge (L2), which in turn will outperform OLS — each by **≥2 R² points**.

## 📊 Results (Default Settings)

| Model               | RMSE ($)    | R² Score | Notes                          |
|---------------------|-------------|----------|--------------------------------|
| **Lasso Regression**| $64,305     | 0.8250   | Zeroes out 184/200 metrics     |
| Ridge Regression    | $68,332     | 0.8024   | Shrinks all, drops none        |
| Linear Regression   | $77,820     | 0.7437   | Overfits on noise              |
| Gradient Boosting   | $82,495     | 0.7119   | Best among tree-based          |
| Random Forest       | $89,274     | 0.6627   |                                |
| AdaBoost            | $95,611     | 0.6131   |                                |
| Decision Tree       | $136,115    | 0.2158   | Severe overfitting             |

**R² Gaps:** Ridge over OLS = **+5.87 points** | Lasso over Ridge = **+2.26 points**

---

## 🧠 Why It Works

The synthetic data is engineered with three properties that create a clear separation between the three linear models:

1. **Sparsity** — Only 5 of 200 features carry true signal. Lasso's L1 penalty can set irrelevant coefficients to exactly zero, while Ridge can only shrink them toward zero.

2. **Heavy Multicollinearity** — 40% of features (80 metrics) are near-exact copies of the 5 true drivers (Gaussian noise σ=0.05). This destabilises OLS coefficient estimates, making unregularised regression the weakest performer.

3. **High Feature-to-Sample Ratio** — 200 features for 1,000 shipments. OLS has too many degrees of freedom; regularisation constrains the model to generalise better.

---

## 🏗️ Dashboard Structure

The app tells the story across **5 chapters**:

| Chapter | Content |
|---------|---------|
| **Ch 1 — The Dataset** | Data preview, sparsity plot, correlation heatmap, and why this data favours Lasso |
| **Ch 2 — The Showdown** | Colour-coded scoreboard with auto thesis verification and R² gap display |
| **Ch 3 — Visual Deep Dive** | 5 tabs: RMSE bars, R² bars, Actual vs Predicted scatter, Coefficient Analysis, Residual Analysis |
| **Ch 4 — Business Impact** | Cost-of-error calculator showing dollar savings from Lasso, and a complexity-vs-performance scatter |
| **Ch 5 — Takeaways** | Summary table with operational recommendations |

All parameters are tuneable via sidebar sliders — sample size, feature count, noise, regularisation strength, and random seed.

---

## 🚀 Quick Start

### Local

```bash
# Clone the repo
git clone https://github.com/<your-username>/supply-chain-regression-showdown.git
cd supply-chain-regression-showdown

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py
```

### Deploy on Streamlit Cloud

1. Push this repo to GitHub (only `app.py`, `requirements.txt`, and `README.md` needed)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Select your repo → Branch: `main` → Main file: `app.py`
4. Click **Deploy**

The app will be live at `https://<your-app>.streamlit.app` within 1–2 minutes.

---

## 📁 Project Structure

```
supply-chain-regression-showdown/
├── app.py               # Full Streamlit dashboard (single-file)
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## ⚙️ Tuneable Parameters

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| Shipments | 1,000 | 500–5,000 | More samples → all models improve; gaps shrink |
| Total Metrics | 200 | 50–300 | More features → OLS degrades faster |
| True Drivers | 5 | 3–15 | Fewer drivers → stronger Lasso advantage |
| Noise (×$1K σ) | 60 | 10–120 | More noise → all R² drop; gaps widen |
| Ridge α | 100 | 1–500 | Higher → more shrinkage; too high → underfitting |
| Lasso α | 5,000 | 100–10,000 | Higher → more features zeroed; sweet spot ~5,000 |

---

## 🔬 Methodology

- **Data:** NumPy-generated with controlled sparsity and multicollinearity
- **Target:** Delivery cost per shipment (USD)
- **Scaling:** StandardScaler applied to linear models only (tree-based are scale-invariant)
- **Split:** Holdout test set (default 20%), seeded for reproducibility
- **Metrics:** RMSE and R² on test set only (no data leakage)
- **Models:** scikit-learn implementations with default hyperparameters except where noted

---

## 🏭 Supply Chain Feature Names (first 30)

The dataset uses realistic supply chain terminology:

`Distance_KM`, `Package_Weight_KG`, `Warehouse_Processing_Hrs`, `Carrier_Rating`, `Route_Complexity_Score`, `Order_Volume_Daily`, `Fuel_Cost_Index`, `Weather_Severity_Index`, `Port_Congestion_Level`, `Customs_Clearance_Days`, `Vehicle_Age_Years`, `Driver_Experience_Yrs`, `Loading_Dock_Wait_Hrs`, `Cross_Dock_Flag`, `Temperature_Sensitive`, `Hazmat_Flag`, `Last_Mile_Distance_KM`, `Return_Rate_Pct`, `Inventory_Turnover_Ratio`, `Supplier_Lead_Time_Days`, `Demand_Forecast_Accuracy`, `Safety_Stock_Level`, `Avg_Transit_Speed_KPH`, `Number_of_Stops`, `Packaging_Type_Score`, `Insurance_Tier`, `SLA_Priority_Level`, `Hub_Throughput_Volume`, `Fleet_Utilization_Pct`, `Backorder_Rate_Pct`

Remaining 170 features are auto-labelled `Metric_31` through `Metric_200`.

---

## 📜 License

MIT — use freely for education, portfolios, or presentations.

---

## 🤝 Contributing

PRs welcome! Ideas for extensions:
- Add XGBoost / LightGBM / CatBoost
- Add cross-validated scoring
- Add feature importance comparison (SHAP values)
- Add time-series version with seasonal delivery patterns
- Add multi-output prediction (delivery time + cost)
