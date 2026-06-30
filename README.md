\# House Price Intelligence Dashboard



A modern, dark-themed Streamlit app that predicts residential house prices using a

trained Random Forest Regressor, with an interactive Plotly analytics dashboard,

feature importance explainability, and downloadable prediction reports.



\## Features



\- Modern dark UI with custom CSS (glassmorphism cards, gradient hero, animated KPIs)

\- Sidebar inputs for property attributes (area, rooms, build year, location, etc.)

\- Beautiful gradient prediction card with an estimated price range

\- 4-tab interactive Plotly dashboard: Price Trends, Location Insights, Property Mix, Model Insights

\- Feature importance visualization (Random Forest)

\- Correlation heatmap and raw dataset explorer

\- Downloadable \*\*PDF\*\* prediction report (styled, table-based) + Markdown report + CSV dataset export



\## Folder contents



```

house\_price\_app/

├── app.py                # Streamlit application

├── house\_model.pkl       # Trained RandomForestRegressor

├── scaler.pkl            # StandardScaler (saved during training)

├── label\_encoders.pkl    # LabelEncoders per categorical column

├── House\_price.csv       # Training dataset (used for dashboard charts)

└── requirements.txt      # Python dependencies

```



Keep all files in the \*\*same folder\*\* — the app loads them by relative path.



\## Run locally



```bash

cd house\_price\_app

pip install -r requirements.txt

streamlit run app.py

```



Then open the URL Streamlit prints (usually `http://localhost:8501`).



\## Deploy for your portfolio / LinkedIn



\*\*Streamlit Community Cloud (free, easiest):\*\*

1\. Push this folder to a public GitHub repo.

2\. Go to share.streamlit.io → "New app" → select the repo, branch, and `app.py`.

3\. Deploy. You'll get a public URL to put on your resume/LinkedIn/GitHub README.



\*\*Other options:\*\* Hugging Face Spaces (Streamlit SDK), Render, or Railway — all work

the same way: push the repo, point to `app.py`, install from `requirements.txt`.



\## Model notes



\- Trained on the included `House\_price.csv` (1,124 listings, 8 features).

\- Features used (in order): `Area\_SqFt, Rooms, Build\_Year, Location, Street\_Type,

&#x20; Furnishing, Property\_Type, Has\_Pool`.

\- Categorical columns are label-encoded using the saved `label\_encoders.pkl`

&#x20; before being passed to the Random Forest model (the model was trained on

&#x20; raw/unscaled features, so `scaler.pkl` is kept for reference but not required

&#x20; for prediction).

\- The "likely range" shown on the prediction card is the 10th–90th percentile

&#x20; spread across all trees in the forest, giving a simple uncertainty estimate.



\## Customizing



\- Update colors/fonts in the `<style>` block at the top of `app.py`.

\- Add more tabs/charts inside the `tab1`–`tab4` sections of the dashboard.

\- Swap in a different trained model by replacing `house\_model.pkl` (keep the

&#x20; same feature order, or update `FEATURE\_ORDER` in `app.py`).

