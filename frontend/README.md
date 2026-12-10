# Frontend (Streamlit)

A small web app for the Credit Risk project with two pages (tabs) and a light/dark switch:

- **Predict**: change any number on the left and the risk meter on the right updates by itself (no button).
- **Data dashboard**: KPIs and charts about the loan data (number of applications, default rate, default rate by
  loan grade / purpose / home ownership / age, loan amounts, and automatic key insights), with filters.
- **Light mode** switch at the top right.

## Run
1. Start the API (from the repository root):
   ```
   docker run --rm -p 8000:8000 credit-risk-api
   ```
2. In a second terminal, from this folder:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. The browser opens at http://localhost:8501.

The page looks for the API on ports 8000 and 9000 of this computer automatically.
Keep the `.streamlit` folder next to `app.py`: it holds the dark theme.

## Data dashboard
Copy `credit_risk_dataset.csv` into the `data/` folder (here, or the repository's top-level `data/` folder).
If the file is not found, the tab shows an upload box instead.

## Pointing it at a deployed API
Open the sidebar (the arrow at the top left) and change **API URL**, or set the `API_URL` environment variable
before running, for example to the address the deployment gives you (https://...). No code change is needed.

## Files
- `app.py`: the page, the prediction form and the light/dark switch
- `dashboard.py`: the data dashboard
- `.streamlit/config.toml`: theme settings
