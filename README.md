# Hotel Revenue Auditflow

This is a Streamlit app for hotel revenue fraud risk scoring.

## Main file

Use this file as the Streamlit entry point:

```text
streamlit_app.py
```

## Required input columns

The uploaded Excel or CSV file should include:

```text
hotel_id
price
seasonality
market_trend
competitor_price
observed_revenue
```

It should also include either:

```text
day
```

or:

```text
date
```

## Deploy on Streamlit Cloud

1. Upload this folder to a GitHub repository.
2. Go to https://share.streamlit.io.
3. Create a new app from the GitHub repository.
4. Set the main file path to:

```text
streamlit_app.py
```

5. Deploy the app.

Streamlit Cloud will install the packages listed in `requirements.txt`.
