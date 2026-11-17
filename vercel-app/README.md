# Sales Forecasting — Vercel edition

A stateless rebuild of the forecasting web app for Vercel's Python functions.

- Upload a CSV with a `month` column (e.g. `2025-01`) and numeric columns, choose the metric and
  how many months ahead; or try the built-in sample data.
- Forecasts with Holt-Winters exponential smoothing (seasonal when there are 24+ months),
  shows accuracy on the last three months, a chart with the likely range and a CSV download.
- English and Arabic (`?lang=ar`).
- Stateless: the dataset travels with the page, so it works on serverless functions
  (the old version kept it in server memory and lost it between requests).

## Deploy

Vercel → Add New → Project → import this repository → **Root Directory: `vercel-app`** → Deploy.
No settings or environment variables are needed.
