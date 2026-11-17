"""AI Sales Forecasting — the Vercel edition.

Upload monthly sales (a CSV with a `month` column and numeric columns), pick a metric and a
horizon, and get a forecast with a chart, accuracy on held-out months and a CSV to download.

Stateless on purpose: serverless functions do not share memory between requests, so the parsed
dataset travels with the page (a hidden field) instead of living on the server. Forecasting is
Holt-Winters exponential smoothing written with numpy alone, so the function stays small and
starts fast.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
import zlib

import numpy as np
from flask import Flask, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB of CSV is plenty for monthly data

MAX_ROWS = 600

TEXT = {
    "en": {
        "dir": "ltr",
        "title": "AI Sales Forecasting",
        "lede": "Upload monthly sales and see where they are heading.",
        "upload": "Upload a sales CSV",
        "hint": "A column named <b>month</b> (e.g. 2025-01) and at least one numeric column.",
        "file": "CSV file",
        "metric": "Metric",
        "months": "Months ahead",
        "go": "Forecast",
        "again": "Forecast again",
        "sample": "Try it with sample data",
        "next": "Next month",
        "growth": "Change over the horizon",
        "accuracy": "Accuracy on the last months",
        "model": "Model",
        "history": "History",
        "forecast": "Forecast",
        "range": "Likely range",
        "download": "Download the forecast (CSV)",
        "table_month": "Month",
        "table_value": "Forecast",
        "table_low": "Low",
        "table_high": "High",
        "lang": "العربية",
        "err_month": "The CSV needs a column named “month”.",
        "err_numeric": "No numeric column was found next to “month”.",
        "err_rows": "At least 4 months of data are needed to forecast.",
        "err_read": "That file could not be read as CSV.",
        "err_state": "The dataset could not be read. Please upload the CSV again.",
        "foot": "Holt-Winters exponential smoothing · Flask on Vercel",
    },
    "ar": {
        "dir": "rtl",
        "title": "توقع المبيعات بالذكاء الاصطناعي",
        "lede": "ارفع مبيعاتك الشهرية واعرف إلى أين تتجه.",
        "upload": "ارفع ملف المبيعات CSV",
        "hint": "عمود باسم <b>month</b> (مثل 2025-01) وعمود رقمي واحد على الأقل.",
        "file": "ملف CSV",
        "metric": "المقياس",
        "months": "عدد الشهور القادمة",
        "go": "توقّع",
        "again": "توقّع من جديد",
        "sample": "جرّب ببيانات تجريبية",
        "next": "الشهر القادم",
        "growth": "التغيّر خلال الفترة",
        "accuracy": "الدقة على آخر الشهور",
        "model": "النموذج",
        "history": "السابق",
        "forecast": "التوقع",
        "range": "النطاق المحتمل",
        "download": "تحميل التوقع (CSV)",
        "table_month": "الشهر",
        "table_value": "التوقع",
        "table_low": "الأدنى",
        "table_high": "الأعلى",
        "lang": "English",
        "err_month": "يجب أن يحتوي الملف على عمود باسم “month”.",
        "err_numeric": "لم يتم العثور على عمود رقمي بجانب “month”.",
        "err_rows": "نحتاج إلى 4 شهور على الأقل للتوقع.",
        "err_read": "تعذّرت قراءة الملف كملف CSV.",
        "err_state": "تعذّرت قراءة البيانات. من فضلك ارفع الملف مرة أخرى.",
        "foot": "تنعيم أسّي (هولت-وينترز) · Flask على Vercel",
    },
}

SAMPLE = [
    ("2024-01", 120), ("2024-02", 135), ("2024-03", 128), ("2024-04", 150), ("2024-05", 162), ("2024-06", 158),
    ("2024-07", 171), ("2024-08", 180), ("2024-09", 176), ("2024-10", 190), ("2024-11", 205), ("2024-12", 232),
    ("2025-01", 141), ("2025-02", 153), ("2025-03", 149), ("2025-04", 171), ("2025-05", 184), ("2025-06", 180),
    ("2025-07", 196), ("2025-08", 204), ("2025-09", 199), ("2025-10", 214), ("2025-11", 231), ("2025-12", 262),
]


# ── Data ─────────────────────────────────────────────────────────────────────────────────────────
def to_number(text: str) -> float | None:
    text = (text or "").strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_csv(raw: bytes, t: dict) -> dict:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        rows = list(csv.DictReader(io.StringIO(text)))
    except csv.Error as exc:
        raise ValueError(t["err_read"]) from exc
    if not rows:
        raise ValueError(t["err_read"])
    fields = {name.strip().lower(): name for name in rows[0].keys() if name}
    if "month" not in fields:
        raise ValueError(t["err_month"])
    month_key = fields["month"]
    columns = {}
    for name in rows[0].keys():
        if not name or name == month_key:
            continue
        values = [to_number(r.get(name, "")) for r in rows[:MAX_ROWS]]
        good = [v for v in values if v is not None]
        if len(good) >= max(2, int(len(values) * 0.8)):
            columns[name.strip()] = values
    if not columns:
        raise ValueError(t["err_numeric"])
    months = [(r.get(month_key) or "").strip() for r in rows[:MAX_ROWS]]
    return {"months": months, "columns": columns}


def pack(data: dict) -> str:
    return base64.urlsafe_b64encode(zlib.compress(json.dumps(data, separators=(",", ":")).encode())).decode()


def unpack(token: str) -> dict:
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(token.encode())).decode())


def fill_gaps(values: list) -> np.ndarray:
    """Missing values are filled from their neighbours, so one blank cell does not stop a forecast."""
    y = np.array([np.nan if v is None else float(v) for v in values])
    idx = np.arange(len(y))
    ok = ~np.isnan(y)
    if ok.sum() == 0:
        return y
    y[~ok] = np.interp(idx[~ok], idx[ok], y[ok])
    return y


def next_months(last: str, n: int) -> list[str]:
    try:
        year, month = (int(p) for p in last.split("-")[:2])
    except ValueError:
        return [f"+{i}" for i in range(1, n + 1)]
    out = []
    for _ in range(n):
        month += 1
        if month > 12:
            year, month = year + 1, 1
        out.append(f"{year:04d}-{month:02d}")
    return out


# ── Forecasting ──────────────────────────────────────────────────────────────────────────────────
def holt_winters(y: np.ndarray, alpha: float, beta: float, gamma: float, season: int, horizon: int):
    """Additive Holt-Winters (no seasonality when season == 0). Returns one-step fits and the forecast."""
    n = len(y)
    if season:
        level = y[:season].mean()
        trend = (y[season:2 * season].mean() - y[:season].mean()) / season
        seas = list(y[:season] - level)
    else:
        level, trend, seas = y[0], y[1] - y[0], []
    fitted = np.empty(n)
    for i in range(n):
        s = seas[i % season] if season else 0.0
        fitted[i] = level + trend + s
        prev_level = level
        level = alpha * (y[i] - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        if season:
            seas[i % season] = gamma * (y[i] - level) + (1 - gamma) * s
    forecast = np.array([level + (h + 1) * trend + (seas[(n + h) % season] if season else 0.0) for h in range(horizon)])
    return fitted, forecast


def best_model(y: np.ndarray, horizon: int):
    season = 12 if len(y) >= 24 else 0
    grid = [0.1, 0.3, 0.5, 0.7, 0.9]
    best = None
    for a in grid:
        for b in [0.05, 0.1, 0.3, 0.5]:
            for g in (grid if season else [0.0]):
                fitted, _ = holt_winters(y, a, b, g, season, 0)
                start = season or 1
                err = float(np.mean((y[start:] - fitted[start:]) ** 2))
                if best is None or err < best[0]:
                    best = (err, a, b, g)
    _, a, b, g = best
    fitted, forecast = holt_winters(y, a, b, g, season, horizon)
    start = season or 1
    sigma = float(np.std(y[start:] - fitted[start:])) or float(np.std(y)) * 0.1
    return {"forecast": forecast, "sigma": sigma, "season": season, "params": (a, b, g)}


def holdout_mape(y: np.ndarray) -> float | None:
    """Accuracy measured honestly: refit without the last three months, then predict them."""
    k = 3
    if len(y) < 10:
        return None
    model = best_model(y[:-k], k)
    actual = y[-k:]
    mask = actual != 0
    if not mask.any():
        return None
    return float(np.mean(np.abs((actual[mask] - model["forecast"][mask]) / actual[mask])) * 100)


# ── Page ─────────────────────────────────────────────────────────────────────────────────────────
def fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}"


def chart(months: list[str], y: np.ndarray, future: list[str], fc: np.ndarray, sigma: float, t: dict) -> str:
    W, H, P = 960, 360, 48
    labels = months + future
    n = len(labels)
    band_hi = fc + 1.64 * sigma * np.sqrt(np.arange(1, len(fc) + 1))
    band_lo = fc - 1.64 * sigma * np.sqrt(np.arange(1, len(fc) + 1))
    lo = float(min(y.min(), band_lo.min()))
    hi = float(max(y.max(), band_hi.max()))
    pad = (hi - lo) * 0.08 or 1
    lo, hi = lo - pad, hi + pad
    X = lambda i: P + (W - 2 * P) * (i / max(1, n - 1))  # noqa: E731
    Y = lambda v: H - P - (H - 2 * P) * ((v - lo) / (hi - lo))  # noqa: E731
    hist = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(y))
    start = len(y) - 1
    fut = " ".join(f"{X(start + i):.1f},{Y(v):.1f}" for i, v in enumerate(np.concatenate([[y[-1]], fc])))
    band = " ".join(f"{X(start + 1 + i):.1f},{Y(v):.1f}" for i, v in enumerate(band_hi)) + " " + " ".join(
        f"{X(start + 1 + i):.1f},{Y(v):.1f}" for i, v in reversed(list(enumerate(band_lo)))
    )
    grid = ""
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        grid += f'<line x1="{P}" x2="{W - P}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="g"/><text x="{P - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{fmt(v)}</text>'
    step = max(1, n // 8)
    ticks = "".join(f'<text x="{X(i):.1f}" y="{H - P + 22}" text-anchor="middle">{html.escape(labels[i])}</text>' for i in range(0, n, step))
    dots = "".join(f'<circle cx="{X(start + 1 + i):.1f}" cy="{Y(v):.1f}" r="4" class="fd"/>' for i, v in enumerate(fc))
    return f"""<svg viewBox="0 0 {W} {H}" role="img" aria-label="{t['forecast']}">
      {grid}{ticks}
      <polygon points="{band}" class="band"/>
      <polyline points="{hist}" class="hist"/>
      <polyline points="{fut}" class="fut"/>{dots}
      <line x1="{X(start):.1f}" x2="{X(start):.1f}" y1="{P}" y2="{H - P}" class="now"/>
    </svg>
    <div class="legend"><span class="l1"></span>{t['history']}<span class="l2"></span>{t['forecast']}<span class="l3"></span>{t['range']}</div>"""


STYLE = """
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,'Segoe UI',Tahoma,Arial,sans-serif;background:#f4f6fb;color:#16203a}
.wrap{max-width:1080px;margin:0 auto;padding:28px 18px 60px}
header{background:linear-gradient(135deg,#1e3a8a,#6d28d9);color:#fff;border-radius:18px;padding:30px;display:flex;justify-content:space-between;gap:18px;align-items:flex-start}
header h1{margin:0 0 8px;font-size:30px}header p{margin:0;opacity:.9}
header a{color:#fff;border:1px solid rgba(255,255,255,.5);border-radius:999px;padding:8px 14px;text-decoration:none;white-space:nowrap}
.card{background:#fff;border-radius:16px;padding:24px;margin-top:20px;box-shadow:0 6px 24px rgba(22,32,58,.07)}
h2{margin:0 0 14px;font-size:20px;color:#1e3a8a}
label{display:block;font-weight:600;margin:10px 0 6px}
input[type=file],select,input[type=number]{width:100%;padding:11px;border:1px solid #cfd6e4;border-radius:10px;font-size:15px;background:#fff}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;align-items:end}
button,.btn{display:inline-block;background:#1e3a8a;color:#fff;border:0;border-radius:10px;padding:12px 22px;font-size:15px;cursor:pointer;text-decoration:none}
button:hover,.btn:hover{background:#172e6e}.ghost{background:#eef2ff;color:#1e3a8a}.ghost:hover{background:#e0e7ff}
.hint{color:#5b6478;font-size:14px;margin:6px 0 14px}.err{background:#fee2e2;color:#991b1b;padding:14px;border-radius:10px;margin-top:20px}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}
.metric{background:#f7f8fc;border-inline-start:4px solid #6d28d9;border-radius:12px;padding:16px}
.metric span{display:block;color:#5b6478;font-size:13px}.metric b{display:block;font-size:24px;margin-top:6px}
svg{width:100%;height:auto;display:block}svg text{font-size:11px;fill:#5b6478}
.g{stroke:#e6e9f2}.hist{fill:none;stroke:#1e3a8a;stroke-width:2.6}.fut{fill:none;stroke:#6d28d9;stroke-width:2.6;stroke-dasharray:7 6}
.fd{fill:#6d28d9}.band{fill:rgba(109,40,217,.12)}.now{stroke:#c7cbe0;stroke-dasharray:3 4}
.legend{display:flex;gap:16px;align-items:center;font-size:13px;color:#5b6478;margin-top:8px;flex-wrap:wrap}
.legend span{display:inline-block;width:22px;height:4px;border-radius:2px;margin-inline-end:6px}
.l1{background:#1e3a8a}.l2{background:#6d28d9}.l3{background:rgba(109,40,217,.25);height:10px!important}
table{width:100%;border-collapse:collapse;margin-top:12px}th,td{padding:10px;text-align:start;border-bottom:1px solid #edf0f6}th{color:#5b6478;font-weight:600}
footer{text-align:center;color:#8a91a5;font-size:13px;margin-top:30px}
"""


def page(lang: str, body: str) -> str:
    t = TEXT[lang]
    other = "en" if lang == "ar" else "ar"
    return f"""<!doctype html><html lang="{lang}" dir="{t['dir']}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{t['title']}</title><style>{STYLE}</style></head>
<body><div class="wrap"><header><div><h1>📈 {t['title']}</h1><p>{t['lede']}</p></div><a href="/?lang={other}">{t['lang']}</a></header>
{body}<footer>{t['foot']}</footer></div></body></html>"""


def upload_form(lang: str) -> str:
    t = TEXT[lang]
    return f"""<section class="card"><h2>📁 {t['upload']}</h2>
<form method="post" enctype="multipart/form-data"><input type="hidden" name="lang" value="{lang}">
<label>{t['file']}</label><input type="file" name="file" accept=".csv,text/csv" required>
<div class="hint">{t['hint']}</div>
<div class="row"><div><label>{t['months']}</label><input type="number" name="months" min="1" max="24" value="6"></div>
<div><button type="submit">🚀 {t['go']}</button></div></div></form>
<form method="post" style="margin-top:14px"><input type="hidden" name="lang" value="{lang}"><input type="hidden" name="sample" value="1">
<button class="ghost" type="submit">✨ {t['sample']}</button></form></section>"""


def result(lang: str, data: dict, column: str, months_ahead: int) -> str:
    t = TEXT[lang]
    months = data["months"]
    y = fill_gaps(data["columns"][column])
    if len(y) < 4 or np.isnan(y).all():
        raise ValueError(t["err_rows"])
    model = best_model(y, months_ahead)
    fc = model["forecast"]
    future = next_months(months[-1], months_ahead)
    sigma = model["sigma"]
    spread = 1.64 * sigma * np.sqrt(np.arange(1, months_ahead + 1))
    mape = holdout_mape(y)
    growth = (fc[-1] - y[-1]) / abs(y[-1]) * 100 if y[-1] else 0.0
    a, b, g = model["params"]
    kind = f"Holt-Winters ({'seasonal ×12' if model['season'] else 'trend'}) · α {a} β {b}" + (f" γ {g}" if model["season"] else "")
    rows = "".join(
        f"<tr><td>{m}</td><td>{fmt(v)}</td><td>{fmt(v - s)}</td><td>{fmt(v + s)}</td></tr>" for m, v, s in zip(future, fc, spread)
    )
    csv_text = "month,forecast,low,high\n" + "\n".join(f"{m},{v:.2f},{v - s:.2f},{v + s:.2f}" for m, v, s in zip(future, fc, spread))
    download = "data:text/csv;base64," + base64.b64encode(csv_text.encode()).decode()
    options = "".join(f'<option value="{html.escape(c)}"{" selected" if c == column else ""}>{html.escape(c)}</option>' for c in data["columns"])
    return f"""<section class="card"><div class="metrics">
<div class="metric"><span>{t['next']} · {future[0]}</span><b><bdi dir="ltr">{fmt(fc[0])}</bdi></b></div>
<div class="metric"><span>{t['growth']}</span><b><bdi dir="ltr">{growth:+.1f}%</bdi></b></div>
<div class="metric"><span>{t['accuracy']}</span><b><bdi dir="ltr">{'—' if mape is None else f'{100 - min(mape, 100):.1f}%'}</bdi></b></div>
<div class="metric"><span>{t['model']}</span><b style="font-size:15px">{kind}</b></div></div></section>
<section class="card"><h2>📊 {html.escape(column)}</h2>{chart(months, y, future, fc, sigma, t)}</section>
<section class="card"><h2>🗓️ {t['forecast']}</h2><table><tr><th>{t['table_month']}</th><th>{t['table_value']}</th><th>{t['table_low']}</th><th>{t['table_high']}</th></tr>{rows}</table>
<p><a class="btn" href="{download}" download="forecast-{html.escape(column)}.csv">⬇ {t['download']}</a></p></section>
<section class="card"><form method="post"><input type="hidden" name="lang" value="{lang}"><input type="hidden" name="data" value="{pack(data)}">
<div class="row"><div><label>{t['metric']}</label><select name="column">{options}</select></div>
<div><label>{t['months']}</label><input type="number" name="months" min="1" max="24" value="{months_ahead}"></div>
<div><button type="submit">🔁 {t['again']}</button></div></div></form></section>"""


@app.route("/", methods=["GET", "POST"])
def home():
    lang = request.values.get("lang", "en")
    lang = lang if lang in TEXT else "en"
    t = TEXT[lang]
    if request.method == "GET":
        return page(lang, upload_form(lang))
    try:
        months_ahead = max(1, min(24, int(request.form.get("months") or 6)))
        if request.form.get("sample"):
            data = {"months": [m for m, _ in SAMPLE], "columns": {"sales": [v for _, v in SAMPLE]}}
        elif request.form.get("data"):
            try:
                data = unpack(request.form["data"])
            except Exception as exc:  # a tampered or truncated field
                raise ValueError(t["err_state"]) from exc
        else:
            file = request.files.get("file")
            if not file:
                raise ValueError(t["err_read"])
            data = parse_csv(file.read(), t)
        column = request.form.get("column") or next(iter(data["columns"]))
        if column not in data["columns"]:
            column = next(iter(data["columns"]))
        return page(lang, result(lang, data, column, months_ahead) + upload_form(lang))
    except ValueError as exc:
        return page(lang, f'<div class="err">❌ {html.escape(str(exc))}</div>' + upload_form(lang)), 400


@app.route("/health")
def health():
    return {"ok": True}
