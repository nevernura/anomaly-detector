"""
generate_report.py
Module 3 — HTML report generator

Responsibility : Accept the raw DataFrame and the flagged DataFrame,
                 produce 4 matplotlib time-series charts (one per sensor),
                 and write a single self-contained report.html file.

Inputs  : df         — pd.DataFrame  (all 500 rows from sample_data.csv)
          flagged_df — pd.DataFrame  (anomalous rows from detect_anomalies.py)
Outputs : report.html written to disk (no external dependencies)
"""

import io
import base64
from datetime import datetime

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_FILE = "report.html"

SENSOR_META = {
    "temperature": {"label": "Temperature",  "unit": "°C",   "normal": (60, 120)},
    "pressure":    {"label": "Pressure",     "unit": "bar",  "normal": (2, 8)},
    "vibration":   {"label": "Vibration",    "unit": "mm/s", "normal": (0, 5)},
    "flow_rate":   {"label": "Flow Rate",    "unit": "m³/h", "normal": (10, 50)},
}

SEVERITY_COLOURS = {
    "Low":    "#FFC107",
    "Medium": "#FF8C00",
    "High":   "#DC3545",
}

SEVERITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}

NORMAL_LINE_COLOUR  = "#4A90D9"
NORMAL_BAND_COLOUR  = "#EAF3FB"
CHART_BG            = "#FAFAFA"
GRID_COLOUR         = "#E5E5E5"


# ─────────────────────────────────────────────────────────────────────────────
# Chart generation
# ─────────────────────────────────────────────────────────────────────────────

def build_chart(df: pd.DataFrame, flagged_df: pd.DataFrame,
                sensor: str) -> str:
    """
    Build a time-series chart for one sensor.
    Normal readings shown as a blue line.
    Anomalous points overlaid as coloured scatter dots (Low/Medium/High).
    Normal operating band shown as a shaded region.
    Returns a base64-encoded PNG string ready for embedding in HTML.
    """
    meta = SENSOR_META[sensor]
    timestamps = pd.to_datetime(df["timestamp"])

    fig, ax = plt.subplots(figsize=(10, 3.2))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    # Normal operating band (shaded)
    low, high = meta["normal"]
    ax.axhspan(low, high, color=NORMAL_BAND_COLOUR, alpha=0.6, zorder=1)
    ax.axhline(low,  color=NORMAL_LINE_COLOUR, linewidth=0.6,
               linestyle="--", alpha=0.5, zorder=2)
    ax.axhline(high, color=NORMAL_LINE_COLOUR, linewidth=0.6,
               linestyle="--", alpha=0.5, zorder=2)

    # Full sensor trace
    ax.plot(timestamps, df[sensor],
            color=NORMAL_LINE_COLOUR, linewidth=1.0,
            alpha=0.85, zorder=3, label="Reading")

    # Anomaly scatter — plotted Low → Medium → High so High dots sit on top
    if not flagged_df.empty:
        sensor_flags = flagged_df[flagged_df["sensor"] == sensor].copy()
        for severity in ["Low", "Medium", "High"]:
            subset = sensor_flags[sensor_flags["severity"] == severity]
            if subset.empty:
                continue
            ax.scatter(
                pd.to_datetime(subset["timestamp"]),
                subset[sensor],
                color=SEVERITY_COLOURS[severity],
                s=55, zorder=5, label=severity,
                edgecolors="white", linewidths=0.5,
            )

    # Axes formatting
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, fontsize=8)
    ax.tick_params(axis="y", labelsize=8)

    ax.set_title(f"{meta['label']} ({meta['unit']})",
                 fontsize=11, fontweight="bold",
                 loc="left", pad=8, color="#222222")
    ax.set_xlabel("Time", fontsize=8, color="#666666")
    ax.set_ylabel(meta["unit"], fontsize=8, color="#666666")

    ax.grid(True, color=GRID_COLOUR, linewidth=0.5, linestyle="-")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOUR)

    # Legend — only unique labels
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h
    ax.legend(seen.values(), seen.keys(),
              fontsize=8, loc="upper right",
              framealpha=0.85, edgecolor=GRID_COLOUR)

    plt.tight_layout(pad=1.2)

    # Encode to base64
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130,
                facecolor=CHART_BG, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# HTML assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_summary_table(flagged_df: pd.DataFrame) -> str:
    """
    Build the HTML anomaly summary table.
    Rows sorted by timestamp. Severity cells colour-coded.
    """
    if flagged_df.empty:
        return "<p>No anomalies detected.</p>"

    severity_bg = {
        "Low":    "#FFF8E1",
        "Medium": "#FFF0D6",
        "High":   "#FEE8E8",
    }
    severity_text = {
        "Low":    "#7A5C00",
        "Medium": "#8A3E00",
        "High":   "#8B1A1A",
    }

    display_cols = [
        "timestamp", "sensor", sensor_value_col := "observed_value",
        "expected_range", "severity", "recommended_action",
    ]

    # Build observed_value and expected_range columns for display
    rows_html = []
    sorted_df = flagged_df.sort_values("timestamp").reset_index(drop=True)

    for _, row in sorted_df.iterrows():
        sensor = row["sensor"]
        meta   = SENSOR_META[sensor]
        obs    = round(row[sensor], 2)
        lo, hi = meta["normal"]
        sev    = row["severity"]

        bg   = severity_bg.get(sev, "#fff")
        fg   = severity_text.get(sev, "#000")

        rows_html.append(f"""
        <tr>
          <td>{row['timestamp']}</td>
          <td>{meta['label']}</td>
          <td>{obs} {meta['unit']}</td>
          <td>{lo} – {hi} {meta['unit']}</td>
          <td style="background:{bg};color:{fg};font-weight:500;
                     text-align:center;">{sev}</td>
          <td>{row['recommended_action']}</td>
        </tr>""")

    return f"""
    <table>
      <thead>
        <tr>
          <th>Timestamp</th>
          <th>Sensor</th>
          <th>Observed value</th>
          <th>Expected range</th>
          <th>Severity</th>
          <th>Recommended action</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>"""


def build_stat_cards(df: pd.DataFrame, flagged_df: pd.DataFrame) -> str:
    """Four summary stat cards shown at the top of the report."""
    total       = len(flagged_df)
    high_count  = len(flagged_df[flagged_df["severity"] == "High"])
    sensors_hit = flagged_df["sensor"].nunique() if not flagged_df.empty else 0
    period      = f"{df['timestamp'].iloc[0][:10]} – {df['timestamp'].iloc[-1][:10]}"

    cards = [
        ("Total anomalies",   str(total),       "#4A90D9"),
        ("High severity",     str(high_count),  "#DC3545"),
        ("Sensors affected",  str(sensors_hit), "#FF8C00"),
        ("Period covered",    period,            "#2E7D32"),
    ]

    html = '<div class="cards">'
    for label, value, colour in cards:
        html += f"""
        <div class="card">
          <div class="card-value" style="color:{colour};">{value}</div>
          <div class="card-label">{label}</div>
        </div>"""
    html += "</div>"
    return html


def generate_report(df: pd.DataFrame, flagged_df: pd.DataFrame) -> None:
    """
    Orchestrate chart generation and HTML assembly.
    Writes a fully self-contained report.html to disk.
    """
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("[generate_report] Building charts ...")
    charts_html = ""
    for sensor in SENSOR_META:
        b64 = build_chart(df, flagged_df, sensor)
        charts_html += (
            f'<div class="chart-wrap">'
            f'<img src="data:image/png;base64,{b64}" '
            f'alt="{sensor} chart" class="chart-img"/>'
            f'</div>\n'
        )

    print("[generate_report] Building summary table ...")
    table_html = build_summary_table(flagged_df)
    cards_html = build_stat_cards(df, flagged_df)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Equipment Anomaly Report</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 14px;
      color: #222;
      background: #F5F6F8;
      padding: 32px 24px;
    }}
    .container {{ max-width: 1060px; margin: 0 auto; }}

    /* ── Header ── */
    header {{
      background: #1B2A3B;
      color: #fff;
      padding: 24px 28px;
      border-radius: 10px;
      margin-bottom: 24px;
    }}
    header h1 {{ font-size: 20px; font-weight: 600; margin-bottom: 4px; }}
    header p  {{ font-size: 12px; color: #94A3B8; }}

    /* ── Stat cards ── */
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin-bottom: 28px;
    }}
    .card {{
      background: #fff;
      border: 1px solid #E5E7EB;
      border-radius: 8px;
      padding: 16px 18px;
    }}
    .card-value {{ font-size: 26px; font-weight: 700; }}
    .card-label {{ font-size: 12px; color: #666; margin-top: 4px; }}

    /* ── Sections ── */
    .section {{
      background: #fff;
      border: 1px solid #E5E7EB;
      border-radius: 10px;
      padding: 22px 24px;
      margin-bottom: 24px;
    }}
    .section h2 {{
      font-size: 15px;
      font-weight: 600;
      color: #1B2A3B;
      margin-bottom: 16px;
      padding-bottom: 10px;
      border-bottom: 1px solid #F0F0F0;
    }}

    /* ── Charts ── */
    .chart-wrap  {{ margin-bottom: 16px; }}
    .chart-img   {{ width: 100%; border-radius: 6px; display: block; }}

    /* ── Table ── */
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    thead tr {{ background: #F8F9FB; }}
    th {{
      text-align: left;
      padding: 10px 12px;
      font-weight: 600;
      color: #444;
      border-bottom: 1px solid #E5E7EB;
      white-space: nowrap;
    }}
    td {{
      padding: 9px 12px;
      border-bottom: 1px solid #F0F0F0;
      vertical-align: top;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td      {{ background: #FAFBFC; }}

    /* ── Footer ── */
    footer {{
      text-align: center;
      font-size: 11px;
      color: #999;
      margin-top: 16px;
    }}
  </style>
</head>
<body>
<div class="container">

  <header>
    <h1>Equipment Anomaly Detection Report</h1>
    <p>Refinery sensor analysis &nbsp;·&nbsp; Generated: {generated_at}</p>
  </header>

  {cards_html}

  <div class="section">
    <h2>Sensor time-series — anomalies highlighted</h2>
    {charts_html}
  </div>

  <div class="section">
    <h2>Anomaly summary ({len(flagged_df)} flagged readings)</h2>
    {table_html}
  </div>

  <footer>
    Equipment Anomaly Detector &nbsp;·&nbsp; SDLC Workshop Demo
    &nbsp;·&nbsp; Deployed via GitHub Pages
  </footer>

</div>
</body>
</html>"""

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[generate_report] {OUTPUT_FILE} written "
          f"({len(html):,} characters).")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df       = pd.read_csv("sample_data.csv")
    from detect_anomalies import detect_anomalies
    flagged  = detect_anomalies(df)
    generate_report(df, flagged)
    print("Open report.html in your browser to view the report.")
