"""Draws the charts in /charts from the files in /data. Run after model.py."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
R = json.load(open(ROOT / "data/results.json")); m = pd.read_csv(ROOT / "data/monthly.csv"); f = pd.read_csv(ROOT / "data/forecast.csv")
RED, BLUE, GREY = "#BE3929", "#1F7FB5", "#9A9CA5"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlelocation": "left"})
def save(n): plt.tight_layout(); plt.savefig(ROOT / f"charts/{n}.png", dpi=150); plt.close()
plt.figure(figsize=(11, 4.6)); plt.plot(m.month, m.visitors / 1e3, color=RED, lw=2.5, marker="o", ms=5); plt.ylim(0); plt.xticks(rotation=60); plt.ylabel("Visitors (thousands)"); plt.title("Monthly footfall (simulated)"); plt.grid(axis="y", alpha=.3); save("monthly_footfall")
plt.figure(figsize=(11, 4.6)); plt.plot(m.month, m.rpv, color=BLUE, lw=2.5, marker="o", ms=5); plt.ylim(0, 900); plt.xticks(rotation=60); plt.ylabel("Tk per visitor"); plt.title("Revenue per visitor (simulated)"); plt.grid(axis="y", alpha=.3); save("revenue_per_visitor")
u = pd.DataFrame(R["ride_util"]).T[["Regular weekday", "Fri-Sat"]] * 100
u.plot.barh(figsize=(10, 4.8), color=[RED, GREY]); plt.xlabel("Share of daily capacity used (%)"); plt.title("Ride use, December 2025 to November 2026 (simulated)"); plt.gca().invert_yaxis(); save("ride_capacity")
b = pd.DataFrame(R["backtest"]); plt.figure(figsize=(10, 4.6)); plt.plot(b.month, b.actual / 1e3, color="black", lw=2.5, label="Actual"); plt.plot(b.month, b.model / 1e3, color=RED, lw=2, ls="--", label=f"Model (average error {R['mape_model']:.1%})"); plt.plot(b.month, b.naive / 1e3, color=GREY, lw=2, ls=":", label=f"Same month last year ({R['mape_naive']:.1%})"); plt.ylim(0); plt.legend(); plt.ylabel("Visitors (thousands)"); plt.title("Forecast test, March to November 2026"); save("forecast_test")
plt.figure(figsize=(11, 4.6)); plt.bar(f.month, f.forecast_visitors / 1e3, color=RED, yerr=[(f.forecast_visitors - f.low_80) / 1e3, (f.high_80 - f.forecast_visitors) / 1e3], ecolor="#444", capsize=3); plt.xticks(rotation=45); plt.ylabel("Visitors (thousands)"); plt.title("Footfall forecast, December 2026 to November 2027"); save("forecast")
