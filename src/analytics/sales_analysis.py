"""Country-level sales analysis for the cleaned Online Retail data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_retail.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
DEFAULT_CHART_PATH = DEFAULT_REPORT_DIR / "top_10_countries_by_revenue.png"
REQUIRED_COLUMNS = {"Country", "Revenue"}


def load_sales_data(file_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load the cleaned transaction CSV used for overall sales analysis."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned sales dataset was not found: {path}")
    try:
        # Invoice numbers are identifiers and may mix numeric-looking values
        # with cancellation codes such as ``C...``.
        data = pd.read_csv(path, dtype={"InvoiceNo": "string"})
    except Exception as exc:
        raise RuntimeError(f"Could not read sales dataset at {path}: {exc}") from exc

    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Sales dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if not pd.api.types.is_numeric_dtype(data["Revenue"]):
        raise TypeError("Revenue must contain numeric values")
    return data


def calculate_country_revenue(data: pd.DataFrame) -> pd.Series:
    """Return total revenue by country, sorted from highest to lowest."""
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Cannot calculate country revenue; missing columns: "
            + ", ".join(missing_columns)
        )
    if not pd.api.types.is_numeric_dtype(data["Revenue"]):
        raise TypeError("Revenue must contain numeric values")
    if data.empty:
        raise ValueError("Cannot calculate country revenue from an empty dataset")

    return (
        data.groupby("Country", dropna=False)["Revenue"]
        .sum()
        .sort_values(ascending=False)
    )


def get_top_countries(
    country_revenue: pd.Series, top_n: int = 10
) -> pd.Series:
    """Select the highest-revenue countries for display and plotting."""
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero")
    if country_revenue.empty:
        raise ValueError("Country revenue results are empty")
    return country_revenue.head(top_n)


def save_country_revenue_chart(
    top_countries: pd.Series,
    output_path: str | Path = DEFAULT_CHART_PATH,
) -> Path:
    """Save a readable horizontal bar chart without overwriting an existing file."""
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing chart: {path}")
    if top_countries.empty:
        raise ValueError("Cannot plot an empty country revenue series")

    # Plot low-to-high so the highest-revenue country appears at the top.
    plotted = top_countries.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
    bars = ax.barh(plotted.index.fillna("Unknown country").astype(str), plotted.values,
                   color="#2878B5", edgecolor="white", linewidth=0.8)
    ax.set_title("Top 10 Countries by Revenue", fontsize=16, weight="bold", pad=14)
    ax.set_xlabel("Revenue (£)", labelpad=8)
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"£{value:,.0f}"))
    ax.xaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=10)

    max_value = float(plotted.max())
    ax.set_xlim(right=max_value * 1.18 if max_value > 0 else 1)
    for bar, value in zip(bars, plotted.values):
        ax.text(
            value + max_value * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"£{value:,.0f}",
            va="center",
            fontsize=9,
        )

    try:
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    except Exception as exc:
        raise RuntimeError(f"Could not save country revenue chart to {path}: {exc}") from exc
    finally:
        plt.close(fig)
    return path


def run_sales_analysis(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    chart_path: str | Path = DEFAULT_CHART_PATH,
) -> tuple[pd.Series, pd.Series, Path]:
    """Load transactions, calculate country totals, and save the top-ten chart."""
    data = load_sales_data(input_path)
    country_revenue = calculate_country_revenue(data)
    top_countries = get_top_countries(country_revenue)
    saved_chart = save_country_revenue_chart(top_countries, chart_path)
    return country_revenue, top_countries, saved_chart


def main() -> int:
    """Run the country sales analysis from the command line."""
    parser = argparse.ArgumentParser(
        description="Summarize revenue by country and save a top-ten chart."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--chart", type=Path, default=DEFAULT_CHART_PATH)
    args = parser.parse_args()

    try:
        country_revenue, top_countries, chart_path = run_sales_analysis(
            args.input, args.chart
        )
    except (FileNotFoundError, FileExistsError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    print("Total revenue by country:")
    print(country_revenue.to_string(float_format=lambda value: f"£{value:,.2f}"))
    print("\nTop 10 countries by revenue:")
    print(top_countries.to_string(float_format=lambda value: f"£{value:,.2f}"))
    print(f"\nChart saved to: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
