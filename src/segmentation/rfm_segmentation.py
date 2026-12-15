"""RFM customer analysis and segmentation for Online Retail transactions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "customer_analysis.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "customer_rfm_segments.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
DEFAULT_MONETARY_CHART = DEFAULT_REPORT_DIR / "customer_monetary_distribution.png"
DEFAULT_SEGMENT_CHART = DEFAULT_REPORT_DIR / "customer_segment_counts.png"

REQUIRED_COLUMNS = {"CustomerID", "InvoiceNo", "InvoiceDate", "Revenue"}
SEGMENT_ORDER = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "At Risk",
    "Lost Customers",
]


def load_customer_data(file_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load customer transactions and validate fields needed for RFM analysis."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Customer-analysis dataset was not found: {path}")
    try:
        # Invoice numbers are identifiers and may include cancellation codes.
        data = pd.read_csv(path, dtype={"InvoiceNo": "string"})
    except Exception as exc:
        raise RuntimeError(f"Could not read customer dataset at {path}: {exc}") from exc

    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Customer-analysis dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Customer-analysis dataset is empty")
    if data["CustomerID"].isna().any():
        raise ValueError(
            "Customer-analysis dataset contains missing CustomerID values"
        )
    if not pd.api.types.is_numeric_dtype(data["Revenue"]):
        raise TypeError("Revenue must contain numeric values")

    original_dates = data["InvoiceDate"]
    parsed_dates = pd.to_datetime(original_dates, errors="coerce")
    invalid_dates = original_dates.notna() & parsed_dates.isna()
    if invalid_dates.any():
        raise ValueError(
            f"InvoiceDate contains {int(invalid_dates.sum()):,} invalid value(s)"
        )
    if parsed_dates.isna().any():
        raise ValueError("InvoiceDate contains missing values")
    data["InvoiceDate"] = parsed_dates
    return data


def calculate_rfm(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Aggregate Recency, Frequency, and Monetary value for each customer."""
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Cannot calculate RFM; missing columns: " + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Cannot calculate RFM from an empty dataset")
    if data["CustomerID"].isna().any():
        raise ValueError("RFM input must not contain missing CustomerID values")
    if not pd.api.types.is_numeric_dtype(data["Revenue"]):
        raise TypeError("Revenue must contain numeric values")

    dates = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    if dates.isna().any():
        raise ValueError("InvoiceDate contains missing or invalid values")
    reference_date = dates.max() + pd.Timedelta(days=1)

    rfm = (
        data.assign(InvoiceDate=dates)
        .groupby("CustomerID", as_index=False)
        .agg(
            LastInvoiceDate=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
    )
    rfm["Recency"] = (reference_date - rfm["LastInvoiceDate"]).dt.days
    rfm = rfm.drop(columns="LastInvoiceDate")
    rfm = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]]
    return rfm, reference_date


def summarize_rfm(rfm: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Return descriptive statistics and customer-level summary metrics."""
    required = {"CustomerID", "Recency", "Frequency", "Monetary"}
    missing_columns = sorted(required.difference(rfm.columns))
    if missing_columns:
        raise ValueError("RFM table is missing columns: " + ", ".join(missing_columns))
    if rfm.empty:
        raise ValueError("Cannot summarize an empty RFM table")

    stats = rfm[["Recency", "Frequency", "Monetary"]].describe()
    summary: dict[str, float | int] = {
        "total_customers": int(rfm["CustomerID"].nunique()),
        "total_revenue": float(rfm["Monetary"].sum()),
        "average_recency_days": float(rfm["Recency"].mean()),
        "average_frequency": float(rfm["Frequency"].mean()),
        "average_monetary": float(rfm["Monetary"].mean()),
    }
    return stats, summary


def save_monetary_histogram(
    rfm: pd.DataFrame,
    output_path: str | Path = DEFAULT_MONETARY_CHART,
) -> Path:
    """Save the notebook's 50-bin customer monetary-value histogram."""
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing chart: {path}")
    if "Monetary" not in rfm or rfm.empty:
        raise ValueError("A non-empty RFM table with Monetary values is required")

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.hist(rfm["Monetary"], bins=50, color="#2878B5", edgecolor="white")
    ax.set_title("Customer Spending Distribution", fontsize=16, weight="bold", pad=14)
    ax.set_xlabel("Total Spending (£)")
    ax.set_ylabel("Number of Customers")
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    try:
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    except Exception as exc:
        raise RuntimeError(f"Could not save monetary histogram to {path}: {exc}") from exc
    finally:
        plt.close(fig)
    return path


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's rank-first quartile scoring and combined score."""
    required = {"Recency", "Frequency", "Monetary"}
    missing_columns = sorted(required.difference(rfm.columns))
    if missing_columns:
        raise ValueError("RFM table is missing columns: " + ", ".join(missing_columns))
    if len(rfm) < 4:
        raise ValueError("At least four customers are required for quartile scoring")

    scored = rfm.copy()
    try:
        scored["R_Score"] = pd.qcut(
            scored["Recency"].rank(method="first"),
            4,
            labels=[4, 3, 2, 1],
        ).astype(int)
        scored["F_Score"] = pd.qcut(
            scored["Frequency"].rank(method="first"),
            4,
            labels=[1, 2, 3, 4],
        ).astype(int)
        scored["M_Score"] = pd.qcut(
            scored["Monetary"].rank(method="first"),
            4,
            labels=[1, 2, 3, 4],
        ).astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not calculate RFM quartile scores: {exc}") from exc

    scored["RFM_Score"] = scored[["R_Score", "F_Score", "M_Score"]].sum(axis=1)
    return scored


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign customer labels using the notebook's exact RFM score thresholds."""
    if "RFM_Score" not in rfm.columns:
        raise ValueError("RFM_Score must be calculated before assigning segments")
    segmented = rfm.copy()
    segmented["Segment"] = "Lost Customers"
    segmented.loc[segmented["RFM_Score"] >= 4, "Segment"] = "At Risk"
    segmented.loc[segmented["RFM_Score"] >= 6, "Segment"] = "Potential Loyalists"
    segmented.loc[segmented["RFM_Score"] >= 8, "Segment"] = "Loyal Customers"
    segmented.loc[segmented["RFM_Score"] >= 10, "Segment"] = "Champions"
    return segmented


def count_segments(rfm: pd.DataFrame) -> pd.Series:
    """Return customer counts by segment in descending RFM priority order."""
    if "Segment" not in rfm.columns:
        raise ValueError("Segment labels must be assigned before counting segments")
    return (
        rfm["Segment"]
        .value_counts()
        .reindex(SEGMENT_ORDER, fill_value=0)
        .rename("CustomerCount")
    )


def save_segment_chart(
    segment_counts: pd.Series,
    output_path: str | Path = DEFAULT_SEGMENT_CHART,
) -> Path:
    """Save customer counts by segment as a labeled bar chart."""
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing chart: {path}")
    if segment_counts.empty:
        raise ValueError("Cannot plot empty segment counts")

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    bars = ax.bar(
        segment_counts.index,
        segment_counts.values,
        color=["#2E8B57", "#4C9F70", "#70AD47", "#ED9B40", "#C94C4C"],
        edgecolor="white",
    )
    ax.set_title("Customer Segmentation", fontsize=16, weight="bold", pad=14)
    ax.set_xlabel("Customer Segment")
    ax.set_ylabel("Number of Customers")
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=25)
    for bar, count in zip(bars, segment_counts.values):
        ax.annotate(
            f"{count:,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_ylim(0, max(segment_counts.values) * 1.12 if max(segment_counts.values) else 1)
    try:
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    except Exception as exc:
        raise RuntimeError(f"Could not save segment chart to {path}: {exc}") from exc
    finally:
        plt.close(fig)
    return path


def run_rfm_analysis(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    monetary_chart_path: str | Path = DEFAULT_MONETARY_CHART,
    segment_chart_path: str | Path = DEFAULT_SEGMENT_CHART,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int], pd.Timestamp, pd.Series]:
    """Run the full RFM workflow and save the scored customer table and charts."""
    destinations = [
        Path(output_path).expanduser(),
        Path(monetary_chart_path).expanduser(),
        Path(segment_chart_path).expanduser(),
    ]
    conflicts = [path for path in destinations if path.exists()]
    if conflicts:
        raise FileExistsError(
            "Refusing to overwrite existing output(s): "
            + ", ".join(str(path) for path in conflicts)
        )

    customer_data = load_customer_data(input_path)
    rfm, reference_date = calculate_rfm(customer_data)
    descriptive_stats, customer_summary = summarize_rfm(rfm)
    save_monetary_histogram(rfm, monetary_chart_path)
    segmented = assign_segments(score_rfm(rfm))
    segment_counts = count_segments(segmented)
    save_segment_chart(segment_counts, segment_chart_path)

    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        segmented.to_csv(output, index=False)
    except Exception as exc:
        raise RuntimeError(f"Could not save RFM results to {output}: {exc}") from exc

    return segmented, descriptive_stats, customer_summary, reference_date, segment_counts


def main() -> int:
    """Run RFM segmentation from the command line and print summary results."""
    parser = argparse.ArgumentParser(
        description="Calculate RFM metrics and segment Online Retail customers."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--monetary-chart", type=Path, default=DEFAULT_MONETARY_CHART)
    parser.add_argument("--segment-chart", type=Path, default=DEFAULT_SEGMENT_CHART)
    args = parser.parse_args()

    try:
        results, stats, summary, reference_date, segment_counts = run_rfm_analysis(
            args.input, args.output, args.monetary_chart, args.segment_chart
        )
    except (FileNotFoundError, FileExistsError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    print(f"Reference date: {reference_date}")
    print("\nRFM descriptive statistics:")
    print(stats.to_string())
    print("\nCustomer summary:")
    for label, value in summary.items():
        print(
            f"{label}: {value:,.2f}"
            if isinstance(value, float)
            else f"{label}: {value:,}"
        )
    print("\nCustomer counts by segment:")
    print(segment_counts.to_string())
    print(f"\nRFM results saved to: {args.output}")
    print(f"Monetary histogram saved to: {args.monetary_chart}")
    print(f"Segment chart saved to: {args.segment_chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
