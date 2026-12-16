"""Streamlit dashboard entry point for the E-commerce Intelligence Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


PAGES = (
    "Business Overview",
    "Sales Analytics",
    "Customer Segmentation",
    "Product Recommendations",
    "Purchase Prediction",
    "AI Chatbot",
)


def _format_currency(value: float) -> str:
    """Format an amount in the dataset's currency (GBP)."""
    return f"£{value:,.2f}"


def _most_common_description(values: pd.Series) -> str:
    """Return the most common available description or a safe fallback."""
    descriptions = values.dropna().astype(str)
    if descriptions.empty:
        return "Unknown"
    modes = descriptions.mode()
    return modes.iloc[0] if not modes.empty else "Unknown"


def _format_customer_id(customer_id: object) -> str:
    """Display integer-like customer identifiers without a trailing decimal."""
    try:
        numeric_id = float(customer_id)
    except (TypeError, ValueError):
        return str(customer_id)
    return str(int(numeric_id)) if numeric_id.is_integer() else str(customer_id)


@st.cache_resource(show_spinner="Preparing the recommendation model...")
def _cached_recommendation_components(file_size: int, modified_ns: int):
    """Cache the expensive customer-product matrices and normalized vectors."""
    from dashboard.utils.data_loader import load_csv
    from src.recommendation.collaborative_filtering import (
        build_interaction_matrices,
        build_product_name_map,
        prepare_normalized_product_vectors,
    )

    # The signature keys the cache to changes in the processed CSV on disk.
    del file_size, modified_ns
    data = load_csv("customer_analysis")
    if data.empty:
        raise ValueError("The customer-analysis dataset could not be loaded.")

    customer_product, product_customer = build_interaction_matrices(data)
    normalized_vectors, product_positions = prepare_normalized_product_vectors(
        product_customer
    )
    product_names = build_product_name_map(data)
    return (
        customer_product,
        product_customer,
        normalized_vectors,
        product_positions,
        product_names,
    )


@st.cache_data(show_spinner=False)
def _cached_customer_recommendations(
    file_size: int,
    modified_ns: int,
    customer_id: object,
    top_n: int,
) -> pd.DataFrame:
    """Cache recommendations by source-file version, customer, and result count."""
    from src.recommendation.collaborative_filtering import recommend_products

    components = _cached_recommendation_components(file_size, modified_ns)
    return recommend_products(customer_id, *components, top_n=top_n)


@st.cache_resource(show_spinner="Loading the semantic search model and catalog...")
def _cached_semantic_product_searcher(
    embeddings_path: str,
    embeddings_size: int,
    embeddings_modified_ns: int,
    mapping_path: str,
    mapping_size: int,
    mapping_modified_ns: int,
):
    """Load the pinned model and vectors once for the running Streamlit app."""
    from src.search.semantic_search import (
        MODEL_NAME,
        MODEL_REVISION,
        SemanticProductSearch,
    )

    # File metadata participates in Streamlit's cache key so replaced artifacts
    # cause a fresh load. The model itself is loaded lazily on a submitted query.
    del embeddings_size, embeddings_modified_ns, mapping_size, mapping_modified_ns
    return SemanticProductSearch.from_files(
        embeddings_path,
        mapping_path,
        model_name=MODEL_NAME,
        model_revision=MODEL_REVISION,
        device="cpu",
    )


def render_business_overview() -> None:
    """Render overview KPIs and charts from the filtered cleaned transactions."""
    # Import after set_page_config has run in the Streamlit entry point.
    from dashboard.utils.data_loader import load_csv

    data = load_csv("cleaned_retail")
    if data.empty:
        return

    required_columns = {
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "CustomerID",
        "Country",
        "Revenue",
    }
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        st.error(
            "The cleaned retail dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
        return

    for column in ("Revenue", "Quantity"):
        if not pd.api.types.is_numeric_dtype(data[column]):
            st.error(f"The `{column}` column must contain numeric values.")
            return

    # Parse dates on the in-memory frame; the processed CSV is read-only here.
    data = data.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    dated_data = data.loc[data["InvoiceDate"].notna()].copy()
    if dated_data.empty:
        st.error("The cleaned retail dataset has no valid invoice dates to filter.")
        return

    first_date = dated_data["InvoiceDate"].min().date()
    last_date = dated_data["InvoiceDate"].max().date()

    with st.sidebar:
        st.divider()
        st.markdown("### Business Overview Filters")
        selected_dates = st.date_input(
            "Invoice date range",
            value=(first_date, last_date),
            min_value=first_date,
            max_value=last_date,
            key="overview_date_range",
        )
        if isinstance(selected_dates, (tuple, list)):
            if len(selected_dates) == 2:
                start_date, end_date = selected_dates
            elif len(selected_dates) == 1:
                start_date = end_date = selected_dates[0]
            else:
                start_date, end_date = first_date, last_date
        else:
            start_date = end_date = selected_dates

        countries = sorted(
            dated_data["Country"].dropna().astype(str).unique().tolist()
        )
        country_options = ["All countries", *countries]
        if dated_data["Country"].isna().any():
            country_options.append("Unknown country")
        selected_country = st.selectbox(
            "Country",
            country_options,
            key="overview_country",
        )

    start_timestamp = pd.Timestamp(start_date)
    end_exclusive = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    date_mask = (
        (dated_data["InvoiceDate"] >= start_timestamp)
        & (dated_data["InvoiceDate"] < end_exclusive)
    )
    filtered = dated_data.loc[date_mask].copy()

    if selected_country == "Unknown country":
        filtered = filtered.loc[filtered["Country"].isna()].copy()
    elif selected_country != "All countries":
        filtered = filtered.loc[
            filtered["Country"].astype("string") == selected_country
        ].copy()

    st.caption(
        f"Business Overview · {start_date:%d %b %Y} – {end_date:%d %b %Y}"
        + (
            f" · {selected_country}"
            if selected_country != "All countries"
            else " · All countries"
        )
    )

    if filtered.empty:
        st.info("No transactions match the selected filters.")

    total_revenue = float(filtered["Revenue"].sum())
    total_orders = int(filtered["InvoiceNo"].nunique(dropna=True))
    unique_customers = int(filtered["CustomerID"].nunique(dropna=True))
    unique_products = int(filtered["StockCode"].nunique(dropna=True))
    total_quantity = float(filtered["Quantity"].sum())

    kpis = st.columns(5)
    kpis[0].metric("Total Revenue", _format_currency(total_revenue))
    kpis[1].metric("Total Orders", f"{total_orders:,}")
    kpis[2].metric("Unique Customers", f"{unique_customers:,}")
    kpis[3].metric("Unique Products", f"{unique_products:,}")
    kpis[4].metric("Total Quantity Sold", f"{total_quantity:,.0f}")
    st.caption(
        "Customer totals count known CustomerIDs; transactions with missing IDs "
        "remain included in sales, order, product, and quantity metrics."
    )

    st.subheader("Monthly Revenue Trend")
    monthly_revenue = (
        filtered.assign(Month=filtered["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month", as_index=False)["Revenue"]
        .sum()
    )
    # Keep real datetime values and explicitly order the line chronologically.
    monthly_revenue["Month"] = pd.to_datetime(monthly_revenue["Month"])
    monthly_revenue = monthly_revenue.sort_values(
        "Month", kind="stable"
    ).reset_index(drop=True)
    if monthly_revenue.empty:
        st.info("No monthly revenue is available for the selected filters.")
    else:
        monthly_chart = (
            alt.Chart(monthly_revenue)
            .mark_line(point=True, color="#176B87", strokeWidth=3)
            .encode(
                x=alt.X(
                    "Month:T",
                    title="Month",
                    axis=alt.Axis(format="%b %Y", labelAngle=-30),
                ),
                y=alt.Y(
                    "Revenue:Q",
                    title="Revenue (£)",
                    axis=alt.Axis(format=",.0f"),
                ),
                tooltip=[
                    alt.Tooltip("Month:T", title="Month", format="%B %Y"),
                    alt.Tooltip("Revenue:Q", title="Revenue (£)", format=",.2f"),
                ],
            )
            .properties(height=320)
            .interactive()
        )
        st.altair_chart(monthly_chart, use_container_width=True)

    left_column, right_column = st.columns([1, 1.4])
    with left_column:
        st.subheader("Top 10 Countries by Revenue")
        country_revenue = (
            filtered.groupby("Country", dropna=False)["Revenue"]
            .sum()
            .rename("Revenue")
            .reset_index()
        )
        country_revenue["Country"] = (
            country_revenue["Country"].astype("string").fillna("Unknown country")
        )
        top_countries = country_revenue.nlargest(10, "Revenue").sort_values(
            "Revenue", ascending=True
        )
        if top_countries.empty:
            st.info("No country revenue is available for the selected filters.")
        else:
            country_chart = (
                alt.Chart(top_countries)
                .mark_bar(color="#39A6A3", cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Revenue:Q", title="Revenue (£)", axis=alt.Axis(format=",.0f")),
                    y=alt.Y("Country:N", title=None, sort="-x"),
                    tooltip=[
                        alt.Tooltip("Country:N", title="Country"),
                        alt.Tooltip("Revenue:Q", title="Revenue (£)", format=",.2f"),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(country_chart, use_container_width=True)

    with right_column:
        st.subheader("Top 10 Products by Revenue")
        product_revenue = (
            filtered.groupby("StockCode", dropna=False)
            .agg(
                Revenue=("Revenue", "sum"),
                Description=("Description", _most_common_description),
            )
            .reset_index()
        )
        product_revenue["StockCode"] = (
            product_revenue["StockCode"].astype("string").fillna("Unknown")
        )
        top_products = product_revenue.nlargest(10, "Revenue").reset_index(drop=True)
        if top_products.empty:
            st.info("No product revenue is available for the selected filters.")
        else:
            st.dataframe(
                top_products,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "StockCode": st.column_config.TextColumn("Stock Code"),
                    "Description": st.column_config.TextColumn("Product Description"),
                    "Revenue": st.column_config.NumberColumn(
                        "Revenue (£)", format="£%.2f"
                    ),
                },
            )


def render_sales_analytics() -> None:
    """Render filtered sales KPIs, trends, rankings, and transaction details."""
    from dashboard.utils.data_loader import load_csv

    data = load_csv("cleaned_retail")
    if data.empty:
        return

    required_columns = {
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "Country",
        "Revenue",
    }
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        st.error(
            "The cleaned retail dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
        return

    for column in ("Revenue", "Quantity"):
        if not pd.api.types.is_numeric_dtype(data[column]):
            st.error(f"The `{column}` column must contain numeric values.")
            return

    # Work on a dashboard copy and keep invoice timestamps as actual datetimes.
    data = data.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    dated_data = data.loc[data["InvoiceDate"].notna()].copy()
    if dated_data.empty:
        st.error("The cleaned retail dataset has no valid invoice dates to filter.")
        return

    first_date = dated_data["InvoiceDate"].min().date()
    last_date = dated_data["InvoiceDate"].max().date()
    with st.sidebar:
        st.divider()
        st.markdown("### Sales Analytics Filters")
        selected_dates = st.date_input(
            "Invoice date range",
            value=(first_date, last_date),
            min_value=first_date,
            max_value=last_date,
            key="sales_date_range",
        )
        if isinstance(selected_dates, (tuple, list)):
            if len(selected_dates) == 2:
                start_date, end_date = selected_dates
            elif len(selected_dates) == 1:
                start_date = end_date = selected_dates[0]
            else:
                start_date, end_date = first_date, last_date
        else:
            start_date = end_date = selected_dates

        countries = sorted(
            dated_data["Country"].dropna().astype(str).unique().tolist()
        )
        country_options = ["All countries", *countries]
        if dated_data["Country"].isna().any():
            country_options.append("Unknown country")
        selected_country = st.selectbox(
            "Country",
            country_options,
            key="sales_country",
        )
        table_row_limit = st.slider(
            "Transaction rows to display",
            min_value=100,
            max_value=5_000,
            value=1_000,
            step=100,
            key="sales_table_row_limit",
        )

    start_timestamp = pd.Timestamp(start_date)
    end_exclusive = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    filtered = dated_data.loc[
        (dated_data["InvoiceDate"] >= start_timestamp)
        & (dated_data["InvoiceDate"] < end_exclusive)
    ].copy()

    if selected_country == "Unknown country":
        filtered = filtered.loc[filtered["Country"].isna()].copy()
    elif selected_country != "All countries":
        filtered = filtered.loc[
            filtered["Country"].astype("string") == selected_country
        ].copy()

    # Use a display fallback for blank descriptions without changing source data.
    filtered["Description"] = filtered["Description"].fillna("Unknown")

    st.subheader("Sales Analytics")
    st.caption(
        f"{start_date:%d %b %Y} – {end_date:%d %b %Y}"
        + (
            f" · {selected_country}"
            if selected_country != "All countries"
            else " · All countries"
        )
    )
    if filtered.empty:
        st.info("No transactions match the selected filters.")

    revenue = float(filtered["Revenue"].sum())
    orders = int(filtered["InvoiceNo"].nunique(dropna=True))
    average_order_value = revenue / orders if orders else 0.0
    quantity_sold = float(filtered["Quantity"].sum())

    kpis = st.columns(4)
    kpis[0].metric("Total Revenue", _format_currency(revenue))
    kpis[1].metric("Total Orders", f"{orders:,}")
    kpis[2].metric("Average Order Value", _format_currency(average_order_value))
    kpis[3].metric("Total Quantity Sold", f"{quantity_sold:,.0f}")

    monthly_sales = (
        filtered.assign(Month=filtered["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month", as_index=False)["Revenue"]
        .sum()
    )
    monthly_sales["Month"] = pd.to_datetime(monthly_sales["Month"])
    monthly_sales = monthly_sales.sort_values("Month", kind="stable").reset_index(drop=True)

    daily_sales = (
        filtered.assign(Date=filtered["InvoiceDate"].dt.floor("D"))
        .groupby("Date", as_index=False)["Revenue"]
        .sum()
    )
    daily_sales["Date"] = pd.to_datetime(daily_sales["Date"])
    daily_sales = daily_sales.sort_values("Date", kind="stable").reset_index(drop=True)

    st.subheader("Sales Trends")
    monthly_column, daily_column = st.columns(2)
    with monthly_column:
        st.markdown("#### Monthly Revenue")
        if monthly_sales.empty:
            st.info("No monthly sales are available for this selection.")
        else:
            monthly_chart = (
                alt.Chart(monthly_sales)
                .mark_line(point=True, color="#176B87", strokeWidth=3)
                .encode(
                    x=alt.X(
                        "Month:T",
                        title="Month",
                        axis=alt.Axis(format="%b %Y", labelAngle=-30),
                    ),
                    y=alt.Y(
                        "Revenue:Q",
                        title="Revenue (£)",
                        axis=alt.Axis(format=",.0f"),
                    ),
                    tooltip=[
                        alt.Tooltip("Month:T", title="Month", format="%B %Y"),
                        alt.Tooltip("Revenue:Q", title="Revenue (£)", format=",.2f"),
                    ],
                )
                .properties(height=320)
                .interactive()
            )
            st.altair_chart(monthly_chart, use_container_width=True)

    with daily_column:
        st.markdown("#### Daily Revenue")
        if daily_sales.empty:
            st.info("No daily sales are available for this selection.")
        else:
            daily_chart = (
                alt.Chart(daily_sales)
                .mark_line(color="#39A6A3", strokeWidth=2)
                .encode(
                    x=alt.X(
                        "Date:T",
                        title="Date",
                        axis=alt.Axis(format="%d %b %Y", labelAngle=-35),
                    ),
                    y=alt.Y(
                        "Revenue:Q",
                        title="Revenue (£)",
                        axis=alt.Axis(format=",.0f"),
                    ),
                    tooltip=[
                        alt.Tooltip("Date:T", title="Date", format="%d %B %Y"),
                        alt.Tooltip("Revenue:Q", title="Revenue (£)", format=",.2f"),
                    ],
                )
                .properties(height=320)
                .interactive()
            )
            st.altair_chart(daily_chart, use_container_width=True)

    country_sales = (
        filtered.groupby("Country", dropna=False)["Revenue"]
        .sum()
        .rename("Revenue")
        .reset_index()
    )
    country_sales["Country"] = (
        country_sales["Country"].astype("string").fillna("Unknown country")
    )
    country_sales = country_sales.sort_values("Revenue", ascending=False)

    products = (
        filtered.groupby("StockCode", dropna=False)
        .agg(
            QuantitySold=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Description=("Description", _most_common_description),
        )
        .reset_index()
    )
    products["StockCode"] = products["StockCode"].astype("string").fillna("Unknown")
    products["Product"] = products["StockCode"] + " · " + products["Description"]

    country_column, quantity_column, revenue_column = st.columns([1, 1, 1])
    with country_column:
        st.subheader("Revenue by Country")
        if country_sales.empty:
            st.info("No country revenue is available for this selection.")
        else:
            country_chart = (
                alt.Chart(country_sales)
                .mark_bar(color="#176B87", cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Revenue:Q", title="Revenue (£)", axis=alt.Axis(format=",.0f")),
                    y=alt.Y("Country:N", title=None, sort="-x"),
                    tooltip=[
                        alt.Tooltip("Country:N", title="Country"),
                        alt.Tooltip("Revenue:Q", title="Revenue (£)", format=",.2f"),
                    ],
                )
                .properties(height=max(320, min(24 * len(country_sales), 760)))
            )
            st.altair_chart(country_chart, use_container_width=True)

    with quantity_column:
        st.subheader("Top 10 Products by Quantity")
        top_quantity = products.nlargest(10, "QuantitySold").sort_values(
            "QuantitySold", ascending=True
        )
        if top_quantity.empty:
            st.info("No product quantities are available for this selection.")
        else:
            quantity_chart = (
                alt.Chart(top_quantity)
                .mark_bar(color="#39A6A3", cornerRadiusEnd=3)
                .encode(
                    x=alt.X("QuantitySold:Q", title="Quantity Sold", axis=alt.Axis(format=",.0f")),
                    y=alt.Y("Product:N", title=None, sort="-x"),
                    tooltip=[
                        alt.Tooltip("Product:N", title="Product"),
                        alt.Tooltip("QuantitySold:Q", title="Quantity Sold", format=",.0f"),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(quantity_chart, use_container_width=True)

    with revenue_column:
        st.subheader("Top 10 Products by Revenue")
        top_revenue = products.nlargest(10, "Revenue").sort_values(
            "Revenue", ascending=True
        )
        if top_revenue.empty:
            st.info("No product revenue is available for this selection.")
        else:
            product_revenue_chart = (
                alt.Chart(top_revenue)
                .mark_bar(color="#E58B3A", cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Revenue:Q", title="Revenue (£)", axis=alt.Axis(format=",.0f")),
                    y=alt.Y("Product:N", title=None, sort="-x"),
                    tooltip=[
                        alt.Tooltip("Product:N", title="Product"),
                        alt.Tooltip("Revenue:Q", title="Revenue (£)", format=",.2f"),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(product_revenue_chart, use_container_width=True)

    st.subheader("Detailed Sales Transactions")
    st.caption(
        f"Showing up to {table_row_limit:,} of {len(filtered):,} transactions matching the filters."
    )
    table_data = filtered.sort_values(
        "InvoiceDate", ascending=False, kind="stable"
    ).head(table_row_limit)
    st.dataframe(
        table_data,
        hide_index=True,
        use_container_width=True,
        column_config={
            "InvoiceDate": st.column_config.DatetimeColumn("Invoice Date", format="D MMM YYYY, HH:mm"),
            "UnitPrice": st.column_config.NumberColumn("Unit Price (£)", format="£%.2f"),
            "Revenue": st.column_config.NumberColumn("Revenue (£)", format="£%.2f"),
            "Description": st.column_config.TextColumn("Product Description"),
        },
    )


def render_customer_segmentation() -> None:
    """Render existing RFM segments and customer metrics without rescoring."""
    from dashboard.utils.data_loader import load_csv

    data = load_csv("customer_rfm_segments")
    if data.empty:
        return

    required_columns = {
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "RFM_Score",
        "Segment",
    }
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        st.error(
            "The RFM segmentation dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
        return

    # Prepare a display copy only. Existing segment labels and scores are used as-is.
    data = data.copy()
    for column in ("Recency", "Frequency", "Monetary", "RFM_Score"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    missing_customer_ids = int(data["CustomerID"].isna().sum())
    data = data.loc[data["CustomerID"].notna()].copy()
    data["Segment"] = data["Segment"].fillna("Unknown").astype(str)
    if data.empty:
        st.error("The RFM segmentation dataset has no customers with a valid CustomerID.")
        return
    if missing_customer_ids:
        st.warning(
            f"Excluded {missing_customer_ids:,} row(s) with missing CustomerID from "
            "customer counts and charts."
        )

    segment_order = [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "At Risk",
        "Lost Customers",
        "Unknown",
    ]
    available_segments = sorted(
        data["Segment"].unique().tolist(),
        key=lambda segment: (
            segment_order.index(segment)
            if segment in segment_order
            else len(segment_order),
            segment,
        ),
    )

    st.subheader("Customer Segmentation")
    all_segments_label = "All Segments"
    filter_column, _ = st.columns([1, 2])
    with filter_column:
        selected_segment = st.selectbox(
            "RFM segment",
            [all_segments_label, *available_segments],
            # New key resets any stale one-segment selection from the earlier page.
            key="segmentation_segment_v2",
        )

    if selected_segment == all_segments_label:
        segment_data = data.copy()
    else:
        segment_data = data.loc[data["Segment"] == selected_segment].copy()

    known_customer_count = int(segment_data["CustomerID"].nunique(dropna=True))
    segment_counts = segment_data["Segment"].value_counts()
    champion_count = int(segment_counts.get("Champions", 0))
    loyal_count = int(segment_counts.get("Loyal Customers", 0))
    at_risk_count = int(segment_counts.get("At Risk", 0))
    lost_count = int(segment_counts.get("Lost Customers", 0))

    kpis = st.columns(5)
    kpis[0].metric("Total Customers", f"{known_customer_count:,}")
    kpis[1].metric("Champions", f"{champion_count:,}")
    kpis[2].metric("Loyal Customers", f"{loyal_count:,}")
    kpis[3].metric("At Risk Customers", f"{at_risk_count:,}")
    kpis[4].metric("Lost Customers", f"{lost_count:,}")

    chart_segment_order = [
        segment for segment in segment_order
        if segment in segment_data["Segment"].astype(str).unique()
    ]
    counts = (
        segment_data.groupby("Segment", as_index=False, observed=True)
        .agg(CustomerCount=("CustomerID", "nunique"))
        .rename(columns={"Segment": "Customer Segment"})
    )
    counts["CustomerCount"] = pd.to_numeric(counts["CustomerCount"], errors="coerce")
    counts = (
        counts.assign(**{"Customer Segment": counts["Customer Segment"].astype(str)})
        .set_index("Customer Segment")
        .reindex(chart_segment_order)
        .rename(columns={"CustomerCount": "Customer Count"})
    )
    counts.index.name = "Customer Segment"
    revenue_by_segment = (
        segment_data.groupby("Segment", as_index=False, observed=True)
        .agg(Revenue=("Monetary", "sum"))
        .rename(columns={"Segment": "Customer Segment"})
    )
    revenue_by_segment["Revenue"] = pd.to_numeric(
        revenue_by_segment["Revenue"], errors="coerce"
    )
    revenue_by_segment = (
        revenue_by_segment.assign(
            **{"Customer Segment": revenue_by_segment["Customer Segment"].astype(str)}
        )
        .set_index("Customer Segment")
        .reindex(chart_segment_order)
    )
    revenue_by_segment.index.name = "Customer Segment"

    count_column, revenue_column = st.columns(2)
    with count_column:
        st.markdown("#### Customer Count by Segment")
        if counts.empty:
            st.info("No customer segment counts are available for this selection.")
        else:
            st.bar_chart(
                counts,
                x_label="Customer Segment",
                y_label="Customer Count",
                color="#176B87",
                height=350,
                width="stretch",
            )

    with revenue_column:
        st.markdown("#### Revenue by Segment")
        if revenue_by_segment.empty:
            st.info("No segment revenue is available for this selection.")
        else:
            st.bar_chart(
                revenue_by_segment,
                x_label="Customer Segment",
                y_label="Revenue (£)",
                color="#39A6A3",
                height=350,
                width="stretch",
            )

    scatter_data = segment_data.dropna(subset=["Recency", "Monetary"])
    frequency_data = segment_data.dropna(subset=["Frequency"])
    scatter_column, frequency_column = st.columns(2)
    with scatter_column:
        st.markdown("#### Recency vs Monetary")
        if scatter_data.empty:
            st.info("No complete Recency and Monetary values are available.")
        else:
            scatter_chart = (
                alt.Chart(scatter_data)
                .mark_circle(size=55, opacity=0.65, color="#E58B3A")
                .encode(
                    x=alt.X("Recency:Q", title="Recency (days)"),
                    y=alt.Y("Monetary:Q", title="Monetary (£)", axis=alt.Axis(format=",.0f")),
                    tooltip=[
                        alt.Tooltip("CustomerID:N", title="Customer ID"),
                        alt.Tooltip("Recency:Q", title="Recency (days)", format=",.0f"),
                        alt.Tooltip("Monetary:Q", title="Monetary (£)", format=",.2f"),
                        alt.Tooltip("Segment:N", title="Segment"),
                    ],
                )
                .properties(height=350)
                .interactive()
            )
            st.altair_chart(scatter_chart, use_container_width=True)

    with frequency_column:
        st.markdown("#### Frequency Distribution")
        if frequency_data.empty:
            st.info("No Frequency values are available for this selection.")
        else:
            frequency_chart = (
                alt.Chart(frequency_data)
                .mark_bar(color="#7B6DAF")
                .encode(
                    x=alt.X("Frequency:Q", bin=alt.Bin(maxbins=30), title="Orders per customer"),
                    y=alt.Y("count():Q", title="Customers"),
                    tooltip=[
                        alt.Tooltip("count():Q", title="Customers", format=",.0f"),
                    ],
                )
                .properties(height=350)
                .interactive()
            )
            st.altair_chart(frequency_chart, use_container_width=True)

    st.markdown("#### Customer Details")
    customer_ids = sorted(
        segment_data["CustomerID"].astype(str).unique().tolist()
    )
    customer_options = ["All customers", *customer_ids]
    selected_customer_id = st.selectbox(
        "Customer ID",
        customer_options,
        key="segmentation_customer_id",
    )

    customer_table = segment_data.copy()
    if selected_customer_id != "All customers":
        customer_table = customer_table.loc[
            customer_table["CustomerID"].astype(str) == selected_customer_id
        ]
    customer_table = customer_table[
        ["CustomerID", "Recency", "Frequency", "Monetary", "RFM_Score", "Segment"]
    ].rename(
        columns={"RFM_Score": "RFM Score", "Segment": "Customer Segment"}
    )
    customer_table = customer_table.sort_values(
        "Monetary", ascending=False, na_position="last"
    )
    st.dataframe(
        customer_table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "CustomerID": st.column_config.NumberColumn("Customer ID", format="%.0f"),
            "Recency": st.column_config.NumberColumn("Recency (days)", format="%.0f"),
            "Frequency": st.column_config.NumberColumn("Frequency", format="%.0f"),
            "Monetary": st.column_config.NumberColumn("Monetary (£)", format="£%.2f"),
            "RFM Score": st.column_config.NumberColumn("RFM Score", format="%.0f"),
        },
    )


def render_product_recommendations() -> None:
    """Render item-based recommendations from the existing collaborative filter."""
    from dashboard.utils.data_loader import load_csv

    data = load_csv("customer_analysis")
    if data.empty:
        return

    required_columns = {"CustomerID", "StockCode", "Quantity", "Description"}
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        st.error(
            "The customer-analysis dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
        return

    dataset_path = PROJECT_ROOT / "data" / "processed" / "customer_analysis.csv"
    try:
        source_stat = dataset_path.stat()
        components = _cached_recommendation_components(
            source_stat.st_size,
            source_stat.st_mtime_ns,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        st.error(f"Could not prepare product recommendations: {exc}")
        return

    customer_product = components[0]
    customer_ids = customer_product.index.tolist()
    if not customer_ids:
        st.warning("No valid customers are available for recommendations.")
        return

    st.subheader("Product Recommendations")
    customer_column, count_column = st.columns([2, 1])
    with customer_column:
        selected_customer_id = st.selectbox(
            "Customer ID",
            customer_ids,
            format_func=_format_customer_id,
            key="recommendation_customer_id",
        )
    with count_column:
        top_n = st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            key="recommendation_top_n",
        )

    st.markdown(f"**Selected CustomerID:** {_format_customer_id(selected_customer_id)}")

    # Guard against stale or externally supplied values despite the valid-ID selector.
    if selected_customer_id not in customer_product.index:
        st.error(
            f"Customer ID {_format_customer_id(selected_customer_id)} was not found "
            "in the customer-analysis dataset."
        )
        return

    source_stat = dataset_path.stat()
    try:
        recommendations = _cached_customer_recommendations(
            source_stat.st_size,
            source_stat.st_mtime_ns,
            selected_customer_id,
            top_n,
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        st.error(f"Could not generate recommendations: {exc}")
        return

    if recommendations.empty:
        st.info(
            "No unseen product recommendations are available for this customer. "
            "The recommendation logic excludes products already purchased."
        )
        return

    display_columns = {"StockCode", "ProductName", "RecommendationScore"}
    missing_result_columns = sorted(display_columns.difference(recommendations.columns))
    if missing_result_columns:
        st.error(
            "The recommendation module returned an incomplete result: "
            + ", ".join(missing_result_columns)
        )
        return

    display_data = recommendations[
        ["StockCode", "ProductName", "RecommendationScore"]
    ].copy()
    display_data["StockCode"] = display_data["StockCode"].astype("string")
    display_data["ProductName"] = (
        display_data["ProductName"].fillna("Unknown").astype(str).replace("", "Unknown")
    )
    display_data["RecommendationScore"] = pd.to_numeric(
        display_data["RecommendationScore"], errors="coerce"
    )
    display_data = display_data.rename(
        columns={
            "ProductName": "Description",
            "RecommendationScore": "Recommendation Score",
        }
    )

    st.dataframe(
        display_data,
        hide_index=True,
        use_container_width=True,
        column_config={
            "StockCode": st.column_config.TextColumn("StockCode"),
            "Description": st.column_config.TextColumn("Description"),
            "Recommendation Score": st.column_config.NumberColumn(
                "Recommendation Score",
                format="%.8f",
            ),
        },
    )

    _render_semantic_product_search()


def _render_semantic_product_search() -> None:
    """Render semantic search separately from collaborative recommendations."""
    st.markdown("---")
    st.subheader("Semantic Product Search")
    st.caption(
        "Describe the kind of product you want. Results use the pinned "
        "all-MiniLM-L6-v2 model and NumPy cosine similarity."
    )

    with st.form("semantic_product_search_form"):
        query = st.text_input(
            "Product description or search phrase",
            placeholder="For example: Christmas decorations",
            key="semantic_product_search_query",
        )
        top_k = st.slider(
            "Number of results",
            min_value=1,
            max_value=10,
            value=5,
            key="semantic_product_search_top_k",
        )
        submitted = st.form_submit_button("Search products")

    if not submitted:
        return
    if not isinstance(query, str) or not query.strip():
        st.warning("Enter a product search phrase before searching.")
        return

    embeddings_path = PROJECT_ROOT / "models" / "semantic_search" / "product_embeddings.npy"
    mapping_path = PROJECT_ROOT / "models" / "semantic_search" / "product_mapping.csv"
    missing_paths = [
        path.name for path in (embeddings_path, mapping_path) if not path.is_file()
    ]
    if missing_paths:
        st.error(
            "Semantic search artifacts are missing: "
            + ", ".join(missing_paths)
            + ". Add the embedding matrix and mapping CSV to the deployment."
        )
        return

    try:
        embeddings_stat = embeddings_path.stat()
        mapping_stat = mapping_path.stat()
        searcher = _cached_semantic_product_searcher(
            str(embeddings_path),
            embeddings_stat.st_size,
            embeddings_stat.st_mtime_ns,
            str(mapping_path),
            mapping_stat.st_size,
            mapping_stat.st_mtime_ns,
        )
        results = searcher.semantic_search(query, top_k=top_k)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        st.error(f"Semantic search could not complete: {exc}")
        return

    if results.empty:
        st.info("No matching products were found.")
        return

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True,
        column_config={
            "StockCode": st.column_config.TextColumn("StockCode"),
            "Description": st.column_config.TextColumn("Description"),
            "Similarity": st.column_config.NumberColumn(
                "Similarity", format="%.4f"
            ),
            "DescriptionAliases": st.column_config.TextColumn(
                "Description aliases"
            ),
        },
    )


def render_purchase_prediction() -> None:
    """Display saved holdout predictions and notebook-recorded model results."""
    from dashboard.utils.data_loader import load_csv

    predictions = load_csv("customer_purchase_predictions")
    features = load_csv("customer_purchase_features")
    if predictions.empty or features.empty:
        return

    prediction_columns = {
        "CustomerID",
        "Purchase_Probability",
        "Predicted_Purchase",
        "Customer_Category",
    }
    missing_prediction_columns = sorted(prediction_columns.difference(predictions.columns))
    if missing_prediction_columns:
        st.error(
            "The saved prediction dataset is missing required columns: "
            + ", ".join(missing_prediction_columns)
        )
        return
    if "CustomerID" not in features.columns:
        st.error("The customer purchase feature dataset is missing CustomerID.")
        return

    predictions = predictions.copy()
    predictions["CustomerID"] = pd.to_numeric(
        predictions["CustomerID"], errors="coerce"
    )
    predictions["Purchase_Probability"] = pd.to_numeric(
        predictions["Purchase_Probability"], errors="coerce"
    )
    predictions["Predicted_Purchase"] = pd.to_numeric(
        predictions["Predicted_Purchase"], errors="coerce"
    )
    missing_id_count = int(predictions["CustomerID"].isna().sum())
    predictions = predictions.loc[predictions["CustomerID"].notna()].copy()
    if predictions.empty:
        st.error("The prediction dataset has no valid CustomerID values.")
        return
    if missing_id_count:
        st.warning(
            f"Excluded {missing_id_count:,} prediction row(s) with missing CustomerID."
        )

    likely_label = "Likely to Purchase"
    less_likely_label = "Less Likely to Purchase"
    category_from_prediction = predictions["Predicted_Purchase"].map(
        {1: likely_label, 0: less_likely_label}
    )
    source_category = predictions["Customer_Category"].astype("string").str.strip()
    known_categories = {likely_label, less_likely_label}
    predictions["Predicted Category"] = source_category.where(
        source_category.isin(known_categories), category_from_prediction
    ).fillna("Unknown")

    has_actual = "Actual_Purchase" in predictions.columns
    if has_actual:
        predictions["Actual_Purchase"] = pd.to_numeric(
            predictions["Actual_Purchase"], errors="coerce"
        )
        predictions["Actual Purchase Status"] = predictions["Actual_Purchase"].map(
            {1: "Purchased", 0: "Not Purchased"}
        ).fillna("Unknown")

    features = features.copy()
    features["CustomerID"] = pd.to_numeric(features["CustomerID"], errors="coerce")
    prepared_customer_count = int(features["CustomerID"].nunique(dropna=True))

    st.subheader("Purchase Prediction")
    st.info(
        "These results are saved holdout/test-set predictions, not live predictions "
        "for every customer. The feature dataset contains "
        f"{prepared_customer_count:,} prepared customers; the prediction file contains "
        f"{predictions['CustomerID'].nunique():,} valid predicted customers."
    )

    filter_column, search_column = st.columns([1, 1])
    with filter_column:
        selected_prediction_filter = st.selectbox(
            "Prediction category",
            ["All Customers", likely_label, less_likely_label],
            key="prediction_category_filter",
        )
    with search_column:
        customer_search = st.text_input(
            "Search CustomerID",
            key="prediction_customer_search",
            placeholder="Enter a full or partial CustomerID",
        ).strip()

    filtered = predictions.copy()
    if selected_prediction_filter != "All Customers":
        filtered = filtered.loc[
            filtered["Predicted Category"] == selected_prediction_filter
        ].copy()
    if customer_search:
        filtered = filtered.loc[
            filtered["CustomerID"]
            .map(_format_customer_id)
            .str.contains(customer_search, case=False, regex=False)
        ].copy()

    total_predicted = int(filtered["CustomerID"].nunique())
    category_counts = filtered.groupby("Predicted Category")["CustomerID"].nunique()
    likely_count = int(category_counts.get(likely_label, 0))
    less_likely_count = int(category_counts.get(less_likely_label, 0))
    likely_percentage = likely_count / total_predicted if total_predicted else 0.0

    kpis = st.columns(4)
    kpis[0].metric("Total Predicted Customers", f"{total_predicted:,}")
    kpis[1].metric("Likely to Purchase", f"{likely_count:,}")
    kpis[2].metric("Less Likely to Purchase", f"{less_likely_count:,}")
    kpis[3].metric("Likely-to-Purchase Percentage", f"{likely_percentage:.1%}")

    st.markdown("#### Saved Model Evaluation")
    evaluation = st.columns(3)
    evaluation[0].metric("Accuracy", "0.68")
    evaluation[1].metric("ROC-AUC", "0.7390")
    evaluation[2].metric("PR-AUC", "0.8200")
    st.caption(
        "Evaluation values are recorded in the original notebook's holdout results; "
        "the saved model pickle is not loaded or executed by this dashboard."
    )

    category_order = [likely_label, less_likely_label]
    distribution = (
        filtered.groupby("Predicted Category")["CustomerID"]
        .nunique()
        .reindex(category_order, fill_value=0)
        .rename("Customer Count")
        .to_frame()
    )
    distribution.index.name = "Prediction Category"
    distribution["Customer Count"] = pd.to_numeric(
        distribution["Customer Count"], errors="coerce"
    ).fillna(0).astype("int64")
    st.markdown("#### Prediction Results")
    distribution_column, probability_column = st.columns(2)
    with distribution_column:
        st.markdown("##### Predicted Customer Distribution")
        st.bar_chart(
            distribution,
            x_label="Prediction Category",
            y_label="Customer Count",
            color="#176B87",
            horizontal=False,
            sort=False,
            height=320,
            width="stretch",
        )

    with probability_column:
        st.markdown("##### Purchase Probability Distribution")
        probability_data = filtered.dropna(subset=["Purchase_Probability"])
        if probability_data.empty:
            st.info("No purchase probabilities are available for these filters.")
        else:
            probability_chart = (
                alt.Chart(probability_data)
                .mark_bar(color="#39A6A3")
                .encode(
                    x=alt.X(
                        "Purchase_Probability:Q",
                        bin=alt.Bin(maxbins=20),
                        title="Purchase Probability",
                        axis=alt.Axis(format=".0%"),
                    ),
                    y=alt.Y("count():Q", title="Customers"),
                    tooltip=[alt.Tooltip("count():Q", title="Customers", format=",.0f")],
                )
                .properties(height=320)
                .interactive()
            )
            st.altair_chart(probability_chart, use_container_width=True)

    st.markdown("#### Actual vs Predicted — Saved Holdout Confusion Matrix")
    # These are the recorded notebook evaluation counts; the CSV's row-wise
    # cross-tab differs, so use the saved holdout result requested for this chart.
    confusion_matrix_data = pd.DataFrame(
        {
            "Predicted: 0 — Not Purchased": [220, 142],
            "Predicted: 1 — Purchased": [69, 233],
        },
        index=[
            "Actual: 0 — Not Purchased",
            "Actual: 1 — Purchased",
        ],
    )
    confusion_matrix_data.index.name = "Actual Class"
    confusion_matrix_data = confusion_matrix_data.apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0).astype("int64")
    st.bar_chart(
        confusion_matrix_data,
        x_label="Actual Class",
        y_label="Customer Count",
        horizontal=False,
        sort=False,
        stack=False,
        height=360,
        width="stretch",
    )
    st.caption(
        "The two series are predicted classes; the x-axis lists actual classes. "
        "Counts: TN=220, FP=69, FN=142, TP=233."
    )

    feature_importance = pd.DataFrame(
        {
            "Feature": [
                "Monetary",
                "TotalQuantity",
                "Recency",
                "Frequency",
                "UniqueProducts",
                "AvgOrderValue",
                "CustomerTenure",
            ],
            "Importance": [
                0.192293,
                0.173192,
                0.161315,
                0.150135,
                0.124948,
                0.104840,
                0.093278,
            ],
        }
    ).sort_values("Importance", ascending=False, kind="stable")
    st.markdown("#### Saved Feature Importance")
    st.caption(
        "Importance scores (0–1) are from the saved output of the original notebook."
    )
    feature_importance["Importance"] = pd.to_numeric(
        feature_importance["Importance"], errors="coerce"
    )
    feature_importance_chart_data = feature_importance.set_index("Feature")[[
        "Importance"
    ]]
    feature_importance_chart_data.index.name = "Feature"
    st.bar_chart(
        feature_importance_chart_data,
        x_label="Feature Importance (0–1)",
        y_label="Feature",
        color="#E58B3A",
        horizontal=True,
        sort=False,
        height=340,
        width="stretch",
    )

    st.markdown("#### Customer Predictions")
    if filtered.empty:
        st.info("No customer predictions match the selected filters.")
        return

    table_columns = ["CustomerID", "Purchase_Probability", "Predicted Category"]
    if has_actual:
        table_columns.append("Actual Purchase Status")
    customer_table = filtered[table_columns].rename(
        columns={
            "Purchase_Probability": "Purchase Probability",
        }
    ).sort_values("Purchase Probability", ascending=False, na_position="last")
    st.dataframe(
        customer_table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "CustomerID": st.column_config.NumberColumn("CustomerID", format="%.0f"),
            "Purchase Probability": st.column_config.NumberColumn(
                "Purchase Probability",
                format="%.4f",
            ),
        },
    )


st.set_page_config(
    page_title="E-commerce Intelligence Platform",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.markdown("## E-commerce Intelligence")
    st.caption("Retail performance and customer insights")
    selected_page = st.radio("Navigate", PAGES, label_visibility="collapsed")

st.title("E-commerce Intelligence Platform")
if selected_page == "Business Overview":
    render_business_overview()
elif selected_page == "Sales Analytics":
    render_sales_analytics()
elif selected_page == "Customer Segmentation":
    render_customer_segmentation()
elif selected_page == "Product Recommendations":
    render_product_recommendations()
elif selected_page == "Purchase Prediction":
    render_purchase_prediction()
elif selected_page == "AI Chatbot":
    from dashboard.chatbot_ui import render_chatbot_page

    render_chatbot_page()
else:
    st.subheader(selected_page)
    st.info(
        f"The **{selected_page}** page is ready for its analytics components. "
        "Detailed charts, filters, and tables will be added in a later step."
    )
