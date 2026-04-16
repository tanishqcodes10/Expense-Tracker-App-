import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# CONFIG
# ---------------------------

DATA_PATH = os.path.join("data", "expenses_clean.csv")

st.set_page_config(
    page_title="Expense Tracker Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------
# DATA LOADING
# ---------------------------

@st.cache_data
def load_data(path: str):
    if not os.path.exists(path):
        st.error(f"Data file not found at {path}. Please run main.py first to generate cleaned data.")
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    # Ensure expected columns exist
    expected_cols = {"date", "category", "amount", "payment_method"}
    missing = expected_cols - set(df.columns)
    if missing:
        st.error(f"Missing expected columns in CSV: {missing}")
        return None

    # If feature engineering not done in CSV, add here (safe even if they exist)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["day_name"] = df["date"].dt.day_name()
    df["is_weekend"] = df["day_name"].isin(["Saturday", "Sunday"])
    return df


df = load_data(DATA_PATH)

if df is None or df.empty:
    st.stop()

# ---------------------------
# SIDEBAR FILTERS
# ---------------------------

st.sidebar.title("Filters")

# Date range filter
min_date = df["date"].min()
max_date = df["date"].max()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

# Handle single date vs range selection
if isinstance(date_range, tuple):
    start_date, end_date = date_range
else:
    start_date = date_range
    end_date = date_range

# Category filter
all_categories = sorted(df["category"].unique())
selected_categories = st.sidebar.multiselect(
    "Categories",
    options=all_categories,
    default=all_categories,
)

# Payment method filter
all_pm = sorted(df["payment_method"].unique())
selected_pm = st.sidebar.multiselect(
    "Payment Methods",
    options=all_pm,
    default=all_pm,
)

# Apply filters
mask = (
    (df["date"].dt.date >= start_date)
    & (df["date"].dt.date <= end_date)
    & (df["category"].isin(selected_categories))
    & (df["payment_method"].isin(selected_pm))
)

df_filtered = df[mask].copy()

st.sidebar.markdown("---")
st.sidebar.write(f"Total records: {len(df_filtered)}")


# ---------------------------
# MAIN LAYOUT
# ---------------------------

st.title("📊 Expense Tracker Dashboard")
st.caption("Interactive dashboard built with Streamlit on top of expenses_clean.csv")

st.markdown(
    f"**Date range:** {start_date} to {end_date} | "
    f"**Categories:** {', '.join(selected_categories) if selected_categories else 'None'} | "
    f"**Payment Methods:** {', '.join(selected_pm) if selected_pm else 'None'}"
)

if df_filtered.empty:
    st.warning("No data for the selected filters. Try expanding the date range or selecting more categories.")
    st.stop()

# ---------------------------
# KPI CARDS
# ---------------------------

total_spend = df_filtered["amount"].sum()
avg_daily_spend = df_filtered.groupby(df_filtered["date"].dt.date)["amount"].sum().mean()
num_transactions = len(df_filtered)

col1, col2, col3 = st.columns(3)
col1.metric("Total Spend", f"{total_spend:,.2f}")
col2.metric("Avg Daily Spend", f"{avg_daily_spend:,.2f}")
col3.metric("Number of Transactions", f"{num_transactions}")

st.markdown("---")


# ---------------------------
# HELPER: CATEGORY SUMMARY
# ---------------------------

def get_category_summary(data: pd.DataFrame):
    summary = (
        data.groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    summary["percent"] = 100 * summary["amount"] / summary["amount"].sum()
    return summary


# ---------------------------
# ROW 1: CATEGORY VIEW
# ---------------------------

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Spend by Category (Bar)")
    cat_summary = get_category_summary(df_filtered)

    fig1, ax1 = plt.subplots(figsize=(8, 4))
    sns.barplot(x="category", y="amount", data=cat_summary, ax=ax1, palette="viridis")
    ax1.set_xlabel("Category")
    ax1.set_ylabel("Amount")
    ax1.set_title("Total Spend by Category")
    plt.xticks(rotation=45)
    st.pyplot(fig1)

with col_right:
    st.subheader("Category Share (Pie)")
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ax2.pie(
        cat_summary["amount"],
        labels=cat_summary["category"],
        autopct="%1.1f%%",
        startangle=140,
    )
    ax2.set_title("Category-wise Spend Share")
    st.pyplot(fig2)


# ---------------------------
# ROW 2: TIME TREND
# ---------------------------

st.subheader("Monthly Expense Trend")

monthly = (
    df_filtered.groupby(["year", "month", "month_name"])["amount"]
    .sum()
    .reset_index()
    .sort_values(["year", "month"])
)

if not monthly.empty:
    monthly["year_month"] = monthly["month_name"] + " " + monthly["year"].astype(str)

    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.plot(monthly["year_month"], monthly["amount"], marker="o")
    ax3.set_xlabel("Month")
    ax3.set_ylabel("Amount")
    ax3.set_title("Monthly Expense Trend")
    plt.xticks(rotation=45)
    st.pyplot(fig3)
else:
    st.info("Not enough data to show monthly trend for selected filters.")


# ---------------------------
# ROW 3: WEEKDAY VS WEEKEND
# ---------------------------

st.subheader("Weekday vs Weekend Spend")

weekday_summary = df_filtered.groupby("is_weekend")["amount"].sum().reset_index()
weekday_summary["day_type"] = weekday_summary["is_weekend"].map(
    {True: "Weekend", False: "Weekday"}
)

fig4, ax4 = plt.subplots(figsize=(5, 4))
sns.barplot(x="day_type", y="amount", data=weekday_summary, palette="Set2", ax=ax4)
ax4.set_xlabel("Day Type")
ax4.set_ylabel("Amount")
ax4.set_title("Total Spend: Weekday vs Weekend")
st.pyplot(fig4)


# ---------------------------
# ROW 4: RAW DATA TABLE
# ---------------------------

st.subheader("Filtered Transactions")
st.dataframe(
    df_filtered[["date", "category", "amount", "payment_method", "day_name"]]
    .sort_values("date", ascending=False)
    .reset_index(drop=True)
)

st.markdown(
    "_Tip: Use the column sort and search features in the table for quick ad-hoc analysis._"
)