"""
Expense Tracker App using Data Science
--------------------------------------
This script:
1. Generates synthetic expense data
2. Cleans and preprocesses it
3. Performs EDA-style analysis
4. Produces visualizations
5. Prints simple text insights

Run:
    python main.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# ---------------------------
# CONFIGURATION
# ---------------------------

DATA_DIR = "data"
OUTPUT_DIR = "outputs"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

RAW_DATA_PATH = os.path.join(DATA_DIR, "expenses.csv")
CLEAN_DATA_PATH = os.path.join(DATA_DIR, "expenses_clean.csv")


# ---------------------------
# 1. SYNTHETIC DATA GENERATION
# ---------------------------

def generate_synthetic_expenses(
    start_date="2025-01-01",
    end_date="2025-12-31",
    avg_transactions_per_day=5,
    random_seed=42
) -> pd.DataFrame:
    """
    Generate synthetic expense data between start_date and end_date.

    Each day will have a Poisson number of transactions around avg_transactions_per_day.
    Categories and amounts are sampled to look somewhat realistic.
    """
    np.random.seed(random_seed)

    start = datetime.fromisoformat(start_date)
    end = datetime.fromisoformat(end_date)
    num_days = (end - start).days + 1

    categories = [
        "Food", "Rent", "Travel", "Shopping",
        "Bills", "Entertainment", "Health", "Others"
    ]
    payment_methods = ["Cash", "UPI", "Card", "NetBanking", "Wallet"]

    rows = []

    for day_offset in range(num_days):
        current_date = start + timedelta(days=day_offset)
        # Draw number of transactions for the current day
        n_tx = np.random.poisson(lam=avg_transactions_per_day)
        if n_tx <= 0:
            continue

        for _ in range(n_tx):
            category = np.random.choice(categories, p=[0.25, 0.2, 0.1, 0.15, 0.1, 0.1, 0.05, 0.05])
            payment_method = np.random.choice(payment_methods, p=[0.3, 0.4, 0.2, 0.05, 0.05])

            # Log-normal to simulate more small expenses and few big ones
            base_amount = np.random.lognormal(mean=3, sigma=0.5)
            # Adjust by category (rent usually bigger, food smaller)
            if category == "Rent":
                amount = base_amount * 5
            elif category == "Travel":
                amount = base_amount * 2
            else:
                amount = base_amount

            # Round and clip
            amount = float(np.round(amount, 2))
            amount = max(amount, 10.0)

            description = f"{category} expense"

            rows.append(
                {
                    "date": current_date.date().isoformat(),
                    "category": category,
                    "amount": amount,
                    "payment_method": payment_method,
                    "description": description,
                }
            )

    df = pd.DataFrame(rows)
    return df


def save_raw_data(df: pd.DataFrame, path: str = RAW_DATA_PATH):
    """Save raw synthetic data to CSV."""
    df.to_csv(path, index=False)
    print(f"[INFO] Raw synthetic data saved to {path}")


# ---------------------------
# 2. DATA CLEANING & FEATURE ENGINEERING
# ---------------------------

def load_and_clean_data(
    raw_path: str = RAW_DATA_PATH,
    clean_path: str = CLEAN_DATA_PATH
) -> pd.DataFrame:
    """
    Load raw expense data, clean it, and add useful features.
    """
    df = pd.read_csv(raw_path)

    # Basic cleaning
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "amount"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df[df["amount"] > 0]

    # Standardize categories (strip & title)
    df["category"] = df["category"].astype(str).str.strip().str.title()

    # Feature engineering
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["day"] = df["date"].dt.day
    df["day_name"] = df["date"].dt.day_name()
    df["is_weekend"] = df["day_name"].isin(["Saturday", "Sunday"])

    # Save cleaned data
    df.to_csv(clean_path, index=False)
    print(f"[INFO] Cleaned data saved to {clean_path}")
    return df


# ---------------------------
# 3. ANALYSIS FUNCTIONS
# ---------------------------

def summarize_overall_spend(df: pd.DataFrame):
    total_spend = df["amount"].sum()
    avg_daily_spend = df.groupby("date")["amount"].sum().mean()
    num_transactions = len(df)
    print("\n=== Overall Spend Summary ===")
    print(f"Total spend: {total_spend:,.2f}")
    print(f"Average daily spend: {avg_daily_spend:,.2f}")
    print(f"Number of transactions: {num_transactions}")


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    summary["percent"] = 100 * summary["amount"] / summary["amount"].sum()
    print("\n=== Category-wise Spend ===")
    print(summary)
    summary.to_csv(os.path.join(OUTPUT_DIR, "category_summary.csv"), index=False)
    return summary


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.groupby(["year", "month", "month_name"])["amount"]
        .sum()
        .reset_index()
        .sort_values(["year", "month"])
    )
    print("\n=== Monthly Spend Summary ===")
    print(monthly)
    monthly.to_csv(os.path.join(OUTPUT_DIR, "monthly_summary.csv"), index=False)
    return monthly


def payment_method_summary(df: pd.DataFrame) -> pd.DataFrame:
    pm = (
        df.groupby("payment_method")["amount"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    print("\n=== Payment Method Spend ===")
    print(pm)
    pm.to_csv(os.path.join(OUTPUT_DIR, "payment_method_summary.csv"), index=False)
    return pm


# ---------------------------
# 4. VISUALIZATION FUNCTIONS
# ---------------------------

def plot_category_spend(summary: pd.DataFrame):
    plt.figure(figsize=(10, 6))
    sns.barplot(x="category", y="amount", data=summary, palette="viridis")
    plt.title("Total Spend by Category")
    plt.xlabel("Category")
    plt.ylabel("Amount")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "category_spend.png")
    plt.savefig(path)
    plt.close()
    print(f"[INFO] Category spend chart saved to {path}")


def plot_category_pie(summary: pd.DataFrame):
    plt.figure(figsize=(8, 8))
    plt.pie(
        summary["amount"],
        labels=summary["category"],
        autopct="%1.1f%%",
        startangle=140,
    )
    plt.title("Category-wise Spend Share")
    path = os.path.join(OUTPUT_DIR, "category_pie.png")
    plt.savefig(path)
    plt.close()
    print(f"[INFO] Category pie chart saved to {path}")


def plot_monthly_trend(monthly: pd.DataFrame):
    # Sort by year and month to ensure proper order
    monthly_sorted = monthly.sort_values(["year", "month"])
    x_labels = [
        f"{row['month_name']} {row['year']}" for _, row in monthly_sorted.iterrows()
    ]
    plt.figure(figsize=(10, 6))
    plt.plot(x_labels, monthly_sorted["amount"], marker="o")
    plt.title("Monthly Expense Trend")
    plt.xlabel("Month")
    plt.ylabel("Amount")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "monthly_trend.png")
    plt.savefig(path)
    plt.close()
    print(f"[INFO] Monthly trend chart saved to {path}")


def plot_weekday_vs_weekend(df: pd.DataFrame):
    weekday_summary = df.groupby("is_weekend")["amount"].sum().reset_index()
    weekday_summary["day_type"] = weekday_summary["is_weekend"].map(
        {True: "Weekend", False: "Weekday"}
    )

    plt.figure(figsize=(6, 5))
    sns.barplot(x="day_type", y="amount", data=weekday_summary, palette="Set2")
    plt.title("Weekday vs Weekend Spend")
    plt.xlabel("Day Type")
    plt.ylabel("Amount")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "weekday_vs_weekend.png")
    plt.savefig(path)
    plt.close()
    print(f"[INFO] Weekday vs weekend chart saved to {path}")


# ---------------------------
# 5. INSIGHTS GENERATION
# ---------------------------

def generate_insights(df: pd.DataFrame, cat_summary: pd.DataFrame, monthly: pd.DataFrame):
    print("\n=== Insights ===")

    total_spend = df["amount"].sum()
    top_cat = cat_summary.iloc[0]
    print(
        f"1. Total spend in the period is {total_spend:,.2f}. "
        f"Top category is '{top_cat['category']}' with {top_cat['percent']:.1f}% of total spend."
    )

    # Compare last two months if available
    if len(monthly) >= 2:
        last_two = monthly.sort_values(["year", "month"]).tail(2)
        prev = last_two.iloc[0]
        curr = last_two.iloc[1]
        prev_amt = prev["amount"]
        curr_amt = curr["amount"]
        change_pct = 100 * (curr_amt - prev_amt) / prev_amt if prev_amt != 0 else np.nan

        direction = "increased" if change_pct > 0 else "decreased"
        print(
            f"2. Comparing {prev['month_name']} {prev['year']} to {curr['month_name']} {curr['year']}, "
            f"spend has {direction} by {abs(change_pct):.1f}%."
        )

        # Simple overspending detection: > 20% increase
        if change_pct > 20:
            print(
                f"   ALERT: Possible overspending detected in {curr['month_name']} {curr['year']} "
                f"(>20% increase vs previous month)."
            )

    # Weekday vs weekend
    weekday_total = df[~df["is_weekend"]]["amount"].sum()
    weekend_total = df[df["is_weekend"]]["amount"].sum()
    if weekend_total > weekday_total:
        print(
            "3. You spend more on weekends than weekdays. Consider planning weekend activities with a budget."
        )
    else:
        print(
            "3. Weekday spending is higher than weekend spending. This may be due to recurring bills, rent, or commuting."
        )


# ---------------------------
# 6. MAIN PIPELINE
# ---------------------------

def main():
    print("[STEP 1] Generating synthetic expenses...")
    df_raw = generate_synthetic_expenses()
    save_raw_data(df_raw)

    print("[STEP 2] Cleaning data and engineering features...")
    df_clean = load_and_clean_data()

    print("[STEP 3] Running analysis...")
    summarize_overall_spend(df_clean)
    cat_sum = category_summary(df_clean)
    monthly_sum = monthly_summary(df_clean)
    pm_sum = payment_method_summary(df_clean)

    print("[STEP 4] Creating visualizations...")
    plot_category_spend(cat_sum)
    plot_category_pie(cat_sum)
    plot_monthly_trend(monthly_sum)
    plot_weekday_vs_weekend(df_clean)

    print("[STEP 5] Generating insights...")
    generate_insights(df_clean, cat_sum, monthly_sum)

    print("\n[DONE] Check the 'outputs/' folder for charts and summary CSV files.")


if __name__ == "__main__":
    main()