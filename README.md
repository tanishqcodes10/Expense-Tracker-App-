# Expense Tracker App using Data Science

## Overview

This project is an end-to-end **Expense Tracker App** built using **Python and Data Science techniques**.  
It generates synthetic expense data, cleans and analyzes it with Pandas, and visualizes spending patterns with Matplotlib/Seaborn.  
An optional Streamlit dashboard can be added for interactive exploration.

## Problem Statement

Many students and professionals struggle to understand where their money goes each month.  
Without proper tracking and analysis, it is difficult to control expenses, plan budgets, or make informed financial decisions.

## Solution

This project simulates a realistic expense dataset and performs:
- Data cleaning and feature engineering  
- Category-wise and monthly expense analysis  
- Visualizations for spending patterns  
- Simple rule-based insights and overspending alerts  

It is designed to be beginner-friendly but follows professional standards, making it ideal as a portfolio project.

## Features

- Synthetic expense data generation (1 year)
- Data cleaning and preprocessing
- Category-wise spend analysis
- Monthly trend analysis
- Weekday vs weekend comparison
- Visualizations:
  - Bar chart: spend by category
  - Line chart: monthly trend
  - Pie chart: category share
- Text-based insights and overspending alerts
- GitHub-ready structure and documentation
- Optional Streamlit dashboard (future extension)

## Tech Stack

- Language: Python (3.10+)
- Libraries:
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - streamlit (optional)
- Tools:
  - Git & GitHub
  - Jupyter Notebook (for EDA – optional)

## Project Structure

```text
Expense-Tracker-App/
├── data/
├── notebooks/
├── src/
├── outputs/
├── images/
├── README.md
├── requirements.txt
└── main.py
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/expense-tracker-data-science.git
cd expense-tracker-data-science
```

2. Create & activate virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the main script:

```bash
python main.py
```

5. Check outputs:

- CSV files in `data/`
- Charts and summaries in `outputs/`

## Results

The project produces:
- Overall spend summary
- Category-wise spend with ranking
- Monthly expense trend
- Payment method breakdown
- Simple insights:
  - Top category and its percentage
  - Month-over-month expense changes
  - Overspending alerts
  - Weekday vs weekend spending pattern


```

  Future Improvements

- Connect to real transaction sources (e.g., bank CSV exports)
- Build full Streamlit dashboard with filters
- Add budgeting module with alerts
- Use machine learning to predict future spending
- Add user authentication and multi-user support

 👤 Author

Tanishq Jakate

🔗 LinkedIn Profile-(www.linkedin.com/in/tanishq-jakate-93617a402)  
💻 GitHub Profile- [tanishqcodes10]()



 ⭐ Show Your Support

If you found this project helpful, please give it a **⭐ star on GitHub**.  
It helps other students discover this project too!




