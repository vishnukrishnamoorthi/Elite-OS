import sqlite3
import pandas as pd
import os

# Make sure data folder exists
os.makedirs("data", exist_ok=True)

# Load CSV
df = pd.read_csv("data/seed_medicines.csv")  # keep your CSV as meds.csv

# Create SQLite DB
conn = sqlite3.connect("data/seed_medicines.csv")
df.to_sql("medicines", conn, if_exists="replace", index=False)
conn.close()

print("✅ meds.db created with medicines table")