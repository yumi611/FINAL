import pandas as pd

# Load dataset
df = pd.read_csv("/Users/tianyumeng/Desktop/BIS 634/final project/Data.csv")

# Select essential variables for analysis
keep_cols = ["YearStart", "LocationDesc", "Topic", "Data_Value", "Stratification1"]
df_clean = df[keep_cols].copy()

# Remove rows missing core values
df_clean = df_clean.dropna(subset=keep_cols)

# Filter Topic (3 target topics)
target_topics = [
    "Lifetime diagnosis of depression",
    "No leisure-time physical activity within past month",
    "Obesity"
]

df_filtered = df_clean[df_clean["Topic"].isin(target_topics)]

# Keep only "Overall" in stratification
df_filtered = df_filtered[df_filtered["Stratification1"] == "Overall"]

# Reset index
df_filtered = df_filtered.reset_index(drop=True)

# Rename columns
df_filtered = df_filtered.rename(columns={
    "YearStart": "Year",
    "LocationDesc": "Location",
    "Topic": "Indicator",
    "Data_Value": "Value",
    "Stratification1": "Population"
})

# Rename indicator categories
df_filtered["Indicator"] = df_filtered["Indicator"].replace({
    "Lifetime diagnosis of depression": "Depression",
    "No leisure-time physical activity within past month": "Inactivity",
    "Obesity": "Obesity"
})

# Ensure data types
df_filtered["Year"] = df_filtered["Year"].astype(int)
df_filtered["Value"] = pd.to_numeric(df_filtered["Value"], errors='coerce')

# Save cleaned version
df_filtered.to_csv("/Users/tianyumeng/Desktop/BIS 634/final project/Data_Cleaned.csv", index=False)

print("Data cleaned successfully. Final size:", df_filtered.shape)