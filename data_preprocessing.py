

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Step 1: Load Dataset
df = pd.read_csv("cardekho.csv")
print("✅ Dataset Loaded Successfully!")

# Step 2: Handle Missing Data
df.fillna(df.mean(numeric_only=True), inplace=True)
for col in df.select_dtypes(include=['object']).columns:
    df[col].fillna(df[col].mode()[0], inplace=True)
print("✅ Missing values handled.")

# Step 3: Encode Categorical Columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])
print("✅ Categorical data encoded.")

# Step 4: Remove Outliers (IQR)
Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1
df_clean = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]
print("✅ Outliers removed.")

# Step 5: Feature Scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_clean)
scaled_df = pd.DataFrame(scaled_data, columns=df_clean.columns)
print("✅ Feature scaling done.")

# Step 6: Save Cleaned Dataset
scaled_df.to_csv("cleaned_cardekho_dataset.csv", index=False)
print("🎯 Preprocessing complete! Cleaned file saved.")
