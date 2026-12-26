import os

import pandas as pd
import torch

# Select GPU if available; otherwise use CPU.
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)

torch.manual_seed(0)

# Download the dataset if it is not already present.
if not os.path.exists("sleep_data.csv"):
    import download_data

df = pd.read_csv("sleep_data.csv")

print("Rows before cleaning:", len(df))

# Remove the ID because it is not a useful prediction feature.
# Remove exact duplicate records.
df = df.drop(columns=["Person ID"])
df = df.drop_duplicates().reset_index(drop=True)

print("Rows after cleaning:", len(df))

# Convert blood pressure text into two numerical columns.
bp = df.pop("Blood Pressure").str.split("/", expand=True).astype(float)
df["Systolic"] = bp[0]
df["Diastolic"] = bp[1]

# Standardize the two names used for the normal BMI category.
df["BMI Category"] = df["BMI Category"].replace(
    {"Normal Weight": "Normal"}
)

# Separate the target from the input features.
y = pd.to_numeric(df.pop("Quality of Sleep"))

# Identify numerical and categorical input columns.
numeric = list(df.select_dtypes(include="number").columns)
categorical = list(df.select_dtypes(exclude="number").columns)

# Split the rows BEFORE learning the one-hot encoded categories.
order = torch.randperm(len(df))
a = int(0.6 * len(df))
b = int(0.8 * len(df))

train_id = order[:a]
val_id = order[a:b]
test_id = order[b:]

# Learn the categorical columns using TRAINING DATA ONLY.
train_cat = pd.get_dummies(
    df.iloc[train_id][categorical],
    dtype=float
)

columns = numeric + list(train_cat.columns)

# Apply the training categories to the complete dataset.
# Categories not seen during training are ignored.
all_cat = pd.get_dummies(df[categorical], dtype=float)
all_cat = all_cat.reindex(columns=train_cat.columns, fill_value=0)

# Numerical columns come first, followed by one-hot columns.
X_df = pd.concat([df[numeric], all_cat], axis=1)
X_df = X_df[columns]

# Convert features and target into PyTorch tensors.
X = torch.tensor(X_df.values, dtype=torch.float32)
Y = torch.tensor(y.values, dtype=torch.float32).reshape(-1, 1)

# Calculate scaling values from TRAINING DATA ONLY.
n = len(numeric)
mean = X[train_id, :n].mean(dim=0)
std = X[train_id, :n].std(dim=0)

# Prevent division by zero if a numerical column is constant.
std[std == 0] = 1

# Apply the training mean and standard deviation to all splits.
X[:, :n] = (X[:, :n] - mean) / std

print("X:", X.shape, "Y:", Y.shape)
print("Train / validation / test:",
      len(train_id), len(val_id), len(test_id))
print("Numerical features:", n)
print("Total input features:", len(columns))
print("One sample:", X[0].shape, "Score:", Y[0].item())