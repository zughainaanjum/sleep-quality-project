import json

import mlflow.pytorch
import pandas as pd
import torch

from tracking import setup_mlflow

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)
setup_mlflow()
# load the model from the last training run
with open("info.json") as f:
    info = json.load(f)
model = mlflow.pytorch.load_model(info["model_uri"], map_location=device)
model.to(device).eval()


# prepare the input the same way as in training
def predict_one(person):
    person = dict(person)
    top, bottom = person.pop("Blood Pressure").split("/")
    person["Systolic"], person["Diastolic"] = float(top), float(bottom)
    if person["BMI Category"] == "Normal Weight":
        person["BMI Category"] = "Normal"

    # match the training columns, missing ones become 0
    row = pd.get_dummies(pd.DataFrame([person]), dtype=float)
    row = row.reindex(columns=info["columns"], fill_value=0)
    x = torch.tensor(row.values.astype("float32"))
    mean, std = torch.tensor(info["mean"]), torch.tensor(info["std"])
    n = len(mean)
    x[:, :n] = (x[:, :n] - mean) / std

    with torch.no_grad():
        return round(model(x.to(device)).item(), 2)


if __name__ == "__main__":
    example = {"Gender": "Male", "Age": 30, "Occupation": "Doctor",
               "Sleep Duration": 6.5, "Physical Activity Level": 40,
               "Stress Level": 7, "BMI Category": "Normal",
               "Blood Pressure": "125/80", "Heart Rate": 72,
               "Daily Steps": 6000, "Sleep Disorder": "None"}
    print("predicted sleep quality:", predict_one(example))
