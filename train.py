import copy
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import X, Y, device, train_id, val_id, test_id, columns, mean, std
from model import Net, SleepDataset
from tracking import setup_mlflow

EPOCHS = 100
N_TRIALS = 20

train_data = SleepDataset(X[train_id], Y[train_id])
val_data = SleepDataset(X[val_id], Y[val_id])
test_data = SleepDataset(X[test_id], Y[test_id])

loss_fn = nn.MSELoss()


# one pass over the training data
def train_one_epoch(model, loader, optimizer):
    model.train()
    total = 0

    for features, scores in loader:
        features = features.to(device)
        scores = scores.to(device)

        pred = model(features)
        loss = loss_fn(pred, scores)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item() * len(features)

    return total / len(loader.dataset)


# same metrics for model and baseline
def evaluate(pred, true):
    mse = ((pred - true) ** 2).mean().item()
    mae = (pred - true).abs().mean().item()
    r2 = 1 - mse / ((true - true.mean()) ** 2).mean().item()
    return {"mse": mse, "mae": mae, "rmse": mse ** 0.5, "r2": r2}


def test(model, data):
    model.eval()
    with torch.no_grad():
        pred = model(data.X.to(device)).cpu()
    return evaluate(pred, data.Y)


# full training for one set of hyperparameters
def train(p):
    torch.manual_seed(0)
    model = Net(X.shape[1], p["hidden"], p["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"],
                                 weight_decay=p["weight_decay"])
    loader = DataLoader(train_data, batch_size=p["batch_size"], shuffle=True)

    train_losses, val_losses = [], []
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, loader, optimizer)
        val = test(model, val_data)
        train_losses.append(train_loss)
        val_losses.append(val["mse"])
        mlflow.log_metrics({"train_loss": train_loss, "val_loss": val["mse"],
                            "val_rmse": val["rmse"], "val_mae": val["mae"]}, step=epoch)
        # keep the weights from the best epoch
        if val["mse"] < best_loss:
            best_loss, best_epoch = val["mse"], epoch
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    mlflow.log_metrics({"best_epoch": best_epoch, "best_val_rmse": best_loss ** 0.5})
    return model, train_losses, val_losses, best_epoch


def save_loss_plot(train_losses, val_losses, best_epoch):
    plt.figure()
    plt.plot(range(1, EPOCHS + 1), train_losses, label="train loss")
    plt.plot(range(1, EPOCHS + 1), val_losses, label="validation loss")
    plt.axvline(best_epoch, linestyle="--", color="gray", label=f"best epoch {best_epoch}")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.yscale("log")
    plt.legend()
    plt.savefig("loss.png")
    plt.close()


# one Optuna trial: pick params, train, score on validation
def objective(trial):
    p = {"lr": trial.suggest_float("lr", 0.005, 0.05, log=True),
         "hidden": trial.suggest_categorical("hidden", [8, 16, 32]),
         "dropout": trial.suggest_float("dropout", 0.0, 0.4),
         "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
         "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}
    with mlflow.start_run(run_name=f"trial-{trial.number}"):
        mlflow.log_params(p)
        model = train(p)[0]
    return test(model, val_data)["rmse"]


# step 1: search for the best params
setup_mlflow()

study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=N_TRIALS)
print("best trial:", study.best_trial.number)
print("best val RMSE:", round(study.best_value, 3))
print("best params:", study.best_params)

# step 2: train again with the best ones, then use the test set
with mlflow.start_run(run_name="final"):
    mlflow.log_params(study.best_params)
    model, train_losses, val_losses, best_epoch = train(study.best_params)

    result = test(model, test_data)
    # baseline: always guess the train average
    average = torch.full_like(test_data.Y, train_data.Y.mean().item())
    baseline = evaluate(average, test_data.Y)
    mlflow.log_metrics({"test_" + k: v for k, v in result.items()})
    mlflow.log_metrics({"baseline_" + k: v for k, v in baseline.items()})

    # step 3: save the model and what predict.py needs
    info = mlflow.pytorch.log_model(model.cpu(), name="model",
                                    serialization_format="pickle")
    settings = {"model_uri": info.model_uri, "columns": columns,
                "mean": mean.tolist(), "std": std.tolist()}
    with open("info.json", "w") as f:
        json.dump(settings, f)
    save_loss_plot(train_losses, val_losses, best_epoch)
    mlflow.log_artifact("loss.png")
    mlflow.log_artifact("info.json")

    # also save plain weights and check they load back
    torch.save(model.state_dict(), "sleep_net.pt")
    best = study.best_params
    loaded = Net(X.shape[1], best["hidden"], best["dropout"])
    loaded.load_state_dict(torch.load("sleep_net.pt", map_location=device))
    loaded = loaded.to(device)
    loaded.eval()

    print("Saved model loaded successfully.")

    mlflow.log_artifact("sleep_net.pt")

    # export to json so the web app can run without torch
    weights = {k: v.tolist() for k, v in model.cpu().state_dict().items()}
    with open("web/model.json", "w") as f:
        json.dump({"weights": weights, "columns": columns,
                   "mean": mean.tolist(), "std": std.tolist()}, f)

print("best epoch:", best_epoch)
print("model    test:", {k: round(v, 3) for k, v in result.items()})
print("baseline test:", {k: round(v, 3) for k, v in baseline.items()})
