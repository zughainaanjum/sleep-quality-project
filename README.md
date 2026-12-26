# Sleep Quality Predictor (PyTorch + Optuna + MLflow)

Predicts self-reported sleep quality from lifestyle and health details
(Kaggle "Sleep Health and Lifestyle" dataset).

| File | What it does |
|---|---|
| download_data.py | downloads from Kaggle, saves sleep_data.csv |
| data.py | device, load, clean, one-hot, tensors, split, scale |
| model.py | Dataset and network (`python model.py` prints shapes) |
| train.py | training loop, Optuna, MLflow, test, baseline, save and load |
| tracking.py | MLflow on this computer or on Databricks |
| predict.py | loads the logged model, one prediction |
| app.py | FastAPI `/predict` |

## A. Run on your laptop (needed for the viva)
Open this folder in the VS Code terminal (Windows):

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python download_data.py
    python model.py
    python train.py
    python predict.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Open http://127.0.0.1:5000 and choose the `sleep-quality` experiment.
In a second terminal (activate .venv again):

    uvicorn app:app

Open http://127.0.0.1:8000/docs > POST /predict > Try it out > Execute.

Mac: use `source .venv/bin/activate`.

## B. Google Colab (free GPU)
1. Go to https://colab.research.google.com > Upload > pick `colab.ipynb`.
2. Runtime > Change runtime type > T4 GPU.
3. Run the cells in order; upload `sleep-quality.zip` when asked.
4. The output should say `Using cuda`.

Free GPUs are not always available, and Colab deletes files when the session ends.
Do not copy Colab's `mlflow.db` to your laptop (it stores Colab file paths);
run `train.py` on the laptop again.

## C. Databricks
1. Sign up for Databricks Free Edition.
2. Workspace URL: copy from the browser bar, only up to `.com`.
3. Token: Settings > Developer > Access tokens > Generate, "Other APIs", scope `mlflow`.
4. In PowerShell, in the same terminal you train in:

        $env:DATABRICKS_HOST="https://YOUR-WORKSPACE.cloud.databricks.com"
        $env:DATABRICKS_EMAIL="you@example.com"
        $env:DATABRICKS_TOKEN="dapi..."
        python train.py

5. In Databricks open Experiments > sleep-quality.

To go back to local tracking, close that terminal and open a new one, then run
`train.py` again (info.json points to the model of the last training run).
Never put the token in a file or on GitHub.

## D. GitHub (use your own account)
Create an empty repo, then:

    git init
    git add .
    git commit -m "Sleep quality predictor"
    git branch -M main
    git remote add origin https://github.com/YOUR-NAME/sleep-quality.git
    git push -u origin main

## E. Vercel
1. Run `python train.py` (creates `web/model.json`).
2. Push to GitHub, including `web/model.json`.
3. In Vercel: Add New > Project > import the repo > set Root Directory to `web` > Deploy.
