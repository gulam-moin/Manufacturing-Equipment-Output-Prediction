# Manufacturing Equipment Output Prediction with Linear Regression

Predicts the **hourly output (`Parts_Per_Hour`)** of injection molding machines from their operating
parameters (temperature, pressure, cycle time, material properties, machine and operator factors).
The production team can use it to tune machine settings, plan schedules and spot underperforming machines.

**Category:** supervised learning (regression) · **Dataset:** `manufacturing_dataset_1000_samples` (1000 rows, 17 features + target)

> **About this project:** this project is built according to the project brief in the `docs` folder,
> [`docs/Capstone Project Details.docx`](docs/Capstone%20Project%20Details.docx), which is the source of the requirements.

Runs on **Windows, Linux and macOS**, with or without Docker.

## Results

| Metric (held-out 20% test set) | Value |
|---|---|
| Selected model | Ridge (chosen from Linear Regression, Ridge and Lasso by 5-fold CV) |
| R² | 0.935 |
| RMSE | 2.92 parts/hour |
| MAE | 2.24 parts/hour |
| MSE | 8.54 |
| Accuracy / Precision / Recall / F1 (Low-Medium-High levels, macro) | 0.870 / 0.892 / 0.878 / 0.876 |

Precision, recall, F1 and accuracy are classification metrics, so the output is grouped into three
performance levels (Low < 21.5 ≤ Medium < 35.2 ≤ High, the thirds of the training data) and the predicted
level is compared with the actual level.

The full methodology, EDA charts, residual analysis and recommendations are in
**[reports/REPORT.md](reports/REPORT.md)**.

## Project structure

```
├── data/manufacturing_dataset_1000_samples.csv   dataset
├── manufacturing/                                shared code
│   ├── config.py        column groups, input ranges, paths
│   ├── features.py      pre-processing (Timestamp → Hour, derived features, IQR capping)
│   └── predictor.py     loads the model and makes predictions
├── train.py             EDA → pre-processing → training → evaluation → report
├── app.py               FastAPI service (POST /predict, GET /health)
├── streamlit_app.py     Streamlit web app for operators
├── models/              trained model (model.joblib) and metrics.json
├── reports/             REPORT.md and figures/
├── docs/                project brief (docx)
├── Dockerfile · docker-compose.yml · .dockerignore · requirements.txt
├── .env.example         settings for ngrok and ports
├── run_local.sh / run_local.bat         run without Docker
└── build_and_run.sh / build_and_run.bat run with Docker
```

The trained model is already included, so you don't need to train before running the apps.

## Option 1: run on localhost without Docker

**Requirements:** Python **3.12 or newer** (`python3 --version`).

### Quick start

| OS | Command |
|---|---|
| Linux / macOS | `bash run_local.sh` |
| Windows | double-click `run_local.bat` |

The script creates a virtual environment, installs the packages, and starts both apps:

* Streamlit app: <http://localhost:8501>
* API docs (Swagger UI): <http://localhost:8000/docs>

The first run takes a few minutes while packages download. Later runs start in seconds.

### Step by step

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv               # Windows: python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Install the dependencies
pip install -r requirements.txt

# 3. (Optional) Re-train the model and regenerate reports/REPORT.md and the figures
python train.py                      # about 40 seconds on a slow laptop

# 4. Start the API (terminal 1)
uvicorn app:app --host 0.0.0.0 --port 8000

# 5. Start the Streamlit app (terminal 2, with the venv activated)
streamlit run streamlit_app.py
```

## Option 2: run on localhost with Docker

**Requirements:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) or
Docker Engine with the Compose plugin (Linux).

| OS | Command |
|---|---|
| Linux / macOS | `bash build_and_run.sh` |
| Windows | double-click `build_and_run.bat` |
| Any | `docker compose up -d --build` |

This builds one image and starts two containers from it: the API on port 8000 and the Streamlit app on port 8501.

```bash
docker compose ps          # status
docker compose logs -f     # logs
docker compose down        # stop
```

If port 8000 or 8501 is already in use, copy `.env.example` to `.env` and change `API_PORT` / `UI_PORT`.

## Option 3: share it on the internet with ngrok

[ngrok](https://ngrok.com) gives your local app a public HTTPS URL, so anyone can open it while your computer
is running it. You need a free ngrok account.

1. Sign up at <https://dashboard.ngrok.com/signup>.
2. Copy your authtoken from <https://dashboard.ngrok.com/get-started/your-authtoken>.

### 3a. With the ngrok program (works with Option 1 or 2)

Install ngrok from <https://ngrok.com/download>, then:

```bash
ngrok config add-authtoken <YOUR_AUTHTOKEN>   # only once

ngrok http 8501      # share the Streamlit app
# or
ngrok http 8000      # share the API (open https://<your-url>/docs)
```

ngrok prints a `Forwarding https://….ngrok-free.dev` (or `.ngrok-free.app`) line. Send that URL to anyone. Press `Ctrl+C` to stop sharing.

### 3b. With Docker (no ngrok install needed)

```bash
cp .env.example .env          # Windows: copy .env.example .env
# edit .env and set NGROK_AUTHTOKEN=<YOUR_AUTHTOKEN>

docker compose --profile ngrok up -d --build
# or: bash build_and_run.sh ngrok   /   build_and_run.bat ngrok
```

The public URL is shown at <http://localhost:4040>, or with `docker compose logs ngrok`.
To share the API instead of the Streamlit app, set `NGROK_TARGET=api:8000` in `.env`.
Stop everything with `docker compose --profile ngrok down`.

### Things to know about the free ngrok plan

* Visitors using a browser see an ngrok warning page first. They click **Visit Site** to continue.
  `curl` and other API clients don't see it.
* You get one fixed `*.ngrok-free.dev` (or `.app`) address, a limit of 20,000 requests and 1 GB of traffic per month,
  and one tunnel at a time on that address. Share either the app or the API.
* The URL is public. Anyone who has it can use the app while it's running, so stop the tunnel when you're done.
* Never commit `.env`. It contains your token, and `.gitignore` already excludes it.

## Using the API

Interactive docs are at `http://localhost:8000/docs`. Example request on Linux/macOS:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Injection_Temperature": 221, "Injection_Pressure": 136,
    "Cycle_Time": 28.7, "Cooling_Time": 13.6,
    "Material_Viscosity": 375.5, "Ambient_Temperature": 28,
    "Machine_Age": 3.8, "Operator_Experience": 11.2, "Maintenance_Hours": 64,
    "Efficiency_Score": 0.063, "Machine_Utilization": 0.51,
    "Shift": "Evening", "Machine_Type": "Type_B",
    "Material_Grade": "Economy", "Day_of_Week": "Thursday", "Hour": 0
  }'
```

On Windows (PowerShell):

```powershell
$body = @{
  Injection_Temperature = 221; Injection_Pressure = 136
  Cycle_Time = 28.7; Cooling_Time = 13.6
  Material_Viscosity = 375.5; Ambient_Temperature = 28
  Machine_Age = 3.8; Operator_Experience = 11.2; Maintenance_Hours = 64
  Efficiency_Score = 0.063; Machine_Utilization = 0.51
  Shift = "Evening"; Machine_Type = "Type_B"
  Material_Grade = "Economy"; Day_of_Week = "Thursday"; Hour = 0
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body
```

Or skip the command line and use the **Try it out** button at <http://localhost:8000/docs>.

Response:

```json
{"predicted_parts_per_hour": 35.82, "performance_level": "High", "model": "Ridge"}
```

The actual value for this row in the dataset is 36.5.

* `Temperature_Pressure_Ratio` and `Total_Cycle_Time` are calculated by the service, so don't send them.
* Each number must lie inside the range seen in the dataset (shown in `/docs`). Out-of-range or unknown values
  get a `422` error that names the field.

## How the model is built

All of these steps run inside `train.py`, in one scikit-learn pipeline fitted only on the training data:

1. **Unnecessary columns:** `Timestamp` is converted to `Hour` and dropped.
2. **Missing values:** `Material_Viscosity`, `Ambient_Temperature` and `Operator_Experience` (20 each) are filled
   with the median. Categorical columns are filled with the mode.
3. **Outliers:** values are capped with the 1.5 × IQR rule. Two rows whose raw values contradict their own
   engineered columns are repaired.
4. **Encoding:** one-hot encoding for `Shift`, `Machine_Type`, `Material_Grade` and `Day_of_Week`.
5. **Scaling:** `StandardScaler` on the numeric features.
6. **Split:** 80% train, 20% test, `random_state=42`.
7. **Models:** Linear Regression, Ridge and Lasso, tuned by 5-fold cross-validation. The lowest CV RMSE wins.
8. **Evaluation:** R², MAE, MSE, RMSE, residual plots, predicted-vs-actual plot, precision/recall/F1/accuracy on
   performance levels, and errors per shift, machine type and material grade.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model file not found` | Run `python train.py` |
| Errors when loading the model after changing package versions | Re-install with `pip install -r requirements.txt`, or re-run `python train.py` |
| `address already in use` | Another program uses the port. Use `--port 8001` / `--server.port 8502`, or change `API_PORT` / `UI_PORT` in `.env` |
| `python` not found on Windows | Install Python 3.12+ from python.org and tick **Add python.exe to PATH** |
| ngrok `ERR_NGROK_4018` | The authtoken is missing or wrong. Run `ngrok config add-authtoken …` or fix `.env` |
| ngrok `ERR_NGROK_108` / endpoint already online | Another ngrok tunnel is running on your account. Stop it first |

## Tech stack

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn · FastAPI · Streamlit · Docker · ngrok
