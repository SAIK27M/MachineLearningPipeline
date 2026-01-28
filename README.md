# ML Pipeline with DVC and MLflow

A complete machine learning pipeline built from scratch using DVC for data versioning and MLflow for experiment tracking. This project shows how to build a proper ML workflow that's reproducible, scalable, and easy to collaborate on.

The pipeline trains a Random Forest model and includes everything you need: data preprocessing, training, evaluation, and experiment tracking. All the code is organized and ready to run.

## What's Inside

**Data Version Control (DVC)**: Instead of storing data files in Git (which is a mess), we use DVC to track and version datasets. The pipeline automatically re-runs when something changes - data, code, or parameters. You can also push data to the cloud (S3, DagsHub, etc) and pull it when needed.

**Experiment Tracking with MLflow**: Every time you train a model, MLflow logs the hyperparameters, metrics, and model files. This makes it super easy to compare different runs and see which settings worked best. No more Excel spreadsheets to track experiments!

**Modular Code**: The pipeline is split into clean stages - preprocessing, training, and evaluation. Each stage is independent and can be tested on its own.

## Project Structure

Here's what the folder layout looks like:

```
mlpipeline/
├── data/
│   ├── raw/              # The original data files
│   └── processed/        # Data after preprocessing
├── models/               # Where trained models are saved
├── src/
│   ├── preprocess.py     # Cleans and prepares the data
│   ├── train.py          # Trains the model
│   └── evaluate.py       # Tests the model and logs metrics
├── dvc.yaml              # Defines the pipeline stages
├── params.yaml           # Model hyperparameters (edit these to experiment)
└── requirements.txt      # All the packages you need
```


## Quick Start

### What You Need
- Python 3.8+
- Git
- DVC
- MLflow

### Setup

Clone the project:
```bash
git clone <your-repo-url>
cd mlpipeline
```

Create a virtual environment (so you don't mess with your system Python):
```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Mac/Linux
```

Install the packages:
```bash
pip install -r requirements.txt
```

If DVC isn't initialized yet:
```bash
dvc init
```


## How It Works

### Stage 1: Preprocessing

The `preprocess.py` script takes the raw data and cleans it up. It reads from `data/raw/data.csv`, renames columns, handles missing values, maybe scales things, and saves the clean version to `data/processed/data.csv`. This way, every time the pipeline runs, the data is processed the same way.

### Stage 2: Training

`train.py` reads the clean data and trains a Random Forest model. It uses the hyperparameters you set in `params.yaml` (like how many trees, how deep they can be, etc). The trained model gets saved as a pickle file in `models/`. MLflow logs all the parameters and other info about this run.

### Stage 3: Evaluation

`evaluate.py` loads the trained model and tests it on the data. It calculates metrics like accuracy, precision, recall, and logs everything to MLflow so you can see how well the model performed. This is where you decide if your model is actually good or if you need to tweak something.

### For Adding Stages

dvc stage add -n preprocess \
    -p preprocess.input,preprocess.output \
    -d src/preprocess.py -d data/raw/data.csv \
    -o data/processed/data.csv \
    python src/preprocess.py
	
	
dvc stage add -n train \
    -p train.data,train.model,train.random_state,train.n_estimators,train.max_depth \
    -d src/train.py -d data/raw/data.csv \
    -o models/model.pkl \
    python src/train.py
	
dvc stage add -n evaluate \
    -d src/evaluate.py -d models/model.pkl -d data/raw/data.csv \
    python src/evaluate.py

## Running the Pipeline

Run everything at once:
```bash
dvc repro
```

This automatically figures out what changed and only runs the stages that need to run. 

Run just one stage if you want:
```bash
dvc repro dvc.yaml --single-item preprocess
dvc repro dvc.yaml --single-item train
dvc repro dvc.yaml --single-item evaluate
```

Want to see your experiments? Fire up MLflow:
```bash
mlflow ui
```

Then open http://localhost:5000 in your browser. You'll see all your runs, metrics, parameters, everything nicely organized.