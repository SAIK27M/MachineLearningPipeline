import pandas as pd
import pickle
from sklearn.metrics import accuracy_score
import yaml
import os
import mlflow
from urllib.parse import urlparse

from dotenv import load_dotenv
load_dotenv()

import os

# Load MLflow credentials from environment. Do NOT hardcode secrets in repository.
mlflow_uri = os.environ.get('MLFLOW_TRACKING_URI')
mlflow_user = os.environ.get('MLFLOW_TRACKING_USERNAME')
mlflow_pwd = os.environ.get('MLFLOW_TRACKING_PASSWORD')
if mlflow_uri:
    os.environ['MLFLOW_TRACKING_URI'] = mlflow_uri
if mlflow_user:
    os.environ['MLFLOW_TRACKING_USERNAME'] = mlflow_user
if mlflow_pwd:
    os.environ['MLFLOW_TRACKING_PASSWORD'] = mlflow_pwd

# Load parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path,model_path):
    data=pd.read_csv(data_path)
    X = data.drop(columns=["Outcome"])
    y = data["Outcome"]

    mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI',''))

    ## load the model from the disk
    model=pickle.load(open(model_path,'rb'))

    predictions=model.predict(X)
    accuracy=accuracy_score(y,predictions)
    ## log metrics to MLFLOW

    mlflow.log_metric("accuracy",accuracy)
    print(f"Model accuracy: {accuracy}")

if __name__=="__main__":
    evaluate(params["data"],params["model"])
