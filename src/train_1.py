import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score, precision_score, recall_score
import mlflow
from mlflow.models import infer_signature
import os
from sklearn.model_selection import train_test_split
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import warnings
from dotenv import load_dotenv

warnings.filterwarnings('ignore')
load_dotenv()  # loads .env into os.environ

# Set up MLflow tracking credentials for logging experiments
import os

# Load MLflow credentials from environment. Do NOT hardcode secrets in repository.
mlflow_uri = os.environ.get('MLFLOW_TRACKING_URI')
mlflow_user = os.environ.get('MLFLOW_TRACKING_USERNAME')
mlflow_pwd = os.environ.get('MLFLOW_TRACKING_PASSWORD')
if mlflow_uri:
    os.environ['MLFLOW_TRACKING_URI'] = mlflow_uri
else:
    print('Warning: MLFLOW_TRACKING_URI not set. MLflow tracking may not work.')
if mlflow_user:
    os.environ['MLFLOW_TRACKING_USERNAME'] = mlflow_user
if mlflow_pwd:
    os.environ['MLFLOW_TRACKING_PASSWORD'] = mlflow_pwd

# Load model training parameters from the params.yaml configuration file
params = yaml.safe_load(open("params.yaml"))["train"]

def objective(trial, X_train, X_test, y_train, y_test):
    """
    This is the objective function that Optuna uses to find the best hyperparameters.
    
    Optuna calls this function multiple times (100 times in our case) with different 
    hyperparameter combinations. Our job is to return a score that shows how good 
    those hyperparameters are.
    
    Args:
        trial: An Optuna trial object that suggests hyperparameters
        X_train, X_test: Training and test feature data
        y_train, y_test: Training and test labels
    
    Returns:
        F1 score (higher is better - between 0 and 1)
    """
    
    # Use trial.suggest_int() to suggest integer values for hyperparameters
    # The format is: suggest_int(name, min_value, max_value, step)
    n_estimators = trial.suggest_int('n_estimators', 50, 300, step=10)
    max_depth = trial.suggest_int('max_depth', 3, 30, step=1)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
    
    # Use trial.suggest_categorical() for choosing from specific options
    max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
    bootstrap = trial.suggest_categorical('bootstrap', [True, False])
    
    # Create a Random Forest model with the suggested hyperparameters
    model = RandomForestClassifier(
        n_estimators=n_estimators,      # Number of decision trees in the forest
        max_depth=max_depth,             # Maximum depth of each tree
        min_samples_split=min_samples_split,  # Minimum samples needed to split a node
        min_samples_leaf=min_samples_leaf,    # Minimum samples needed at leaf node
        max_features=max_features,       # Number of features to consider at each split
        bootstrap=bootstrap,             # Whether to use bootstrap samples
        random_state=42,                 # Fixed seed for reproducibility
        n_jobs=-1                        # Use all available CPU cores
    )
    
    # Train the model on the training data
    model.fit(X_train, y_train)
    
    # Make predictions on the test set
    predictions = model.predict(X_test)
    
    # Calculate F1 score (better than accuracy for imbalanced datasets)
    # F1 score considers both precision and recall
    f1 = f1_score(y_test, predictions)
    
    return f1

def train_with_optuna(data_path, model_path, random_state, n_trials=100):
    """
    Main training function that uses Optuna to find the best hyperparameters.
    
    Instead of trying a fixed grid of parameters (like GridSearchCV),
    Optuna intelligently explores the parameter space and focuses on 
    promising regions, making it faster and often more effective.
    
    Args:
        data_path: Path to the CSV file with training data
        model_path: Path where to save the final trained model
        random_state: Seed for reproducibility
        n_trials: Number of different hyperparameter combinations to try
    """
    
    # Load the data from CSV file
    print("\nLoading data from:", data_path)
    data = pd.read_csv(data_path)
    
    # Separate features (X) from target variable (y)
    # We remove the "Outcome" column which is what we want to predict
    X = data.drop(columns=["Outcome"])
    y = data['Outcome']
    
    # Split data into training and test sets
    # test_size=0.20 means 20% of data for testing, 80% for training
    # stratify=y ensures both sets have similar class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    
    # Print dataset information
    print("\n" + "="*60)
    print("Dataset Information")
    print("="*60)
    print("Total training samples: {}".format(len(X_train)))
    print("Total test samples: {}".format(len(X_test)))
    print("Number of features: {}".format(X_train.shape[1]))
    print("Class distribution in training set:")
    print(y_train.value_counts().to_dict())
    
    # Set up MLflow to track our experiments
    mlflow.set_tracking_uri("https://dagshub.com/SAIK27M/mlpipeline.mlflow")
    
    # Start an MLflow run to log all the details
    with mlflow.start_run(run_name="Optuna_Hyperparameter_Tuning"):
        print("\n" + "="*60)
        print("Starting Optuna Optimization")
        print("="*60)
        print("Number of trials: {}".format(n_trials))
        print("This will test different hyperparameter combinations...")
        print("(This may take a few minutes)\n")
        
        # Create an Optuna study
        # - TPESampler: Uses Tree-structured Parzen Estimator, a smart algorithm
        #   that learns which parameters work better
        # - MedianPruner: Stops unpromising trials early to save time
        sampler = TPESampler(seed=random_state)
        pruner = MedianPruner(n_startup_trials=5)
        
        # Create the study object that will manage the optimization
        study = optuna.create_study(
            direction='maximize',  # We want to maximize F1 score
            sampler=sampler,
            pruner=pruner
        )
        
        # Run the optimization
        # This will call our objective() function 'n_trials' times
        # with different hyperparameter combinations each time
        study.optimize(
            lambda trial: objective(trial, X_train, X_test, y_train, y_test),
            n_trials=n_trials,
            show_progress_bar=True
        )
        
        # Get the best hyperparameters found
        best_params = study.best_params
        best_f1_score = study.best_value
        
        print("\n" + "="*60)
        print("Best Hyperparameters Found")
        print("="*60)
        for param_name, param_value in best_params.items():
            print("{}: {}".format(param_name, param_value))
        print("\nBest F1 Score (during optimization): {:.4f}".format(best_f1_score))
        
        # Train the final model using the best hyperparameters
        print("\n" + "="*60)
        print("Training Final Model with Best Parameters")
        print("="*60)
        
        final_model = RandomForestClassifier(
            n_estimators=best_params['n_estimators'],
            max_depth=best_params['max_depth'],
            min_samples_split=best_params['min_samples_split'],
            min_samples_leaf=best_params['min_samples_leaf'],
            max_features=best_params['max_features'],
            bootstrap=best_params['bootstrap'],
            random_state=random_state,
            n_jobs=-1
        )
        
        # Train the model
        final_model.fit(X_train, y_train)
        
        # Make predictions on the test set
        predictions = final_model.predict(X_test)
        
        # Calculate various performance metrics
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        confusion_mat = confusion_matrix(y_test, predictions)
        
        # Print the results
        print("\n" + "="*60)
        print("Model Performance on Test Set")
        print("="*60)
        print("Accuracy:  {:.4f} ({:.2f}%)".format(accuracy, accuracy*100))
        print("F1 Score:  {:.4f}".format(f1))
        print("Precision: {:.4f}".format(precision))
        print("Recall:    {:.4f}".format(recall))
        
        print("\nConfusion Matrix:")
        print(confusion_mat)
        print("\nBreakdown:")
        print("True Negatives (TN):  {}".format(confusion_mat[0,0]))
        print("False Positives (FP): {}".format(confusion_mat[0,1]))
        print("False Negatives (FN): {}".format(confusion_mat[1,0]))
        print("True Positives (TP):  {}".format(confusion_mat[1,1]))
        
        # Log all parameters and metrics to MLflow
        # This allows you to compare different experiments later
        mlflow.log_params({
            **best_params,
            'random_state': random_state,
            'n_trials': n_trials,
            'test_size': 0.20
        })
        
        mlflow.log_metrics({
            'accuracy': accuracy,
            'f1_score': f1,
            'precision': precision,
            'recall': recall,
            'best_f1_optimization': best_f1_score,
            'true_negatives': confusion_mat[0,0],
            'false_positives': confusion_mat[0,1],
            'false_negatives': confusion_mat[1,0],
            'true_positives': confusion_mat[1,1]
        })
        
        # Log the classification report as text
        report = classification_report(y_test, predictions)
        mlflow.log_text(report, "classification_report.txt")
        
        # Log the model to MLflow
        signature = infer_signature(X_train, y_train)
        mlflow.sklearn.log_model(final_model, "model", signature=signature)
        
        # Save the model to disk as a pickle file
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, 'wb') as file:
            pickle.dump(final_model, file)
        
        print("\nModel saved to: {}".format(model_path))
        
        return final_model, accuracy, f1

if __name__ == "__main__":
    print("\n" + "="*60)
    print("Random Forest Model Training with Optuna Tuning")
    print("="*60)
    
    # Start the training process
    train_with_optuna(
        params['data'],
        params['model'],
        params.get('random_state', 42),
        n_trials=100
    )
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("Check MLflow dashboard for experiment details")
    print("="*60 + "\n")
