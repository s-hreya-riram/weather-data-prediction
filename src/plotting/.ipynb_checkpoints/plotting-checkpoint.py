from pyspark.sql import SparkSession
from pyspark.ml.regression import (
    LinearRegressionModel,
    DecisionTreeRegressionModel,
    GBTRegressionModel, 
    RandomForestRegressionModel
)
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

GCS_PHASE2_INPUT_PATH = "gs://dsa-5208-weather/processed/phase2_output.parquet"
GCS_MODELS_PATH = "gs://dsa-5208-weather/processed/phase3_output/models"

# Mapping for scaled features
NUMERIC_COLS = [
    "WND_Direction_Angle_imputed", 
    "WND_Speed_Rate_imputed", 
    "DEW_Dew_Point_Temperature_imputed", 
    "VIS_Distance_Dimension_imputed",
    "LATITUDE", 
    "LONGITUDE", 
    "ELEVATION"
]

# Using the values obtained at the end of Phase 3
TEST_METRICS = {
    "Linear Regression": {"R2": 0.6330, "RMSE": 73.23},
    "Decision Tree": {"R2": 0.8403, "RMSE": 48.31},
    "GBT": {"R2": 0.7998, "RMSE": 54.09},
    "Random Forest": {"R2": 0.7020, "RMSE": 65.98},
    "GBT (Tuned)": {"R2": 0.9125, "RMSE": 35.76},
    "RF (Tuned)": {"R2": 0.8439, "RMSE": 47.76}
}

# retrieve the numeric feature names from the feature indices
def get_readable_feature_name(index, feature_names):
    if index >= len(feature_names):
        return f"Feature {index}"
    
    name = feature_names[index]
    
    if name.startswith("scaled_numerical_features_"):
        try:
            scaled_idx = int(name.split("_")[-1])
            if 0 <= scaled_idx < len(NUMERIC_COLS):
                return NUMERIC_COLS[scaled_idx]
        except Exception as e:
            print(f"Couldn't load feature names: {e}")
    
    return name

# get the feature names from the output of Phase 2
def get_feature_names_from_parquet(spark, parquet_path):
    try:
        df = spark.read.parquet(parquet_path)
        feature_metadata = df.schema["features"].metadata.get("ml_attr")
        
        if feature_metadata and "attrs" in feature_metadata:
            names = [
                attr["name"] 
                for attr_type in feature_metadata["attrs"].values() 
                for attr in attr_type
            ]
            return names
    except Exception as e:
        print(f"Couldn't load feature names: {e}")
    return None

gcp_creds = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")

spark = (
    SparkSession.builder
    .appName("Model Visualization")
    .config("spark.driver.extraJavaOptions", "-Djavax.security.auth.useSubjectCredsOnly=false")
    .config("spark.executor.extraJavaOptions", "-Djavax.security.auth.useSubjectCredsOnly=false")
    .config("spark.hadoop.fs.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")
    .config("spark.hadoop.fs.gs.auth.service.account.enable", "true")
    .config("spark.hadoop.google.cloud.auth.service.account.json.keyfile", gcp_creds)
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

print("Loading models...")

feature_names = get_feature_names_from_parquet(spark, GCS_PHASE2_INPUT_PATH)

# Load models
lr = LinearRegressionModel.load(f"{GCS_MODELS_PATH}/linear_regression_latest")
dt = DecisionTreeRegressionModel.load(f"{GCS_MODELS_PATH}/decision_tree_latest")
gbt_tuned = GBTRegressionModel.load(f"{GCS_MODELS_PATH}/gbt with hyperparameter tuning_latest")
rf_tuned = RandomForestRegressionModel.load(f"{GCS_MODELS_PATH}/rf with hyperparameter tuning_latest")

models = {
    "Linear Regression": lr,
    "Decision Tree": dt,
    "GBT (Tuned)": gbt_tuned,
    "Random Forest (Tuned)": rf_tuned
}

print("Loaded models!")

# Part 1: Model Performance Comparison
print("Generating metrics comparison plots...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

model_names = list(TEST_METRICS.keys())
r2_values = [TEST_METRICS[m]["R2"] for m in model_names]
rmse_values = [TEST_METRICS[m]["RMSE"] for m in model_names]

# R² plot
bars1 = ax1.barh(model_names, r2_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'])
ax1.set_xlabel('R² Score', fontsize=12)
ax1.set_title('Model Comparison: R² on Test Set', fontsize=14, fontweight='bold')
ax1.set_xlim([0, 1])
ax1.grid(True, axis='x', alpha=0.3)

for i, (bar, val) in enumerate(zip(bars1, r2_values)):
    ax1.text(val + 0.01, i, f'{val:.4f}', va='center', fontsize=10)

# RMSE plot
bars2 = ax2.barh(model_names, rmse_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'])
ax2.set_xlabel('RMSE (°C)', fontsize=12)
ax2.set_title('Model Comparison: RMSE on Test Set', fontsize=14, fontweight='bold')
ax2.grid(True, axis='x', alpha=0.3)

for i, (bar, val) in enumerate(zip(bars2, rmse_values)):
    ax2.text(val + 1, i, f'{val:.2f}', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("Generated metrics comparison plots!")

# Part 2: Feature Importance Comparison
print("Generating feature importance plots...")

tree_models = {
    "Decision Tree": dt,
    "GBT (Tuned)": gbt_tuned,
    "Random Forest (Tuned)": rf_tuned
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (name, model) in enumerate(tree_models.items()):
    importances = model.featureImportances
    
    imp_list = [(i, importances[i]) for i in range(len(importances)) if importances[i] > 0]
    imp_list.sort(key=lambda x: x[1], reverse=True)
    top_10 = imp_list[:10]
    
    feature_labels = [get_readable_feature_name(i, feature_names) for i, _ in top_10]
    importance_values = [imp for _, imp in top_10]
    
    feature_labels = feature_labels[::-1]
    importance_values = importance_values[::-1]
    
    axes[idx].barh(feature_labels, importance_values, color='steelblue')
    axes[idx].set_xlabel('Importance', fontsize=11)
    axes[idx].set_title(f'{name}', fontsize=10, fontweight='bold')
    axes[idx].grid(True, axis='x', alpha=0.3)
    
    for i, val in enumerate(importance_values):
        axes[idx].text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('feature_importance_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("Generated feature importance plots!")