from pyspark.sql import SparkSession
from pyspark.ml.regression import (
    LinearRegressionModel,
    DecisionTreeRegressionModel,
    GBTRegressionModel,
    RandomForestRegressionModel
)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import traceback

# Paths
GCS_PHASE2_INPUT_PATH = "gs://dsa-5208-weather/processed/phase2_output.parquet"
SAMPLED_DATA_PATH = "gs://dsa-5208-weather/processed/phase3_output/sampled_test_data.parquet"
GCS_MODELS_PATH = "gs://dsa-5208-weather/processed/phase3_output/models"
PLOT_PATH = "./plots"  # local folder for plotting
os.makedirs(PLOT_PATH, exist_ok=True)

# Dictionary of models
MODEL_PATHS = {
    "Linear Regression": f"{GCS_MODELS_PATH}/linear_regression_latest",
    "Decision Tree": f"{GCS_MODELS_PATH}/decision_tree_latest",
    "GBT": f"{GCS_MODELS_PATH}/gbt_latest",
    "Random Forest": f"{GCS_MODELS_PATH}/rf_latest",
    "GBT with hyperparameter tuning": f"{GCS_MODELS_PATH}/gbt with hyperparameter tuning_latest",
    "Random Forest with hyperparameter tuning": f"{GCS_MODELS_PATH}/rf with hyperparameter tuning_latest"
}

# Start Spark
gcp_creds = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")
spark = (
    SparkSession.builder
    .appName("Plotting")
    .config("spark.driver.extraJavaOptions", "-Djavax.security.auth.useSubjectCredsOnly=false")
    .config("spark.executor.extraJavaOptions", "-Djavax.security.auth.useSubjectCredsOnly=false")
    .config("spark.hadoop.fs.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")
    .config("spark.hadoop.fs.gs.auth.service.account.enable", "true")
    .config("spark.hadoop.google.cloud.auth.service.account.json.keyfile", gcp_creds)
    .getOrCreate()
)


# Check if sampled test data already exists
if os.path.exists("/tmp/sampled_test_data.parquet") or os.path.exists(SAMPLED_DATA_PATH):
    print(f"Reading existing sampled test data from: {SAMPLED_DATA_PATH}")
    sample_df = spark.read.parquet(SAMPLED_DATA_PATH)
else:
    # Retrieving data from Parquet (Phase 2) to create sample
    print(f"Reading model-ready data from: {GCS_PHASE2_INPUT_PATH}")
    df = spark.read.parquet(GCS_PHASE2_INPUT_PATH)
    df.cache()  # speed up sampling

    print(f"Total rows: {df.count():,}")

    # Split into train/test
    trainingData, testData = df.randomSplit([0.7, 0.3], seed=42)
    print(f"Train size: {trainingData.count():,}, Test size: {testData.count():,}")

    # Sampling
    sample_fraction = 0.0001       # extremely small fraction
    max_sample_rows = 5_000        # cap to avoid driver memory issues

    sample_df = testData.sample(fraction=sample_fraction, seed=42).limit(max_sample_rows)
    sample_df.repartition(10).write.mode("overwrite").parquet(SAMPLED_DATA_PATH)
    print(f"Writing sampled test data to: {SAMPLED_DATA_PATH}")
print(f"Reading existing sampled test data")
sample_df = spark.read.parquet("./sampled_data/sampled_test_data.parquet")

# Loop through models, generate predictions, and plot
for model_name, model_path in MODEL_PATHS.items():
    try:
        print(f"\nLoading model: {model_name}")
        if "Linear Regression" in model_name:
            model = LinearRegressionModel.load(model_path)
        elif "Decision Tree" in model_name:
            model = DecisionTreeRegressionModel.load(model_path)
        elif "GBT" in model_name:
            model = GBTRegressionModel.load(model_path)
        elif "Random Forest" in model_name:
            model = RandomForestRegressionModel.load(model_path)
        else:
            print(f"Unknown model type for {model_name}, skipping...")
            continue

        # Generate predictions
        predictions_df = model.transform(sample_df).select("prediction", "label")
        sample_pd = predictions_df.toPandas()

        # Prediction vs Actual
        scatter_path = os.path.join(PLOT_PATH, f"{model_name.replace(' ', '_')}_prediction_vs_actual.png")
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x="prediction", y="label", data=sample_pd, alpha=0.6)
        plt.xlabel("Predicted Temperature (in Celsius)")
        plt.ylabel("Actual Temperature (in Celsius)")
        plt.title(f"Prediction vs Actual - {model_name}")
        plt.tight_layout()
        plt.savefig(scatter_path)
        plt.close()

        # Residuals vs Prediction
        residual_scatter_path = os.path.join(PLOT_PATH, f"{model_name.replace(' ', '_')}_residuals_vs_predictions.png")
        sample_pd["residual"] = sample_pd["label"] - sample_pd["prediction"]
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x="prediction", y="residual", data=sample_pd, alpha=0.6)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel("Predicted Temperature (in Celsius)")
        plt.ylabel("Residual (in Celsius)")
        plt.title(f"Residuals vs Predictions - {model_name}")
        plt.tight_layout()
        plt.savefig(residual_scatter_path)
        plt.close()

        print(f"Plots saved for {model_name}")

    except Exception as e:
        print(f"Failed for {model_name}: {e}")
        traceback.print_exc()

spark.stop()
print(f"\nAll plots saved in {PLOT_PATH}")