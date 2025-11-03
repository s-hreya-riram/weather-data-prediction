from pyspark.sql import SparkSession
from pyspark.ml.regression import (
    LinearRegressionModel,
    DecisionTreeRegressionModel,
    GBTRegressionModel,
    RandomForestRegressionModel
)
import sys
import os
import traceback

GCS_PHASE2_OUTPUT_PATH = "gs://dsa-5208-weather/processed/phase2_output.parquet"
GCS_MODELS_PATH = "gs://dsa-5208-weather/processed/phase3_output/models"

# using the numeric columns from Phase 2 to mapped the scaled numeric features
NUMERIC_COLS = [
    "WND_Direction_Angle_imputed", 
    "WND_Speed_Rate_imputed", 
    "DEW_Dew_Point_Temperature_imputed", 
    "VIS_Distance_Dimension_imputed",
    "LATITUDE", 
    "LONGITUDE", 
    "ELEVATION"
]

MODEL_PATHS = {
    "Linear Regression": f"{GCS_MODELS_PATH}/linear_regression_latest",
    "Decision Tree": f"{GCS_MODELS_PATH}/decision_tree_latest",
    "GBT": f"{GCS_MODELS_PATH}/gbt_latest",
    "Random Forest": f"{GCS_MODELS_PATH}/rf_latest",
    "GBT with hyperparameter tuning": f"{GCS_MODELS_PATH}/gbt with hyperparameter tuning_latest",
    "Random Forest with hyperparameter tuning": f"{GCS_MODELS_PATH}/rf with hyperparameter tuning_latest"
}

# retrieve the numeric feature names from the feature indices
def get_readable_feature_name(index, feature_names=None):
    if not feature_names or index >= len(feature_names):
        return f"Feature {index}"
    
    name = feature_names[index]
    
    if name.startswith("scaled_numerical_features_"):
        try:
            scaled_idx = int(name.split("_")[-1])
            if 0 <= scaled_idx < len(NUMERIC_COLS):
                return f"Scaled {NUMERIC_COLS[scaled_idx]}"
        except (ValueError, IndexError):
            pass
    
    return name


# get the feature names from the output of Phase 2
def get_feature_names_from_parquet(spark, parquet_path):
    try:
        print(f"Reading features from {parquet_path}")
        df = spark.read.parquet(parquet_path)
        
        feature_metadata = df.schema["features"].metadata.get("ml_attr")

        names = []
        if feature_metadata and "attrs" in feature_metadata:
            for attr_type in feature_metadata["attrs"].values():
                for attr in attr_type:
                    names.append(attr["name"])
            return names
            
    except Exception as e:
        print(f"Couldn't load feature names: {e}\n")
        traceback.print_exc()
        return None


def show_top_features(importances, feature_names):
    imp_list = [(i, importances[i]) for i in range(len(importances)) if importances[i] > 0]
    imp_list.sort(key=lambda x: x[1], reverse=True)
    
    total = sum(imp for _, imp in imp_list)
    
    print("Top 5 features:")
    for rank, (idx, imp) in enumerate(imp_list[:5], 1):
        name = get_readable_feature_name(idx, feature_names)
        pct = (imp / total * 100) if total > 0 else 0
        print(f"  {rank}. {name}: {pct:.1f}%")


def show_linear_regression(model, model_name, feature_names=None):
    print(f"\n{model_name}")  
    print(f"Intercept: {model.intercept:.4f}")
    
    coeffs = model.coefficients.toArray()
    coeff_list = [(i, coeffs[i]) for i in range(len(coeffs))]
    coeff_list.sort(key=lambda x: abs(x[1]), reverse=True)
    
    print("Top 5 coefficients:")
    for rank, (idx, coef) in enumerate(coeff_list[:5], 1):
        name = get_readable_feature_name(idx, feature_names)
        print(f"  {rank}. {name}: {coef:+.4f}")


def show_decision_tree(model, model_name, feature_names=None):
    print(f"\n{model_name}")
    print(f"Depth: {model.depth}")
    print(f"Nodes: {model.numNodes}")
    
    show_top_features(model.featureImportances, feature_names)


def show_gbt(model, model_name, feature_names=None):
    print(f"\n{model_name}")
    print(f"Iterations: {model.getMaxIter()}")
    print(f"Max depth: {model.getMaxDepth()}")
    
    show_top_features(model.featureImportances, feature_names)


def show_rf(model, model_name, feature_names=None):
    print(f"\n{model_name}")
    print(f"Trees: {model.getNumTrees}")
    print(f"Max depth: {model.getMaxDepth()}")
    
    show_top_features(model.featureImportances, feature_names)

try:
    gcp_creds = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")
    spark = (
        SparkSession.builder
        .appName("Model Inspector")
        .config("spark.driver.extraJavaOptions", "-Djavax.security.auth.useSubjectCredsOnly=false")
        .config("spark.executor.extraJavaOptions", "-Djavax.security.auth.useSubjectCredsOnly=false")
        .config("spark.hadoop.fs.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")
        .config("spark.hadoop.fs.gs.auth.service.account.enable", "true")
        .config("spark.hadoop.google.cloud.auth.service.account.json.keyfile", gcp_creds)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR") # to just see model info w/o info and warn logs
    feature_names = get_feature_names_from_parquet(spark, GCS_PHASE2_OUTPUT_PATH)

    results = []
    
    for name, path in MODEL_PATHS.items():
        try:
            if name == "Linear Regression":
                model = LinearRegressionModel.load(path)
                show_linear_regression(model, name, feature_names)
            elif name == "Decision Tree":
                model = DecisionTreeRegressionModel.load(path)
                show_decision_tree(model, name, feature_names)
            elif name == "GBT":
                model = GBTRegressionModel.load(path)
                show_gbt(model, name, feature_names)
            elif name == "Random Forest":
                model = RandomForestRegressionModel.load(path)
                show_rf(model, name, feature_names)
            elif name == "GBT with hyperparameter tuning":
                model = GBTRegressionModel.load(path)
                show_gbt(model, name, feature_names)
            elif name == "Random Forest with hyperparameter tuning":
                model = RandomForestRegressionModel.load(path)
                show_rf(model, name, feature_names)

            results.append((name, "succeeded"))
            
        except Exception as e:
            results.append((name, "failed"))
            print(f"Encountered exception: {e}")
            traceback.print_exc()


except Exception as e:
    print("Script failed")
    traceback.print_exc()

finally:
    if 'spark' in locals():
        spark.stop()

"""
Output is as follows (added # before the model name for readability below) :

# Linear Regression  

Intercept: 85.3002  
Top 5 coefficients: 

WND_Type_Code_oneHotEncoded_N: +89.5894 
Scaled LATITUDE: +69.5041 
Scaled DEW_Dew_Point_Temperature_imputed: +48.1751 
Scaled WND_Direction_Angle_imputed: +32.5484 
Scaled WND_Speed_Rate_imputed: +20.5895 

# Decision Tree  

Depth: 10  
Nodes: 2047  

Top 5 features: 

WND_Type_Code_oneHotEncoded_N: 68.9% 
WND_Type_Code_oneHotEncoded_V: 14.0% 
Month: 10.2% 
WND_Type_Code_oneHotEncoded_H: 2.1% 
WND_Type_Code_oneHotEncoded_R: 1.9% 

# GBT  

Iterations: 10  
Max depth: 5  

Top 5 features: 

WND_Type_Code_oneHotEncoded_N: 43.4% 
WND_Type_Code_oneHotEncoded_V: 21.9% 
Month: 10.4% 
WND_Type_Code_oneHotEncoded_R: 8.1% 
WND_Type_Code_oneHotEncoded_H: 6.4% 

# Random Forest  

Trees: 10  
Max depth: 5  

Top 5 features: 

WND_Type_Code_oneHotEncoded_N: 56.9% 
WND_Type_Code_oneHotEncoded_V: 24.0% 
Month: 13.8% 
WND_Type_Code_oneHotEncoded_R: 2.6% 
WND_Type_Code_oneHotEncoded_C: 1.2% 

# GBT with hyperparameter tuning  

Iterations: 30  
Max depth: 10  

Top 5 features: 

WND_Type_Code_oneHotEncoded_N: 41.4% 
WND_Type_Code_oneHotEncoded_V: 15.2% 
Month: 12.7% 
WND_Type_Code_oneHotEncoded_R: 10.5% 
HourOfDay: 8.0% 

# Random Forest with hyperparameter tuning  

Trees: 30  
Max depth: 10  

Top 5 features: 

WND_Type_Code_oneHotEncoded_N: 53.3% 
WND_Type_Code_oneHotEncoded_V: 23.5% 
Month: 13.4% 
WND_Type_Code_oneHotEncoded_R: 3.7% 
WND_Type_Code_oneHotEncoded_H: 1.7% 
 
"""