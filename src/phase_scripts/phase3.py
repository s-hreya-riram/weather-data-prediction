from pyspark.sql import SparkSession
from pyspark.ml.regression import LinearRegression, GBTRegressor, RandomForestRegressor, DecisionTreeRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.util import MLWritable
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("Phase3").getOrCreate()

GCS_PHASE2_INPUT_PATH = "gs://dsa-5208-weather/processed/phase2_output.parquet"
GCS_PHASE3_OUTPUT_PATH = "gs://dsa-5208-weather/processed/phase3_output/models/"

print(f"Reading model-ready data from: {GCS_PHASE2_INPUT_PATH}")
df = spark.read.parquet(GCS_PHASE2_INPUT_PATH)
df.cache() 
print(f"Total rows for training/testing: {df.count():,}")

(trainingData, testData) = df.randomSplit([0.7, 0.3], seed=42)

print(f"Training set size: {trainingData.count():,}")
print(f"Test set size: {testData.count():,}")

def save_model(model: MLWritable, name: str):
    """
    Saves the trained model unconditionally to GCS
    """
    try:
        save_path = f"{GCS_PHASE3_OUTPUT_PATH}{name.lower()}_latest" 
        model.write().overwrite().save(save_path)
        print(f"{name} model saved successfully to the path: {save_path}")
    except Exception as e:
        print(f" Error saving {name} model: {e}")

evaluator_r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")
evaluator_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
results = {}

def evaluate_model(model: MLWritable, name: str):
    """
    Evaluates the model and prints metrics.
    """
    global results
    predictions = model.transform(testData)
    r2 = evaluator_r2.evaluate(predictions)
    rmse = evaluator_rmse.evaluate(predictions)
    
    results[name] = {"R2": r2, "RMSE": rmse}
    print(f"Results of the model: {name}")
    print(f"R-squared: {r2:.4f} | RMSE: {rmse:.2f}")


# Model 1: Linear Regression (Baseline)
print("Started linear regression model training...")
lr_crossval = CrossValidator(
    estimator=LinearRegression(featuresCol="features", labelCol="label"),
    estimatorParamMaps=ParamGridBuilder().build(), 
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
lr_model = lr_crossval.fit(trainingData).bestModel
print("Linear regression training complete")

save_model(lr_model, "linear_regression") 
evaluate_model(lr_model, "linear_regression") 


# Model 2: Decision tree w/o hyperparameter tuning
print("Started decision tree model training...")
dt = DecisionTreeRegressor(featuresCol="features", labelCol="label", seed=42)
paramGrid_dt = (
    ParamGridBuilder()
    .addGrid(dt.maxDepth, [10]) 
    .build()
)
dt_crossval = CrossValidator(
    estimator=dt,
    estimatorParamMaps=paramGrid_dt,
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
dt_model = dt_crossval.fit(trainingData).bestModel
print("Decision tree training complete")

save_model(dt_model, "decision_tree")
evaluate_model(dt_model, "decision_tree")


# Model 3: GBT w/o hyperparameter tuning
print("Started GBT model training...")
gbt = GBTRegressor(featuresCol="features", labelCol="label", seed=42)
paramGrid_gbt = (
    ParamGridBuilder()
    .addGrid(gbt.maxIter, [10])
    .addGrid(gbt.maxDepth, [5])
    .build()
)
gbt_crossval = CrossValidator(
    estimator=gbt,
    estimatorParamMaps=paramGrid_gbt,
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
gbt_model = gbt_crossval.fit(trainingData).bestModel
print("GBT training complete")

save_model(gbt_model, "GBT")
evaluate_model(gbt_model, "GBT")


# Model 4: Random Forest w/o hyperparameter tuning
print("Started Random Forest model training...")
rf = RandomForestRegressor(featuresCol="features", labelCol="label", seed=42)
paramGrid_rf = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [10])
    .addGrid(rf.maxDepth, [5])
    .build()
)
rf_crossval = CrossValidator(
    estimator=rf,
    estimatorParamMaps=paramGrid_rf,
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
rf_model = rf_crossval.fit(trainingData).bestModel
print("Random Forest training complete")

save_model(rf_model, "RF")
evaluate_model(rf_model, "RF")


# Model 5: GBT with hyperparameter tuning
print("Started GBT model training (with hyperparameter tuning)...")
gbt_max = GBTRegressor(featuresCol="features", labelCol="label", seed=42)
paramGrid_gbt_max = (
    ParamGridBuilder()
    .addGrid(gbt_max.maxIter, [15, 30]) # choosing moderate values for a reasonable runtime
    .addGrid(gbt_max.maxDepth, [8,10]) # reasonable for 17 features (only five OHE cols as one is reference)
    .build()
)
gbt_crossval_max = CrossValidator(
    estimator=gbt_max,
    estimatorParamMaps=paramGrid_gbt_max,
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
gbt_model_max = gbt_crossval_max.fit(trainingData).bestModel
print("GBT (with hyperparameter tuning) training complete")

save_model(gbt_model_max, "GBT with hyperparameter tuning")
evaluate_model(gbt_model_max, "GBT with hyperparameter tuning")


# Model 6: Random Forest with hyperparameter tuning
print("Started Random Forest model training (with hyperparameter tuning)...")
rf_max = RandomForestRegressor(featuresCol="features", labelCol="label", seed=42)
paramGrid_rf_max = (
    ParamGridBuilder()
    .addGrid(rf_max.numTrees, [15, 30]) # choosing moderate values for a reasonable runtime
    .addGrid(rf_max.maxDepth, [8, 10]) # reasonable for 17 features (only five OHE cols as one is reference)
    .build()
)
rf_crossval_max = CrossValidator(
    estimator=rf_max,
    estimatorParamMaps=paramGrid_rf_max,
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
rf_model_max = rf_crossval_max.fit(trainingData).bestModel
print("Random Forest (with hyperparameter tuning) training complete")

save_model(rf_model_max, "RF with hyperparameter tuning")
evaluate_model(rf_model_max, "RF with hyperparameter tuning")

print("\n Summary of all models:")
for name, metrics in results.items():
    print(f"{name}: R2={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.2f}")

spark.stop()
