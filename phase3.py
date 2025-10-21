from pyspark.sql import SparkSession
from pyspark.ml.regression import LinearRegression, GBTRegressor, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.util import MLWritable

spark = SparkSession.builder.appName("Phase3").getOrCreate()

GCS_PHASE2_OUTPUT_PATH = "gs://dsa-5208-weather/processed/phase2_output.parquet"
GCS_PHASE3_OUTPUT_PATH = "gs://dsa-5208-weather/processed/phase3_output/models/"

print(f"Reading model-ready data from: {GCS_PHASE2_OUTPUT_PATH}")
df = spark.read.parquet(GCS_PHASE2_OUTPUT_PATH)
df.cache() 
print(f"Total rows for training/testing: {df.count():,}")

# Splitting the data into 80% training and 20% testing sets
# Skipping cross validation for now as it could be very time & resource consuming
(trainingData, testData) = df.randomSplit([0.8, 0.2], seed=42)

print(f"Training set size: {trainingData.count():,}")
print(f"Test set size: {testData.count():,}")

# Trying out 3 models - Linear Regression, XG Boost, Random Forests - all with 5 fold CV
# Model 1: Linear Regression
crossval = CrossValidator(
    estimator=LinearRegression(featuresCol="features", labelCol="label"),
    estimatorParamMaps=ParamGridBuilder().build(),
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
print("Linear regression training in progress")
lr_model = crossval.fit(trainingData).bestModel
print("Linear Regression training complete")

# Model 2: Gradient Boosted Trees
gbt = GBTRegressor(featuresCol="features", labelCol="label", seed=42)
paramGrid = (
    ParamGridBuilder()
    .addGrid(gbt.maxIter, [50, 100])
    .addGrid(gbt.maxDepth, [5, 10])
    .build()
)
crossval = CrossValidator(
    estimator=gbt,
    estimatorParamMaps=paramGrid,
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
print("GBT training in progress")
gbt_model = crossval.fit(trainingData).bestModel
print("GBT training complete")

# Model 3: Random Forest Regressor
rf = RandomForestRegressor(featuresCol="features", labelCol="label", seed=42)
paramGrid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [50, 100])
    .addGrid(rf.maxDepth, [5, 10])
    .build()
)
crossval = CrossValidator(
    estimator=rf,
    estimatorParamMaps=paramGrid,
    evaluator=RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse"),
    numFolds=5
)
print("Starting Random Forest training with hyperparameter tuning")
rf_model = crossval.fit(trainingData).bestModel
print("Random Forest training complete")

# tracking both r2 and rmse for different models
evaluator_r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")
evaluator_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")

results = {}

# Helper function to evaluate and save results
def evaluate_and_save(model: MLWritable, name: str):
    """Evaluates model and saves it if R2 meets the threshold."""
    predictions = model.transform(testData)
    r2 = evaluator_r2.evaluate(predictions)
    rmse = evaluator_rmse.evaluate(predictions)
    
    results[name] = {"R2": r2, "RMSE": rmse}
    print(f"\n--- {name} Results ---")
    print(f"R-squared (R2): {r2:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

    MIN_R2 = 0.5
    if r2 >= MIN_R2:
        try:
            # Save the model to GCS
            save_path = f"{GCS_PHASE3_OUTPUT_PATH}{name.lower().replace(' ', '_')}_final"
            model.write().overwrite().save(save_path)
            print(f"Model saved successfully to {save_path}")
        except Exception as e:
            print(f" Error saving {name} model: {e}")
    else:
        print(f"Model of {name}'s R2 ({r2:.4f}) did not meet threshold of {MIN_R2}. Skipping save.")

# Run evaluation and save for all models
evaluate_and_save(gbt_model, "GBT_Regressor")
evaluate_and_save(rf_model, "Random_Forest")
evaluate_and_save(lr_model, "Linear_Regression")


# printing summary of all results
for name, metrics in results.items():
    print(f"{name}: R2={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}")

spark.stop()