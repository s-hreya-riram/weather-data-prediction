import sys
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder, StandardScaler
from pyspark.sql.functions import col
from pyspark.sql.types import DoubleType

spark = SparkSession.builder.appName("Phase2_Encoding_Assembly").getOrCreate()

GCS_PHASE1_OUTPUT_PATH = "gs://dsa-5208-weather/processed/phase1_output.parquet"
GCS_PHASE2_OUTPUT_PATH = "gs://dsa-5208-weather/processed/phase2_output.parquet"

print(f"Reading data from Phase 1 output: {GCS_PHASE1_OUTPUT_PATH}")
df = spark.read.parquet(GCS_PHASE1_OUTPUT_PATH)
df.cache()

CATEGORICAL_COL = "WND_Type_Code"
INDEXED_COL = CATEGORICAL_COL + "_index"
OHE_COL = CATEGORICAL_COL + "_oneHotEncoded"

indexer = StringIndexer(
    inputCol=CATEGORICAL_COL, 
    outputCol=INDEXED_COL, 
    handleInvalid="keep" #nulls/invalids have already been taken care of in Phase 1 so this doesn't matter
)
df = indexer.fit(df).transform(df)

# OneHotEncoder: Converts the index column to a one-hot vector
oneHotEncoder = OneHotEncoder(
    inputCol=INDEXED_COL, 
    outputCol=OHE_COL
)
df = oneHotEncoder.fit(df).transform(df)
print(f"Encoded categorical feature: {CATEGORICAL_COL}")

# date attributes and one hot encoded attributes do not need to be scaled
COLUMNS_NOT_TO_BE_SCALED = [
    "Year",
    "Month", 
    "DayOfMonth", 
    "DayOfWeek", 
    "HourOfDay",
    "WND_Type_Code_oneHotEncoded"
]

NUMERIC_COLS = [
    "WND_Direction_Angle_imputed", "WND_Speed_Rate_imputed", 
    "DEW_Dew_Point_Temperature_imputed", "VIS_Distance_Dimension_imputed",
    "LATITUDE", "LONGITUDE", "ELEVATION"
]
LABEL_COL = ["TMP_Air_Temperature"]

for c in NUMERIC_COLS + LABEL_COL:
    df = df.withColumn(c, col(c).cast(DoubleType()))

# Scale the continuous numerical features (excluding date attributes and one hot encoded attributes)
temp_assembler = VectorAssembler(
    inputCols=NUMERIC_COLS, 
    outputCol="numerical_features_temp"
)
df = temp_assembler.transform(df)

scaler = StandardScaler(
    inputCol="numerical_features_temp",
    outputCol="scaled_numerical_features",
    withStd=True, withMean=True
)
scaler_model = scaler.fit(df)
df = scaler_model.transform(df)

# Final vector assembling before writing to GCS
FINAL_FEATURE_COLS = COLUMNS_NOT_TO_BE_SCALED + ["scaled_numerical_features"]
assembler = VectorAssembler(
    inputCols=FINAL_FEATURE_COLS, 
    outputCol="features"
)
df_model_ready = assembler.transform(df).withColumnRenamed("TMP_Air_Temperature", "label")
print("Vector Assembly complete. Final DataFrame is ready for training.")

print("\nWriting Phase 2 output.")
df_model_ready.coalesce(200).write.parquet(
    path=GCS_PHASE2_OUTPUT_PATH,
    mode="overwrite",
    compression="snappy"
)

print("Phase 2 is complete.")
spark.stop()