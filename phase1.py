import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import Imputer
from pyspark.sql.functions import col, when, lit, isnull
from pyspark.sql.types import DoubleType

# Breaking the remaining steps into three phases
# Phase 1 - imputation and feature engineering, Phase 2 - encoding, scaling and vector assembly, Phase 3 - modeling 
spark = SparkSession.builder.appName("Phase1").getOrCreate()

# Define GCS paths (UPDATE THESE WITH YOUR ACTUAL BUCKET NAME)
GCS_INPUT_PATH = "gs://dsa-5208-weather/processed/final_clean_data.parquet"
GCS_PHASE1_OUTPUT_PATH = "gs://dsa-5208-weather/processed/phase1_output.parquet"

print(f"Reading data from: {GCS_INPUT_PATH}")
df = spark.read.parquet(GCS_INPUT_PATH)
print(f"Read {df.count():,} rows from GCS")

# Check data marked as invalid/missing for any of the critical columns
# List of all columns and their specific invalid/placeholder values
COLUMNS_TO_CHECK = [
    ("LATITUDE", "+99999"), # non null
    ("LONGITUDE", "+999999"), # non null
    ("ELEVATION", "+9999"), # non null
    ("WND_Direction_Angle", "999"), #imputation
    ("WND_Type_Code", "9"), #imputation
    ("WND_Speed_Rate", "9999"), #imputation
    ("CIG_Ceiling_Height", "99999"), #filtered
    ("CIG_Ceiling_Determination", "9"), #filtered
    ("VIS_Distance_Dimension", "999999"), #imputation
    ("VIS_Variability_Code", "9"), #filtering
    ("TMP_Air_Temperature", "+9999"), # non null - target variable
    ("DEW_Dew_Point_Temperature", "+9999"), #imputation
    ("SLP_Sea_Level_Pressure", "99999") #filtered
]

MISSING_PERCENTAGES_BY_COLUMN = {}

total_count = df.count()
print(f"Total count:", total_count)

# Replace invalid placeholder values with nulls for easier processing
for column_name, invalid_value in COLUMNS_TO_CHECK:
    # Use col(column_name) to correctly reference the column.
    df = df.withColumn(
        column_name, 
        when(col(column_name) == lit(invalid_value), lit(None)).otherwise(col(column_name))
    )
    
    # Use column_name here for reporting and filtering
    missing_count = df.filter(col(column_name).isNull()).count()
    missing_percentage = (missing_count / total_count) * 100
    MISSING_PERCENTAGES_BY_COLUMN[column_name] = missing_percentage
    print(f"Column '{column_name}': {missing_count:,} missing values ({missing_percentage:.2f}%)")

# Drop rows where the target (TMP) is missing (non-negotiable for training)
# though already dropped, adding this for sanity check
df = df.filter(F.col("TMP_Air_Temperature").isNotNull())
print(f"Filtered rows where TMP_Air_Temperature was null. Remaining: {df.count():,}")

# Drop columns identified as too sparse (>50% missingness)
COLUMNS_TO_DROP = ['CIG_Ceiling_Height', 'CIG_Ceiling_Determination', 
                   'VIS_Variability_Code', 'SLP_Sea_Level_Pressure']
df = df.drop(*COLUMNS_TO_DROP)
print(f"Dropped highly sparse columns: {COLUMNS_TO_DROP}")

print("Casting numeric columns from String to Double before imputation")
df_casted = df

NUMERIC_IMPUTE_COLS = [
    "WND_Direction_Angle", "WND_Speed_Rate", 
    "DEW_Dew_Point_Temperature", "VIS_Distance_Dimension"
]

for c in NUMERIC_IMPUTE_COLS:
    df_casted = df_casted.withColumn(c, col(c).cast(DoubleType()))

# Create output column names
output_cols = [c + "_imputed" for c in NUMERIC_IMPUTE_COLS]

# Impute numerical columns using the median
numeric_imputer = Imputer(
    inputCols=NUMERIC_IMPUTE_COLS,
    outputCols=output_cols,
    strategy="median"
).fit(df_casted)

df_imputed = numeric_imputer.transform(df_casted)
print("Median imputation complete for missing columns with numeric values.")

#Impute categorical columns with mode
CATEGORICAL_IMPUTE_COLS = ["WND_Type_Code"]
for col_name in CATEGORICAL_IMPUTE_COLS:
    mode_value = df_imputed.groupBy(col_name).count().orderBy(F.desc("count")).first()[0]
    df_imputed = df_imputed.withColumn(
        col_name + "_imputed",
        when(col(col_name).isNull(), lit(mode_value)).otherwise(col(col_name))
    )
    print(f"Imputed missing values in '{col_name}' with mode: {mode_value}")

df_final = df_imputed.withColumn("Year", F.year(F.col("DATE"))) \
                     .withColumn("Month", F.month(F.col("DATE"))) \
                     .withColumn("DayOfMonth", F.dayofmonth(F.col("DATE"))) \
                     .withColumn("DayOfWeek", F.dayofweek(F.col("DATE"))) \
                     .withColumn("HourOfDay", F.hour(F.col("DATE")))

print("Feature engineering on DATE column complete.")
df_final.printSchema()

print(f"\nWriting Phase 1 output to: {GCS_PHASE1_OUTPUT_PATH}")

# Coalescing data before writing
df_final.coalesce(200).write.parquet(
    path=GCS_PHASE1_OUTPUT_PATH,
    mode="overwrite",
    compression="snappy"
)

print(f"Phase 1 complete with {df_final.count():,} records.")
spark.stop()