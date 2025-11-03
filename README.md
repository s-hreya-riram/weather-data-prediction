# How to run the code

1. Run the temperature_prediction_clean.ipynb on Vertex AI Workbench, run all the cells - this reads the NOAA dataset and writes the processed/cleaned up data to GCS in Parquet format

2. The data written in Step 1 is then processed in phases:
    - Phase 1: The data from GCS is further cleaned, imputed, feature engineered (added a date based attributes based on the year column) and the final data is written again to GCS in phase1.py
    - Phase 2: The data from Phase 1 is scaled (using StandardScaler) and one hot encoded before writing it again to GCS in phase2.py
    - Phase 3: Multiple models (linear regression, Decision Tree, GBT, RF, GBT w/ hyperparameters, RF with hyperparameters) are trained on the data from Phase 2 and their models are written to GCS in phase3.py

    Each of the three phases were executed on Google Cloud using Apache Spark on a Dataproc cluster comprising 1 master node, 2 worker nodes and 2 preemptible secondary nodes with each of the nodes being of type n4-standard-4 (4 vCPUs, 16 GB Memory). Two preemptible nodes were included to reduce cost, accepting potential task retries due to node preemption.

3. Hyperparameters chosen during Phase 3 are derived from the models in get_hyperparams.py.

This script was simply run using `spark-submit --jars libs/gcs-connector-hadoop3-2.2.9-shaded.jar,libs/google-api-client-1.35.2.jar,libs/google-http-client-1.42.3.jar,libs/google-http-client-jackson2-1.42.3.jar,libs/google-oauth-client-1.34.1.jar get_hyperparams.py`

4. Plots for R2, RMSE along with feature importance are created using plotting.py and plots for predicted-actual curves for all the different models are created using prediction_plots.py

Run plotting.py using `spark-submit --jars libs/gcs-connector-hadoop3-2.2.9-shaded.jar,libs/google-api-client-1.35.2.jar,libs/google-http-client-1.42.3.jar,libs/google-http-client-jackson2-1.42.3.jar,libs/google-oauth-client-1.34.1.jar plotting.py`

Run prediction_plots.py on the same cluster referred to in Step 2.


# Folder structure

```
models/
|__ linear_regression_latest                    # Linear regression model
|__ decision_tree_latest                        # Decision tree model
|__ gbt_latest                                  # GBT model
|__ rf_latest                                   # RF model
|__ gbt with hyperparameter tuning_latest       # GBT model trained using hyperparameter tuning
|__ rf with hyperparameter tuning_latest        # RF model trained using hyperparameter tuning
src/
|__ jupyter_notebook/
    temperature_prediction_clean.ipynb          # Jupyter notebook to execute preliminary processing
|__ phase_scripts
    phase1.py                                   # Python script to run further preprocessing, imputation and feature engineering
    phase2.py                                   # Python script to run scaling, one-hot encoding, vector assembly
    phase3.py                                   # Python script to train, save and evaluate models
    get_hyperparams.py                          # Python script to get models from Phase 3 and retrieve the chosen hyperparams
|__ plotting
    plotting.py                                 # Python script to plot RMSE/R2 along with feature importance
    prediction_plots.py                         # Python script to plot the predicted vs actual values using a sample of test 
                                                # data from Phase 2 and the models saved in Phase 3
README.md
Report.pdf
report.tex
.gitignore
```
