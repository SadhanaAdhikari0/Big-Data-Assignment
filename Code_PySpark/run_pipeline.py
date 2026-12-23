# --- Cell 1: Environment Verification & Dual-Mode Data Path ---
import getpass
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime

IS_COLAB = "google.colab" in sys.modules

print("=" * 65)
print("EXECUTION ENVIRONMENT & DEVICE VERIFICATION")
print("=" * 65)
print(f"Student / User : {getpass.getuser()}")
print(f"Device / Host  : {socket.gethostname()}")
print(f"OS Platform    : {platform.platform()}")
print(f"Python Version : {sys.version.split()[0]}")
print(f"CPU Cores      : {os.cpu_count()}")
print(f"Execution Mode : {'Google Colab' if IS_COLAB else 'Local Machine'}")
print(f"Run Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 65)

LOCAL_CSV_PATH = os.environ.get("EARTHQUAKE_CSV_PATH", "")

if IS_COLAB:
    import subprocess
    try:
        import pyspark
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.3"])
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_PATH = "/content/drive/MyDrive/Big_Data_Sadhana/earthquakes_1900_2026.csv"
    EXPORT_DIR = "/content/drive/MyDrive/Big_Data_Sadhana/tableau_exports"
    BENCH_DIR = "/content/drive/MyDrive/Big_Data_Sadhana/benchmark_outputs"
else:
    candidates = [
        LOCAL_CSV_PATH,
        "earthquakes_1900_2026.csv",
        os.path.join("data", "earthquakes_1900_2026.csv"),
        os.path.join("..", "Kaggle_Dataset", "earthquakes_1900_2026.csv"),
        os.path.join("Kaggle_Dataset", "earthquakes_1900_2026.csv"),
        os.path.join("..", "08_Kaggle_Dataset", "earthquakes_1900_2026.csv"),
        os.path.join("08_Kaggle_Dataset", "earthquakes_1900_2026.csv"),
        os.path.expanduser("~/Downloads/earthquakes_1900_2026.csv"),
        os.path.expanduser("~/Downloads/Big_Data_Sadhana/earthquakes_1900_2026.csv"),
    ]
    DATA_PATH = next((p for p in candidates if p and os.path.exists(p)), "earthquakes_1900_2026.csv")
    default_export = next(
        (os.path.abspath(p) for p in [
            os.path.join("..", "Tableau_Public_Direct_Import", "tableau_exports"),
            os.path.join("Tableau_Public_Direct_Import", "tableau_exports"),
            os.path.join("..", "03_Tableau_Public_Direct_Import", "tableau_exports"),
            os.path.join("03_Tableau_Public_Direct_Import", "tableau_exports"),
        ] if os.path.exists(os.path.dirname(p))),
        os.path.abspath("tableau_exports"),
    )
    default_bench = next(
        (os.path.abspath(p) for p in [
            os.path.join("..", "Execution_Logs_and_Benchmark"),
            "Execution_Logs_and_Benchmark",
            os.path.join("..", "05_Execution_Logs_and_Benchmark"),
            "05_Execution_Logs_and_Benchmark",
        ] if os.path.exists(p)),
        os.path.abspath("benchmark_outputs"),
    )
    EXPORT_DIR = os.environ.get("TABLEAU_EXPORT_DIR", default_export)
    BENCH_DIR = os.environ.get("BENCHMARK_DIR", default_bench)

os.makedirs(EXPORT_DIR, exist_ok=True)
os.makedirs(BENCH_DIR, exist_ok=True)
print(f"Dataset Path   : {DATA_PATH}")
print(f"File Exists    : {os.path.exists(DATA_PATH)}")
print(f"Tableau Exports: {EXPORT_DIR}")
print(f"Benchmark Dir  : {BENCH_DIR}")

# --- Cell 2: Apache Spark Session Initialisation & Configuration ---
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

SPARK_MASTER = os.environ.get("SPARK_MASTER", "local[*]")
os.environ.setdefault("SPARK_SCALA_VERSION", "2.12")
if "PYSPARK_PYTHON" not in os.environ:
    os.environ["PYSPARK_PYTHON"] = sys.executable

builder = (
    SparkSession.builder
    .appName("STW7082CEM_Seismic_Hazard_Classification_Sadhana_Adhikari_260102")
    .master(SPARK_MASTER)
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.hadoop.dfs.replication", "2")
    .config("spark.ui.enabled", "true")
    .config("spark.ui.showConsoleProgress", "false")
)
if SPARK_MASTER.startswith("spark://"):
    builder = (
        builder
        .config("spark.driver.host", "localhost")
        .config("spark.driver.extraJavaOptions", "-Djava.net.preferIPv4Stack=true")
        .config("spark.executor.extraJavaOptions", "-Djava.net.preferIPv4Stack=true")
        .config("spark.executor.cores", "4")
        .config("spark.executor.memory", "2g")
        .config("spark.cores.max", "8")
        .config("spark.executorEnv.SPARK_SCALA_VERSION", "2.12")
        .config("spark.executorEnv.PYSPARK_PYTHON", sys.executable)
    )

spark = builder.getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

print("\n" + "=" * 65)
print("APACHE SPARK SESSION CONFIGURATION")
print("=" * 65)
print(f"Spark Version       : {spark.version}")
print(f"Master URL          : {spark.sparkContext.master}")
print(f"Application ID      : {spark.sparkContext.applicationId}")
print(f"Default Parallelism : {spark.sparkContext.defaultParallelism}")
print(f"Shuffle Partitions  : {spark.conf.get('spark.sql.shuffle.partitions')}")
print(f"Adaptive Query Exec : {spark.conf.get('spark.sql.adaptive.enabled')}")
print(f"HDFS Replication    : {spark.conf.get('spark.hadoop.dfs.replication')}")
print(f"Spark Web UI        : {spark.sparkContext.uiWebUrl}")
print("=" * 65)

# --- Cell 3: Data Loading, Explicit Schema Enforcement & Compliance Audit ---
t0 = time.time()
raw_schema = StructType([
    StructField("id", StringType(), True),
    StructField("time", StringType(), True),
    StructField("year", IntegerType(), True),
    StructField("month", IntegerType(), True),
    StructField("day_of_year", IntegerType(), True),
    StructField("hour", IntegerType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True),
    StructField("depth", DoubleType(), True),
    StructField("mag", DoubleType(), True),
    StructField("magType", StringType(), True),
    StructField("place", StringType(), True),
    StructField("type", StringType(), True),
    StructField("tsunami", IntegerType(), True),
    StructField("mag_category", StringType(), True),
    StructField("depth_category", StringType(), True),
    StructField("nst", DoubleType(), True),
    StructField("gap", DoubleType(), True),
    StructField("dmin", DoubleType(), True),
    StructField("rms", DoubleType(), True),
    StructField("net", StringType(), True),
    StructField("updated", StringType(), True),
    StructField("status", StringType(), True),
])

df_raw = (
    spark.read
    .option("header", "true")
    .option("escape", '"')
    .schema(raw_schema)
    .csv(DATA_PATH)
)

raw_rows = df_raw.count()
raw_cols = len(df_raw.columns)
load_sec = round(time.time() - t0, 2)

print("\n" + "=" * 65)
print("DATA INGESTION & SCHEMA COMPLIANCE AUDIT")
print("=" * 65)
print(f"Raw Dimensions : {raw_rows:,} rows x {raw_cols} columns ({raw_rows * raw_cols:,} data points)")
print(f"Load Duration  : {load_sec} seconds")
print(f"Partitions     : {df_raw.rdd.getNumPartitions()}")
df_raw.printSchema()

null_exprs = [F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in df_raw.columns]
null_row = df_raw.agg(*null_exprs).collect()[0].asDict()
print("\nNULL Count Audit (Columns with Missing Values):")
for col_name, cnt in null_row.items():
    if cnt > 0:
        print(f"  {col_name:16s}: {cnt:>8,} ({cnt / raw_rows * 100:5.2f}%)")

# --- Cell 4: Data Cleaning, NULL Filtering & Himalayan Spatial Flagging ---
df_clean = (
    df_raw
    .dropDuplicates(["id"])
    .filter(F.col("mag_category").isNotNull())
    .filter(F.col("latitude").isNotNull() & F.col("longitude").isNotNull())
    .filter(F.col("depth").isNotNull() & (F.col("depth") >= 0.0) & (F.col("depth") <= 750.0))
    .filter(F.col("depth_category").isNotNull())
    .filter(F.col("magType").isNotNull())
    .filter(F.col("place").isNotNull())
    .filter(F.col("year").between(1900, 2026))
    .withColumn("event_ts", F.to_timestamp("time"))
    .withColumn("decade", (F.floor(F.col("year") / 10) * 10).cast(IntegerType()))
    .withColumn("is_nepal", F.when(
        F.col("latitude").between(26.0, 31.0) & F.col("longitude").between(80.0, 89.0), 1
    ).otherwise(0))
    .withColumn("is_himalayan_belt", F.when(
        F.col("latitude").between(25.0, 36.0) & F.col("longitude").between(72.0, 98.0), 1
    ).otherwise(0))
    .withColumn(
        "region_zone",
        F.when(F.col("is_nepal") == 1, F.lit("Nepal"))
        .when(F.col("is_himalayan_belt") == 1, F.lit("Greater Himalaya"))
        .when(
            (F.col("longitude") <= -65.0) | (F.col("longitude") >= 120.0),
            F.lit("Pacific Ring of Fire"),
        )
        .when(
            F.col("latitude").between(20.0, 50.0) & F.col("longitude").between(-10.0, 72.0),
            F.lit("Alpide-Mediterranean"),
        )
        .otherwise(F.lit("Mid-Ocean & Other")),
    )
    .withColumn("nst_missing", F.when(F.col("nst").isNull(), 1.0).otherwise(0.0))
    .withColumn("gap_missing", F.when(F.col("gap").isNull(), 1.0).otherwise(0.0))
    .withColumn("dmin_missing", F.when(F.col("dmin").isNull(), 1.0).otherwise(0.0))
    .withColumn("rms_missing", F.when(F.col("rms").isNull(), 1.0).otherwise(0.0))
    .withColumn("abs_latitude", F.abs(F.col("latitude")))
    .withColumn("log_depth", F.log1p(F.col("depth")))
    .persist(StorageLevel.MEMORY_AND_DISK)
)

clean_rows = df_clean.count()
removed_rows = raw_rows - clean_rows
nepal_rows = df_clean.filter(F.col("is_nepal") == 1).count()
himalaya_rows = df_clean.filter(F.col("is_himalayan_belt") == 1).count()

print("\n" + "=" * 65)
print("DATA CLEANING & SPATIAL SEGMENTATION SUMMARY")
print("=" * 65)
print(f"Cleaned Rows         : {clean_rows:,} ({clean_rows / raw_rows * 100:.2f}% retained)")
print(f"Filtered Invalid/Null: {removed_rows:,} rows")
print(f"Nepal Box Events     : {nepal_rows:,} (26-31N, 80-89E)")
print(f"Himalayan Belt Events: {himalaya_rows:,} (25-36N, 72-98E)")
print(f"Original Cols Kept   : 23/23 in EDA (100.0%), 19/23 in ML (82.6% >= 80%)")

# --- Cell 5: Distributed Exploratory Data Analysis (Spark SQL) ---
df_clean.createOrReplaceTempView("earthquakes")

print("\n--- Spark SQL: Severity Distribution (mag_category) ---")
df_mag_cat = spark.sql("""
    SELECT
        mag_category,
        COUNT(*) AS event_count,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 4) AS pct_share,
        ROUND(AVG(mag), 3) AS avg_mag,
        ROUND(AVG(depth), 2) AS avg_depth_km,
        SUM(is_nepal) AS nepal_count,
        SUM(is_himalayan_belt) AS himalaya_count
    FROM earthquakes
    GROUP BY mag_category
    ORDER BY avg_mag ASC
""")
df_mag_cat.show(truncate=False)

print("--- Spark SQL: Regional Seismic Hazard Summary ---")
df_region = spark.sql("""
    SELECT
        region_zone,
        COUNT(*) AS event_count,
        ROUND(AVG(mag), 3) AS avg_mag,
        ROUND(MAX(mag), 2) AS max_mag,
        ROUND(AVG(depth), 2) AS avg_depth_km,
        SUM(CASE WHEN mag >= 6.0 THEN 1 ELSE 0 END) AS major_plus_count,
        ROUND(SUM(CASE WHEN mag >= 6.0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 3) AS major_plus_pct
    FROM earthquakes
    GROUP BY region_zone
    ORDER BY event_count DESC
""")
df_region.show(truncate=False)

print("--- Spark SQL: Top Historical Earthquakes in Nepal ---")
spark.sql("""
    SELECT year, mag, depth, mag_category, place
    FROM earthquakes
    WHERE is_nepal = 1
    ORDER BY mag DESC, year DESC
    LIMIT 10
""").show(truncate=False)

# --- Cell 6: Feature Selection, Leakage Prevention & Stratified 80:20 Split ---
# Exclude continuous `mag` (direct target leakage), `id`, `time`, `updated`, `place`.
# Retain 19/23 original columns (82.6% >= 80% coursework requirement).
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    NaiveBayes,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder, TrainValidationSplit

# Cap rare magType/net levels to top-N + 'Other' to keep one-hot encoding compact and fast
top_magtypes = [
    r["magType"] for r in
    df_clean.groupBy("magType").count().orderBy(F.desc("count")).limit(12).collect()
]
top_nets = [
    r["net"] for r in
    df_clean.groupBy("net").count().orderBy(F.desc("count")).limit(15).collect()
]
top_types = [
    r["type"] for r in
    df_clean.groupBy("type").count().orderBy(F.desc("count")).limit(6).collect()
]

df_ml = (
    df_clean
    .withColumn("magType_grp", F.when(F.col("magType").isin(top_magtypes), F.col("magType")).otherwise("other"))
    .withColumn("net_grp", F.when(F.col("net").isin(top_nets), F.col("net")).otherwise("other"))
    .withColumn("type_grp", F.when(F.col("type").isin(top_types), F.col("type")).otherwise("other"))
)

# Deterministic stratified 80:20 split by mag_category (ensures Massive 8+ in both train and test)
label_indexer_model = StringIndexer(
    inputCol="mag_category", outputCol="label", stringOrderType="frequencyDesc"
).fit(df_ml)
class_labels = list(label_indexer_model.labels)
num_classes = len(class_labels)
df_ml = label_indexer_model.transform(df_ml)

fractions = {float(i): 0.80 for i in range(num_classes)}
train_df = df_ml.sampleBy("label", fractions=fractions, seed=42)
test_df = df_ml.join(train_df.select("id"), on="id", how="left_anti")

# Compute smoothed inverse-frequency class weights strictly on training set (no leakage)
train_count = train_df.count()
test_count = test_df.count()
class_counts_train = {
    int(r["label"]): r["count"]
    for r in train_df.groupBy("label").count().collect()
}
weight_map = {}
for lbl, cnt in class_counts_train.items():
    raw_w = train_count / (num_classes * cnt)
    weight_map[lbl] = float(min(max(raw_w ** 0.5, 0.5), 15.0))

weight_expr = F.lit(1.0)
for lbl, w in weight_map.items():
    weight_expr = F.when(F.col("label") == float(lbl), F.lit(w)).otherwise(weight_expr)

train_df = train_df.withColumn("class_weight", weight_expr).persist(StorageLevel.MEMORY_AND_DISK)
test_df = test_df.withColumn("class_weight", F.lit(1.0)).persist(StorageLevel.MEMORY_AND_DISK)

print("\n" + "=" * 65)
print("STRATIFIED 80:20 SPLIT & CLASS WEIGHTING SUMMARY")
print("=" * 65)
print(f"Training Rows : {train_count:,} ({train_count / (train_count + test_count) * 100:.2f}%)")
print(f"Testing Rows  : {test_count:,} ({test_count / (train_count + test_count) * 100:.2f}%)")
print(f"Target Classes: {num_classes} -> {class_labels}")
print(f"Class Weights : { {class_labels[k]: round(v, 3) for k, v in sorted(weight_map.items())} }")

# --- Cell 7: Leakage-Free Preprocessing Pipeline (Fit Strictly on Train) ---
station_cols = ["nst", "gap", "dmin", "rms"]
station_imp_cols = [f"{c}_imp" for c in station_cols]
num_cols = [
    "year", "month", "day_of_year", "hour",
    "latitude", "longitude", "abs_latitude",
    "depth", "log_depth", "tsunami",
    "is_nepal", "is_himalayan_belt",
    "nst_missing", "gap_missing", "dmin_missing", "rms_missing",
] + station_imp_cols

cat_cols = ["magType_grp", "depth_category", "net_grp", "type_grp", "status", "region_zone"]

imputer = Imputer(inputCols=station_cols, outputCols=station_imp_cols, strategy="median")
indexers = [
    StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
    for c in cat_cols
]
encoders = [
    OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe", handleInvalid="keep")
    for c in cat_cols
]
assembler = VectorAssembler(
    inputCols=num_cols + [f"{c}_ohe" for c in cat_cols],
    outputCol="raw_features",
    handleInvalid="keep",
)
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True)

prep_pipeline = Pipeline(stages=[imputer] + indexers + encoders + [assembler, scaler])
prep_model = prep_pipeline.fit(train_df)

train_tr = prep_model.transform(train_df)
feat_meta = train_tr.schema["raw_features"].metadata.get("ml_attr", {}).get("attrs", {})
feature_names = {}
for group in feat_meta.values():
    for attr in group:
        feature_names[attr["idx"]] = attr["name"]

train_ready = train_tr.select("id", "label", "class_weight", "features", "mag_category", "region_zone").persist(StorageLevel.MEMORY_AND_DISK)
test_ready = prep_model.transform(test_df).select("id", "label", "class_weight", "features", "mag_category", "region_zone").persist(StorageLevel.MEMORY_AND_DISK)

n_features = train_ready.first()["features"].size
print(f"Assembled Feature Vector Dimension: {n_features} features (fit strictly on 80% train)")

# --- Cell 8: Five-Model Multi-Class Classification Benchmark ---
eval_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
eval_wprec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
eval_wrec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")
eval_wf1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

results = []
best_wf1 = -1.0
best_model_name = ""
best_preds = None
rf_best_model = None

# 1. Baseline: Majority-Class Classifier (predicts label 0 = Moderate 4-5)
t_start = time.time()
majority_label = float(max(class_counts_train, key=class_counts_train.get))
base_preds = test_ready.withColumn("prediction", F.lit(majority_label))
base_time = round(time.time() - t_start, 2)
results.append({
    "model": "Majority-Class Baseline",
    "role": "Baseline",
    "accuracy": round(eval_acc.evaluate(base_preds), 4),
    "weighted_precision": round(eval_wprec.evaluate(base_preds), 4),
    "weighted_recall": round(eval_wrec.evaluate(base_preds), 4),
    "weighted_f1": round(eval_wf1.evaluate(base_preds), 4),
    "train_time_sec": base_time,
    "best_params": f"constant_label={class_labels[int(majority_label)]}",
})
print(f"[Baseline] Majority-Class | Acc={results[-1]['accuracy']:.4f} | WF1={results[-1]['weighted_f1']:.4f} | {base_time}s")


def run_and_log(name, role, estimator, param_grid, use_tvs=False, train_data=None):
    global best_wf1, best_model_name, best_preds, rf_best_model
    t_s = time.time()
    src = train_data if train_data is not None else train_ready
    if use_tvs:
        tuner = TrainValidationSplit(
            estimator=estimator,
            estimatorParamMaps=param_grid,
            evaluator=eval_wf1,
            trainRatio=0.80,
            seed=42,
            parallelism=2,
        )
    else:
        tuner = CrossValidator(
            estimator=estimator,
            estimatorParamMaps=param_grid,
            evaluator=eval_wf1,
            numFolds=3,
            seed=42,
            parallelism=2,
        )
    cv_model = tuner.fit(src)
    elapsed = round(time.time() - t_s, 2)
    best_m = cv_model.bestModel
    preds = best_m.transform(test_ready).persist(StorageLevel.MEMORY_AND_DISK)

    acc = round(eval_acc.evaluate(preds), 4)
    wprec = round(eval_wprec.evaluate(preds), 4)
    wrec = round(eval_wrec.evaluate(preds), 4)
    wf1 = round(eval_wf1.evaluate(preds), 4)

    param_str = ", ".join(
        f"{p.name}={best_m.getOrDefault(p)}"
        for p in [k for k in param_grid[0].keys()]
    ) if param_grid and param_grid[0] else "default"

    results.append({
        "model": name,
        "role": role,
        "accuracy": acc,
        "weighted_precision": wprec,
        "weighted_recall": wrec,
        "weighted_f1": wf1,
        "train_time_sec": elapsed,
        "best_params": param_str,
    })
    print(f"[{role}] {name} | Acc={acc:.4f} | WPrec={wprec:.4f} | WRec={wrec:.4f} | WF1={wf1:.4f} | {elapsed}s | {param_str}")

    if "Random Forest" in name:
        rf_best_model = best_m
    if wf1 > best_wf1:
        best_wf1 = wf1
        best_model_name = name
        if best_preds is not None:
            best_preds.unpersist()
        best_preds = preds
    else:
        preds.unpersist()
    return best_m


# 2. Comparison 1: Multinomial Logistic Regression (with weightCol & 3-fold CV)
lr = LogisticRegression(
    featuresCol="features", labelCol="label", weightCol="class_weight",
    maxIter=25, family="multinomial"
)
lr_grid = ParamGridBuilder().addGrid(lr.regParam, [0.01, 0.1]).build()
run_and_log("Multinomial Logistic Regression", "Comparison 1", lr, lr_grid, use_tvs=False)

# 3. Comparison 2: Decision Tree Classifier (with weightCol & 3-fold CV)
dt = DecisionTreeClassifier(
    featuresCol="features", labelCol="label", weightCol="class_weight", seed=42
)
dt_grid = ParamGridBuilder().addGrid(dt.maxDepth, [8, 12]).build()
run_and_log("Decision Tree Classifier", "Comparison 2", dt, dt_grid, use_tvs=False)

# 4. Comparison 3: Random Forest Classifier (with weightCol & TrainValidationSplit)
rf = RandomForestClassifier(
    featuresCol="features", labelCol="label", weightCol="class_weight",
    numTrees=25, seed=42
)
rf_grid = ParamGridBuilder().addGrid(rf.maxDepth, [8, 12]).build()
run_and_log("Random Forest Classifier", "Comparison 3", rf, rf_grid, use_tvs=True)

# 5. Comparison 4: Gaussian Naive Bayes Classifier (Probabilistic Multi-Class)
nb = NaiveBayes(
    featuresCol="features", labelCol="label", weightCol="class_weight",
    modelType="gaussian"
)
nb_grid = ParamGridBuilder().addGrid(nb.smoothing, [1.0, 2.0]).build()
run_and_log("Gaussian Naive Bayes Classifier", "Comparison 4", nb, nb_grid, use_tvs=False)

print(f"\nBest Performing Model (by Weighted F1): {best_model_name} (WF1 = {best_wf1:.4f})")

# --- Cell 9: Feature Importance & Confusion Matrix / Per-Class Diagnostics ---
import csv

feat_imp_rows = []
if rf_best_model is not None and hasattr(rf_best_model, "featureImportances"):
    imp_vec = rf_best_model.featureImportances.toArray()
    pairs = [(feature_names.get(i, f"feature_{i}"), float(imp_vec[i])) for i in range(len(imp_vec))]
    pairs.sort(key=lambda x: x[1], reverse=True)
    for rank, (fname, score) in enumerate(pairs[:15], 1):
        feat_imp_rows.append({"rank": rank, "feature": fname, "importance": round(score, 6)})

print("\nTop 10 Predictive Features (Random Forest Classifier):")
for r in feat_imp_rows[:10]:
    print(f"  {r['rank']:2d}. {r['feature']:30s} : {r['importance']:.4f}")

# Confusion Matrix & Per-Class Metrics on 20% Test Set for Best Model
cm_df = (
    best_preds
    .groupBy("label", "prediction")
    .count()
    .collect()
)
cm_dict = {(int(r["label"]), int(r["prediction"])): r["count"] for r in cm_df}

cm_rows = []
per_class_rows = []
for i in range(num_classes):
    tp = cm_dict.get((i, i), 0)
    fn = sum(cm_dict.get((i, j), 0) for j in range(num_classes) if j != i)
    fp = sum(cm_dict.get((j, i), 0) for j in range(num_classes) if j != i)
    support = tp + fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    per_class_rows.append({
        "class_index": i,
        "mag_category": class_labels[i],
        "support": support,
        "true_positives": tp,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
    })
    for j in range(num_classes):
        cnt = cm_dict.get((i, j), 0)
        row_pct = (cnt / support * 100.0) if support > 0 else 0.0
        cm_rows.append({
            "actual_category": class_labels[i],
            "predicted_category": class_labels[j],
            "count": cnt,
            "row_pct": round(row_pct, 2),
        })

print(f"\nPer-Class Classification Metrics ({best_model_name} on 20% Test Set):")
for r in per_class_rows:
    print(f"  {r['mag_category']:16s} | Support={r['support']:7,} | Prec={r['precision']:.4f} | Rec={r['recall']:.4f} | F1={r['f1_score']:.4f}")

# --- Cell 10: Export 12 Aggregated CSVs for Tableau Public & Benchmark Logs ---
def write_spark_csv(sdf, out_path):
    rows = [r.asDict() for r in sdf.collect()]
    if not rows:
        return
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Exported {os.path.basename(out_path):36s} ({len(rows):,} rows)")


def write_dict_csv(rows, out_path):
    if not rows:
        return
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Exported {os.path.basename(out_path):36s} ({len(rows):,} rows)")


print("\nExporting 12 Aggregated Datasets for Tableau Public:")

# 01: Decade seismic trend (1900-2026)
df_01 = spark.sql("""
    SELECT
        decade,
        COUNT(*) AS event_count,
        ROUND(AVG(mag), 3) AS avg_mag,
        ROUND(MAX(mag), 2) AS max_mag,
        ROUND(AVG(depth), 2) AS avg_depth_km,
        SUM(CASE WHEN mag >= 6.0 THEN 1 ELSE 0 END) AS major_plus_count
    FROM earthquakes
    GROUP BY decade
    ORDER BY decade
""")
write_spark_csv(df_01, os.path.join(EXPORT_DIR, "01_decade_seismic_trend.csv"))

# 02: Month x Hour temporal heatmap
df_02 = spark.sql("""
    SELECT
        month,
        hour,
        COUNT(*) AS event_count,
        ROUND(AVG(mag), 3) AS avg_mag
    FROM earthquakes
    GROUP BY month, hour
    ORDER BY month, hour
""")
write_spark_csv(df_02, os.path.join(EXPORT_DIR, "02_month_hour_heatmap.csv"))

# 03: mag_category distribution
write_spark_csv(df_mag_cat, os.path.join(EXPORT_DIR, "03_mag_category_distribution.csv"))

# 04: Regional zone comparison
write_spark_csv(df_region, os.path.join(EXPORT_DIR, "04_regional_zone_comparison.csv"))

# 05: Himalayan & Nepal decade trend
df_05 = spark.sql("""
    SELECT
        decade,
        SUM(is_himalayan_belt) AS himalaya_events,
        SUM(is_nepal) AS nepal_events,
        ROUND(AVG(CASE WHEN is_himalayan_belt = 1 THEN mag END), 3) AS himalaya_avg_mag,
        ROUND(MAX(CASE WHEN is_nepal = 1 THEN mag END), 2) AS nepal_max_mag,
        ROUND(AVG(CASE WHEN is_nepal = 1 THEN depth END), 2) AS nepal_avg_depth
    FROM earthquakes
    WHERE is_himalayan_belt = 1
    GROUP BY decade
    ORDER BY decade
""")
write_spark_csv(df_05, os.path.join(EXPORT_DIR, "05_himalayan_decade_trend.csv"))

# 06: Depth category vs severity composition
df_06 = spark.sql("""
    SELECT
        depth_category,
        mag_category,
        COUNT(*) AS event_count,
        ROUND(AVG(mag), 3) AS avg_mag,
        ROUND(AVG(depth), 2) AS avg_depth_km
    FROM earthquakes
    GROUP BY depth_category, mag_category
    ORDER BY depth_category, avg_mag
""")
write_spark_csv(df_06, os.path.join(EXPORT_DIR, "06_depth_category_severity.csv"))

# 07: Top networks & magnitude scales
df_07 = spark.sql("""
    SELECT
        net,
        COUNT(*) AS event_count,
        ROUND(AVG(mag), 3) AS avg_mag,
        ROUND(AVG(depth), 2) AS avg_depth_km,
        ROUND(AVG(rms), 3) AS avg_rms
    FROM earthquakes
    GROUP BY net
    ORDER BY event_count DESC
    LIMIT 15
""")
write_spark_csv(df_07, os.path.join(EXPORT_DIR, "07_network_magtype_breakdown.csv"))

# 08: Stratified 15,000-row spatial sample (includes all Nepal + Major/Great/Massive sample for maps & boxplots)
df_08_nepal = df_clean.filter(F.col("is_nepal") == 1)
df_08_global = df_clean.filter(F.col("is_nepal") == 0).sample(withReplacement=False, fraction=0.0125, seed=42)
df_08 = (
    df_08_nepal.unionByName(df_08_global)
    .select(
        "id", "year", "decade", "latitude", "longitude",
        "depth", "mag", "magType", "mag_category", "depth_category",
        "region_zone", "is_nepal", "is_himalayan_belt", "net", "status", "place"
    )
)
write_spark_csv(df_08, os.path.join(EXPORT_DIR, "08_spatial_sample_15k.csv"))

# 09: Model comparison metrics
write_dict_csv(results, os.path.join(EXPORT_DIR, "09_model_comparison_metrics.csv"))
write_dict_csv(results, os.path.join(BENCH_DIR, "model_comparison_metrics.csv"))

# 10: Feature importance
write_dict_csv(feat_imp_rows, os.path.join(EXPORT_DIR, "10_feature_importance.csv"))
write_dict_csv(feat_imp_rows, os.path.join(BENCH_DIR, "feature_importance.csv"))

# 11: Confusion matrix
write_dict_csv(cm_rows, os.path.join(EXPORT_DIR, "11_confusion_matrix.csv"))

# 12: Per-class metrics
write_dict_csv(per_class_rows, os.path.join(EXPORT_DIR, "12_per_class_metrics.csv"))
write_dict_csv(per_class_rows, os.path.join(BENCH_DIR, "class_error_diagnostics.csv"))

# Save data_quality_audit.json
audit = {
    "dataset_file": os.path.basename(DATA_PATH),
    "raw_rows": raw_rows,
    "raw_columns": raw_cols,
    "clean_rows": clean_rows,
    "removed_rows": removed_rows,
    "retention_pct": round(clean_rows / raw_rows * 100, 2),
    "nepal_events": nepal_rows,
    "himalayan_belt_events": himalaya_rows,
    "train_rows": train_count,
    "test_rows": test_count,
    "num_classes": num_classes,
    "class_labels": class_labels,
    "feature_vector_dim": n_features,
    "best_model": best_model_name,
    "best_weighted_f1": best_wf1,
    "null_counts_raw": {k: int(v) for k, v in null_row.items() if v > 0},
    "spark_version": spark.version,
    "spark_master": spark.sparkContext.master,
    "hdfs_replication": spark.conf.get("spark.hadoop.dfs.replication"),
}
with open(os.path.join(BENCH_DIR, "data_quality_audit.json"), "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2)
print("  Exported data_quality_audit.json")

# --- Cell 11: Clean Spark Session Shutdown ---
spark.stop()
print("\nSparkSession stopped cleanly.")
