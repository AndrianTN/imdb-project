"""Етап аналізу даних: регресійні та класифікаційні моделі Spark MLlib.

Регресія:     прогноз вартості поїздки за лічильником (fare_amount)
              для стандартного тарифу (rate_code = 1).
Класифікація: прогноз способу оплати - картка (1) чи готівка (0).
"""

import time
from typing import Dict, List, Tuple

from pyspark.ml import Pipeline
from pyspark.ml.classification import (DecisionTreeClassifier, GBTClassifier,
                                       LogisticRegression, RandomForestClassifier)
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   MulticlassClassificationEvaluator, RegressionEvaluator)
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import (DecisionTreeRegressor, GBTRegressor,
                                   LinearRegression, RandomForestRegressor)
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

SEED = 42

# Ознаки, спільні для обох задач (без цільових і «підглядаючих» колонок)
BASE_FEATURES = [
    "trip_distance", "trip_time_in_secs", "passenger_count",
    "pickup_hour", "pickup_dow", "is_weekend", "is_night",
    "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
]
# Для класифікації додатково відомі до оплати суми (без tip_amount і total_amount,
# бо чайові готівкою не фіксуються - це було б витоком цільової змінної)
CLF_EXTRA_FEATURES = ["fare_amount", "surcharge", "tolls_amount", "rate_code"]


# --------------------------------------------------------------------------
# Попередня обробка
# --------------------------------------------------------------------------
def add_features(df: DataFrame) -> DataFrame:
    """Додає бінарні ознаки вихідного дня та нічного часу."""
    return (df
            .withColumn("is_weekend", F.col("pickup_dow").isin(1, 7).cast("int"))
            .withColumn("is_night", ((F.col("pickup_hour") >= 22) | (F.col("pickup_hour") < 6)).cast("int")))


def prepare_regression_data(joined: DataFrame) -> DataFrame:
    """Дані для регресії: стандартний тариф, ціль fare_amount."""
    return (add_features(joined)
            .filter(F.col("rate_code") == 1)
            .select("vendor_id", *BASE_FEATURES, F.col("fare_amount").alias("label")))


def prepare_classification_data(joined: DataFrame) -> DataFrame:
    """Дані для класифікації: оплата CRD/CSH, ціль 1 = картка."""
    return (add_features(joined)
            .filter(F.col("payment_type").isin("CRD", "CSH"))
            .withColumn("label", (F.col("payment_type") == "CRD").cast("double"))
            .select("vendor_id", *BASE_FEATURES, *CLF_EXTRA_FEATURES, "label"))


def feature_stages(numeric_cols: List[str], scale: bool) -> list:
    """Етапи Pipeline: кодування vendor_id -> вектор ознак -> (масштабування)."""
    stages = [
        StringIndexer(inputCol="vendor_id", outputCol="vendor_idx", handleInvalid="keep"),
        OneHotEncoder(inputCols=["vendor_idx"], outputCols=["vendor_ohe"]),
        VectorAssembler(inputCols=numeric_cols + ["vendor_ohe"],
                        outputCol="raw_features" if scale else "features",
                        handleInvalid="skip"),
    ]
    if scale:
        stages.append(StandardScaler(inputCol="raw_features", outputCol="features",
                                     withMean=True, withStd=True))
    return stages


def describe_split(name: str, train: DataFrame, test: DataFrame) -> None:
    n_train, n_test = train.count(), test.count()
    print(f"{name}: навчальна вибірка {n_train:,}, тестова {n_test:,}".replace(",", " "))
    print("Розподіл цільової змінної (навчальна вибірка):")
    train.select("label").summary("count", "mean", "stddev", "min", "50%", "max").show()


# --------------------------------------------------------------------------
# Регресія
# --------------------------------------------------------------------------
def regression_models():
    return [
        ("LinearRegression", LinearRegression(maxIter=50, regParam=0.01, elasticNetParam=0.0), True),
        ("DecisionTreeRegressor", DecisionTreeRegressor(maxDepth=10, seed=SEED), False),
        ("RandomForestRegressor", RandomForestRegressor(numTrees=40, maxDepth=10, seed=SEED), False),
        ("GBTRegressor", GBTRegressor(maxIter=40, maxDepth=6, stepSize=0.1, seed=SEED), False),
    ]


def run_regression(spark: SparkSession, data: DataFrame) -> Tuple[DataFrame, Dict]:
    train, test = data.randomSplit([0.8, 0.2], seed=SEED)
    train, test = train.persist(), test.persist()
    describe_split("Регресія (fare_amount)", train, test)

    rmse = RegressionEvaluator(metricName="rmse")
    r2 = RegressionEvaluator(metricName="r2")
    mae = RegressionEvaluator(metricName="mae")
    rows, fitted = [], {}
    for name, model, scale in regression_models():
        print(f"\n--- {name} ---")
        pipeline = Pipeline(stages=feature_stages(BASE_FEATURES, scale) + [model])
        start = time.time()
        pm = pipeline.fit(train)
        train_time = time.time() - start
        pred_train, pred_test = pm.transform(train), pm.transform(test)
        row = (name, round(train_time, 1),
               round(rmse.evaluate(pred_train), 4), round(rmse.evaluate(pred_test), 4),
               round(r2.evaluate(pred_train), 4), round(r2.evaluate(pred_test), 4),
               round(mae.evaluate(pred_test), 4))
        print(f"час навчання {row[1]} c | RMSE train/test {row[2]}/{row[3]} | "
              f"R2 train/test {row[4]}/{row[5]} | MAE test {row[6]}")
        report_training(name, pm.stages[-1], BASE_FEATURES)
        pred_test.select("label", F.round("prediction", 2).alias("prediction")).show(5)
        rows.append(row)
        fitted[name] = pm
    result = spark.createDataFrame(rows, ["model", "train_time_s", "rmse_train", "rmse_test",
                                          "r2_train", "r2_test", "mae_test"])
    train.unpersist(); test.unpersist()
    return result, fitted


# --------------------------------------------------------------------------
# Класифікація
# --------------------------------------------------------------------------
def classification_models():
    return [
        ("LogisticRegression", LogisticRegression(maxIter=50, regParam=0.01), True),
        ("DecisionTreeClassifier", DecisionTreeClassifier(maxDepth=10, seed=SEED), False),
        ("RandomForestClassifier", RandomForestClassifier(numTrees=40, maxDepth=10, seed=SEED), False),
        ("GBTClassifier", GBTClassifier(maxIter=40, maxDepth=6, stepSize=0.1, seed=SEED), False),
    ]


def run_classification(spark: SparkSession, data: DataFrame) -> Tuple[DataFrame, Dict]:
    features = BASE_FEATURES + CLF_EXTRA_FEATURES
    train, test = data.randomSplit([0.8, 0.2], seed=SEED)
    train, test = train.persist(), test.persist()
    describe_split("Класифікація (1 = картка, 0 = готівка)", train, test)

    ev = {m: MulticlassClassificationEvaluator(metricName=m)
          for m in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]}
    auc = BinaryClassificationEvaluator(metricName="areaUnderROC")
    rows, fitted = [], {}
    for name, model, scale in classification_models():
        print(f"\n--- {name} ---")
        pipeline = Pipeline(stages=feature_stages(features, scale) + [model])
        start = time.time()
        pm = pipeline.fit(train)
        train_time = time.time() - start
        pred_train, pred_test = pm.transform(train), pm.transform(test)
        row = (name, round(train_time, 1),
               round(ev["accuracy"].evaluate(pred_train), 4),
               round(ev["accuracy"].evaluate(pred_test), 4),
               round(ev["weightedPrecision"].evaluate(pred_test), 4),
               round(ev["weightedRecall"].evaluate(pred_test), 4),
               round(ev["f1"].evaluate(pred_test), 4),
               round(auc.evaluate(pred_test), 4))
        print(f"час навчання {row[1]} c | Accuracy train/test {row[2]}/{row[3]} | "
              f"Precision {row[4]} | Recall {row[5]} | F1 {row[6]} | AUC {row[7]}")
        report_training(name, pm.stages[-1], features)
        print("Матриця помилок (тестова вибірка):")
        pred_test.groupBy("label").pivot("prediction", [0.0, 1.0]).count().orderBy("label").show()
        rows.append(row)
        fitted[name] = pm
    result = spark.createDataFrame(rows, ["model", "train_time_s", "accuracy_train", "accuracy_test",
                                          "precision", "recall", "f1", "auc"])
    train.unpersist(); test.unpersist()
    return result, fitted


# --------------------------------------------------------------------------
# Аналіз процесу навчання
# --------------------------------------------------------------------------
def report_training(name: str, model, features: List[str]) -> None:
    """Історія функції втрат (лінійні моделі) або важливість ознак (дерева)."""
    names = features + ["vendor_CMT/VTS"]
    if hasattr(model, "summary") and hasattr(model.summary, "objectiveHistory"):
        hist = model.summary.objectiveHistory
        print(f"Ітерацій: {model.summary.totalIterations}; функція втрат: "
              f"старт {hist[0]:.4f} -> кінець {hist[-1]:.4f}")
        step = max(1, len(hist) // 8)
        print("  історія: " + ", ".join(f"{i}:{hist[i]:.4f}" for i in range(0, len(hist), step)))
    if hasattr(model, "featureImportances"):
        imp = model.featureImportances.toArray()
        top = sorted(zip(names, imp), key=lambda x: -x[1])[:6]
        print("Важливість ознак (топ-6): " + ", ".join(f"{n}={v:.3f}" for n, v in top))
    elif hasattr(model, "coefficients"):
        coef = model.coefficients.toArray()
        top = sorted(zip(names, coef), key=lambda x: -abs(x[1]))[:6]
        print("Найбільші коефіцієнти (стандартизовані ознаки): "
              + ", ".join(f"{n}={v:+.3f}" for n, v in top))
