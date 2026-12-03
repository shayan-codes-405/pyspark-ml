from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import NaiveBayes, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder.appName("Social Network Ads").getOrCreate()

path = r"C:\Users\ASUS\OneDrive\Desktop\LPU ALL DATA\LPU Seventh Sem\All Subject\INT315 CLUSTER COMPUTING\Unit 6\Social_Network_Ads.csv"

df = spark.read.csv(path, header=True, inferSchema=True)

df.show(5)
df.printSchema()

df = df.dropna()
assembler = VectorAssembler(
    inputCols=["Age", "EstimatedSalary"],
    outputCol="features"
)

data = assembler.transform(df)

data = data.withColumnRenamed("Purchased", "label")

data.select("features", "label").show(5)
train, test = data.randomSplit([0.8, 0.2], seed=42)
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features",
    withMean=True,
    withStd=True
)

scaler_model = scaler.fit(train)

train = scaler_model.transform(train)
test = scaler_model.transform(test)
nb = NaiveBayes(
    featuresCol="scaled_features",
    labelCol="label",
    modelType="gaussian"
)

nb_model = nb.fit(train)

nb_predictions = nb_model.transform(test)

nb_predictions.select(
    "label", "prediction", "probability"
).show(10, truncate=False)
lr = LogisticRegression(
    featuresCol="scaled_features",
    labelCol="label"
)

lr_model = lr.fit(train)

lr_predictions = lr_model.transform(test)

lr_predictions.select(
    "label", "prediction", "probability"
).show(10, truncate=False)
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction"
)

evaluator.setMetricName("accuracy")
nb_accuracy = evaluator.evaluate(nb_predictions)

evaluator.setMetricName("weightedPrecision")
nb_precision = evaluator.evaluate(nb_predictions)

evaluator.setMetricName("weightedRecall")
nb_recall = evaluator.evaluate(nb_predictions)

evaluator.setMetricName("f1")
nb_f1 = evaluator.evaluate(nb_predictions)

print("Gaussian Naive Bayes Results")
print("Accuracy:", nb_accuracy)
print("Precision:", nb_precision)
print("Recall:", nb_recall)
print("F1 Score:", nb_f1)
evaluator.setMetricName("accuracy")
lr_accuracy = evaluator.evaluate(lr_predictions)

evaluator.setMetricName("weightedPrecision")
lr_precision = evaluator.evaluate(lr_predictions)

evaluator.setMetricName("weightedRecall")
lr_recall = evaluator.evaluate(lr_predictions)

evaluator.setMetricName("f1")
lr_f1 = evaluator.evaluate(lr_predictions)

print("Logistic Regression Results")
print("Accuracy:", lr_accuracy)
print("Precision:", lr_precision)
print("Recall:", lr_recall)
print("F1 Score:", lr_f1)
nb_predictions.groupBy("label", "prediction").count().show()
lr_predictions.groupBy("label", "prediction").count().show()
print("Naive Bayes Accuracy:", nb_accuracy * 100)
print("Logistic Regression Accuracy:", lr_accuracy * 100)

if nb_accuracy > lr_accuracy:
    print("Naive Bayes has higher accuracy")
elif lr_accuracy > nb_accuracy:
    print("Logistic Regression has higher accuracy")
else:
    print("Both models have equal accuracy")