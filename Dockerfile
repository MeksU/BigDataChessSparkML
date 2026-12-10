FROM apache/spark:3.5.5-python3

USER root

# pyspark.ml (linalg, Correlation, ChiSquareTest, PCA, KMeans, GMM) wymaga numpy (<2.0 dla Spark 3.5.x / Python 3.8)
RUN pip install --no-cache-dir "numpy>=1.21.0,<2.0.0"

WORKDIR /app
