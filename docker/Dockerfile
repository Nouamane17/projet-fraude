# Image des scripts Python : Spark (Java 17) et les bibliothèques du projet
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pyspark==4.3.0 "pandas==2.3.3" numpy pyarrow \
    confluent-kafka psycopg2-binary

WORKDIR /app
