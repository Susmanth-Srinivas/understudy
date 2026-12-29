FROM apache/airflow:3.4.1-python3.12

# Spark runs on the JVM. Copy a Java runtime from the official Temurin image
# instead of installing one with apt, which keeps the build short.
COPY --from=eclipse-temurin:17-jre /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# The pipeline jobs get their own virtualenv. Airflow pins hundreds of
# packages, and keeping Spark and Great Expectations out of its environment
# means the two can never break each other.
COPY requirements.txt /opt/airflow/understudy/requirements.txt
RUN python -m venv /opt/airflow/pipeline-venv \
    && /opt/airflow/pipeline-venv/bin/pip install --no-cache-dir \
       -r /opt/airflow/understudy/requirements.txt
ENV PYSPARK_PYTHON=/opt/airflow/pipeline-venv/bin/python

# Start Spark once so the Delta Lake jars are downloaded into the image.
# After this the jobs start without needing Maven.
COPY pipeline /opt/airflow/understudy/pipeline
WORKDIR /opt/airflow/understudy
RUN /opt/airflow/pipeline-venv/bin/python -c \
    "from pipeline.spark import get_spark; get_spark('warmup').stop()"

WORKDIR /opt/airflow
