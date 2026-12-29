"""Create the Spark session used by every job."""

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def get_spark(app_name: str) -> SparkSession:
    """Local Spark session with Delta Lake turned on.

    local[*] runs Spark inside this one process using all CPU cores. The data
    here is small, so a cluster would only add cost. The job code itself does
    not change if the master is later pointed at a real cluster.
    """
    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # Timestamps in GH Archive are UTC, so keep the session in UTC too.
        .config("spark.sql.session.timeZone", "UTC")
        # The default of 200 shuffle partitions is meant for big clusters.
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
