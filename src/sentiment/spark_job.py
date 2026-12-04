"""PySpark version of clean + VADER labelling, for comment dumps too big for pandas.

    spark-submit src/sentiment/spark_job.py data/youtube_comments_raw.csv data/spark_out
"""
from __future__ import annotations

import sys

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType


def main(src: str, dst: str) -> None:
    spark = SparkSession.builder.appName("youtube-sentiment").getOrCreate()
    df = spark.read.csv(src, header=True, inferSchema=True, multiLine=True, escape='"')

    @F.pandas_udf(StringType())
    def clean_udf(s: pd.Series) -> pd.Series:
        from sentiment.clean import clean_text

        return s.map(clean_text)

    @F.pandas_udf(StringType())
    def vader_udf(s: pd.Series) -> pd.Series:
        from sentiment.label import vader_label

        return s.map(lambda t: vader_label(t)[0])

    out = (
        df.select("comment", "published_at")
        .withColumn("clean", clean_udf("comment"))
        .filter(F.length("clean") >= 2)
        .dropDuplicates(["clean"])
        .withColumn("vader_label", vader_udf("clean"))
    )
    out.groupBy("vader_label").count().show()
    out.write.mode("overwrite").parquet(dst)
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
