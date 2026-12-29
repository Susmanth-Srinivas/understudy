"""Airflow DAG that runs the data pipeline end to end.

download -> bronze -> silver -> quality -> gold

Airflow only decides what runs and in which order. Each task is a plain
Python module, so the same step can be run by hand without Airflow:
    python -m pipeline.silver
"""

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

PROJECT_DIR = "/opt/airflow/understudy"
PYTHON = "/opt/airflow/pipeline-venv/bin/python"
DATE_ARGS = "--start {{ params.start_date }} --days {{ params.days }}"


def pipeline_task(name: str, args: str = "") -> BashOperator:
    """One task that runs one pipeline module in the pipeline's virtualenv."""
    return BashOperator(
        task_id=name,
        bash_command=f"{PYTHON} -m pipeline.{name} {args}".strip(),
        cwd=PROJECT_DIR,
    )


with DAG(
    dag_id="issues_pipeline",
    description="GH Archive issues to clean Delta tables with a frozen eval holdout",
    schedule=None,  # started by hand, with the days to load as parameters
    params={
        "start_date": Param("2026-12-01", type="string", format="date"),
        "days": Param(7, type="integer", minimum=1, maximum=31),
    },
    tags=["understudy"],
):
    download = pipeline_task("download", DATE_ARGS)
    bronze = pipeline_task("bronze", DATE_ARGS)
    silver = pipeline_task("silver")
    quality = pipeline_task("quality")
    gold = pipeline_task("gold")

    # If quality fails, gold does not run.
    download >> bronze >> silver >> quality >> gold
