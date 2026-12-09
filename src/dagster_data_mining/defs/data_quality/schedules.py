"""Daily run of the workstream 1 pipeline, with a run history log.

Every finished run of ``data_quality_job`` adds one line to
``<data_quality_output_dir>/run_history.log``, saying whether it was started
by the schedule or manually and whether it succeeded.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

from dagster import (
    AssetSelection,
    DagsterRun,
    DagsterRunStatus,
    DefaultScheduleStatus,
    DefaultSensorStatus,
    RunStatusSensorContext,
    ScheduleDefinition,
    define_asset_job,
    run_status_sensor,
)

from dagster_data_mining.load_config import settings

# The group plus everything upstream of it, so raw data is reloaded each run.
data_quality_job = define_asset_job(
    "data_quality_job",
    selection=AssetSelection.groups("data_quality").upstream(),
)

data_quality_daily = ScheduleDefinition(
    name="data_quality_daily",
    job=data_quality_job,
    cron_schedule="0 6 * * *",
    execution_timezone="Europe/Brussels",
    default_status=DefaultScheduleStatus.RUNNING,
)


def _log_run(context: RunStatusSensorContext, run: DagsterRun, status: str) -> None:
    """Append one line about a finished run to the history file."""
    schedule = run.tags.get("dagster/schedule_name")
    trigger = f"schedule:{schedule}" if schedule else "manual"
    now = datetime.now(ZoneInfo("Europe/Brussels")).isoformat(timespec="seconds")
    line = f"{now} | {status} | {trigger} | run_id={run.run_id}"

    path = settings.paths.data_quality_output_dir / "run_history.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    context.log.info(line)


@run_status_sensor(
    run_status=DagsterRunStatus.SUCCESS,
    monitored_jobs=[data_quality_job],
    default_status=DefaultSensorStatus.RUNNING,
)
def data_quality_success_log(context: RunStatusSensorContext) -> None:
    _log_run(context, context.dagster_run, "SUCCESS")


@run_status_sensor(
    run_status=DagsterRunStatus.FAILURE,
    monitored_jobs=[data_quality_job],
    default_status=DefaultSensorStatus.RUNNING,
)
def data_quality_failure_log(context: RunStatusSensorContext) -> None:
    _log_run(context, context.dagster_run, "FAILURE")
