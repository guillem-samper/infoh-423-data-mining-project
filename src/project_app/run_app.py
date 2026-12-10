"""Launch Dagster and the project-wide Streamlit application.

Functions: _commands, _spawn, _signal_process_tree, _stop_processes, main.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_ENTRYPOINT = PROJECT_ROOT / "src" / "project_app" / "Project_Overview.py"


def _commands() -> list[list[str]]:
    """Build commands for Dagster and the project-wide Streamlit app.

    Args:
        None.

    Process:
        Resolve the Dagster CLI from the active environment and use the
        current Python executable to start Streamlit.

    Returns:
        Commands in startup order.
    """
    environment_cli = Path(sys.executable).with_name("dg.exe" if os.name == "nt" else "dg")
    dagster_cli = str(environment_cli) if environment_cli.is_file() else shutil.which("dg")
    if dagster_cli is None:
        raise FileNotFoundError("Dagster CLI 'dg' was not found; install dagster-dg-cli in this environment.")
    return [
        [dagster_cli, "dev"],
        [sys.executable, "-m", "streamlit", "run", str(APP_ENTRYPOINT)],
    ]


def _spawn(command: list[str]) -> subprocess.Popen:
    """Start a child in its own process group for clean shutdown.

    Args:
        command: Executable and arguments to run.

    Process:
        Create a new process group on Windows or session on POSIX.

    Returns:
        The started child process.
    """
    python_path = Path(sys.executable).resolve()
    environment_root = python_path.parent.parent
    environment = os.environ.copy()
    environment["VIRTUAL_ENV"] = str(environment_root)
    environment["PATH"] = str(python_path.parent) + os.pathsep + environment.get("PATH", "")
    if os.name == "nt":
        return subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    return subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment, start_new_session=True)


def _signal_process_tree(process: subprocess.Popen, force: bool = False) -> None:
    """Request graceful shutdown or force-stop a child process tree.

    Args:
        process: Child process to stop.
        force: Whether to force-stop the process tree.

    Process:
        Send a process-group signal on POSIX and use Windows console or
        taskkill signals on Windows.

    Returns:
        None.
    """
    if os.name == "nt":
        if force:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        return
    os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)


def _stop_processes(processes: list[subprocess.Popen]) -> None:
    """Stop all children and force-stop any that do not exit promptly.

    Args:
        processes: Child processes started by this launcher.

    Process:
        Signal running process groups, wait up to five seconds, then force
        terminate remaining process trees.

    Returns:
        None.
    """
    running = [process for process in processes if process.poll() is None]
    for process in running:
        try:
            _signal_process_tree(process)
        except (OSError, ProcessLookupError):
            pass
    for process in running:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                _signal_process_tree(process, force=True)
            except (OSError, ProcessLookupError):
                pass
            process.wait()


def main() -> int:
    """Run Dagster and Streamlit until either exits or the user interrupts.

    Args:
        None.

    Process:
        Start both web applications, monitor their exit status, and stop the
        remaining child when either exits.

    Returns:
        The first child exit code, or 130 after a keyboard interrupt.
    """
    processes = []
    try:
        commands = _commands()
        for label, command in zip(("Dagster", "Streamlit"), commands, strict=True):
            print(f"Starting {label}: {' '.join(command)}", flush=True)
            processes.append(_spawn(command))
        print("Dagster: http://localhost:3000 | Streamlit: http://localhost:8501 | Press Ctrl+C to stop both.", flush=True)
        while True:
            for process in processes:
                return_code = process.poll()
                if return_code is not None:
                    return return_code
            time.sleep(0.25)
    except KeyboardInterrupt:
        return 130
    except OSError as error:
        print(f"Unable to start the application: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        _stop_processes(processes)


if __name__ == "__main__":
    raise SystemExit(main())