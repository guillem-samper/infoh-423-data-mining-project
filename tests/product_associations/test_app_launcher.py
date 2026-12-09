from pathlib import Path

from project_app import run_app


def test_launcher_stops_sibling_when_a_service_exits(monkeypatch):
    processes = []

    class FakeProcess:
        def __init__(self, exit_code=None):
            self.exit_code = exit_code
            self.signals = []

        def poll(self):
            return self.exit_code

        def wait(self, timeout=None):
            if self.exit_code is None:
                self.exit_code = 0
            return self.exit_code

    def spawn(command):
        process = FakeProcess(exit_code=7 if len(processes) == 1 else None)
        processes.append((command, process))
        return process

    def signal_process_tree(process, force=False):
        process.signals.append(force)

    monkeypatch.setattr(run_app.sys, "executable", str(Path("fake-env") / "python.exe"))
    monkeypatch.setattr(run_app.shutil, "which", lambda _: "dg")
    monkeypatch.setattr(run_app, "_spawn", spawn)
    monkeypatch.setattr(run_app, "_signal_process_tree", signal_process_tree)
    monkeypatch.setattr(run_app.time, "sleep", lambda _: None)

    assert run_app.main() == 7
    assert processes[0][0] == ["dg", "dev"]
    assert processes[1][0] == [str(Path("fake-env") / "python.exe"), "-m", "streamlit", "run", str(run_app.APP_ENTRYPOINT)]
    assert processes[0][1].signals == [False]
    assert processes[1][1].signals == []


def test_spawn_sets_the_selected_python_environment(monkeypatch):
    call = {}
    python_path = Path("fake-env") / "Scripts" / "python.exe"

    def fake_popen(command, **kwargs):
        call.update(kwargs)
        return object()

    monkeypatch.setattr(run_app.sys, "executable", str(python_path))
    monkeypatch.setenv("VIRTUAL_ENV", "another-environment")
    monkeypatch.setattr(run_app.subprocess, "Popen", fake_popen)

    run_app._spawn(["test-command"])

    resolved_python = python_path.resolve()
    assert call["env"]["VIRTUAL_ENV"] == str(resolved_python.parent.parent)
    assert call["env"]["PATH"].startswith(str(resolved_python.parent))


def test_project_home_page_loads_and_workstream_pages_exist():
    from streamlit.testing.v1 import AppTest

    app_root = run_app.APP_ENTRYPOINT.parent
    app = AppTest.from_file(str(run_app.APP_ENTRYPOINT)).run()

    assert not app.exception
    assert {path.name for path in (app_root / "pages").glob("*.py")} == {
        "1_Data_Mining.py",
        "2_Data_Quality.py",
        "3_Daily_Sales_Forecasting.py",
    }
    for path in (app_root / "pages").glob("*.py"):
        page = AppTest.from_file(str(path)).run(timeout=15)
        assert not page.exception, path.name