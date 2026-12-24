import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from cppagent.llm.gate import InteractiveGate
from cppagent.trace.events import TaskCreatedEvent, TaskFinishEvent
from cppagent.trace.tracer import JsonlTracer
from cppagent.trace.web import discover_runs, project_root_of, start_server


def _get(url: str):
    with urlopen(url, timeout=5) as resp:
        return resp.status, resp.read()


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "main.cpp").write_text("int main() {}\n")
    (root / "build").mkdir()
    (root / "build" / "junk.o").write_bytes(b"\0\1")
    tracer = JsonlTracer(str(root))
    tracer.emit(TaskCreatedEvent(ts=0, run_id="", task_id="1", task_type="generic", description="root"))
    return root, tracer


@pytest.fixture
def server(project):
    root, _ = project
    srv = start_server([root.parent], port=0)
    yield srv
    srv.shutdown()
    srv.server_close()


def test_discover_accepts_file_project_traces_dir_and_parent(project):
    root, tracer = project
    for p in (tracer.path, root, tracer.path.parent, root.parent):
        assert discover_runs([p]) == [tracer.path.resolve()]
    assert project_root_of(tracer.path) == root


def test_runs_events_since_and_files(project, server):
    root, tracer = project
    _, body = _get(server.url + "api/runs")
    (run,) = json.loads(body)
    assert run["num_events"] == 1 and run["finished"] is False and run["project"] == str(root)

    # A still-running trace grows; ?since= returns only events after the given seq.
    tracer.emit(TaskFinishEvent(ts=0, run_id="", task_id="1", success=True))
    _, body = _get(f'{server.url}api/events?run={run["key"]}&since=0')
    assert [e["event"] for e in json.loads(body)["events"]] == ["task.finish"]

    _, body = _get(f'{server.url}api/files?run={run["key"]}')
    paths = [f["path"] for f in json.loads(body)["files"]]
    assert paths == ["src/main.cpp"]  # build/ and .cppagent/ are skipped

    status, page = _get(server.url)
    assert status == 200 and b"cppagent steps" in page


def test_unknown_run_is_404(server):
    with pytest.raises(HTTPError) as err:
        _get(server.url + "api/events?run=nope")
    assert err.value.code == 404


def _post(url: str, body: dict, content_type: str = "application/json"):
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": content_type}, method="POST")
    with urlopen(req, timeout=5) as resp:
        return json.loads(resp.read())


def test_gate_endpoints(project):
    root, _ = project
    gate = InteractiveGate()
    srv = start_server([root], port=0, gate=gate)
    try:
        assert json.loads(_get(srv.url + "api/gate")[1]) == {"available": True, "enabled": False, "pending": []}
        assert _post(srv.url + "api/gate", {"enabled": True})["enabled"] is True and gate.enabled
        with pytest.raises(HTTPError) as err:  # a cross-site form post cannot send JSON
            _post(srv.url + "api/gate", {"enabled": False}, content_type="text/plain")
        assert err.value.code == 415 and gate.enabled
        with pytest.raises(HTTPError) as err:
            _post(srv.url + "api/gate/decide", {"id": 99, "action": "send"})
        assert err.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_gate_endpoints_without_agent(server):
    assert json.loads(_get(server.url + "api/gate")[1]) == {"available": False}
    with pytest.raises(HTTPError) as err:
        _post(server.url + "api/gate", {"enabled": True})
    assert err.value.code == 409


class _FakeLauncher:
    def __init__(self, base):
        self.base = base
        self.release = __import__("threading").Event()

    def fields(self):
        return [{"name": "model", "label": "Model", "type": "text", "value": "m"}]

    def check(self, params):
        if not params.get("model"):
            raise ValueError("model required")
        return {"model": params["model"]}

    def run(self, params):
        tracer = JsonlTracer(str(self.base / f"run_{params['model']}"))
        tracer.emit(TaskCreatedEvent(ts=0, run_id="", task_id="1", task_type="generic", description=params["model"]))
        self.release.wait(5)
        if params["model"] == "boom":
            raise RuntimeError("provider down")


def test_launch_starts_one_run_at_a_time_and_reports_errors(tmp_path):
    import time

    launcher = _FakeLauncher(tmp_path)
    srv = start_server([tmp_path], port=0, launcher=launcher)
    try:
        state = json.loads(_get(srv.url + "api/launch")[1])
        assert state["available"] and state["fields"][0]["name"] == "model" and not state["running"]

        with pytest.raises(HTTPError) as err:
            _post(srv.url + "api/launch", {"params": {"model": ""}})
        assert err.value.code == 400

        assert _post(srv.url + "api/launch", {"params": {"model": "a"}})["running"] is True
        with pytest.raises(HTTPError) as err:
            _post(srv.url + "api/launch", {"params": {"model": "b"}})
        assert err.value.code == 409
        for _ in range(100):  # the launched run's trace is discovered under the served dir
            if json.loads(_get(srv.url + "api/runs")[1]):
                break
            time.sleep(0.02)
        assert len(json.loads(_get(srv.url + "api/runs")[1])) == 1

        launcher.release.set()
        for _ in range(100):
            state = json.loads(_get(srv.url + "api/launch")[1])
            if not state["running"]:
                break
            time.sleep(0.02)
        assert state["last"]["error"] is None and state["last"]["finished"]

        _post(srv.url + "api/launch", {"params": {"model": "boom"}})
        for _ in range(100):
            state = json.loads(_get(srv.url + "api/launch")[1])
            if not state["running"]:
                break
            time.sleep(0.02)
        assert "provider down" in state["last"]["error"]
    finally:
        srv.shutdown()
        srv.server_close()
