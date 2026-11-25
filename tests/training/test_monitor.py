"""Real-time monitoring: log lines are complete and flushed; the dashboard serves them."""
import json
import threading
import urllib.error
import urllib.request

from cafa6.training.dashboard import PAGE, serve
from cafa6.training.monitor import TrainLog, read_log


def test_every_line_is_flushed_and_strict_json(tmp_path):
    with TrainLog(tmp_path / "r1", "r1") as log:
        log.write("step", "MF", step=5, epoch=1, train_loss=0.5, eta_s=float("nan"))
        # read while the file is still open: the line must already be on disk
        lines = (tmp_path / "r1" / "train_log.jsonl").read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])  # strict JSON: NaN became null
    assert rec["event"] == "step" and rec["aspect"] == "MF" and rec["eta_s"] is None
    assert {"time", "run"} <= set(rec)


def test_read_log_ignores_partial_last_line(tmp_path):
    p = tmp_path / "x" / "train_log.jsonl"
    p.parent.mkdir()
    p.write_text('{"event": "step"}\n{"event": "ep')
    assert read_log(p) == [{"event": "step"}]


def test_page_is_self_contained():
    assert "<script src" not in PAGE and "http://" not in PAGE and "https://" not in PAGE
    assert "setInterval" in PAGE and "canvas" in PAGE


def test_dashboard_serves_runs_and_log(tmp_path):
    with TrainLog(tmp_path / "runA", "runA") as log:
        log.write("start", None)
        log.write("end", None)
    srv = serve(tmp_path, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "canvas" in html
        runs = json.load(urllib.request.urlopen(base + "/api/runs"))
        assert runs[0]["run"] == "runA" and runs[0]["done"] is True
        lines = json.load(urllib.request.urlopen(base + "/api/log?run=runA"))
        assert [l["event"] for l in lines] == ["start", "end"]
        try:
            urllib.request.urlopen(base + "/api/log?run=../etc")
            raise AssertionError("path traversal accepted")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()
