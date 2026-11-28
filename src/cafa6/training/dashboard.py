"""One-command live training dashboard: stdlib HTTP server + one self-contained HTML page.

    python -m cafa6.training.dashboard --root /workspace/artifacts/training --host 0.0.0.0 --port 8765

Inside Docker publish the port to the host loopback only (see docs/experiments/10-embedding-mlp.md):
    docker run --rm -p 127.0.0.1:8765:8765 ... python -m cafa6.training.dashboard --host 0.0.0.0

Endpoints: `/` the page, `/api/runs` runs (newest first) with their last status, `/api/log?run=ID`
the parsed log lines of one run.  The page refreshes every 2 s and draws curves on <canvas> with
inline JavaScript only (no external script, stylesheet or font).
"""
from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .monitor import LOG_NAME, read_log

_RUN_RE = re.compile(r"^[A-Za-z0-9._-]+$")

PAGE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CAFA6 training monitor</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--grid:#ddd;--c0:#1f77b4;--c1:#d62728;--c2:#2ca02c}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e8e8e8;--mut:#9a9a9a;--grid:#333;--c0:#6aa9e0;--c1:#ef6b6b;--c2:#6fcf6f}}
body{background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif;margin:0;padding:12px 16px}
h1{font-size:18px;margin:0 0 8px}select{font:inherit;background:var(--bg);color:var(--fg)}
.row{display:flex;flex-wrap:wrap;gap:16px}.card{border:1px solid var(--grid);border-radius:6px;padding:8px;flex:1 1 360px}
.card h2{font-size:14px;margin:0 0 4px}canvas{width:100%;height:210px;display:block}
.stat{display:flex;flex-wrap:wrap;gap:6px 18px;margin:6px 0 10px}.stat b{font-variant-numeric:tabular-nums}
.leg span{margin-right:12px}.mut{color:var(--mut)}
</style></head><body>
<h1>CAFA6 training monitor <span class="mut" id="upd"></span></h1>
<div>Run: <select id="run"></select> <span class="mut" id="meta"></span></div>
<div class="stat" id="stat"></div>
<div class="row" id="panels"></div>
<script>
const ASPECTS=["MF","BP","CC"], COL={train:"--c0",val:"--c1",fm:"--c2",mi:"--c0"};
let cur=null;
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
function fmt(x,d){return x==null?"-":Number(x).toFixed(d)}
function hms(s){if(s==null)return"-";s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return(h?h+"h ":"")+m+"m "+(s%60)+"s"}
function draw(cv,series,ymin){
  const r=window.devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;cv.width=w*r;cv.height=h*r;
  const g=cv.getContext("2d");g.scale(r,r);g.clearRect(0,0,w,h);
  let xs=[],ys=[];series.forEach(s=>s.pts.forEach(p=>{if(p[1]!=null){xs.push(p[0]);ys.push(p[1])}}));
  if(!xs.length){g.fillStyle=css("--mut");g.fillText("chua co du lieu",10,20);return}
  let x0=Math.min(...xs),x1=Math.max(...xs),y0=ymin!=null?ymin:Math.min(...ys),y1=Math.max(...ys);
  if(x1==x0)x1=x0+1;if(y1==y0)y1=y0+1;const L=44,B=18,T=6,R=6;
  const X=x=>L+(x-x0)/(x1-x0)*(w-L-R),Y=y=>h-B-(y-y0)/(y1-y0)*(h-B-T);
  g.strokeStyle=css("--grid");g.fillStyle=css("--mut");g.font="11px system-ui";
  for(let i=0;i<=4;i++){const y=y0+(y1-y0)*i/4;g.beginPath();g.moveTo(L,Y(y));g.lineTo(w-R,Y(y));g.stroke();g.fillText(y.toPrecision(3),2,Y(y)+4)}
  g.fillText(x0.toFixed(0),L,h-3);g.fillText(x1.toFixed(0),w-R-20,h-3);
  series.forEach(s=>{g.strokeStyle=css(s.col);g.lineWidth=1.6;g.beginPath();let st=false;
    s.pts.forEach(p=>{if(p[1]==null)return;const x=X(p[0]),y=Y(p[1]);st?g.lineTo(x,y):g.moveTo(x,y);st=true});g.stroke();
    s.pts.forEach(p=>{if(p[1]==null||!s.dots)return;g.fillStyle=css(s.col);g.beginPath();g.arc(X(p[0]),Y(p[1]),2.5,0,7);g.fill()})});
}
function panel(id,title,legend){let el=document.getElementById(id);if(!el){el=document.createElement("div");el.className="card";el.id=id;
  el.innerHTML="<h2>"+title+"</h2><div class='leg mut'>"+legend+"</div><canvas></canvas>";document.getElementById("panels").appendChild(el)}return el.querySelector("canvas")}
function render(lines){
  const by={};lines.forEach(l=>{(by[l.aspect||"-"]=by[l.aspect||"-"]||[]).push(l)});
  const last=lines[lines.length-1]||{},start=lines.find(l=>l.event=="start")||{},end=lines.find(l=>l.event=="end");
  const stp=lines.filter(l=>l.event=="step").pop()||{};
  document.getElementById("meta").textContent=(start.config?JSON.stringify(start.config):"")+(start.val_subset?"  val subset: "+JSON.stringify(start.val_subset):"");
  document.getElementById("stat").innerHTML=["aspect: <b>"+(last.aspect||"-")+"</b>","epoch: <b>"+(last.epoch!=null?last.epoch:"-")+"</b>",
    "train loss: <b>"+fmt(stp.train_loss,4)+"</b>","samples/s: <b>"+fmt(stp.samples_per_s,0)+"</b>","VRAM: <b>"+fmt(stp.vram_mib,0)+" MiB</b>",
    "ETA: <b>"+hms(last.eta_s!=null?last.eta_s:stp.eta_s)+"</b>","state: <b>"+(end?"xong":"dang chay")+"</b>"].map(x=>"<span>"+x+"</span>").join("");
  const ex=lines.filter(l=>l.event=="extract");
  if(ex.length){const e=ex[ex.length-1];
    document.getElementById("stat").innerHTML=["da xong: <b>"+e.done+" / "+e.total+" ("+(100*e.done/e.total).toFixed(1)+"%)</b>","cache hit: <b>"+e.cache_hits+"</b>","seq/s: <b>"+fmt(e.seq_per_s,2)+"</b>","RAM dinh: <b>"+fmt(e.peak_ram_gib,2)+" GiB</b>","VRAM dinh: <b>"+fmt(e.peak_vram_gib,2)+" GiB</b>","ETA: <b>"+hms(e.eta_s)+"</b>","state: <b>"+(end?"xong":"dang chay")+"</b>"].map(x=>"<span>"+x+"</span>").join("");
    draw(panel("ex-done","Protein da xong","<span style='color:var(--c0)'>done</span>"),[{pts:ex.map(l=>[l.elapsed_s,l.done]),col:"--c0"}],0);
    draw(panel("ex-rate","Toc do (seq/s tich luy)","<span style='color:var(--c1)'>seq/s</span>"),[{pts:ex.map(l=>[l.elapsed_s,l.seq_per_s]),col:"--c1"}],0);
    draw(panel("ex-eta","ETA con lai (s)","<span style='color:var(--c2)'>eta_s</span>"),[{pts:ex.map(l=>[l.elapsed_s,l.eta_s]),col:"--c2"}],0);}
  ASPECTS.forEach(a=>{const L=by[a]||[];if(!L.length&&!document.getElementById("loss-"+a))return;
    const st=L.filter(l=>l.event=="step").map(l=>[l.step,l.train_loss]);
    const ep=L.filter(l=>l.event=="epoch");
    draw(panel("loss-"+a,"Loss "+a,"<span style='color:var(--c0)'>train (step)</span><span style='color:var(--c1)'>validation (epoch)</span>"),
      [{pts:st,col:"--c0"},{pts:ep.map(l=>[l.step,l.val_loss]),col:"--c1",dots:1}],0);
    draw(panel("fm-"+a,"Weighted F-max "+a+" (val subset)","<span style='color:var(--c2)'>macro</span><span style='color:var(--c0)'>micro</span>"),
      [{pts:ep.map(l=>[l.step,l.fmax_macro]),col:"--c2",dots:1},{pts:ep.map(l=>[l.step,l.fmax_micro]),col:"--c0",dots:1}],0)});
}
async function tick(){
  try{const runs=await (await fetch("/api/runs",{cache:"no-store"})).json();const sel=document.getElementById("run");
    if(sel.options.length!=runs.length||[...sel.options].some((o,i)=>o.value!=runs[i].run)){const keep=sel.value;sel.innerHTML="";
      runs.forEach(r=>{const o=document.createElement("option");o.value=r.run;o.textContent=r.run+(r.done?" (xong)":"");sel.appendChild(o)});if(keep)sel.value=keep}
    else runs.forEach((r,i)=>{sel.options[i].textContent=r.run+(r.done?" (xong)":"")});
    if(!sel.value&&runs.length)sel.value=runs[0].run;
    if(sel.value!==cur){cur=sel.value;document.getElementById("panels").innerHTML=""}
    if(cur){const lines=await (await fetch("/api/log?run="+encodeURIComponent(cur),{cache:"no-store"})).json();render(lines)}
    document.getElementById("upd").textContent="cap nhat "+new Date().toLocaleTimeString();
  }catch(e){document.getElementById("upd").textContent="loi: "+e}
}
document.getElementById("run").addEventListener("change",tick);tick();setInterval(tick,2000);
</script></body></html>
"""


def list_runs(root: Path) -> list[dict]:
    runs = []
    for log in root.glob(f"*/{LOG_NAME}"):
        lines = read_log(log)
        runs.append({"run": log.parent.name, "mtime": log.stat().st_mtime, "n_lines": len(lines),
                     "done": any(rec.get("event") == "end" for rec in lines)})
    runs.sort(key=lambda r: -r["mtime"])
    return runs


def make_handler(root: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/api/runs":
                self._send(200, json.dumps(list_runs(root)).encode(), "application/json")
            elif u.path == "/api/log":
                run = parse_qs(u.query).get("run", [""])[0]
                if not _RUN_RE.match(run):
                    self._send(400, b"bad run id", "text/plain")
                    return
                self._send(200, json.dumps(read_log(root / run / LOG_NAME)).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *args):  # keep the container log quiet
            pass

    return Handler


def serve(root, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(Path(root)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Live training dashboard")
    ap.add_argument("--root", default="artifacts/training")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside Docker (publish with -p 127.0.0.1:PORT:PORT)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    srv = serve(args.root, args.host, args.port)
    print(f"dashboard on http://{args.host}:{args.port}/ reading {args.root}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
