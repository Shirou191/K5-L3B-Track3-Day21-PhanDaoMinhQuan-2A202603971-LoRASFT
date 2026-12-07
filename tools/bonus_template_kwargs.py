#!/usr/bin/env python3
"""Bonus · what changes when llama-server is NOT sent enable_thinking=false?

Controlled version of `steps/4_export.py --no-template-kwargs`: one GGUF file, one machine, the same dev
tasks and k, and ONE difference between the two runs: whether chat_template_kwargs={"enable_thinking": false}
is sent. (Re-running step 4 would also re-export and overwrite results/export.json.)

    python tools/bonus_template_kwargs.py --gguf D:/Downloads/n21-Q4_K_M.gguf --limit 30

Writes results/bonus-kwargs-on.json, results/bonus-kwargs-off.json and results/bonus_template_kwargs.json.
"""
import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import labkit.prompts as P  # noqa: E402
from labkit import data, evaluate, export  # noqa: E402
from labkit.generate import ServerBackend, _to_openai  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--limit", type=int, default=30)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--server", help="llama-server binary (default: PATH, then .llama-bin/, then download on Linux)")
ap.add_argument("--ngl", type=int, default=0, help="GPU layers for llama-server (Kaggle/Colab GPU: 99)")
a = ap.parse_args()


def find_server():
    if a.server:
        return a.server
    found = shutil.which("llama-server") or next(
        (str(p) for p in (ROOT / ".llama-bin").rglob("llama-server*") if p.suffix in ("", ".exe") and p.is_file()), None)
    return found or export.fetch_binaries()["server"]      # Linux/Colab/Kaggle: pinned prebuilt build


server_bin = find_server()
print(f"llama-server: {server_bin} · -ngl {a.ngl}")

gguf = Path(a.gguf)
dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == "tool"][: a.limit]
orig_kwargs = P.chat_kwargs
(ROOT / "out").mkdir(exist_ok=True)


def probe(url, kwargs, n=3):
    """Raw replies for the first n tasks: does the model think, and where does the thinking end up?"""
    out = []
    for t in dev[:n]:
        msgs = [{"role": "system", "content": P.system_prompt("tool", "zero", None)}, {"role": "user", "content": t["user"]}]
        body = {"messages": _to_openai(msgs), "temperature": 0.0, "max_tokens": 160, "tools": P.tools_for("tool")}
        if kwargs is not None:
            body["chat_template_kwargs"] = kwargs
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            j = json.loads(r.read())
        ch = j["choices"][0]
        m = ch["message"]
        out.append({"task_id": t["task_id"], "finish_reason": ch.get("finish_reason"),
                    "completion_tokens": j.get("usage", {}).get("completion_tokens"),
                    "reasoning_content": (m.get("reasoning_content") or "")[:300],
                    "content": (m.get("content") or "")[:300],
                    "tool_calls": [c["function"]["name"] for c in m.get("tool_calls") or []]})
    return out


runs = {}
for name, kw in (("on", orig_kwargs), ("off", lambda: {})):
    P.chat_kwargs = kw
    print(f"\n== template kwargs {name}: {kw()} ==", flush=True)
    with export.Server(server_bin, gguf, port=a.port, gpu_layers=a.ngl) as srv:
        r = evaluate.run(ServerBackend(srv.url, label=gguf.name), dev, "tool", mode="zero", k=a.k, label="live")
        r["probe"] = probe(srv.url, kw() or None)
    trials = r["trials"]
    calls = sum(t["turns"] for t in trials)
    r["name"] = f"bonus-kwargs-{name}"
    r["gguf"] = gguf.name
    r["template_kwargs"] = kw()
    r["completion_tokens_per_call"] = round(sum(t["completion_tokens"] for t in trials) / max(1, calls), 1)
    r["calls"] = calls
    evaluate.save(r, r["name"])
    runs[name] = r
    print(evaluate.table([r]), flush=True)

on, off = runs["on"], runs["off"]
assert on["task_ids"] == off["task_ids"]
summary = {
    "gguf": gguf.name, "n_tasks": len(dev), "k": a.k, "backend": f"llama-server b12977 --jinja, -ngl {a.ngl}",
    "kwargs_on": {"pass_k": on["pass_k"], "pass1": on["pass1"], "format": on["format"],
                  "completion_tokens_per_call": on["completion_tokens_per_call"], "tokens_per_solved": on["tokens_per_solved"],
                  "wall_s": on["wall_s"], "failures": on["failures"][:4]},
    "kwargs_off": {"pass_k": off["pass_k"], "pass1": off["pass1"], "format": off["format"],
                   "completion_tokens_per_call": off["completion_tokens_per_call"], "tokens_per_solved": off["tokens_per_solved"],
                   "wall_s": off["wall_s"], "failures": off["failures"][:4]},
    "delta_pass_k": round(off["pass_k"] - on["pass_k"], 4),
    "probe_off": off["probe"], "probe_on": on["probe"],
}
(ROOT / "results" / "bonus_template_kwargs.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if not k.startswith("probe")}, ensure_ascii=False, indent=1))
