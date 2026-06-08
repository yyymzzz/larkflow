"""Auto-editing agent (demo) — 小云雀-style: instruction + clips → edit plan.

Showcases: multi-agent (planner / executor / critic) with a REAL revision loop — the
critic rejects an over-length cut and the supervisor re-plans tighter. Offline, it emits
an EDL + ffmpeg commands from a transcript. `transcribe()` (faster-whisper) feeds the ASR in;
`render()` runs ffmpeg to actually cut real clips out — the offline harness/critic logic stays
testable without any media or models.
"""
from __future__ import annotations
import json
import re

from larkflow import MockLLM, LLMResponse, ToolRegistry, Supervisor, Tracer

# A tiny transcript: list of {start, end, text}. In production this comes from faster-whisper.
DEMO_TRANSCRIPT = [
    {"start": 0.0, "end": 6.0, "text": "大家好，今天聊 AI agent 的 harness 怎么做"},
    {"start": 6.0, "end": 14.0, "text": "先说 RAG，检索增强让回答更准"},
    {"start": 14.0, "end": 20.0, "text": "中间这段是闲聊，跳过"},
    {"start": 20.0, "end": 30.0, "text": "重点来了：多 agent 协同 planner executor critic"},
    {"start": 30.0, "end": 40.0, "text": "还有上下文压缩 compaction，省 token 的关键"},
    {"start": 40.0, "end": 46.0, "text": "最后总结，谢谢观看"},
]


class AutoEditAgent:
    def __init__(self, transcript=None, target_seconds: float = 20.0, tracer: Tracer | None = None) -> None:
        self.transcript = transcript or DEMO_TRANSCRIPT
        self.target = target_seconds
        self.tracer = tracer or Tracer()
        self.keywords = ["RAG", "agent", "compaction", "harness"]
        self.session: dict = {"highlights": [], "edl": None}
        self.tools = ToolRegistry()
        self.tools.add(
            "pick_highlights", self._pick,
            "Select transcript segments matching keywords up to max_seconds.",
            {"type": "object",
             "properties": {"keywords": {"type": "array"}, "max_seconds": {"type": "number"}}},
        )
        self.tools.add("build_edl", self._build_edl,
                       "Build an EDL + ffmpeg commands from the picked highlights.", {})

    def _pick(self, keywords, max_seconds) -> dict:
        kws = [k.lower() for k in keywords]
        picked, total = [], 0.0
        for seg in self.transcript:
            dur = seg["end"] - seg["start"]
            if any(k in seg["text"].lower() for k in kws) and total + dur <= max_seconds:
                picked.append(seg)
                total += dur
        self.session["highlights"] = picked
        return {"count": len(picked), "seconds": round(total, 1)}

    def _build_edl(self) -> dict:
        hi = self.session["highlights"]
        total = round(sum(s["end"] - s["start"] for s in hi), 1)
        edl = [{"in": s["start"], "out": s["end"], "text": s["text"]} for s in hi]
        # re-encode (not -c copy) so cuts are frame-accurate at arbitrary timestamps — matches render()
        cmds = [f'ffmpeg -y -i input.mp4 -ss {s["start"]} -to {s["end"]} -c:v libx264 -c:a aac clip_{i}.mp4'
                for i, s in enumerate(hi)]
        self.session["edl"] = {"edl": edl, "duration": total, "ffmpeg": cmds}
        return self.session["edl"]

    def _policy(self, messages, tools):
        sys = messages[0]["content"].lower()
        user = messages[-1]["content"]
        if "planner" in sys:
            max_s = self.target if "FIX" in user else 999  # first try greedy; trim after critic
            steps = [
                {"tool": "pick_highlights", "args": {"keywords": self.keywords, "max_seconds": max_s}},
                {"tool": "build_edl", "args": {}},
            ]
            return LLMResponse(text=json.dumps(steps))
        if "critic" in sys:
            m = re.search(r'"duration":\s*([0-9.]+)', user)
            if not m:
                return LLMResponse(text=json.dumps({"passed": False, "feedback": "no EDL produced"}))
            dur = float(m.group(1))
            if dur > self.target:
                return LLMResponse(text=json.dumps(
                    {"passed": False, "feedback": f"exceeds target {self.target}s (got {dur}s), trim to target"}))
            return LLMResponse(text=json.dumps({"passed": True, "feedback": ""}))
        return LLMResponse(text="{}")

    def run(self, instruction: str) -> dict:
        sup = Supervisor(MockLLM(self._policy), self.tools, tracer=self.tracer, max_revisions=2)
        out = sup.run(f"{instruction} (target {self.target}s)")
        out["edl"] = self.session["edl"]
        return out


# ───────────────────── real I/O: ASR in (faster-whisper) · ffmpeg out (P2) ─────────────────────
def transcribe(audio_or_video: str, model_size: str = "base") -> list[dict]:
    """Real ASR via faster-whisper → [{start, end, text}] — the transcript the agent edits.

    Lazy import; needs `pip install faster-whisper` and a file containing speech. Offline demos &
    tests use DEMO_TRANSCRIPT instead, so the harness/critic logic needs no media or model download.
    """
    from faster_whisper import WhisperModel  # lazy, optional
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_or_video)
    return [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]


def render(edl: dict, input_video: str, out_dir: str = "out", *, concat: bool = True) -> dict:
    """Execute an EDL against a real video with ffmpeg → real clip files (+ an optional reel).

    The agent/critic decide WHAT to cut (offline, tested); ffmpeg actually cuts it here. Each
    segment is re-encoded so cuts are frame-accurate at arbitrary timestamps. Needs ffmpeg on PATH.
    Returns {"clips": [paths], "reel": path | None}.
    """
    import os
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not on PATH — install ffmpeg to render (the EDL still works offline).")
    os.makedirs(out_dir, exist_ok=True)
    clips = []
    for i, seg in enumerate(edl["edl"]):
        clip = os.path.join(out_dir, f"clip_{i}.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_video, "-ss", str(seg["in"]), "-to", str(seg["out"]),
             "-c:v", "libx264", "-c:a", "aac", "-loglevel", "error", clip],
            check=True, timeout=180, stdin=subprocess.DEVNULL,   # don't inherit stdin → no block in non-interactive envs
        )
        clips.append(clip)
    reel = None
    if concat and clips:
        listfile = os.path.join(out_dir, "concat.txt")
        with open(listfile, "w", encoding="utf-8") as f:
            for c in clips:
                f.write(f"file '{os.path.basename(c)}'\n")
        reel = os.path.join(out_dir, "highlight_reel.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", listfile,
             "-c", "copy", "-loglevel", "error", reel],
            check=True, timeout=180, stdin=subprocess.DEVNULL,
        )
    return {"clips": clips, "reel": reel}
