"""Auto-editing agent → REAL ffmpeg output (P2 真出片 demo).

Generates a throwaway test clip, lets the multi-agent planner/executor/critic pick highlights
(with a real revision when the first cut runs long), then renders actual clips + a concatenated
highlight reel with ffmpeg. Needs ffmpeg on PATH. For real speech → transcript, see `transcribe()`.

    python examples/run_auto_editor_render.py
"""
import os
import subprocess
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from apps.auto_editor import AutoEditAgent, render  # noqa: E402


def main() -> None:
    out_dir = os.path.join(ROOT, "examples", "_render_out")
    os.makedirs(out_dir, exist_ok=True)
    test_video = os.path.join(out_dir, "test_input.mp4")
    # self-contained throwaway 46s test clip (color pattern + tone)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=46",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=46",
         "-c:v", "libx264", "-c:a", "aac", "-loglevel", "error", test_video],
        check=True,
    )
    res = AutoEditAgent(target_seconds=20.0).run("剪一条高光，突出 RAG 和 agent")
    print(f"plan: {len(res['edl']['edl'])} segments, {res['edl']['duration']}s "
          f"(critic forced {res.get('revisions', 0)} revision)")
    out = render(res["edl"], test_video, out_dir=out_dir)
    print(f"rendered {len(out['clips'])} clips → {os.path.relpath(out['reel'], ROOT)}")
    print("(swap the test clip for a real video with speech + transcribe() for a real cut)")


if __name__ == "__main__":
    main()
