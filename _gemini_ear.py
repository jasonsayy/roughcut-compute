#!/usr/bin/env python3
"""Gemini as EAR (second opinion, no PASS authority): listen to a render, report
second-voice moments + unsmooth cuts with MM:SS (treat timestamps as ±5s hints)."""
import sys, os, subprocess, shutil, tempfile, base64, json, requests
FF=os.environ.get("ROUGHCUT_FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
# CLOUD/CI: key from env first (orchestrator sets GEMINI_API_KEY); fall back to the
# studio .env.local only if that file actually exists (it won't in CI).
KEY=os.environ.get("GEMINI_API_KEY")
_ENV=os.environ.get("ROUGHCUT_STUDIO_ENV", os.path.expanduser("~/Downloads/jason-agent/studio/.env.local"))
if not KEY and os.path.exists(_ENV):
    for line in open(_ENV):
        if line.startswith("GEMINI_API_KEY="): KEY=line.strip().split("=",1)[1]
assert KEY, "no GEMINI_API_KEY (env or studio .env.local)"
PROMPT=("You are a professional audio QC listener for talking-head short videos. "
"This should be ONE male speaker (Malaysian Chinese, code-switching) speaking continuously to camera. "
"Listen carefully and report: (1) EVERY moment you hear a SECOND person's voice — even faint, "
"in the background, under the main voice, between sentences, feeding lines, or a different-pitch "
"interjection. (2) Every moment that sounds like a BAD EDIT: abrupt cut mid-word, unnatural pause, "
"robotic rhythm, repeated content, or jarring joint. "
"Format: one line per finding: MM:SS | second-voice OR bad-edit | what you heard (quote words if any) | confidence high/med/low. "
"If genuinely none, say CLEAN. Do not invent findings.")
for path in sys.argv[1:]:
    t=tempfile.mktemp(suffix=".m4a")
    subprocess.run([FF,"-y","-v","error","-i",path,"-vn","-c:a","aac","-b:a","64k","-ac","1",t],check=True)
    data=base64.b64encode(open(t,"rb").read()).decode()
    os.remove(t)
    body={"contents":[{"parts":[{"text":PROMPT},{"inline_data":{"mime_type":"audio/mp4","data":data}}]}]}
    MODEL=os.environ.get("GEMINI_EAR_MODEL","gemini-flash-latest")
    import time
    for attempt in range(6):
        r=requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={KEY}",
                        json=body,timeout=300)
        j=r.json()
        code=j.get("error",{}).get("code") if isinstance(j,dict) else None
        if r.status_code in (503,429) or code in (503,429):
            time.sleep(20*(attempt+1)); continue
        break
    try: txt=j["candidates"][0]["content"]["parts"][0]["text"]
    except Exception: txt=json.dumps(j)[:500]
    print(f"===== {os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}\n{txt}\n")
