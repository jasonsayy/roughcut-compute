#!/Users/jasonsay/.claude/skills/ai-edit/.venv/bin/python
"""
roughcut.py — ONE entrypoint for the validated IP rough-cut pipeline (2026-07-03).
Orchestration only: it wires the proven pieces (cutgen.py / qc_gates.py /
_gemini_ear.py / _measure_gaps.py / transcribe_assemblyai.py) — it does NOT
reimplement any of them. Operating manual = PLAYBOOK.md (read it).

    roughcut.py <raw_video_path> [--name vXXXX]     # new video, phases 0..6
    roughcut.py <name>                              # resume by name (state file)
    roughcut.py <name> --check [--render PATH]      # re-verify loop: phases 4-6 only
    roughcut.py <name> --force                      # redo everything
    roughcut.py <name> --from-phase 3               # redo phase 3 onward

Phases (idempotent — each skips if its outputs exist; state in
analysis/<name>/roughcut_state.json):
  0 ingest      probe (fps/duration/audio, DEAD-CHANNEL detect -> auto mono-pan,
                the IMG_5618 lesson) + extract 16k wav + write paths.json
  1 preprocess  AssemblyAI transcript + 10ms energy map/dips + Light-ASD (~15 min)
  2 script      HALT: operator READS the transcript and hand-writes
                analysis/<name>/script.json (canonical beats). NEVER blind-cluster.
  3 cut         cutgen.py <name> --p70-slack 8.5 (subprocess; renders ROUGH.mp4
                + runs its own bootstrapped-voiceprint verify)
  4 gates       fresh render transcript -> qc_gates.py (B/C/D) + standalone
                cutgen verify + gap stats (pacing spec: median 0.20-0.45s)
  5 ear         _gemini_ear.py x3 (quota-exhausted -> PENDING, never blocks);
                findings are printed for the OPERATOR to route (override surgery)
  6 report      ROUGHCUT_STATUS.md: per-line mode/cov/spans, gate verdicts,
                known-unrecoverable list, PENDING items. Honest status only.

Lark ingest: this script accepts a LOCAL path only. If the raw lives in Lark
Drive, download it first (memory `lark_drive_binary_download.md`: MCP can list
but not download — decrypt storage.json user_access_token, then
`curl -L -H "Authorization: Bearer <token>" .../drive/v1/files/<file_token>/download -o raw.mov`)
and pass the downloaded path here.

DELIVERY RULE (locked 2026-07-02): builder PASS is never delivery-grade.
Delivery = this pipeline PASS -> fresh audit-manager sign-off -> Jason ear.

WORKER MODE (studio web tool, 2026-07-03):
  --headless            never halts; phase 2 script.json is written by an LLM
                        (claude-sonnet-5, prompt validated >=85% beat agreement
                        vs the 4 hand-written scripts; --regress-scriptwriter re-runs
                        that regression)
  --status-json PATH    machine-readable progress + outputs manifest for the worker
  exit codes: 0 = done clean | 2 = done with flags (needs human surgery; details
              in status json needs_attention) | 1 = error | 3 = interactive halt
              (phase 2, non-headless only)
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

BASE = Path(__file__).resolve().parent
# CLOUD/CI ADAPTATION: every launcher path the orchestrator hardcoded to Mac is now
# env-overridable so the whole pipeline can run inside ONE merged venv. In CI set
# ROUGHCUT_VPY=python ROUGHCUT_ASD_PY=python (both point at the single merged env);
# ffmpeg/ffprobe resolve via env -> PATH (shutil.which) -> Homebrew default.
FF = os.environ.get("ROUGHCUT_FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = os.environ.get("ROUGHCUT_FFPROBE") or shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
VPY = os.environ.get("ROUGHCUT_VPY", os.path.expanduser("~/.claude/skills/ai-edit/.venv/bin/python"))
AAI_HELPER = os.environ.get("ROUGHCUT_AAI_HELPER", str(BASE / "helpers" / "transcribe_assemblyai.py"))
ASD_DIR = BASE / "Light-ASD"
ASD_PY = Path(os.environ.get("ROUGHCUT_ASD_PY", str(ASD_DIR / ".venv/bin/python")))
QUIET_DB = 9.0        # dips = within floor+9dB (must match cutgen.py QUIET_DB)
DIP_MIN_S = 0.12      # >=120ms quiet valleys
DEAD_CH_DB = 15.0     # per-channel mean_volume imbalance -> dead channel
P70_SLACK = "8.5"     # validated on the 2026-07-02 batch (default 4.0 cost 2 lines)
# Jason's TWO ear-locked specs conflict: the original pacing spec said gap
# median 0.2-0.45, but his later 8/10-round spec fixed lead=0.25-0.40 +
# tail=0.15-0.20, which SUMS to 0.40-0.60 per joint — so the render was built
# to a target the gate then flagged on every video (v4 0.59 / v5 0.55 = false
# alarms). Align the gate with the later (more specific) spec: band 0.25-0.55,
# matching his own 硬上限 0.55s. 2026-07-07.
GAP_SPEC = (0.25, 0.55)
SCRIPT_MODEL = os.environ.get("ROUGHCUT_SCRIPT_MODEL", "claude-sonnet-5")
_SECOND_EAR_TXT = ""   # set by phase 2 when transcripts/second_ear.txt exists
STUDIO_ENV = os.environ.get("ROUGHCUT_STUDIO_ENV", os.path.expanduser("~/Downloads/jason-agent/studio/.env.local"))

def log(msg): print(f"[roughcut] {msg}", flush=True)

# --------------------------- status json (worker feed) ---------------------------
_STATUS = {"path": None, "name": None}
_PHASE_PCT = {"p0": 5, "p1": 45, "p2": 50, "p3": 80, "p4": 90, "p5": 95, "p6": 100}

def write_status(phase, status, percent=None, error=None, outputs=None, needs_attention=None):
    """Best-effort machine-readable state for the unattended worker. Never raises."""
    if not _STATUS["path"]: return
    try:
        doc = dict(name=_STATUS["name"], updated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   phase=phase, percent=percent if percent is not None else _PHASE_PCT.get(phase, 0),
                   status=status, error=error, outputs=outputs or {},
                   needs_attention=needs_attention or [])
        json.dump(doc, open(_STATUS["path"], "w"), indent=1, ensure_ascii=False)
    except Exception as e:
        print(f"[roughcut] (status-json write failed: {e})", flush=True)

def die(msg, code=1):
    print(f"[roughcut] ❌ {msg}", flush=True)
    write_status("error", "error", error=msg)
    sys.exit(code)

def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], **kw)

def md5_8(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()[:8]

# ------------------------------ state ------------------------------
def state_path(name): return BASE / "analysis" / name / "roughcut_state.json"

def load_state(name):
    p = state_path(name)
    return json.load(open(p)) if p.exists() else {"name": name, "phases": {}}

def save_state(st):
    p = state_path(st["name"]); p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(st, open(p, "w"), indent=1, ensure_ascii=False)

def mark(st, phase, **info):
    st["phases"][phase] = dict(done=True, at=time.strftime("%Y-%m-%d %H:%M:%S"), **info)
    save_state(st)

def phase_done(st, phase, outputs):
    """done = state says done AND every listed output exists on disk."""
    return st["phases"].get(phase, {}).get("done") and all(Path(o).exists() for o in outputs)

# ------------------------------ paths ------------------------------
def derive_name(raw):
    m = re.match(r"IMG_(\d+)", Path(raw).stem, re.I)
    if m: return "v" + m.group(1)
    return re.sub(r"[^a-z0-9_]", "", Path(raw).stem.lower()) or "video"

def paths_for(name, raw=None):
    """Pipeline paths. raw=None -> resume mode, read from paths.json."""
    an = BASE / "analysis" / name
    pj = an / "paths.json"
    if raw is None:
        if pj.exists():
            raw = json.load(open(pj))["raw"]
        else:
            # pre-orchestrator videos (v5532 era) used cutgen's default convention
            digits = re.sub(r"\D", "", name)
            cand = Path.home() / "Downloads/ip-roughcut-data/batch1" / f"IMG_{digits}.MOV"
            if not cand.exists():
                die(f"no {pj} and no conventional raw {cand} — pass the raw video path")
            raw = cand
    raw = Path(raw).resolve()
    return dict(
        name=name, an=an, raw=raw, paths_json=pj,
        wav=raw.parent / f"_{name}_16k.wav",
        transcript=an / "transcripts" / f"{raw.stem}.json",
        second_ear=an / "transcripts" / "second_ear.txt",
        script=an / "script.json",
        energy=BASE / f"_energy10ms_{name}.npz",
        dips=BASE / f"_dips_{name}.json",
        demo_mp4=ASD_DIR / "demo" / f"{name}.mp4",
        pywork=ASD_DIR / "demo" / name / "pywork",
        render=an / "ROUGH.mp4",
        takes=an / "rough_takes.json",
        overrides=BASE / f"_{name}_overrides.json",
    )

# ============================ phase 0: ingest ============================
def probe_audio_layout(raw):
    """Return (n_streams, per-stream channel counts, fps, duration)."""
    r = run([FFPROBE, "-v", "error", "-show_entries",
             "stream=index,codec_type,channels,r_frame_rate:format=duration",
             "-of", "json", raw], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    vids = [s for s in j["streams"] if s["codec_type"] == "video"]
    auds = [s for s in j["streams"] if s["codec_type"] == "audio"]
    def _fps(s):  # ffprobe rational like "30000/1001" — parse, never eval
        try:
            num, _, den = s.partition("/")
            return float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            return 0.0
    fps = _fps(vids[0]["r_frame_rate"]) if vids else 0.0
    dur = float(j["format"]["duration"])
    return auds, fps, dur

def mean_volume(raw, af=None, astream=0):
    cmd = [FF, "-v", "info", "-i", raw, "-map", f"0:a:{astream}"]
    if af: cmd += ["-af", f"{af},volumedetect"]
    else:  cmd += ["-af", "volumedetect"]
    cmd += ["-f", "null", "-"]
    r = run(cmd, capture_output=True, text=True)
    m = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", r.stderr)
    return float(m.group(1)) if m else -91.0

def phase0_ingest(P, st):
    outs = [P["wav"], P["paths_json"]]
    if phase_done(st, "p0", outs):
        log("phase 0 ingest: SKIP (outputs exist)"); return
    raw = P["raw"]
    if not raw.exists(): die(f"raw not found: {raw}")
    auds, fps, dur = probe_audio_layout(raw)
    if not auds: die("raw has no audio stream")
    log(f"phase 0: {raw.name}  dur={dur:.1f}s fps={fps:.2f} "
        f"audio_streams={len(auds)} ch={[a.get('channels') for a in auds]}")
    # pick loudest audio STREAM (IMG_5618 class: dual-track, one dead)
    a_idx, note = 0, "single-stream"
    if len(auds) > 1:
        vols = [mean_volume(raw, astream=i) for i in range(len(auds))]
        a_idx = int(max(range(len(vols)), key=lambda i: vols[i]))
        note = f"multi-stream vols={vols} -> use a:{a_idx}"
        log(f"phase 0: {note}")
    # inside that stream: dead CHANNEL detect -> pan to the live one
    nch = int(auds[a_idx].get("channels", 1))
    af = None
    if nch >= 2:
        chv = [mean_volume(raw, af=f"pan=mono|c0=c{i}", astream=a_idx) for i in range(nch)]
        live = int(max(range(nch), key=lambda i: chv[i]))
        if max(chv) - min(chv) >= DEAD_CH_DB:
            af = f"pan=mono|c0=c{live}"
            note += f"; ch vols={chv} DEAD CHANNEL -> {af}"
            log(f"phase 0: dead channel detected (per-ch mean_volume {chv}) -> {af}")
        else:
            note += f"; ch vols={chv} balanced -> -ac 1 downmix"
    cmd = [FF, "-y", "-v", "error", "-i", raw, "-map", f"0:a:{a_idx}", "-vn",
           "-ar", "16000"]
    cmd += (["-af", af] if af else ["-ac", "1"])
    run(cmd + [P["wav"]], check=True)
    # paths.json: explicit overrides for cutgen --paths-json (raw may live anywhere,
    # name may not match the IMG_<digits> convention)
    P["an"].mkdir(parents=True, exist_ok=True)
    json.dump({"raw": str(raw), "wav": str(P["wav"]), "transcript": str(P["transcript"])},
              open(P["paths_json"], "w"), indent=1)
    mark(st, "p0", raw=str(raw), duration=round(dur, 2), fps=round(fps, 3),
         audio_note=note, wav=str(P["wav"]))
    log(f"phase 0 ingest: DONE -> {P['wav'].name}")

# ========================== phase 1: preprocess ==========================
def build_energy_dips(P):
    import numpy as np, soundfile as sf   # ai-edit venv (shebang)
    y, sr = sf.read(P["wav"])
    y = np.asarray(y, "float32")
    if y.ndim > 1: y = y[:, 0].copy()
    rms = np.sqrt(np.convolve(y**2, np.ones(400) / 400, "valid"))[::160]
    db = 20 * np.log10(rms + 1e-9)
    floor = float(np.percentile(db, 5))
    np.savez(P["energy"], db=db, hop_s=0.01, floor=floor)
    quiet = db < floor + QUIET_DB
    dips, i, n = [], 0, len(quiet)
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]: j += 1
            if (j - i) * 0.01 >= DIP_MIN_S:
                dips.append([round(i * 0.01, 2), round(j * 0.01, 2)])
            i = j
        else: i += 1
    json.dump(dips, open(P["dips"], "w"))
    log(f"phase 1: energy map {len(db)} frames floor={floor:.1f}dB, {len(dips)} dips")

def gemini_second_ear(P):
    """Full independent listen of the raw audio (Gemini 2.5 Pro multimodal) —
    one timestamped line per delivered sentence. Written to transcripts/second_ear.txt."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("no GEMINI_API_KEY")
    import base64, urllib.request
    mp3 = P["an"] / "transcripts" / "_second_ear.mp3"
    mp3.parent.mkdir(parents=True, exist_ok=True)
    run([FF, "-y", "-v", "error", "-i", str(P["raw"]), "-vn", "-ac", "1",
         "-ar", "16000", "-b:a", "40k", str(mp3)], check=True)
    if mp3.stat().st_size > 14_000_000:
        raise RuntimeError(f"audio too large for inline ({mp3.stat().st_size}B)")
    log("phase 1a2: Gemini second ear listening to the full raw...")
    b64 = base64.b64encode(mp3.read_bytes()).decode()
    prompt = ("這是短視頻拍攝現場 raw 音頻：IP 對鏡頭唸口播稿（每句常重錄多次），旁邊導演會餵詞。"
              "請完整轉錄成一行一句、行首帶 [分:秒] 時間戳。包含所有重錄；聽得出是導演低聲餵詞的行，"
              "行首標 [導]。不要總結、不要去重、不要漏任何一句。")
    body = json.dumps({"contents": [{"parts": [
        {"text": prompt},
        {"inline_data": {"mime_type": "audio/mp3", "data": b64}}]}]}).encode()
    last = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-pro:generateContent?key={key}",
                data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.loads(r.read().decode())
            txt = j["candidates"][0]["content"]["parts"][0]["text"]
            if len(txt) < 50:
                raise RuntimeError(f"second ear too short: {txt[:80]!r}")
            P["second_ear"].write_text(txt)
            log(f"phase 1a2: second ear DONE ({len(txt)} chars)")
            return
        except Exception as e:
            last = e; time.sleep(20)
    raise RuntimeError(f"second ear failed after 2 tries: {last}")


def phase1_preprocess(P, st, no_asd=False):
    outs = [P["transcript"], P["energy"], P["dips"]]
    asd_outs = [P["pywork"] / "scores.pckl", P["pywork"] / "tracks.pckl"]
    if phase_done(st, "p1", outs) and (no_asd or all(o.exists() for o in asd_outs)):
        log("phase 1 preprocess: SKIP (outputs exist)"); return
    # 1a transcript (helper caches by output path)
    if not P["transcript"].exists():
        log("phase 1a: AssemblyAI transcript (U3-Pro, KL glossary)...")
        run([VPY, AAI_HELPER, P["raw"], "--edit-dir", P["an"]], check=True)
    else:
        log("phase 1a: transcript cached")
    # 1a2 SECOND EAR (round-5 2026-07-09, Jason: no-script must still be 一句不漏):
    # AssemblyAI mis-hears fast/soft Malaysian-Chinese segments; whatever it
    # garbles vanishes from BOTH the script and the matching. Gemini listens to
    # the SAME audio independently (it heard everything AAI missed on 男生的朋友)
    # — the script-writer then uses it as a completeness map back onto AAI's
    # words. Non-fatal: no key / API down -> single-ear behaviour.
    if not P["second_ear"].exists():
        try:
            gemini_second_ear(P)
        except Exception as e:
            log(f"phase 1a2: second ear skipped (non-fatal): {e}")
    else:
        log("phase 1a2: second ear cached")
    # 1b energy + dips
    if not (P["energy"].exists() and P["dips"].exists()):
        build_energy_dips(P)
    else:
        log("phase 1b: energy/dips cached")
    # 1c Light-ASD (the on-screen-lips-match channel; ~15 min on M-series)
    if no_asd:
        log("phase 1c: Light-ASD SKIPPED (--no-asd) — spk gate disabled downstream")
    elif all(o.exists() for o in asd_outs):
        log("phase 1c: Light-ASD cached")
    else:
        # ASD_PY may be a real venv path (Mac) or a bare command on PATH (CI,
        # ROUGHCUT_ASD_PY=python → the single merged env). Accept either.
        if not (ASD_PY.exists() or shutil.which(str(ASD_PY))):
            die(f"Light-ASD venv missing ({ASD_PY}) — see HANDOFF for install, "
                f"or pass --no-asd to run without the lip gate")
        if not P["demo_mp4"].exists():
            log("phase 1c: downscaling raw -> Light-ASD/demo (608w @25fps)...")
            P["demo_mp4"].parent.mkdir(parents=True, exist_ok=True)  # CI: demo/ not in repo
            run([FF, "-y", "-v", "error", "-i", P["raw"],
                 "-vf", "scale=608:-2:flags=lanczos,fps=25",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "1", "-ar", "16000",
                 P["demo_mp4"]], check=True)
        log("phase 1c: Light-ASD running (budget ~15 min; face detect + ASD scoring)...")
        r = run([ASD_PY, "Columbia_test.py", "--videoName", P["name"],
                 "--videoFolder", "demo", "--pretrainModel", "weight/finetuning_TalkSet.model"],
                cwd=ASD_DIR)
        if r.returncode != 0 or not all(o.exists() for o in asd_outs):
            die("Light-ASD failed — inspect Light-ASD/demo/%s; or re-run with --no-asd" % P["name"])
    mark(st, "p1", transcript=str(P["transcript"]), asd="skipped" if no_asd else "done")
    log("phase 1 preprocess: DONE")

# ==================== LLM script writer (headless phase 2) ====================
def anthropic_auth():
    """Resolve an Anthropic API KEY (env -> keychain 'anthropic-api-key' ->
    studio .env.local). Returns headers dict or None. NOTE: the Claude Code OAuth
    keychain token is NOT usable for /v1/messages inference (probed 2026-07-03:
    429 on every call) — when no key exists we fall back to headless `claude -p`
    (subscription, $0, the BK8-factory-proven pattern)."""
    k = os.environ.get("ANTHROPIC_API_KEY")
    if k: return {"x-api-key": k}
    r = run(["security", "find-generic-password", "-s", "anthropic-api-key", "-w"],
            capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip(): return {"x-api-key": r.stdout.strip()}
    if os.path.exists(STUDIO_ENV):
        for line in open(STUDIO_ENV):
            if line.startswith("ANTHROPIC_API_KEY="):
                v = line.strip().split("=", 1)[1]
                if v: return {"x-api-key": v}
    return None

# Rules distilled from the 4 hand-written scripts (newvid/v6222/v5618/v5532) —
# validated by --regress-scriptwriter (target >=85% beat recall per video).
SCRIPT_WRITER_SYSTEM = """你是短视频口播 IP 的前期编导，任务是从 raw 拍摄的 ASR 逐字稿还原「正式脚本」（canonical beats）。

拍摄现场情况（重要）：IP（主角）对镜头逐句念稿；每句台词通常连续重录 2-4 次（结巴、口误、或导演说「再来」后重讲）；导演在旁边小声喂词（先低声念一遍这句，IP 跟着讲）和下指令；ASR 把所有人的声音混在同一条流里逐字转出。

你要先读懂整个故事，再输出 IP 实际交付的台词清单。规则：

1. 一个 beat = IP 一口气交付的一句完整的话（一个 breath group），按故事在 raw 里的顺序排列。
2. 绝不把多句合并成一个 beat：如果你发现自己要在一个 beat 里用逗号串起两三个完整句子，那就是并错了，拆开各写一条。宁可拆、不要并。
3. 但连珠炮式的排比短语（例如「强队输了啦假球 爆冷了假球 裁判给罚球假球」这种一口气连着轰完的）是一个 beat，照它连念的样子写成一条，不要拆散。
4. 每句台词只写一次：连续出现、意思相同只是措辞小异的段落 = 同一句的多个 takes（重录），只留一条，用讲得最完整、说对了的那次的字（口误版 vs 更正版，取更正版）。相邻两个 beat 若意思一样，你就是把 takes 当成了两句——删一条。
5. 刻意的排比句/副歌句（结构相似但关键词不同、推进故事的，如「错过一届」vs「错过一班」）是不同的 beat，各写一条，不要当成重录去重。
6. 只用 ASR 逐字稿里出现过的字词，逐字照抄（包括它的用字习惯、语气词、简繁混排、中英夹杂），不加任何标点符号，绝不改写、润色、纠错、翻译——下游做逐字对齐，你改一个字链条就断。
7. 丢弃：导演指令（再来、可以、预备、等一下、OK、卡……）、导演喂词、闲聊、没讲完的半截口误、纯语气词段。
8. beat 长度通常 8~45 字，典型总数 20~40 条。正式脚本的每一句都必须出现——开头的铺垫句、结尾的 punchline 都不能漏。
9. 半截起头不收：IP 讲到一半卡住重来的开头（如「兄弟，」「兄弟我最近...」这种没讲完的）绝不单独成 beat——只收讲完整的那次。
10. 【最重要：宁可多收，不可漏】漏掉一句正式台词是最严重的错误（比多收一条重录严重 10 倍）。输出前自查：把你的 beats 按顺序连起来默读一遍，故事若有断层、跳跃、缺环节，就是你漏了台词——回逐字稿里把那句找回来补上。

只输出 JSON 对象：{"beats": ["...", "...", ...]}，不要任何其他文字。"""

def _parse_beats(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m: raise ValueError(f"no JSON object in LLM output: {txt[:200]}")
    beats = json.loads(m.group(0))["beats"]
    assert isinstance(beats, list) and all(isinstance(x, str) and x.strip() for x in beats) \
        and 5 <= len(beats) <= 80, f"LLM beats failed sanity check (n={len(beats) if isinstance(beats, list) else '?'})"
    return [b.strip() for b in beats]

def _claude_p_beats(system, user_msg, attempts=3):
    """Headless subscription path (no API key). `--output-format json` returns a
    structured envelope whose `result` field is the model's final text only;
    `--allowedTools ""` forces a single tool-free turn so the subprocess claude
    can't fire user hooks / run the task tracker and just answers. (Probed
    2026-07-03: WITHOUT these flags a full agentic session occasionally replied
    in prose — even ran task.mjs — and broke JSON parse, crashing the job.)
    Retries with escalating JSON-only pressure; raises after `attempts`."""
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    hard = ("\n\n[SYSTEM] 你是 JSON API。回复的第一个字符必须是 {。只输出那一个 JSON 对象，"
            "不要任何解释、前后缀、打卡或工具调用。")
    last = ""
    for i in range(attempts):
        prompt = system + ("" if i == 0 else hard) + "\n\n" + user_msg
        r = subprocess.run(
            ["claude", "-p", "--model", "sonnet", "--output-format", "json",
             "--allowedTools", ""],
            input=prompt, capture_output=True, text=True, env=env,
            cwd=tempfile.gettempdir(), timeout=900)
        if r.returncode != 0:
            last = f"rc={r.returncode}: {r.stderr[-200:]}"; continue
        try:
            env_obj = json.loads(r.stdout)
            if isinstance(env_obj, dict) and env_obj.get("is_error"):
                last = f"claude is_error: {str(env_obj.get('result'))[:180]}"; continue
            txt = env_obj.get("result", "") if isinstance(env_obj, dict) else r.stdout
            return _parse_beats(txt)
        except Exception as e:
            last = f"parse fail: {e} | stdout[:160]={r.stdout[:160]!r}"; continue
    raise RuntimeError(f"claude -p script-writer failed after {attempts} tries — {last}")


def _endpoint_beats(endpoint, transcript_dump):
    """Cloud path (CI, no claude subscription / no API key): POST the transcript
    to the studio /api/roughcut/write-script endpoint, which runs the same
    SCRIPT_WRITER_SYSTEM prompt through studio's LLM providers. stdlib-only so it
    runs in a bare CI env. ⚠️ different LLM backend than the validated claude path
    — coverage must be re-checked with a full E2E."""
    secret = os.environ.get("ROUGHCUT_WORKER_SECRET", "")
    payload = {"transcript": transcript_dump}
    orig = os.environ.get("ROUGHCUT_ORIGINAL_SCRIPT", "").strip()
    if orig:  # 编导原稿 — completeness anchor (see write-script route)
        payload["originalScript"] = orig[:8000]
    se = globals().get("_SECOND_EAR_TXT", "")
    if se:
        payload["secondEar"] = se[:12000]
    data = json.dumps(payload).encode()
    import urllib.request, urllib.error
    # Retry transient gateway errors: one flaky LLM call must not kill a 45-min
    # job (v7 2026-07-08 died on a single 502). 3 attempts, 30s backoff.
    j = None; last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(endpoint, data=data, method="POST", headers={
                "Content-Type": "application/json", "x-roughcut-secret": secret})
            with urllib.request.urlopen(req, timeout=300) as r:
                j = json.loads(r.read().decode())
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
            code = getattr(e, "code", None)
            if isinstance(e, urllib.error.HTTPError) and code and code < 500:
                raise                       # 4xx = permanent (auth/body) — no retry
            last = e
            print(f"[script] write-script attempt {attempt+1}/3 failed ({e}) — retrying in 30s", flush=True)
            time.sleep(30)
    if j is None:
        raise RuntimeError(f"write-script endpoint unreachable after 3 tries: {last}")
    if not j.get("ok"):
        raise RuntimeError(f"write-script endpoint failed: {j.get('error')}")
    beats = j["beats"]
    assert isinstance(beats, list) and all(isinstance(b, str) and b.strip() for b in beats) \
        and 5 <= len(beats) <= 80, f"endpoint beats failed sanity (n={len(beats)})"
    return [b.strip() for b in beats]


def llm_call_beats(transcript_dump):
    user_msg = "ASR 逐字稿（14词/行，行首[分:秒]）：\n\n" + transcript_dump
    if _SECOND_EAR_TXT:
        user_msg += ("\n\n【第二耳（另一个模型独立听同一段音频的转录，整体听感更准，仅供核对完整性）】\n"
                     + _SECOND_EAR_TXT[:12000]
                     + "\n\n核对要求：第二耳里有、而 ASR 逐字稿也在对应时间附近有词（哪怕转错字）的句子，"
                       "一句都不准漏 — 用 ASR 逐字稿在那个时间点的实际用字输出该 beat（照抄错字也行，"
                       "下游按 ASR 的字对齐，剪出来的语音是对的）。")
    orig = os.environ.get("ROUGHCUT_ORIGINAL_SCRIPT", "").strip()
    if orig:
        user_msg += ("\n\n【编导原稿（拍摄前的正式文案，IP 按它逐句念）】\n" + orig[:8000] +
                     "\n\n核对要求：原稿的每一句都必须在你的 beats 里有对应——一句都不准漏。"
                     "IP 实拍时可能小改字词，一律以 ASR 逐字稿的实际用字逐字照抄；"
                     "原稿只用来核对完整性和顺序，绝不照抄原稿的字。")
    endpoint = os.environ.get("ROUGHCUT_LLM_ENDPOINT")
    if endpoint:                          # cloud/CI: studio LLM providers
        # CI-LLM-TODO: this is THE cloud script-writer path. `claude -p` does not
        # exist in CI, so the orchestrator MUST set ROUGHCUT_LLM_ENDPOINT (+
        # ROUGHCUT_WORKER_SECRET) to studio's write-script endpoint. Coverage of
        # this LLM backend vs the validated claude path still needs a full E2E.
        return _endpoint_beats(endpoint, transcript_dump)
    auth = anthropic_auth()
    if auth is None:
        if shutil.which("claude") is None:
            raise RuntimeError(
                "no script-writer available: set ROUGHCUT_LLM_ENDPOINT (+ "
                "ROUGHCUT_WORKER_SECRET) for the cloud path, or ANTHROPIC_API_KEY, "
                "or provide the `claude` CLI, or pre-place analysis/<name>/script.json "
                "to skip phase 2. (CI-LLM-TODO)")
        return _claude_p_beats(SCRIPT_WRITER_SYSTEM, user_msg)
    import requests
    headers = dict(auth)
    headers.update({"anthropic-version": "2023-06-01", "content-type": "application/json"})
    schema = {"type": "object", "additionalProperties": False, "required": ["beats"],
              "properties": {"beats": {"type": "array", "items": {"type": "string"}}}}
    body = {"model": SCRIPT_MODEL, "max_tokens": 16000,
            "system": SCRIPT_WRITER_SYSTEM,
            "messages": [{"role": "user", "content": user_msg}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    for attempt in range(4):
        r = requests.post("https://api.anthropic.com/v1/messages", headers=headers,
                          json=body, timeout=600)
        if r.status_code in (429, 529, 500):
            time.sleep(15 * (attempt + 1)); continue
        if r.status_code == 400 and "output_config" in r.text and "output_config" in body:
            body.pop("output_config"); continue  # surface without structured outputs
        break
    if r.status_code != 200:
        die(f"script-writer LLM call failed: HTTP {r.status_code} {r.text[:300]}")
    j = r.json()
    if j.get("stop_reason") == "refusal":
        die("script-writer LLM refused (stop_reason=refusal)")
    txt = next(b["text"] for b in j["content"] if b["type"] == "text")
    return _parse_beats(txt)

def llm_write_script(P):
    log(f"phase 2 (headless): {SCRIPT_MODEL} reading the transcript -> canonical beats...")
    global _SECOND_EAR_TXT
    _SECOND_EAR_TXT = P["second_ear"].read_text() if P["second_ear"].exists() else ""
    if _SECOND_EAR_TXT:
        log(f"phase 2: second ear attached ({len(_SECOND_EAR_TXT)} chars)")
    beats = llm_call_beats(dump_transcript_compact(P))
    json.dump(beats, open(P["script"], "w"), ensure_ascii=False, indent=1)
    log(f"phase 2 (headless): wrote {len(beats)} beats -> {P['script']}")
    return beats

def regress_scriptwriter():
    """Run the LLM script-writer on the 4 hand-scripted videos, diff vs the
    hand-written script.json. Metric: hand beat matched iff best zh-normalized
    SequenceMatcher ratio vs any generated beat >= 0.70."""
    from difflib import SequenceMatcher
    from zhconv import convert
    nrm = lambda t: re.sub(r"[^\w一-鿿]", "", convert(t, "zh-cn")).lower()
    videos = {"newvid": "analysis/newvid/transcripts/raw.json",
              "v6222": "analysis/v6222/transcripts/IMG_6222.json",
              "v5618": "analysis/v5618/transcripts/IMG_5618.json",
              "v5532": "analysis/v5532/transcripts/IMG_5532.json"}
    results = {}
    for name, tr in videos.items():
        P = {"transcript": BASE / tr}
        hand = json.load(open(BASE / "analysis" / name / "script.json"))
        try:
            gen = llm_call_beats(dump_transcript_compact(P))
        except Exception as e:
            print(f"\n=== {name}: SCRIPT-WRITER FAILED — {e}")
            results[name] = dict(hand=len(hand), gen=0, recall=0.0,
                                 recall_strict=0.0, precision=0.0)
            continue
        out = BASE / "analysis" / name / "script_llm_regress.json"
        json.dump(gen, open(out, "w"), ensure_ascii=False, indent=1)
        H = [nrm(x) for x in hand]; G = [nrm(x) for x in gen]
        def pool_with_concats(beats):
            """beats + concatenations of 2-3 CONSECUTIVE beats (split-tolerance:
            downstream cutgen matches per-beat and assembles chunks, so a hand
            beat present as 2-3 adjacent gen beats still cuts correctly)."""
            p = list(beats)
            for i in range(len(beats) - 1):
                p.append(beats[i] + beats[i+1])
                if i < len(beats) - 2: p.append(beats[i] + beats[i+1] + beats[i+2])
            return p
        def best(a, pool): return max((SequenceMatcher(None, a, b, autojunk=False).ratio() for b in pool), default=0)
        Gp, Hp = pool_with_concats(G), pool_with_concats(H)
        rec = [(best(h, G), best(h, Gp)) for h in H]
        recall_s = sum(1 for s, _ in rec if s >= 0.70) / len(H)
        recall_t = sum(1 for _, t in rec if t >= 0.70) / len(H)
        prec_t = sum(1 for g in G if best(g, Hp) >= 0.70) / len(G) if G else 0
        results[name] = dict(hand=len(H), gen=len(G), recall=round(recall_t * 100, 1),
                             recall_strict=round(recall_s * 100, 1), precision=round(prec_t * 100, 1))
        print(f"\n=== {name}: hand={len(H)} gen={len(G)} recall={recall_t*100:.1f}% "
              f"(strict {recall_s*100:.1f}%) precision={prec_t*100:.1f}%  (gen saved -> {out.name})")
        for (s, t), hb in zip(rec, hand):
            if t < 0.70: print(f"   MISSED (best {t:.2f}): {hb[:44]}")
    avg = sum(r["recall"] for r in results.values()) / len(results)
    print(f"\n=== OVERALL mean recall {avg:.1f}%  target >=85% per video ===")
    for n, r in results.items():
        print(f"  {n}: recall {r['recall']}% precision {r['precision']}% ({r['gen']} gen vs {r['hand']} hand)")
    return results

# ============================ phase 2: script ============================
def dump_transcript_compact(P, per_line=14):
    words = [w for w in json.load(open(P["transcript"]))["words"] if w.get("type") == "word"]
    lines = []
    for i in range(0, len(words), per_line):
        grp = words[i:i + per_line]
        t = float(grp[0]["start"])
        lines.append(f"[{int(t//60):02d}:{int(t%60):02d}] " + " ".join(w["text"] for w in grp))
    return "\n".join(lines)

def phase2_script(P, st, headless=False):
    if not P["script"].exists() and headless:
        try:
            beats = llm_write_script(P)
        except Exception as e:
            # script-writer is the least-reliable link (no API key -> claude -p).
            # A failure here must NOT crash silently: surface as an operator halt
            # so the worker reports needs_human instead of a broken/empty cut.
            die(f"headless script-writer failed — needs a hand-written "
                f"analysis/{P['name']}/script.json. Cause: {e}", code=3)
        mark(st, "p2", lines=len(beats), generator=f"llm:{SCRIPT_MODEL}")
        return
    if P["script"].exists():
        try:
            s = json.load(open(P["script"]))
            assert isinstance(s, list) and all(isinstance(x, str) for x in s) and s
        except Exception:
            die(f"{P['script']} exists but is not a non-empty JSON list of strings")
        if not st["phases"].get("p2", {}).get("done"): mark(st, "p2", lines=len(s))
        log(f"phase 2 script: SKIP ({len(s)} canonical beats present)"); return
    print("\n" + "=" * 78)
    print(f"PHASE 2 HALT — hand-write the script for '{P['name']}' (operator = Claude)")
    print("=" * 78)
    print(f"""
READ the transcript below (the story, the retakes, the director feeds) and write
  {P['script']}
as a JSON list of canonical beat strings — the lines the IP actually delivers,
in raw order, one string per beat. Simplified or Traditional both fine
(matching is zhconv-normalized). NEVER blind-cluster; understanding the story
IS the job. Splitting long run-ons into 2 beats is fine; the engine assembles
chunks when no single take covers a beat.

Compact transcript ({P['transcript'].name}, 14 words/line):
""")
    print(dump_transcript_compact(P))
    print(f"\nThen resume:  roughcut.py {P['name']}\n")
    write_status("p2", "halted", error="script.json missing — operator must hand-write it (or run --headless)")
    sys.exit(3)

# ============================ phase 3: cut ============================
def phase3_cut(P, st, p70_slack, no_asd):
    outs = [P["render"], P["takes"]]
    if phase_done(st, "p3", outs):
        log("phase 3 cut: SKIP (ROUGH.mp4 exists — --force to re-render)"); return
    logdir = P["an"] / "logs"; logdir.mkdir(exist_ok=True)
    lf = logdir / f"cutgen_{time.strftime('%m%d_%H%M%S')}.log"
    cmd = [VPY, BASE / "cutgen.py", P["name"], "--paths-json", P["paths_json"],
           "--p70-slack", str(p70_slack)]
    if no_asd: cmd.append("--no-asd")
    log(f"phase 3: {' '.join(str(c) for c in cmd)}  (tee -> {lf.name})")
    with open(lf, "w") as fh:
        proc = subprocess.Popen([str(c) for c in cmd], cwd=BASE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        verify_line = ""
        for line in proc.stdout:
            print(line, end="", flush=True); fh.write(line)
            if "[verify] VERDICT" in line: verify_line = line.strip()
        proc.wait()
    if proc.returncode != 0: die(f"cutgen failed (rc={proc.returncode}) — log: {lf}")
    if not P["render"].exists(): die(f"cutgen finished but no {P['render']}")
    mark(st, "p3", log=str(lf), p70_slack=p70_slack, cutgen_verify=verify_line)
    # ============ AUTO-SURGERY LOOP (round-8 2026-07-10) ============
    # Jason heard director voice at 18-22s in a DELIVERED cut whose own verify
    # had flagged those exact windows — the machine detected the problem and
    # handed it to a human. No more: consume our own QC. Each flagged director
    # window is mapped back to raw, excised from the owning lines via the
    # overrides mechanism, and cutgen re-runs (caches make this ~2min). Max 2
    # rounds; whatever remains after that stays loudly flagged.
    for _round in (1, 2, 3):
        vf = P["an"] / "_verify_flags.json"
        if not vf.exists(): break
        regs = json.load(open(vf))
        if not regs: break
        try:
            regs = confirm_director_windows(P, regs)
            if not regs:
                log("auto-surgery: no window CONFIRMED by the ear — verifier noise, no cutting"); break
            n_ex = auto_excise_director(P, regs)
        except Exception as e:
            log(f"auto-surgery skipped (non-fatal): {e}"); break
        if not n_ex: break
        log(f"auto-surgery round {_round}: excised {n_ex} director window(s) — re-cutting...")
        lf2 = logdir / f"cutgen_surgery{_round}_{time.strftime('%H%M%S')}.log"
        with open(lf2, "w") as fh:
            pr = subprocess.Popen([str(c) for c in cmd], cwd=BASE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
            for line in pr.stdout:
                print(line, end="", flush=True); fh.write(line)
            pr.wait()
        if pr.returncode != 0:
            log(f"surgery re-cut failed (rc={pr.returncode}) — keeping previous render"); break


def confirm_director_windows(P, regs):
    """The embed verifier over-flags (measured 60% precision on 8979); Gemini is
    the precision layer — it listens to each flagged window on the RENDER and
    only confirmed windows reach the knife. No ear -> no surgery (never cut blind)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        log("auto-surgery: no GEMINI_API_KEY — skipping surgery (never cut blind)")
        return []
    import base64, urllib.request
    regs = regs[:6]
    parts = [{"text": "一支口播影片的多個片段。現場有 IP（對鏡頭大聲唸稿）和導演（在旁小聲餵詞/"
                      "下指令的另一人聲）。逐段判斷是否含「導演聲」。嚴格輸出每段一行：W<n>: yes|no"}]
    for i, reg in enumerate(regs, 1):
        a = max(0.0, float(reg[0]) - 1.0)
        d = float(reg[1]) - float(reg[0]) + 2.0
        clip = P["an"] / f"_confirm_w{i}.mp3"
        run([FF, "-y", "-v", "error", "-ss", f"{a:.2f}", "-i", str(P["render"]),
             "-t", f"{d:.2f}", "-vn", "-ac", "1", "-ar", "16000", "-b:a", "40k", str(clip)], check=True)
        parts.append({"text": f"W{i}:"})
        parts.append({"inline_data": {"mime_type": "audio/mp3",
                                      "data": base64.b64encode(clip.read_bytes()).decode()}})
    body = json.dumps({"contents": [{"parts": parts}]}).encode()
    txt = None; last = None
    for attempt in range(3):
        try:
            # flash: a yes/no confirm doesn't need pro, whose daily quota is the
            # first to die on heavy days (the 3 ear runs already burn it)
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={key}",
                data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                txt = json.loads(r.read().decode())["candidates"][0]["content"]["parts"][0]["text"]
            break
        except Exception as e:
            last = e
            code = getattr(e, "code", None)
            if code == 429:                     # per-minute burst — wait it out
                log(f"auto-surgery: ear 429 — backing off 65s ({attempt+1}/3)")
                time.sleep(65); continue
            break
    if txt is None:
        log(f"auto-surgery: ear confirm failed ({last}) — skipping surgery (never cut blind)")
        return []
    confirmed = []
    for i, reg in enumerate(regs, 1):
        m = re.search(rf"W{i}\s*[:：]\s*(yes|no)", txt, re.I)
        v = m.group(1).lower() if m else "no"
        log(f"auto-surgery: window {reg[0]:.1f}-{reg[1]:.1f}s ear-confirm = {v}")
        if v == "yes":
            confirmed.append(reg)
    return confirmed


def auto_excise_director(P, regs):
    """Map verify FAIL windows (render-output time) back to raw spans and write
    verbatim overrides that EXCISE those ranges from the owning lines. Returns
    the number of excisions applied (0 = nothing actionable)."""
    takes = json.load(open(P["takes"]))
    pads = json.load(open(P["an"] / "rough_pads.json"))
    # rebuild the output timeline span-by-span (same math as cutgen out_at)
    timeline = []  # (out_start, out_end, line_idx, raw_a, raw_b)
    tout = 0.0; si = 0
    for q in takes:
        sp = q.get("spans") or []
        for pi, (a, b) in enumerate(sp):
            if pi == 0:
                tout += pads[si] if si < len(pads) else 0.0
            timeline.append((tout, tout + (b - a), q["line"], a, b))
            tout += (b - a); si += 1
    # collect per-line excised raw ranges
    cuts = {}
    for reg in regs:
        oa, ob = float(reg[0]), float(reg[1])
        for so, eo, li, a, b in timeline:
            ov0, ov1 = max(oa, so), min(ob, eo)
            if ov1 - ov0 < 0.15: continue
            ra = a + (ov0 - so); rb = a + (ov1 - so)
            cuts.setdefault(li, []).append([round(ra, 2), round(rb, 2)])
    if not cuts: return 0
    # STRATEGY: re-pick beats excision beats dropping. First offence for a
    # (line, take) -> BAN the dirty take so cutgen re-picks another take of the
    # SAME sentence (content preserved). Only when the line re-offends (no clean
    # take exists) do we excise the director range from its spans.
    ban_path = BASE / f"_{P['name']}_banned.json"
    bans = json.load(open(ban_path)) if ban_path.exists() else {}
    ov_path = BASE / f"_{P['name']}_overrides.json"   # cutgen reads repo-root overrides
    overrides = json.load(open(ov_path)) if ov_path.exists() else {}
    n = 0
    for li, ranges in cuts.items():
        q = next(x for x in takes if x["line"] == li)
        tag = q.get("tag", "")
        lb = bans.setdefault(str(li), [])
        if tag and tag not in lb and str(li) not in overrides:
            lb.append(tag)
            n += 1
            log(f"auto-surgery: L{li} take '{tag}' banned — re-pick a clean take")
            continue
        # recurrence (or override already in play): excise the director range
        pieces = [list(p) for p in (q.get("spans") or [])]
        for ra, rb in ranges:
            nxt = []
            for a, b in pieces:
                if rb <= a or ra >= b:
                    nxt.append([a, b]); continue
                if ra - a >= 0.30: nxt.append([a, round(ra, 2)])
                if b - rb >= 0.30: nxt.append([round(rb, 2), b])
                n += 1
            pieces = nxt
        if pieces:
            overrides[str(li)] = {"spans": pieces, "note": "auto-surgery: director window excised"}
            log(f"auto-surgery: L{li} excised -> {len(pieces)} piece(s)")
        else:
            overrides[str(li)] = {"spans": [], "note": "auto-surgery: line fully director — dropped"}
            log(f"auto-surgery: L{li} fully director — dropped")
    json.dump(bans, open(ban_path, "w"), ensure_ascii=False, indent=1)
    json.dump(overrides, open(ov_path, "w"), ensure_ascii=False, indent=1)
    return n
    log("phase 3 cut: DONE")

# ============================ phase 4: gates ============================
_QC_DIRS = {}
def qc_dir_for(P, render):
    """Hash the render ONCE per invocation — the render can be rewritten mid-run
    (another agent / a re-cut); all phase-4/5/6 artifacts must key to the same version."""
    key = str(render)
    if key not in _QC_DIRS:
        _QC_DIRS[key] = P["an"] / "qc_render" / md5_8(render)
    d = _QC_DIRS[key]
    d.mkdir(parents=True, exist_ok=True)
    return d

def phase4_gates(P, st, render, force=False):
    qd = qc_dir_for(P, render)
    gates_json = qd / "gates.json"
    if gates_json.exists() and not force:
        g = json.load(open(gates_json))
        log(f"phase 4 gates: SKIP (cached for render {qd.name}: "
            f"qc={g['qc_gates']['verdict']} verify={g['cutgen_verify']} "
            f"gap_med={g['gaps'].get('median')})")
        return g
    log(f"phase 4: render={Path(render).name} md5={qd.name}")
    res = {"render": str(render), "md5_8": qd.name}
    # 4a fresh render transcript (hash-keyed dir = cache-proof; the audit lesson)
    rt = qd / "transcripts" / f"{Path(render).stem}.json"
    if not rt.exists():
        log("phase 4a: fresh AssemblyAI transcript of the RENDER...")
        run([VPY, AAI_HELPER, render, "--edit-dir", qd], check=True)
    res["render_transcript"] = str(rt)
    # 4b qc_gates B/C/D
    log("phase 4b: qc_gates.py (B loudness-band, C text-reconcile, D voiced-hole)...")
    r = run([VPY, BASE / "qc_gates.py", render, "--script", P["script"],
             "--transcript", rt], capture_output=True, text=True, cwd=BASE)
    print(r.stdout, end="")
    if r.returncode != 0: print(r.stderr[-2000:])
    m = re.search(r"VERDICT:\s*(\w+)\s*\((\S+)\s*flags\)", r.stdout)
    res["qc_gates"] = {"verdict": m.group(1) if m else "ERROR",
                       "flags": m.group(2) if m else None,
                       "detail": [l for l in r.stdout.splitlines() if l.strip().startswith("{") or "flags=" in l]}
    (qd / "qc_gates.txt").write_text(r.stdout + r.stderr)
    # 4c standalone cutgen verify (bootstrapped-voiceprint judge on the render)
    log("phase 4c: cutgen verify (dual-voiceprint windows on the render)...")
    pj = str(P["paths_json"]) if P["paths_json"].exists() else None
    snip = (f"import sys; sys.path.insert(0, {str(BASE)!r}); import cutgen; "
            f"cutgen.init({P['name']!r}, {pj!r}, True, need_caches=False); "
            f"ok = cutgen.verify_render({str(render)!r}); sys.exit(0 if ok else 1)")
    rv = run([VPY, "-c", snip], capture_output=True, text=True, cwd=BASE)
    print(rv.stdout, end="")
    if rv.returncode not in (0, 1):
        print(rv.stderr[-1500:]); res["cutgen_verify"] = "ERROR"
    else:
        res["cutgen_verify"] = "PASS" if rv.returncode == 0 else "FAIL"
    (qd / "cutgen_verify.txt").write_text(rv.stdout + rv.stderr)
    # 4d gap stats vs pacing spec
    rg = run([VPY, BASE / "_measure_gaps.py", render], capture_output=True, text=True, cwd=BASE)
    print(rg.stdout, end="")
    mg = re.search(r"joints\(>=0\.12s\)=(\d+) median=([\d.]+)s .*p90=([\d.]+) max=([\d.]+)", rg.stdout)
    res["gaps"] = ({"joints": int(mg.group(1)), "median": float(mg.group(2)),
                    "p90": float(mg.group(3)), "max": float(mg.group(4)),
                    "in_spec": GAP_SPEC[0] <= float(mg.group(2)) <= GAP_SPEC[1]}
                   if mg else {"error": rg.stdout[-300:]})
    json.dump(res, open(gates_json, "w"), indent=1)
    mark(st, "p4", **{k: res[k] for k in ("md5_8", "cutgen_verify")},
         qc_verdict=res["qc_gates"]["verdict"], gap_median=res["gaps"].get("median"))
    # ROUND-7 belt-and-suspenders: the empirical chopped-voice detector runs on
    # the RENDER itself — whatever any upstream logic did, a knife on the IP's
    # voice shows up as a >=20dB/30ms cliff after sustained voice. Flag, loud.
    try:
        r = run([VPY, str(BASE / "helpers" / "chopped_voice_detector.py"), str(render)],
                capture_output=True, text=True, timeout=300)
        chops = json.loads(r.stdout).get("chops", []) if r.returncode == 0 else None
        if chops is None:
            log(f"chop detector failed (non-fatal): {r.stderr[-120:]}")
        else:
            res["voice_chops"] = [round(c.get("time_s", 0), 2) for c in chops]
            log(f"chop detector: {len(chops)} knife(s) on voice in the render"
                + (f" @ {res['voice_chops'][:8]}" if chops else " — CLEAN"))
    except Exception as e:
        log(f"chop detector skipped (non-fatal): {e}")
    log(f"phase 4 gates: DONE qc={res['qc_gates']['verdict']} verify={res['cutgen_verify']} "
        f"gap_med={res['gaps'].get('median')} (spec {GAP_SPEC[0]}-{GAP_SPEC[1]})")
    return res

# ============================ phase 5: ear ============================
QUOTA_SIGNS = ("RESOURCE_EXHAUSTED", '"code": 429', "'code': 429", "quota", "rateLimitExceeded")

def phase5_ear(P, st, render, runs=3, force=False):
    qd = qc_dir_for(P, render)
    existing = sorted(qd.glob("ear_run*.txt"))
    if len(existing) >= runs and not force:
        log(f"phase 5 ear: SKIP ({len(existing)} runs cached in {qd.name}/)")
        return summarize_ear(existing, pending=(qd / "ear_PENDING").exists())
    log(f"phase 5: Gemini ear x{runs} (independent listens; keep >=2-run or "
        f"quoted-word findings; timestamps ±5s)")
    for i in range(len(existing), runs):
        r = run([VPY, BASE / "_gemini_ear.py", render], capture_output=True, text=True, cwd=BASE)
        out = r.stdout + r.stderr
        if any(s.lower() in out.lower() for s in QUOTA_SIGNS):
            log(f"phase 5 ear run {i+1}: QUOTA EXHAUSTED -> marked PENDING, continuing "
                f"(re-run `roughcut.py {P['name']} --check` after daily reset; "
                f"GEMINI_EAR_MODEL=gemini-2.5-flash is the noisier fallback)")
            (qd / "ear_PENDING").write_text(time.strftime("%F %T") + "\n" + out[:800])
            break
        (qd / f"ear_run{i+1}.txt").write_text(out)
        (qd / "ear_PENDING").unlink(missing_ok=True)  # quota recovered
        print(out)
    files = sorted(qd.glob("ear_run*.txt"))
    summary = summarize_ear(files, pending=(qd / "ear_PENDING").exists())
    mark(st, "p5", runs_done=len(files), pending=summary["pending"], clean=summary["clean_runs"])
    if summary["findings"]:
        log("phase 5 ear: FINDINGS above are OPERATOR work — verify each with "
            "_gemini_clip.py <raw> <a> <b> (probe-before-write), then route real ones "
            "into _%s_overrides.json (verbatim spans) and re-run phase 3+. See PLAYBOOK." % P["name"])
    return summary

def summarize_ear(files, pending=False):
    clean = 0; findings = []
    for f in files:
        body = f.read_text()
        payload = "\n".join(l for l in body.splitlines() if not l.startswith("====="))
        if re.search(r"\bCLEAN\b", payload) and "|" not in payload: clean += 1
        else: findings.append(f.name)
    return {"runs": len(files), "clean_runs": clean, "findings": findings, "pending": pending}

# ============================ phase 6: report ============================
def phase6_report(P, st, render, gates, ear):
    qd = qc_dir_for(P, render)
    now = md5_8(render)
    if now != qd.name:
        log(f"⚠️ render CHANGED mid-run ({qd.name} -> {now}) — someone re-rendered it; "
            f"these gate results describe the OLD file. Re-run --check.")
    takes = json.load(open(P["takes"])) if P["takes"].exists() else []
    script = json.load(open(P["script"])) if P["script"].exists() else []
    dur = float(subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(render)], capture_output=True,
                               text=True).stdout.strip() or 0)
    zero = [q for q in takes if not q.get("spans")]
    n_spans = sum(len(q.get("spans", [])) for q in takes)
    L = []
    L.append(f"# {P['name']} ROUGHCUT STATUS — {time.strftime('%Y-%m-%d %H:%M')} "
             f"(render {Path(render).name} md5 {qd.name})")
    L.append("")
    g = gates
    L.append(f"- render: {dur:.1f}s, {len(takes)-len(zero)}/{len(script) or len(takes)} lines, {n_spans} spans")
    L.append(f"- qc_gates: **{g['qc_gates']['verdict']}** ({g['qc_gates'].get('flags')} flags) | "
             f"cutgen verify: **{g['cutgen_verify']}** | "
             f"gap median {g['gaps'].get('median')}s "
             f"({'IN' if g['gaps'].get('in_spec') else 'OUT OF'} pacing spec {GAP_SPEC[0]}-{GAP_SPEC[1]})")
    ear_s = (f"{ear['clean_runs']}/{ear['runs']} CLEAN" +
             (", findings: " + ", ".join(ear["findings"]) if ear["findings"] else "") +
             (" — **PENDING quota**" if ear["pending"] else ""))
    L.append(f"- gemini ear: {ear_s} (see {qd.relative_to(BASE)}/)")
    L.append(f"- ⚠️ builder PASS ≠ delivery. Remaining: audit-manager sign-off -> Jason ear.")
    L.append("")
    L.append("| line | mode | cov | out@ | spans | text |")
    L.append("|---|---|---|---|---|---|")
    for q in takes:
        sp = " ".join(f"[{a:.2f},{b:.2f}]" for a, b in q.get("spans", []))
        oa = q.get("out_at", 0.0)
        L.append(f"| L{q['line']:02d} | {q.get('tag','-')} | {q.get('cov',0):.2f} | "
                 f"{int(oa//60)}:{int(oa%60):02d} | {sp or '—'} | {q.get('text','')[:34]} |")
    if zero:
        L.append("")
        L.append("## Known-missing lines (candidate unrecoverable — confirm director-only before telling Jason)")
        for q in zero:
            L.append(f"- L{q['line']:02d}: {q.get('text','')}")
    pend = []
    if ear["pending"]: pend.append("Gemini ear re-listen (quota) — rerun --check after reset")
    if st["phases"].get("p1", {}).get("asd") == "skipped": pend.append("Light-ASD never ran (--no-asd)")
    if pend:
        L.append("")
        L.append("## PENDING")
        for x in pend: L.append(f"- {x}")
    out = P["an"] / "ROUGHCUT_STATUS.md"
    out.write_text("\n".join(L) + "\n")
    mark(st, "p6", report=str(out))
    print("\n" + "\n".join(L[:12]))
    log(f"phase 6 report: DONE -> {out}")

# ============================ main ============================
def collect_flags(P, st, gates, ear):
    """needs_attention list -> drives exit code 2 (done-with-flags)."""
    flags = []
    if gates["qc_gates"]["verdict"] != "PASS":
        flags.append({"kind": "qc_gates", "detail": f"{gates['qc_gates']['verdict']} "
                      f"({gates['qc_gates'].get('flags')} flags)",
                      "items": gates["qc_gates"].get("detail", [])[:10]})
    if gates["cutgen_verify"] != "PASS":
        flags.append({"kind": "cutgen_verify", "detail": gates["cutgen_verify"]})
    if not gates["gaps"].get("in_spec"):
        flags.append({"kind": "pacing", "detail": f"gap median {gates['gaps'].get('median')} "
                      f"outside {GAP_SPEC[0]}-{GAP_SPEC[1]}s"})
    # Ear-check gating: only a COMPLETE ear-check gates delivery. When Gemini
    # quota cut it short (ear["pending"]), the partial findings are unreliable
    # and the quota itself is infra, not content — neither must force needs_human.
    # The render is delivered; the editor ear-checks regardless. Quota is surfaced
    # as a limitation note (outputs.ear.pending), not a blocking flag.
    if ear["findings"] and not ear["pending"]:
        flags.append({"kind": "ear_findings", "detail": f"{len(ear['findings'])} ear run(s) with findings "
                      "(route via override surgery, see PLAYBOOK)", "items": ear["findings"]})
    if P["takes"].exists():
        takes = json.load(open(P["takes"]))
        zero = [f"L{q['line']:02d} {q.get('text','')[:24]}" for q in takes
                if not q.get("spans")]
        if zero:
            flags.append({"kind": "missing_lines", "detail": f"{len(zero)} zero-span line(s) "
                          "(confirm director-only / unrecoverable)", "items": zero})
        # 結尾必須收好 (round-3): the LAST 1-2 beats missing = the punchline never
        # lands — that is a broken video, not a soft warning. Dedicated flag so
        # the editor sees 「結尾沒收到」 in bold, with the exact sentence + where.
        tail_missing = [q for q in takes[-2:] if not q.get("spans")]
        if tail_missing:
            flags.append({"kind": "ending_missing",
                          "detail": f"結尾沒收到 — 最後 {len(tail_missing)} 句 punchline 找不到乾淨 take，"
                                    "必須人工從 raw 補（看 items 的句子）",
                          "items": [f"L{q['line']:02d} {q.get('text','')}" for q in tail_missing]})
    if gates.get("voice_chops"):
        flags.append({"kind": "voice_chops",
                      "detail": f"{len(gates['voice_chops'])} 刀切在人聲上（成片實測）— 必聽",
                      "items": [f"{t}s" for t in gates["voice_chops"][:10]]})
    # ROUND-7: any tail the VAD gate could not push to real silence = a knife
    # on the IP's voice — the exact complaint class. LOUD flag, never silent.
    tu = P["an"] / "_tail_unsafe.json"
    if tu.exists():
        items = json.load(open(tu))
        if items:
            flags.append({"kind": "cutting_into_voice",
                          "detail": f"{len(items)} 刀無法推到真實靜音（人聲連續）— 剪輯師必須聽這些點",
                          "items": [f"raw {x['raw']}s → pushed {x['pushed']}s" for x in items[:10]]})
    # STORY-COHERENCE gate (round-3): LLM reads the assembled cut vs the full
    # transcript (+原稿 when supplied) — judges connection breaks, ending closure.
    try:
        sg = story_gate(P)
        if sg:
            flags.append(sg)
    except Exception as e:
        log(f"story gate skipped (non-fatal): {e}")
    return flags


def story_gate(P):
    """LLM story-coherence audit of the assembled cut. Returns a flag dict or None.
    Uses the same studio endpoint infra as the script-writer (cloud), or is a
    no-op when no endpoint is configured (local runs use the editor's ear)."""
    endpoint = os.environ.get("ROUGHCUT_LLM_ENDPOINT", "")
    if not endpoint or not P["takes"].exists():
        return None
    takes = json.load(open(P["takes"]))
    kept = [f"[{q['out_at']:.0f}s] {q['text']}" for q in takes if q.get("spans")]
    if len(kept) < 3:
        return None
    body = {"transcript": dump_transcript_compact(P),
            "assembledCut": "\n".join(kept),
            "originalScript": os.environ.get("ROUGHCUT_ORIGINAL_SCRIPT", "")[:8000]}
    secret = os.environ.get("ROUGHCUT_WORKER_SECRET", "")
    import urllib.request
    url = endpoint.replace("write-script", "story-check")
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "x-roughcut-secret": secret})
    with urllib.request.urlopen(req, timeout=180) as r:
        j = json.loads(r.read().decode())
    if not j.get("ok"):
        log(f"story gate endpoint error (non-fatal): {j.get('error')}")
        return None
    v = j.get("verdict", {})
    issues = (v.get("brokenJunctions") or []) + (v.get("missingBeats") or [])
    if v.get("endingComplete") is False:
        issues.append("LLM 判定結尾不完整")
    if not issues:
        log("story gate: PASS — cut reads as a connected story")
        return None
    return {"kind": "story_coherence",
            "detail": f"LLM 通讀成片 vs 逐字稿：{len(issues)} 個連貫性問題（斷點/漏拍/結尾）",
            "items": issues[:10]}

def finish(P, st, render, gates, ear):
    """Phase 6 + status manifest + exit code (0 clean / 2 done-with-flags)."""
    phase6_report(P, st, render, gates, ear)
    flags = collect_flags(P, st, gates, ear)
    outputs = dict(render=str(render), status_md=str(P["an"] / "ROUGHCUT_STATUS.md"),
                   qc_dir=str(qc_dir_for(P, render)), script=str(P["script"]),
                   gates=dict(qc=gates["qc_gates"]["verdict"], verify=gates["cutgen_verify"],
                              gap_median=gates["gaps"].get("median")),
                   ear=dict(runs=ear["runs"], clean=ear["clean_runs"], pending=ear["pending"]))
    if flags:
        write_status("p6", "done_with_flags", percent=100, outputs=outputs, needs_attention=flags)
        log(f"DONE WITH FLAGS ({len(flags)}) — exit 2; details in status json / ROUGHCUT_STATUS.md")
        sys.exit(2)
    write_status("p6", "done", percent=100, outputs=outputs)
    log("DONE CLEAN — exit 0 (still requires audit-manager + Jason ear before delivery)")
    sys.exit(0)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="raw video path (new) OR analysis/<name> name (resume)")
    ap.add_argument("--name", default=None, help="override derived name (IMG_5532.MOV -> v5532)")
    ap.add_argument("--check", action="store_true", help="phases 4-6 only, on the existing render (read-only re-verify)")
    ap.add_argument("--render", default=None, help="render to check (default analysis/<name>/ROUGH.mp4)")
    ap.add_argument("--force", action="store_true", help="redo all phases")
    ap.add_argument("--from-phase", type=int, default=None, help="redo phase N onward")
    ap.add_argument("--p70-slack", default=P70_SLACK, help="cutgen loudness slack (validated 8.5)")
    ap.add_argument("--no-asd", action="store_true", help="skip Light-ASD (lip gate disabled — weaker)")
    ap.add_argument("--ear-runs", type=int, default=3, help="Gemini ear listens (default 3)")
    ap.add_argument("--headless", action="store_true",
                    help="unattended worker mode: no halts; phase 2 script.json written by LLM")
    ap.add_argument("--status-json", default=None, help="write machine-readable progress/manifest here")
    ap.add_argument("--regress-scriptwriter", action="store_true",
                    help="validate the LLM script-writer vs the 4 hand-written scripts, then exit")
    a = ap.parse_args()
    _STATUS["path"] = a.status_json; _STATUS["name"] = a.target  # early: die() must reach the worker

    if a.regress_scriptwriter:
        regress_scriptwriter(); return

    t = Path(a.target)
    if t.exists() and t.is_file():
        name = a.name or derive_name(t)
        P = paths_for(name, raw=t)
    else:
        name = a.name or a.target
        if not (BASE / "analysis" / name).exists():
            die(f"'{a.target}' is neither a video file nor a known analysis/<name>")
        P = paths_for(name)
    st = load_state(name)
    if a.force: st["phases"] = {}
    if a.from_phase is not None:
        st["phases"] = {k: v for k, v in st["phases"].items() if int(k[1:]) < a.from_phase}
    save_state(st)
    _STATUS["name"] = name
    log(f"video='{name}' raw={P['raw']}  mode={'CHECK' if a.check else 'FULL'}"
        f"{' HEADLESS' if a.headless else ''}")

    render = Path(a.render).resolve() if a.render else P["render"]
    if a.check:
        if not render.exists(): die(f"--check: render not found: {render}")
        if not P["script"].exists(): die("--check needs analysis/%s/script.json" % name)
        write_status("p4", "running")
        gates = phase4_gates(P, st, render, force=a.force)
        write_status("p5", "running")
        ear = phase5_ear(P, st, render, runs=a.ear_runs, force=a.force)
        finish(P, st, render, gates, ear)
        return

    write_status("p0", "running")
    phase0_ingest(P, st)
    write_status("p1", "running", percent=10)
    phase1_preprocess(P, st, no_asd=a.no_asd)
    write_status("p2", "running")
    phase2_script(P, st, headless=a.headless)  # exits(3) if missing and not headless
    write_status("p3", "running", percent=55)
    phase3_cut(P, st, a.p70_slack, a.no_asd)
    write_status("p4", "running")
    gates = phase4_gates(P, st, render, force=a.force)
    write_status("p5", "running")
    ear = phase5_ear(P, st, render, runs=a.ear_runs, force=a.force)
    finish(P, st, render, gates, ear)

if __name__ == "__main__":
    main()
