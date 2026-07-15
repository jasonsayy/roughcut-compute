#!/usr/bin/env python3
"""
ci_run.py — GitHub Actions job runner for the IP rough-cut pipeline.

This is the CLOUD port of worker/roughcut_worker.py's process(): instead of
POLLING a queue, CI is handed ONE job via env vars, runs roughcut.py --headless
in the SAME (merged) python env, streams progress back to studio, uploads the
render to a GitHub Release asset, and reports the terminal result.

The heavy functions (github_release_upload / build_result / ffprobe_dur /
read_status / PHASE_MAP) are COPIED from the proven, tested roughcut_worker.py —
same contract, same studio endpoints. Stdlib + `requests`-free (urllib only) so
it runs before the merged env is even relevant to it.

This repo is PUBLIC (free unlimited Actions minutes), so the dispatch payload
carries only JOB_ID + STUDIO_URL — nothing sensitive. The raw source URL, the
编导原稿, and the filename are PULLED from studio at start via the secret-authed
POST /api/roughcut/worker/job. Results are pushed to a SEPARATE PRIVATE repo
(RESULT_REPO) with RESULT_REPO_TOKEN, so no client footage is ever public.

Env (all required unless noted):
  JOB_ID                  studio job id (Release tag = job-<JOB_ID>)
  STUDIO_URL              studio origin, e.g. https://studio.example.com
  ROUGHCUT_WORKER_SECRET  shared secret -> x-roughcut-secret header (pull + updates)
  RESULT_REPO             PRIVATE owner/repo that receives the Release asset
  RESULT_REPO_TOKEN       token with `contents:write` on RESULT_REPO (cross-repo);
                          falls back to GITHUB_TOKEN when unset
  WORKER_ID               label (optional, default 'ci-github-actions')
  RAW_URL                 (legacy/optional) direct HTTPS URL, only if no packet

It also EXPORTS to the roughcut.py child (so the whole pipeline uses this one env):
  ROUGHCUT_VPY = ROUGHCUT_ASD_PY = sys.executable   (unless already set)
  ffmpeg/ffprobe resolve via PATH (shutil.which).
The orchestrator additionally sets ROUGHCUT_LLM_ENDPOINT + ASSEMBLYAI_API_KEY +
GEMINI_API_KEY so phases 2 and 5 work with no Mac / no `claude` CLI.
"""
import json, os, shutil, subprocess, sys, tempfile, time
import urllib.request, urllib.error
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROUGHCUT = REPO / "roughcut.py"
FFPROBE = os.environ.get("ROUGHCUT_FFPROBE") or shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

JOB_ID = os.environ.get("JOB_ID", "")
RAW_URL = os.environ.get("RAW_URL", "")
STUDIO_URL = os.environ.get("STUDIO_URL", "").rstrip("/")
SECRET = os.environ.get("ROUGHCUT_WORKER_SECRET", "")
RESULT_REPO = os.environ.get("RESULT_REPO", "")
# Cross-repo token: the auto GITHUB_TOKEN only reaches THIS (public) repo; the
# result Release lives in a SEPARATE private repo, so a PAT is required.
RESULT_REPO_TOKEN = os.environ.get("RESULT_REPO_TOKEN", "") or os.environ.get("GITHUB_TOKEN", "")
WORKER_ID = os.environ.get("WORKER_ID", "ci-github-actions")
LARK_APP_ID = os.environ.get("LARK_APP_ID", "")
LARK_APP_SECRET = os.environ.get("LARK_APP_SECRET", "")
# SOURCE / FILENAME / 编导原稿 are PULLED from studio (see fetch_job_packet); the
# public dispatch payload never carries them. Populated in main().
SOURCE = None
ORIGINAL_SCRIPT = ""
DOWNLOAD = None  # {sourceUrl} for r2-key sources, else None

# roughcut.py status phase -> studio contract phase + human sub-label
# (copied verbatim from roughcut_worker.py)
PHASE_MAP = {"p0": "preprocessing", "p1": "preprocessing", "p2": "cutting",
             "p3": "cutting", "p4": "earcheck", "p5": "earcheck", "p6": "earcheck",
             "error": "failed"}
PHASE_LABEL = {"p0": "读取视频", "p1": "预处理 Light-ASD/声纹", "p2": "AI 写脚本",
               "p3": "剪辑渲染", "p4": "质检 QC", "p5": "耳检", "p6": "生成报告"}


def log(m): print(f"[ci_run {time.strftime('%H:%M:%S')}] {m}", flush=True)


# --------------------------- studio API (copied from worker) ---------------------------
def api(method, path, body=None, timeout=60):
    url = STUDIO_URL + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("x-roughcut-secret", SECRET)
    if data is not None:
        req.add_header("content-type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {"ok": False, "error": f"http {e.code}"}
    except Exception as e:
        return 0, {"ok": False, "error": str(e)}


def post_update(job_id, **fields):
    fields["id"] = job_id
    fields["workerId"] = WORKER_ID
    st, body = api("POST", "/api/roughcut/worker/update", fields)
    if st != 200:
        log(f"  update({fields.get('phase','?')}) -> HTTP {st} {body.get('error')}")
    return st, body


def fetch_job_packet(job_id):
    """Pull the PRIVATE work packet (source url, 编导原稿, filename) from studio.
    This repo is public; the dispatch payload only had jobId + studioUrl, so the
    sensitive bits come back here over the secret-authed endpoint."""
    st, body = api("POST", "/api/roughcut/worker/job", {"jobId": job_id})
    if st != 200 or not body.get("ok"):
        raise RuntimeError(f"worker/job HTTP {st}: {body.get('error', body)}")
    return body  # {job, download, originalScript}


def download(url, dest, timeout=1800):
    log(f"  downloading raw -> {dest.name}")
    req = urllib.request.Request(url)  # presigned/public: no auth header
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    log(f"  downloaded {dest.stat().st_size/1e6:.1f} MB")


# --------------------------- result upload (copied from worker) ---------------------------
def github_release_upload(render_path, job_id, timeout=1800):
    """Free result hosting: upload the render as a GitHub Release asset (no R2).
    Returns the asset API URL — studio /api/roughcut/download proxies it (authed,
    stream) to the editor. Idempotent per job: replaces tag `job-<id>`."""
    tok = RESULT_REPO_TOKEN
    if not tok:
        raise RuntimeError("no RESULT_REPO_TOKEN for result upload")
    api_base = "https://api.github.com"
    repo = RESULT_REPO
    tag = f"job-{job_id}"

    def gh(method, url, data=None, ctype=None, timeout=60):
        h = {"Authorization": f"token {tok}", "Accept": "application/vnd.github+json"}
        if ctype:
            h["Content-Type"] = ctype
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read().decode() or "{}"
                return r.status, json.loads(body)
        except urllib.error.HTTPError as e:
            return e.code, (json.loads(e.read().decode() or "{}") if e.code < 500 else {})

    # replace any prior release for this job so re-runs don't collide
    st, rel = gh("GET", f"{api_base}/repos/{repo}/releases/tags/{tag}")
    if st == 200 and rel.get("id"):
        gh("DELETE", f"{api_base}/repos/{repo}/releases/{rel['id']}")
        gh("DELETE", f"{api_base}/repos/{repo}/git/refs/tags/{tag}")
    st, rel = gh("POST", f"{api_base}/repos/{repo}/releases",
                 data=json.dumps({"tag_name": tag, "name": f"roughcut {job_id}",
                                  "body": "初剪機 rough cut"}).encode(),
                 ctype="application/json")
    if st // 100 != 2 or "upload_url" not in rel:
        raise RuntimeError(f"release create failed HTTP {st}: {str(rel)[:200]}")
    upload_url = rel["upload_url"].split("{")[0]
    with open(render_path, "rb") as f:
        blob = f.read()
    st, asset = gh("POST", f"{upload_url}?name=ROUGH.mp4", data=blob,
                   ctype="video/mp4", timeout=timeout)
    if st // 100 != 2 or asset.get("state") != "uploaded":
        raise RuntimeError(f"asset upload failed HTTP {st}: {str(asset)[:200]}")
    return asset["url"]


# --------------------------- result assembly (copied from worker) ---------------------------
def ffprobe_dur(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def read_status(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def build_result(status, filename, raw_dur):
    """Assemble the contract `result` object from roughcut outputs."""
    out = status.get("outputs", {}) if status else {}
    render = out.get("render")
    result = {}
    md = out.get("status_md")
    if md and os.path.exists(md):
        result["qcMarkdown"] = Path(md).read_text()[:800_000]
    lims = []
    for f in (status.get("needs_attention") or []):
        d = f.get("detail", "")
        if d:
            lims.append(d)
        for it in (f.get("items") or [])[:8]:
            lims.append(f"　- {it}")
    if lims:
        result["limitations"] = lims[:40]
    stats = {}
    if render and os.path.exists(render):
        kept = ffprobe_dur(Path(render))
        if kept is not None:
            stats["keptSec"] = round(kept)
            if raw_dur:
                stats["removedSec"] = max(0, round(raw_dur - kept))
    name = status.get("name") if status else None
    if name:
        takes_p = REPO / "analysis" / name / "rough_takes.json"
        if takes_p.exists():
            try:
                takes = json.load(open(takes_p))
                stats["cutCount"] = sum(len(q.get("spans", [])) for q in takes)
            except Exception:
                pass
    if stats:
        result["stats"] = stats
    return result, render


# ------------------------------------- main -------------------------------------
def run_pipeline(raw, status_p, logf_p):
    """Launch roughcut.py --headless in THIS env, tail status.json, post progress."""
    child = dict(os.environ)
    child.setdefault("ROUGHCUT_VPY", sys.executable)      # single merged env
    child.setdefault("ROUGHCUT_ASD_PY", sys.executable)
    child["PYTHONUNBUFFERED"] = "1"                        # flush logs promptly to follow
    # Fast mode: skip Light-ASD (the 34-min/72%-of-runtime on-screen-speaking
    # gate). Safe for pure talking-head — with no ASD the spk gate falls back to
    # 1.0, which for a to-camera monologue equals "on-screen the whole time"
    # anyway. Editor opts in per-job via source.fast; keep ASD for montage/b-roll.
    args = [sys.executable, str(ROUGHCUT), str(raw), "--headless",
            "--status-json", str(status_p)]
    if isinstance(SOURCE, dict) and SOURCE.get("fast"):
        args.append("--no-asd")
        log("FAST mode: --no-asd (skipping Light-ASD, ~3x faster)")
    log(f"launching roughcut.py --headless on {raw.name}")
    # stdout→file (no PIPE, so no fill-buffer deadlock), but we FOLLOW that file
    # and echo new lines to our own stdout → the CI/Action log shows live phase
    # progress instead of going dark for the whole pipeline.
    with open(logf_p, "w") as logf:
        proc = subprocess.Popen(
            args, stdout=logf, stderr=subprocess.STDOUT, cwd=str(REPO), env=child)
        last_key = None
        with open(logf_p, "r") as rl:
            while proc.poll() is None:
                time.sleep(8)
                chunk = rl.read()
                if chunk:
                    sys.stdout.write(chunk); sys.stdout.flush()
                s = read_status(status_p)
                if not s:
                    continue
                ph, pct = s.get("phase"), s.get("percent", 0)
                key = (ph, pct)
                if key != last_key and ph in PHASE_MAP:
                    post_update(JOB_ID, phase=PHASE_MAP[ph],
                                phaseLabel=PHASE_LABEL.get(ph, ph), progress=int(pct))
                    last_key = key
            tail = rl.read()          # flush whatever is left after exit
            if tail:
                sys.stdout.write(tail); sys.stdout.flush()
    return proc.returncode


def lark_app_token():
    """Server-side Lark tenant_access_token from app creds (no user, no Mac)."""
    if not LARK_APP_ID or not LARK_APP_SECRET:
        raise RuntimeError("LARK_APP_ID / LARK_APP_SECRET not set")
    data = json.dumps({"app_id": LARK_APP_ID, "app_secret": LARK_APP_SECRET}).encode()
    req = urllib.request.Request(
        "https://open.larksuite.com/open-apis/auth/v3/tenant_access_token/internal",
        data=data, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        j = json.loads(r.read().decode())
    if j.get("code") != 0:
        raise RuntimeError(f"lark app token failed: {j.get('msg')}")
    return j["tenant_access_token"]


def lark_download(share_url, dest, timeout=1800):
    """Download a Lark Drive file via the APP token (cloud, no Mac)."""
    import re
    m = re.search(r"/file/([A-Za-z0-9_-]+)", share_url) or \
        re.search(r"[?&]file[_-]?token=([A-Za-z0-9_-]+)", share_url)
    if not m:
        raise RuntimeError(f"can't parse Lark file token from: {share_url[:120]}")
    ft = m.group(1)
    # Prefer a user_access_token (studio supplies a fresh one per-job via the
    # dispatch payload → LARK_USER_TOKEN): the app/tenant token is drive-scope
    # blocked for team files, the user token downloads them fine (verified).
    user_tok = os.environ.get("LARK_USER_TOKEN", "").strip()
    if user_tok:
        tok = user_tok
        log(f"  Lark(user) download file_token={ft[:10]}…")
    else:
        tok = lark_app_token()
        log(f"  Lark(app) download file_token={ft[:10]}…")
    # CHUNKED Range download (2026-07-08 root cause): Akamai edge in front of
    # open.larksuite.com 403s FULL GETs of large files — even with a valid token
    # from any IP (repro'd from the Mac: full GET 403 HTML edge error, Range GET
    # 206 OK on the same file+token). Small files were fine, which made this
    # masquerade as a permission problem. Range-loop 32MB chunks always works.
    url = f"https://open.larksuite.com/open-apis/drive/v1/files/{ft}/download"
    CH = 32 << 20
    pos = 0; total = None; t0 = time.time()
    with open(dest, "wb") as f:
        while True:
            req = urllib.request.Request(url, headers={
                "Authorization": f"Bearer {tok}",
                "Range": f"bytes={pos}-{pos + CH - 1}"})
            try:
                r = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as e:
                if e.code == 416 and pos > 0:
                    break                                  # past EOF — done
                if e.code == 403:
                    raise RuntimeError(
                        "Lark 403 — 下載被拒。若這是別人的檔：分享設定改「任何人可下載」；"
                        "或直接把檔案拖進上方上傳區（永遠可用）") from e
                if e.code == 401:
                    raise RuntimeError(
                        "Lark 401 — 雲端的 Lark token 過期（Jason 的 Mac 可能關機了）。"
                        "先用拖檔上傳，或等 Jason 開機後 30 分鐘內自動恢復") from e
                raise
            with r:
                data = r.read()
                f.write(data); pos += len(data)
                cr = r.headers.get("Content-Range", "")    # "bytes 0-333/5000"
                if "/" in cr:
                    total = int(cr.split("/")[-1])
                if r.status == 200:                        # server ignored Range: whole file
                    break
                if not data or (total is not None and pos >= total):
                    break
            if pos and pos % (256 << 20) < CH:
                log(f"  Lark chunked: {pos/1e6:.0f}/{(total or 0)/1e6:.0f} MB "
                    f"({pos/max(1,time.time()-t0)/1e6:.0f} MB/s)")
    if dest.stat().st_size < 1024:
        raise RuntimeError(f"Lark download too small ({dest.stat().st_size}B): "
                           f"{dest.read_bytes()[:200].decode('utf-8','replace')}")


def download_source(dest):
    """Storage-agnostic: SOURCE={kind:link,url}|{kind:r2,key}, else RAW_URL."""
    if SOURCE and SOURCE.get("kind") == "link":
        u = SOURCE["url"]
        if any(h in u for h in ("larksuite.com", "feishu.cn", "feishu.com")):
            lark_download(u, dest)
        else:
            download(u, dest)
    elif SOURCE and SOURCE.get("kind") == "r2":
        if DOWNLOAD and DOWNLOAD.get("sourceUrl"):
            download(DOWNLOAD["sourceUrl"], dest)  # studio presigned R2 GET
        else:
            raise RuntimeError("r2 source but studio returned no presigned sourceUrl")
    elif RAW_URL:
        download(RAW_URL, dest)
    else:
        raise RuntimeError("no SOURCE_JSON and no RAW_URL to download from")


def main():
    global SOURCE, ORIGINAL_SCRIPT, DOWNLOAD
    missing = [k for k, v in {
        "JOB_ID": JOB_ID, "STUDIO_URL": STUDIO_URL,
        "ROUGHCUT_WORKER_SECRET": SECRET, "RESULT_REPO": RESULT_REPO,
        "RESULT_REPO_TOKEN": RESULT_REPO_TOKEN}.items() if not v]
    if missing:
        log(f"FATAL: missing env: {', '.join(missing)}")
        sys.exit(1)

    log(f"job {JOB_ID} start (studio={STUDIO_URL} result_repo={RESULT_REPO})")
    post_update(JOB_ID, phase="preprocessing", phaseLabel="准备中", progress=1)

    # Pull the private work packet (public repo → nothing sensitive in dispatch).
    try:
        packet = fetch_job_packet(JOB_ID)
        job = packet.get("job") or {}
        SOURCE = job.get("source")
        DOWNLOAD = packet.get("download")
        ORIGINAL_SCRIPT = packet.get("originalScript") or ""
        # roughcut.py's script-writer reads this from the env of its child proc.
        os.environ["ROUGHCUT_ORIGINAL_SCRIPT"] = ORIGINAL_SCRIPT
        packet_filename = job.get("filename") or ""
    except Exception as e:
        post_update(JOB_ID, phase="failed", error=f"拉取任务失败: {e}")
        log(f"job {JOB_ID} FAILED (fetch packet): {e}")
        sys.exit(1)

    workdir = Path(tempfile.mkdtemp(prefix="roughcut_ci_"))
    filename = packet_filename or (
        (SOURCE.get("url", "").split("?", 1)[0].rsplit("/", 1)[-1]
         if SOURCE and SOURCE.get("kind") == "link" else "")
        or os.path.basename(RAW_URL.split("?", 1)[0]) or "raw.mp4")
    raw = workdir / filename
    try:
        download_source(raw)
    except Exception as e:
        post_update(JOB_ID, phase="failed", error=f"下载失败: {e}")
        log(f"job {JOB_ID} FAILED (download): {e}")
        sys.exit(1)

    raw_dur = ffprobe_dur(raw)
    if raw_dur:
        post_update(JOB_ID, phase="preprocessing", phaseLabel="预处理",
                    progress=3, durationSec=round(raw_dur, 1))

    status_p = workdir / "status.json"
    logf_p = workdir / "roughcut.log"
    try:
        rc = run_pipeline(raw, status_p, logf_p)
    except Exception as e:
        post_update(JOB_ID, phase="failed", error=f"pipeline launch 异常: {e}")
        log(f"job {JOB_ID} FAILED (launch): {e}")
        sys.exit(1)
    try:
        tail = logf_p.read_text()[-1500:]
    except Exception:
        tail = ""
    log(f"roughcut.py exited rc={rc}")

    status = read_status(status_p)
    result, render = build_result(status, filename, raw_dur)

    # terminal handling by exit code (0 clean / 2 flags / 1 error / 3 halt)
    if rc in (0, 2) and render and os.path.exists(render):
        try:
            result["roughUrl"] = github_release_upload(render, JOB_ID)
        except Exception as e:
            post_update(JOB_ID, phase="failed", error=f"结果上传异常: {e}")
            log(f"job {JOB_ID} FAILED (upload): {e}")
            sys.exit(1)
        if rc == 0:
            post_update(JOB_ID, phase="done", progress=100, result=result)
            log(f"job {JOB_ID} DONE (clean) -> {result['roughUrl']}")
            sys.exit(0)
        # rc == 2: render produced but flagged — needs human ear-check
        flags = [{"code": str(f.get("kind", "FLAG")).upper(),
                  "detail": f.get("detail", "")[:290]}
                 for f in (status.get("needs_attention") or [])]
        post_update(JOB_ID, phase="needs_human", progress=100,
                    result=result, flags=flags[:50])
        log(f"job {JOB_ID} NEEDS_HUMAN ({len(flags)} flags) — render delivered")
        sys.exit(0)

    err = (status or {}).get("error") or f"pipeline exit {rc}\n{tail}"
    post_update(JOB_ID, phase="failed", error=str(err)[:1900])
    log(f"job {JOB_ID} FAILED: {str(err)[:200]}")
    sys.exit(1)


if __name__ == "__main__":
    main()
