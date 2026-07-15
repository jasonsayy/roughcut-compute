#!/usr/bin/env python3
"""
cutgen.py — VIDEO-AGNOSTIC rough-cut engine for raw-only videos (no editor reference).
Same engine as asd_v5.py (script-supervised take selection + energy boundaries + render)
+ perfect_v5.py (per-line candidate enumeration + calibrated fine CAM++ judge +
coverage-aware pick + repair + rhythm), with the ONE structural difference:

  BOOTSTRAPPED voiceprints from the raw itself (no editor cut, no _dualvp_nv.npz):
    character = 20 loudest (p70) dip-separated speech regions >=1.5s that are also
                Light-ASD on-screen-speaking (spk_frac>=0.5; skipped in --no-asd),
                CAM++ 2s windows, centroid = norm mean after dropping 10% least
                self-similar.
    director  = regions with p70 <= char median p70 - 5 dB (quiet off-mic voice),
                bottom-30% cos-to-char cohort. Fallback if <4 windows: all windows
                NOT overlapping character regions, bottom 20% cos-to-char.
  Per-video CHAR_P70_MIN = character median p70 - 4 dB.
  Per-video 2s + 1s dual-cos caches (_dualcos2_<name>.npz / _dualcos1_<name>.npz,
  0.25s hop, same format as _build_dualcos2.py).

Usage:
  cutgen.py v6222                      # full run: prints -> caches -> build -> render -> verify
  cutgen.py v5618 --caches-only        # pre-compute the expensive part, stop
  cutgen.py nv --paths-json nv.json --validate-agreement   # bootstrap-vs-editor-print check
  cutgen.py v5532 --dry-check          # regression: rebuild spans only, print conflicts + cov
Overrides: _<name>_overrides.json {"<line>": {"copy": i} | {"spans": [[s,e],...]}}
  Override spans are VERBATIM (asd_v5 manual semantics): no boundary/rhythm/repair
  re-processing, exempt from conflict resolution (always win), tag stays "override".
Out: analysis/<name>/ROUGH.mp4 + rough_takes.json + rough_spans.json
"""
import os, json, re, argparse, subprocess, shutil, pickle, tempfile
os.environ.setdefault("MODELSCOPE_CACHE", os.path.expanduser("~/.cache/modelscope"))
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np, soundfile as sf
from zhconv import convert

BASE = Path(__file__).parent
# CLOUD/CI: env -> PATH -> Homebrew default (see roughcut.py header).
FF = os.environ.get("ROUGHCUT_FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = os.environ.get("ROUGHCUT_FFPROBE") or shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
FPS = 25.0          # Light-ASD demo videos are 25fps (Columbia_test converts)
SR = 16000
OUTFPS = 30
SPK_MIN = 0.0       # Light-ASD on-screen-speaking gate DISABLED (2026-07-07).
# Was 0.30 — on multi-face footage (8875/8979: KTV, 95 face tracks) Light-ASD
# picks the wrong "character" track, spk_frac≈0 for the IP's real speech, and
# the gate killed 22/23 matched lines (bootstrap fix alone didn't help — this
# per-line gate was the second kill switch). The VOICEPRINT (CHAR_P70_MIN +
# prec + cosine) is the robust speaker test; fast mode always ran spk=1.0 and
# shipped 24/27. Face track is still used for zoom centering — that part works.
LEAD_MAX = 0.27     # editor median pre-roll +272ms
QUIET_DB = 9.0      # within floor+9dB = quiet (matches _dips builds)
PARTICLES = set("啦啊嘛咯呢哦吧了的呀哈嘞喔啰")

def norm(t): return re.sub(r'[^\w一-鿿]', '', convert(t, 'zh-cn')).lower()

# =============================== paths ===============================
def default_paths(name):
    data = Path.home() / "Downloads/ip-roughcut-data/batch1"
    digits = re.sub(r'\D', '', name)
    an = BASE / "analysis" / name
    return dict(
        raw=str(data / f"IMG_{digits}.MOV"),
        wav=str(data / f"_{name}_16k.wav"),
        transcript=str(an / f"transcripts/IMG_{digits}.json"),
        script=str(an / "script.json"),
        energy=str(BASE / f"_energy10ms_{name}.npz"),
        dips=str(BASE / f"_dips_{name}.json"),
        pywork=str(BASE / f"Light-ASD/demo/{name}/pywork"),
        overrides=str(BASE / f"_{name}_overrides.json"),
        outdir=str(an),
        prints=str(BASE / f"_bootvp_{name}.npz"),
        cos2=str(BASE / f"_dualcos2_{name}.npz"),
        cos1=str(BASE / f"_dualcos1_{name}.npz"),
        segdir=str(BASE / f"_cg_{name}_segs"),
        listfile=str(BASE / f"_cg_{name}_list.txt"),
        concat=str(BASE / f"_cg_{name}_concat.mp4"),
    )

def resolve_paths(name, paths_json):
    P = default_paths(name)
    if paths_json:
        ov = json.load(open(paths_json))
        for k, v in ov.items():
            p = Path(os.path.expanduser(v))
            P[k] = str(p if p.is_absolute() else BASE / p)
    return P

# =============================== CAM++ (batched, from perfect_v5) ===============================
_sv = None
def sv():
    global _sv
    if _sv is None:
        from modelscope.pipelines import pipeline
        _sv = pipeline(task='speaker-verification', model='iic/speech_campplus_sv_zh-cn_16k-common')
    return _sv

def embed_batch(wavs):
    out = []; tmp = Path(tempfile.mkdtemp())
    for i in range(0, len(wavs), 48):
        ps = []
        for j, w in enumerate(wavs[i:i+48]):
            p = tmp / f"w{i+j}.wav"; sf.write(p, w, SR); ps.append(str(p))
        if len(ps) == 1: ps = ps * 2; single = True
        else: single = False
        r = sv()(ps, output_emb=True)['embs']
        E = np.array(r).reshape(len(ps), -1)
        out.append(E[:1] if single else E)
        for p in set(ps): os.unlink(p)
    return np.vstack(out) if out else np.zeros((0, 192))

def rownorm(E): return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
def vnorm(v): return v / (np.linalg.norm(v) + 1e-9)
def cosn(E, v):
    return rownorm(E) @ vnorm(v)

# =============================== per-video state (set by init) ===============================
SCRIPT = None; words = None; RUNS = None
DB = None; FLOOR = None; DIPS = None
Y = None; RAW = None; AN = None; PTH = None
CHAR = None; DIRP = None; CHAR_SELFSIM = None; CHAR_P70_MIN = None
NO_ASD = False; s_state = None; NAS = 0
FACE_C = None; FACE_SCALE = (1.0, 1.0)
_cc = _cd = _ct = None; DWIN = None
_cc1 = _cd1 = _ct1 = None; DWIN1 = None

def raw_display_dims(raw):
    """decoded (display) WxH of the raw — ffmpeg filters see the AUTOROTATED frame"""
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height:stream_side_data=rotation",
                        "-of", "json", str(raw)], capture_output=True, text=True)
    j = json.loads(r.stdout)["streams"][0]
    w, h = int(j["width"]), int(j["height"])
    rot = 0
    for sd in j.get("side_data_list", []) or []:
        if "rotation" in sd: rot = int(sd["rotation"])
    return (h, w) if rot % 180 else (w, h)

def db_at(t): return DB[min(len(DB)-1, max(0, int(t*100)))]

def spk_frac(s, e):
    if NO_ASD: return 1.0
    a, b = int(s*FPS), min(int(e*FPS)+1, NAS)
    return float((s_state[a:b] >= 0.15).mean()) if b > a else 0.0

def p70_dbfs(s, e):
    i0, i1 = int(s*100), min(len(DB), int(e*100))
    if i1 <= i0: return -90.0
    seg = DB[i0:i1]; voiced = seg[seg > FLOOR + QUIET_DB]
    return float(np.percentile(voiced, 70)) if len(voiced) >= 10 else -90.0

# =============================== bootstrap prints ===============================
def speech_regions():
    """dip-separated voiced regions over [0, dur] (complement of the quiet valleys)"""
    dur = len(Y) / SR
    bounds = [0.0]
    for a, b in DIPS: bounds += [a, b]
    bounds.append(dur)
    regs = []
    for i in range(0, len(bounds)-1, 2):
        ra, rb = bounds[i], bounds[i+1]
        if rb - ra > 0.05: regs.append([ra, rb])
    return regs

def _region_windows(a, b, W=2.0, H=1.0, minw=1.0):
    out = []
    if b - a < W:
        if b - a >= minw: out.append((a, b))
        return out
    t = a
    while t + W <= b + 1e-6:
        out.append((t, t + W)); t += H
    return out

def _embed_spans(spans):
    wavs = [Y[int(a*SR):int(b*SR)] for a, b in spans]
    return rownorm(embed_batch(wavs))

def bootstrap_prints(P):
    """char + director centroids from the raw itself. Returns (char, dirp, selfsim, med_p70, stats)."""
    regs = speech_regions()
    info = [(p70_dbfs(a, b), a, b) for a, b in regs]
    # --- character: 20 loudest >=1.5s regions (voiceprint from all loud speech) ---
    # NOT gated on on-screen-speaking (spk_frac). The ASD gate HURT matching on
    # multi-face footage — 8875 (95 face tracks) picked the wrong char track and
    # matched 1/24 lines — with no benefit on clean footage (5532: all-loud 31 vs
    # gated 29). Light-ASD still runs for the FACE TRACK (zoom/centering); we just
    # don't gate the voiceprint on it. The IP's 口播 is the loudest sustained
    # speaker, so the loud-region top-20 reliably captures them.
    cand = [(p, a, b) for p, a, b in info if b - a >= 1.5 and p > -80]
    cand.sort(key=lambda x: -x[0])
    char_regs = cand[:20]
    if len(char_regs) < 5:
        raise SystemExit(f"[prints] only {len(char_regs)} character regions — cannot bootstrap "
                         f"(video has almost no sustained speech — check the raw)")
    med_p70 = float(np.median([p for p, _, _ in char_regs]))
    cw = []
    for _, a, b in char_regs: cw += _region_windows(a, b, minw=1.5)
    Ec = _embed_spans(cw)
    c0 = vnorm(Ec.mean(0)); s0 = Ec @ c0
    keep = s0 >= np.percentile(s0, 10)          # drop 10% least self-similar
    char = vnorm(Ec[keep].mean(0))
    selfsim = Ec @ char
    # --- director: quiet regions (p70 <= char med - 5dB), bottom-30% cos-to-char ---
    thr = med_p70 - 5.0
    char_set = [(a, b) for _, a, b in char_regs]
    def in_char(a, b): return any(min(b, cb) - max(a, ca) > 0.2 for ca, cb in char_set)
    dregs = [(p, a, b) for p, a, b in info
             if b - a >= 0.6 and -80 < p <= thr and not in_char(a, b)]
    dw = []
    for _, a, b in dregs: dw += _region_windows(a, b, minw=0.6)
    dw = dw[:300]
    mode = "quiet-regions"
    if len(dw) >= 4:
        Ed = _embed_spans(dw)
        dcos = Ed @ char
        cohort = dcos <= np.percentile(dcos, 30)
        if cohort.sum() < 2: cohort = dcos <= np.percentile(dcos, 50)
        dirp = vnorm(Ed[cohort].mean(0))
        nd, nc = len(dw), int(cohort.sum())
    else:
        mode = "fallback-nonchar"
        fw = []
        for p, a, b in info:
            if b - a >= 0.6 and p > -80 and not in_char(a, b):
                fw += _region_windows(a, b, minw=0.6)
        fw = fw[:400]
        if len(fw) < 2:
            raise SystemExit("[prints] no non-character windows at all — cannot bootstrap director")
        Ed = _embed_spans(fw)
        dcos = Ed @ char
        cohort = dcos <= np.percentile(dcos, 20)
        if cohort.sum() < 2: cohort = dcos <= np.percentile(dcos, 40)
        dirp = vnorm(Ed[cohort].mean(0))
        nd, nc = len(fw), int(cohort.sum())
    ccd = float(np.dot(char, dirp))
    stats = dict(n_char_regions=len(char_regs), n_char_windows=len(cw),
                 char_med_p70=round(med_p70, 1), char_p70_min=round(med_p70 - 4.0, 1),
                 n_dir_regions=len(dregs), n_dir_windows=nd, dir_cohort=nc,
                 dir_mode=mode, cos_char_dir=round(ccd, 3))
    print(f"[prints] char: {len(char_regs)} regions / {len(cw)} windows, med p70={med_p70:.1f} dBFS "
          f"-> CHAR_P70_MIN={med_p70-4.0:.1f}", flush=True)
    print(f"[prints] dir({mode}): {len(dregs)} quiet regions / {nd} windows, cohort={nc}", flush=True)
    print(f"[prints] cos(char,dir) = {ccd:.3f}  (want well under 0.5)", flush=True)
    if ccd > 0.6:
        print(f"[prints] ⚠️⚠️  cos(char,dir)={ccd:.3f} > 0.6 — PRINTS UNRELIABLE FOR THIS VIDEO "
              f"(character and 'director' voices not separable). Results untrustworthy.", flush=True)
    elif ccd > 0.5:
        print(f"[prints] ⚠️ cos(char,dir)={ccd:.3f} above 0.5 — weaker separation than newvid", flush=True)
    np.savez(P['prints'], char=char, dir=dirp, char_selfsim=selfsim,
             cos_char_dir=ccd, char_med_p70=med_p70, stats=json.dumps(stats))
    return char, dirp, selfsim, med_p70, stats

# =============================== dual-cos caches ===============================
def build_dualcos(P, char, dirp, W, out):
    HOP = 0.25
    dur = len(Y) / SR
    ct = np.arange(0.0, dur - W, HOP)
    E = []
    for i in range(0, len(ct), 96):
        wavs = [Y[int(t*SR):int(t*SR)+int(W*SR)] for t in ct[i:i+96]]
        E.append(embed_batch(wavs))
        print(f"  dualcos{int(W)} {min(i+96, len(ct))}/{len(ct)}", flush=True)
    E = rownorm(np.vstack(E))
    cc = E @ vnorm(char); cd = E @ vnorm(dirp)
    np.savez(out, cc=cc, cd=cd, ct=ct, win=W)
    print(f"saved {out} ({len(ct)} windows)", flush=True)

# =============================== init ===============================
def init(name, paths_json=None, no_asd=False, need_caches=True):
    global SCRIPT, words, RUNS, DB, FLOOR, DIPS, Y, RAW, AN, PTH
    global CHAR, DIRP, CHAR_SELFSIM, CHAR_P70_MIN, NO_ASD, s_state, NAS
    global _cc, _cd, _ct, DWIN, _cc1, _cd1, _ct1, DWIN1
    P = resolve_paths(name, paths_json); PTH = P
    RAW = Path(P['raw']); AN = Path(P['outdir']); AN.mkdir(parents=True, exist_ok=True)
    SCRIPT = json.load(open(P['script']))
    raww = [w for w in json.load(open(P['transcript']))["words"] if norm(w['text'])]
    words = [dict(t=norm(w['text']), s=float(w['start']), e=float(w['end'])) for w in raww]
    ez = np.load(P['energy']); DB = ez["db"]; FLOOR = float(ez["floor"])
    DIPS = json.load(open(P['dips']))
    y, _ = sf.read(P['wav']); Y = np.asarray(y, "float32")
    if Y.ndim > 1: Y = Y[:, 0].copy()
    # Light-ASD
    pw = Path(P['pywork'])
    have_asd = (pw / "scores.pckl").exists() and (pw / "tracks.pckl").exists()
    NO_ASD = no_asd or not have_asd
    if NO_ASD:
        print(f"[init] ⚠️ NO Light-ASD ({pw}) — spk gate falls back to 1.0 "
              f"(on-screen-speaking check DISABLED)", flush=True)
        s_state = None; NAS = 0
    else:
        # pickle OK: local trusted Light-ASD cache we generated ourselves (same as asd_v5.py)
        tracks = pickle.load(open(pw / "tracks.pckl", "rb"))
        scores = pickle.load(open(pw / "scores.pckl", "rb"))
        main_t = int(np.argmax([len(t['track']['frame']) for t in tracks]))
        fr = np.array(tracks[main_t]['track']['frame']).astype(int)
        sc = np.array(scores[main_t]).astype(float)
        M = min(len(fr), len(sc)); fr = fr[:M]; sc = sc[:M]; NAS = int(fr.max()) + 1
        s_state = np.full(NAS, -5.0)
        for k, f in enumerate(fr):
            s_state[f] = float(np.mean(sc[max(k-2, 0):min(k+3, len(sc))]))
        # ROUND-2 SPEC: face centers for zoom centering (bbox in DEMO-video coords, 25fps)
        global FACE_C, FACE_SCALE
        bb = np.array(tracks[main_t]['track']['bbox'], dtype=float)[:len(fr)]
        FACE_C = np.full((NAS, 2), np.nan)
        FACE_C[fr, 0] = (bb[:, 0] + bb[:, 2]) / 2
        FACE_C[fr, 1] = (bb[:, 1] + bb[:, 3]) / 2
        # fill gaps (nearest known)
        for c in (0, 1):
            v = FACE_C[:, c]; ok = ~np.isnan(v)
            if ok.any():
                idx = np.where(ok)[0]
                FACE_C[:, c] = np.interp(np.arange(NAS), idx, v[idx])
        # demo video width (Columbia_test downscales) -> scale to RAW display pixels
        demo_avi = pw.parent / "pyavi" / "video.avi"
        try:
            r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width,height", "-of", "csv=p=0", str(demo_avi)],
                               capture_output=True, text=True)
            dw, dh = [int(x) for x in r.stdout.strip().split("\n")[0].split(",")[:2]]
        except Exception:
            dw, dh = 608, 1080
        rw, rh = raw_display_dims(RAW)
        FACE_SCALE = (rw / dw, rh / dh)
        print(f"[init] face track: {len(fr)} frames, demo {dw}x{dh} -> raw {rw}x{rh} "
              f"scale {FACE_SCALE[0]:.2f}/{FACE_SCALE[1]:.2f}", flush=True)
    # speech runs (from asd_v5)
    global RUNS
    RUNGAP = 0.9
    _groups = []; _cur = [0]
    for k in range(1, len(words)):
        if words[k]['s'] - words[k-1]['e'] > RUNGAP: _groups.append(_cur); _cur = [k]
        else: _cur.append(k)
    _groups.append(_cur)
    RUNS = []
    for idx in _groups:
        text = "".join(words[k]['t'] for k in idx)
        cmap = []
        for k in idx: cmap += [k] * len(words[k]['t'])
        RUNS.append(dict(i0=idx[0], i1=idx[-1], text=text, cmap=cmap))
    # prints (bootstrap or cached)
    if Path(P['prints']).exists():
        z = np.load(P['prints'])
        CHAR = z["char"]; DIRP = z["dir"]; CHAR_SELFSIM = z["char_selfsim"]
        med = float(z["char_med_p70"]); ccd = float(z["cos_char_dir"])
        print(f"[init] prints cached: cos(char,dir)={ccd:.3f} char_med_p70={med:.1f}", flush=True)
        if ccd > 0.6: print(f"[init] ⚠️⚠️ cached prints cos(char,dir)={ccd:.3f} > 0.6 — UNRELIABLE", flush=True)
    else:
        CHAR, DIRP, CHAR_SELFSIM, med, _ = bootstrap_prints(P)
    CHAR_P70_MIN = med - 4.0
    # caches
    if need_caches:
        if not Path(P['cos2']).exists(): build_dualcos(P, CHAR, DIRP, 2.0, P['cos2'])
        if not Path(P['cos1']).exists(): build_dualcos(P, CHAR, DIRP, 1.0, P['cos1'])
        zc = np.load(P['cos2']); _cc = zc["cc"]; _cd = zc["cd"]; _ct = zc["ct"]
        DWIN = ((_cd - _cc) > 0.0) & (_cd >= 0.28)
        z1 = np.load(P['cos1']); _cc1 = z1["cc"]; _cd1 = z1["cd"]; _ct1 = z1["ct"]
        DWIN1 = ((_cd1 > _cc1) & (_cd1 >= 0.28))
        print(f"[init] caches: 2s flags {int(DWIN.sum())}/{len(DWIN)}  "
              f"1s flags {int(DWIN1.sum())}/{len(DWIN1)}", flush=True)
    return P

# =============================== asd_v5 machinery (verbatim logic) ===============================
def hard_risk(s, e):
    ov = np.minimum(_ct + 2.0, e) - np.maximum(_ct, s)
    return int(DWIN[ov >= min(1.25, max(0.5, (e - s) * 0.8))].sum())

def piece_dirty(a, b):
    inside = (_ct >= a - 0.10) & (_ct + 2.0 <= b + 0.10)
    if inside.any() and DWIN[inside].any(): return True
    in1 = np.where((_ct1 >= a - 0.05) & (_ct1 + 1.0 <= b + 0.05))[0]
    f = DWIN1[in1]
    return bool(len(f) >= 2 and np.any(f[:-1] & f[1:]))

def line_matches(C):
    out = {}; LC = len(C)
    for R in RUNS:
        T = R['text']
        if len(T) < 4: continue
        offs = []; pos = 0
        for k in range(R['i0'], R['i1']+1): offs.append(pos); pos += len(words[k]['t'])
        for o in offs:
            seg = T[o:o+int(LC*1.25)+2]
            if len(seg) < max(4, int(LC*0.30)): continue
            sm = SequenceMatcher(None, C, seg, autojunk=False)
            blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
            if not blocks: continue
            matched = sum(b.size for b in blocks); cov = matched / LC
            if cov < 0.15: continue
            apos = set(); charw = {}; bmin = None; bmax = 0
            for b in blocks:
                for k in range(b.size):
                    apos.add(b.a+k); charw[b.a+k] = R['cmap'][o+b.b+k]
                bmin = b.b if bmin is None else min(bmin, b.b); bmax = max(bmax, b.b+b.size-1)
            w0 = R['cmap'][o+bmin]; w1 = R['cmap'][o+bmax]
            s, e = words[w0]['s'], words[w1]['e']
            span_chars = sum(len(words[k]['t']) for k in range(w0, w1+1))
            m = dict(cov=cov, prec=matched/max(1, span_chars), apos=apos, charw=charw,
                     w0=w0, w1=w1, s=s, e=e, amin=min(apos), amax=max(apos))
            key = (w0, w1)
            if key not in out or cov > out[key]['cov']: out[key] = m
    ms = list(out.values())
    for m in ms:
        m['spk'] = round(spk_frac(m['s'], m['e']), 2)
        m['p70'] = round(p70_dbfs(m['s'], m['e']), 1)
        m['hard'] = hard_risk(m['s'], m['e'])
        exp = len(C)*0.17 + 0.3
        m['durr'] = round((m['e'] - m['s']) / exp, 2)
    return ms

def qualified(m, LC, amin_best, amax_best):
    if m['p70'] < CHAR_P70_MIN or m['spk'] < SPK_MIN: return False
    if m['amin'] > amin_best+1 or m['amax'] < min(LC-3, amax_best-1): return False
    if m['durr'] > 1.75: return False
    if m['cov'] >= 0.88: return True
    return m['cov'] >= 0.70 and m['durr'] >= 0.55

def chunk_ok(m):
    return (m['p70'] >= CHAR_P70_MIN and m['spk'] >= SPK_MIN and m['prec'] >= PREC_MIN
            and m['cov'] >= 0.15 and m['durr'] <= 1.75)

def lead_in(ws, prev_end):
    j = int(ws*100); lo = max(0, j-int(LEAD_MAX*100), int((prev_end+0.06)*100))
    k = j
    while k > lo and DB[k-1] < FLOOR + QUIET_DB: k -= 1
    return min(ws-0.02, k/100) if k < j else ws-0.02

def extend_particles(w1):
    while w1+1 < len(words) and words[w1+1]['t'] and words[w1+1]['t'] in PARTICLES \
          and words[w1+1]['s'] - min(words[w1]['e'], words[w1+1]['s']) < 0.30:
        w1 += 1
    return w1

def word_decay_end(w1):
    """FIX C (sentence-end protection): earliest legal cut point after word w1 =
    where the word's energy peak has DECAYED. ROUND-2 SPEC 2026-07-03 (owner: sentences
    end half-way): looser = first sustained 150ms below peak-25dB (was 20dB/120ms).
    Returns the start of that decayed region (seconds), or None if no decay before the
    next word / +1.5s."""
    s = words[w1]['s']
    nxt = words[w1+1]['s'] if w1+1 < len(words) else len(DB)/100
    i0 = int(s*100); i1 = min(len(DB), int(min(nxt, s+1.5)*100)+5)
    if i1 - i0 < 15: return None
    seg = DB[i0:i1]
    pk = int(np.argmax(seg)); thr = seg[pk] - 25.0
    run = 0
    for j in range(pk, len(seg)):
        if seg[j] < thr:
            run += 1
            if run >= 15: return (i0 + j - 14) / 100
        else:
            run = 0
    return None

def extend_script_tail(w1, C):
    """FIX C part 2 (晚安/等不到 class): AssemblyAI inflates the FINAL word's end across
    trailing silence, so durr disqualifies the match that includes it and the pick ends a
    word early (…还会讲|晚安). If the next raw word belongs to the line's tail and starts
    right after, extend w1 — the decay-protected trim_end then finds its real end."""
    if not C: return w1
    tail = C[-6:]
    guard = 0
    while w1+1 < len(words) and guard < 3:
        w = words[w1+1]
        if w['t'] and w['t'] in tail and w['s'] - words[w1]['s'] < 1.0:
            w1 += 1; guard += 1
        else:
            break
    return w1

def trim_end(w1, e_hint, C=None):
    w1 = extend_script_tail(w1, C)
    w1 = extend_particles(w1)
    s = words[w1]['s']
    nxt = words[w1+1]['s'] - 0.05 if w1+1 < len(words) else len(DB)/100
    dec = word_decay_end(w1)
    if dec is None:
        # no energy decay before the next word: word runs into it — never cut early
        return max(min(nxt, max(e_hint, s + 0.25)), min(s + 0.10, nxt))
    lo = max(s + 0.25, dec)              # never cut before the word's real decay
    cap = min(nxt, max(e_hint, lo))
    for a, b in DIPS:
        if a >= lo and a < cap:
            return min(a+0.06, cap)
    return cap

def localizer_excise(a, b):
    idx = np.where(DWIN & (_ct+2.0 > a) & (_ct < b))[0]
    reg = []
    for i in idx:
        ra, rb = float(_ct[i]), float(_ct[i])+2.0
        if reg and ra <= reg[-1][1]+0.26: reg[-1][1] = rb
        else: reg.append([ra, rb])
    if not reg: return []
    exc = []
    for i in np.where(DWIN1 & (_ct1+0.25 > a) & (_ct1 < b))[0]:
        xa, xb = max(a, float(_ct1[i])), min(b, float(_ct1[i])+0.25)
        if not any(min(rb, xb)-max(ra, xa) > 0 for ra, rb in reg): continue
        if exc and xa <= exc[-1][1]+0.13: exc[-1][1] = max(exc[-1][1], xb)
        else: exc.append([xa, xb])
    out = []; cur = a
    for xa, xb in exc:
        if xa > cur+0.05: out.append([cur, min(xa, b)])
        cur = max(cur, xb)
    if b > cur+0.05: out.append([cur, b])
    return [p for p in out if p[1]-p[0] >= 0.30 and not piece_dirty(*p)]

def intruder_split(a, b):
    ds = [d for d in DIPS if d[0] > a+0.05 and d[1] < b-0.05]
    bounds = [a] + [x for d in ds for x in d] + [b]
    keep = []
    for i in range(0, len(bounds)-1, 2):
        ra, rb = bounds[i], bounds[i+1]
        if rb-ra < 0.05: continue
        if rb-ra >= 0.30 and p70_dbfs(ra, rb) <= -30.5: continue
        keep.append([ra, rb])
    out = []
    for ra, rb in keep:
        if out and ra-out[-1][1] <= 0.50: out[-1][1] = rb
        else: out.append([ra, rb])
    return out if out else [[a, b]]

def pick_line(li, ms, LC, overrides):
    ov = overrides.get(str(li))
    if ov and 'spans' in ov: return [dict(s=a, e=b, w0=None, w1=None, manual=True) for a, b in ov['spans']], "manual"
    ok_voice = [m for m in ms if m['p70'] >= CHAR_P70_MIN and m['spk'] >= SPK_MIN]
    amin_best = min((m['amin'] for m in ok_voice), default=0)
    amax_best = max((m['amax'] for m in ok_voice), default=LC-1)
    copies = sorted([m for m in ms if qualified(m, LC, amin_best, amax_best)], key=lambda m: m['s'])
    if ov and 'copy' in ov and copies: return [copies[min(ov['copy'], len(copies)-1)]], f"override#{ov['copy']}"
    if copies:
        clean = [m for m in copies if m['hard'] == 0]
        pickd = clean[-1] if clean else copies[-1]
        return [pickd], f"take(last{' clean' if clean else '*'} of {len(copies)})"
    frags = [m for m in ms if chunk_ok(m)]
    picks = []; cp = 0; guard = 0
    while cp < LC-2 and guard < 12:
        guard += 1
        cands = [m for m in frags if m['amin'] <= cp+2 and m['amax'] > cp+2]
        if not cands: break
        best_reach = max(m['amax'] for m in cands)
        top = [m for m in cands if m['amax'] >= best_reach-2]
        top.sort(key=lambda m: m['s'])
        chosen = top[-1]
        if picks and abs(chosen['s']-picks[-1]['s']) < 0.05: break
        picks.append(chosen); cp = chosen['amax']+1
    if picks and cp >= LC-3: return picks, f"chunks×{len(picks)}"
    if copies or picks: return (picks or [copies[-1]]), "partial"
    return None, "NONE"

# =============================== perfect_v5 machinery ===============================
def judge_windows(pieces):
    wavs = []; meta = []
    for pi, (a, b) in enumerate(pieces):
        for W, H in ((1.5, 0.25), (1.0, 0.20)):
            if b-a < W+0.05: continue
            t = a
            while t+W <= b+0.01:
                s0 = int(t*SR); wavs.append(Y[s0:s0+int(W*SR)])
                meta.append((t, W)); t += H
        if b-a < 1.05:
            s0 = int(max(0, (b+a)/2-0.5)*SR); wavs.append(Y[s0:s0+SR]); meta.append(((b+a)/2-0.5, 1.0))
    if not wavs: return []
    E = embed_batch(wavs); cc = cosn(E, CHAR); cd = cosn(E, DIRP)
    return [(meta[i][0], meta[i][1], bool(cd[i] > cc[i] and cd[i] >= 0.28), float(cd[i]-cc[i]))
            for i in range(len(meta))]

def flags_of(pieces):
    js = [x for x in judge_windows(pieces) if x[2]]
    strong = [x for x in js if x[3] >= 0.25]
    ts = sorted(x[0] for x in js)
    pairs = any(ts[i+1]-ts[i] <= 0.4 for i in range(len(ts)-1))
    return strong or (js if pairs else [])

TAIL_LOG = []
def tail_air_extend(spans):
    """ROUND-2: give the LINE-END span 0.15-0.20s of tail air after its last voice,
    extending only through REAL raw quiet (a voiced frame stops us -> director feeds
    stay excluded). Used for verbatim override lines; rhythm() does it for the rest."""
    import random
    if not spans: return spans
    a, b = spans[-1]
    rng = random.Random(6007 + int(b*100))
    tail_keep = rng.uniform(0.18, 0.25)   # round-6: 句尾要落地
    j = int(b*100)
    while j > int(a*100)+35 and DB[j-1] < FLOOR+QUIET_DB: j -= 1
    want = j/100 + tail_keep
    b2 = b
    lim = min(want, len(DB)/100 - 0.01)
    while b2 < lim and DB[int(b2*100)] < FLOOR+QUIET_DB:
        b2 = round(b2 + 0.01, 5)
    k1 = int(b2*100); k2 = min(len(DB), k1+15)
    if (DB[k1:k2] >= FLOOR+QUIET_DB).any():
        TAIL_LOG.append((round(b2, 2), "voice<0.15s after line-end cut (unextendable)"))
    spans[-1] = [a, b2]
    return spans

def rhythm(spans):
    """FIX B (joint air): pieces of ONE line. ROUND-2 SPEC 2026-07-03 (owner 8/10,
    last-2-points): line START keeps up to 0.35s real head air (breath stays); line END
    ALWAYS keeps 0.15-0.20s tail air after the last word's decay — EXTENDING the span
    end through real raw quiet when the take was cut tighter (never through voice, so
    director feeds still blocked); WITHIN-line piece joints stay tight (0.02/0.03).
    Logs any line-end cut that still sits within 0.15s of raw voice (unextendable =
    director talks right after)."""
    import random
    out = []
    n = len(spans)
    for i, (a, b) in enumerate(spans):
        if i == n-1:
            rng = random.Random(6007 + int(b*100))
            tail_keep = rng.uniform(0.18, 0.25)   # round-6: 句尾要落地
        else:
            tail_keep = 0.02
        head_keep = 0.35 if i == 0 else 0.03
        j = int(b*100)
        while j > int(a*100)+35 and DB[j-1] < FLOOR+QUIET_DB: j -= 1
        want = j/100 + tail_keep
        if i == n-1 and want > b:
            # extend line-end through REAL quiet only (voice frame stops us cold)
            b2 = b
            lim = min(want, len(DB)/100 - 0.01)
            while b2 < lim and DB[int(b2*100)] < FLOOR+QUIET_DB:
                b2 = round(b2 + 0.01, 5)
            b2 = max(a+0.30, b2)
        else:
            b2 = max(a+0.30, min(b, want))
        if i == n-1:
            # round-2 check: cut within 0.15s of upcoming raw voice activity?
            k1 = int(b2*100); k2 = min(len(DB), k1+15)
            if (DB[k1:k2] >= FLOOR+QUIET_DB).any():
                TAIL_LOG.append((round(b2, 2), "voice<0.15s after line-end cut (unextendable)"))
        k = int(a*100)
        while k < int(b2*100)-35 and DB[k] < FLOOR+QUIET_DB: k += 1
        a2 = min(b2-0.30, max(a, k/100-head_keep))
        out.append([round(a2*30)/30, round(b2*30)/30])
    return out

def load_overrides():
    ovf = Path(PTH['overrides'])
    return json.load(open(ovf)) if ovf.exists() else {}

def word_mid(k):
    """word midpoint with AssemblyAI end-inflation clamped: end = min(word_end,
    next_word_start) — inflated ends drag midpoints into trailing silence."""
    w = words[k]
    e = w['e']
    if k + 1 < len(words): e = min(e, words[k+1]['s'])
    return (w['s'] + max(w['s'], e)) / 2

def candidates_for(li, line):
    C = norm(line); ms = line_matches(C)
    ok = [m for m in ms if m['p70'] >= CHAR_P70_MIN and m['spk'] >= SPK_MIN]
    amin_b = min((m['amin'] for m in ok), default=0); amax_b = max((m['amax'] for m in ok), default=len(C)-1)
    quals = sorted([m for m in ms if qualified(m, len(C), amin_b, amax_b)], key=lambda m: m['s'])
    cands = []
    ov = load_overrides().get(str(li))
    if ov and 'spans' in ov: cands.append(dict(tag="override", pieces=[list(x) for x in ov['spans']], last=1))
    for rank, m in enumerate(reversed(quals[-3:])):
        a = lead_in(m['s'], 0.0); b = trim_end(m['w1'], m['e']+0.05, C)
        ps = [p for p in intruder_split(a, b) if p[1]-p[0] >= 0.30 and not piece_dirty(*p)] \
             or localizer_excise(a, b)
        if ps: cands.append(dict(tag=f"take-{rank}", pieces=ps, last=1 if rank == 0 else 0))
        ps2 = [[max(p[0], m['s']-0.06), p[1]] for p in ps]
        if ps2 and ps2 != ps: cands.append(dict(tag=f"take-{rank}t", pieces=ps2, last=1 if rank == 0 else 0))
    if not any(c['tag'].startswith('take') for c in cands):
        chosen, mode = pick_line(li, ms, len(C), {})
        if chosen and not any(m.get('manual') for m in chosen):
            ps = []
            for m in chosen:
                a = lead_in(m['s'], 0.0); b = trim_end(m['w1'], m['e']+0.05, C)
                ps += [p for p in intruder_split(a, b) if p[1]-p[0] >= 0.30]
            if ps: cands.append(dict(tag=str(mode)[:14], pieces=ps, last=0))
    return cands

def excise_flags(pieces, fl):
    cuts = sorted([[x[0]+0.05, x[0]+x[1]-0.05] for x in fl])
    out = []
    for a, b in pieces:
        cur = a
        for xa, xb in cuts:
            if xb <= cur or xa >= b: continue
            if xa > cur+0.30: out.append([cur, xa])
            cur = max(cur, xb)
        if b > cur+0.30: out.append([cur, b])
    return out

def cov_of(C, ms, pieces):
    got = set()
    for m in ms:
        for p, k in m['charw'].items():
            mid = word_mid(k)
            if any(a-0.03 <= mid <= b+0.03 for a, b in pieces): got.add(p)
    return len(got)/max(1, len(C))

def repair(C, ms, pieces):
    for _ in range(3):
        got = set()
        for m in ms:
            for p, k in m['charw'].items():
                mid = word_mid(k)
                if any(a-0.03 <= mid <= b+0.03 for a, b in pieces): got.add(p)
        runs = []; r = None
        for p in range(len(C)):
            if p not in got: r = [p, p] if r is None else [r[0], p]
            else:
                if r and r[1]-r[0] >= 2: runs.append(r)
                r = None
        if r and r[1]-r[0] >= 2: runs.append(r)
        hit = False
        for lo, hi in runs:
            cands = [m for m in ms if chunk_ok(m) and m['amin'] <= lo+2 and m['amax'] >= hi-2
                     and not any(min(m['e'], b)-max(m['s'], a) > 0.4 for a, b in pieces)]
            cands.sort(key=lambda m: m['s'])
            for m in reversed(cands):
                a = lead_in(m['s'], 0.0); b = trim_end(m['w1'], m['e']+0.05, C)
                ps = [p for p in intruder_split(a, b) if p[1]-p[0] >= 0.30
                      and not any(min(p[1], y)-max(p[0], x) > 0.15 for x, y in pieces)]
                if ps and not flags_of(ps): pieces = pieces+ps; hit = True; break
            if hit: break
        if not hit: break
    return pieces

def pick(li, line, banned, excl=None):
    C = norm(line); ms = line_matches(C)
    # OVERRIDE = VERBATIM (asd_v5 manual semantics): exact spans, file order, no
    # excise/repair/rhythm, exempt from conflict resolution, tag stays "override".
    ov = load_overrides().get(str(li))
    if ov and 'spans' in ov:
        pieces = [list(x) for x in ov['spans']]
        cov = cov_of(C, ms, pieces)
        return (0, -round(cov, 1), -1, len(pieces), dict(tag="override", pieces=pieces, last=1))
    excl = excl or []
    def blocked(ps): return any(min(b, y)-max(a, x) > 0.10 for a, b in ps for x, y in excl)
    cands = [c for c in candidates_for(li, line)
             if c['tag'] != "override" and c['tag'] not in banned.get(li, set())]
    scored = []
    for c in cands:
        if excl:
            ps0 = [p for p in c['pieces'] if not blocked([p])]
            if not ps0: continue
            c = dict(c, pieces=ps0)
        fl = flags_of(c['pieces'])
        if fl:
            ps = excise_flags(c['pieces'], fl)
            if ps and not flags_of(ps): c = dict(tag=c['tag']+"-x", pieces=ps, last=c['last']); fl = []
        pieces = repair(C, ms, c['pieces']) if not fl else c['pieces']
        if excl:
            pieces = [p for p in pieces if not blocked([p])]
            if not pieces: continue
        cov = cov_of(C, ms, pieces)
        def clo(pc):
            b = 10**9
            for m in ms:
                for p, k in m['charw'].items():
                    if pc[0]-0.03 <= word_mid(k) <= pc[1]+0.03: b = min(b, p)
            return b
        c = dict(c, pieces=sorted(pieces, key=clo))
        scored.append((len(fl), -round(cov, 1), -c['last'], len(pieces), c))
        if not fl and cov >= 0.92 and c['last']: break
    scored.sort(key=lambda t: t[:4])
    return scored[0] if scored else None

# =============================== build loop (perfect_v5 main) ===============================
def raw_text_in(a, b):
    """normalized raw ASR text inside [a,b] (±0.2s, clamped word midpoints) — like perfect_v5._rp_assign"""
    return "".join(words[k]['t'] for k in range(len(words)) if a-0.2 <= word_mid(k) <= b+0.2)

def span_text(a, b):
    """tight version for FIX A dedup: raw ASR text strictly inside [a,b] (clamped mids)"""
    return "".join(words[k]['t'] for k in range(len(words)) if a <= word_mid(k) <= b)

def _ratio(x, y):
    return SequenceMatcher(None, x, y, autojunk=False).ratio()

def dedup_within_line(emitted, is_ov, conflicts):
    """FIX A part 2: two pieces of one line whose raw texts match >0.65 = same content
    delivered twice (retake stutter) — keep the LATER one (raw time)."""
    for li in sorted(emitted):
        if is_ov(li): continue
        ps = emitted.get(li) or []
        i = 0
        changed = False
        while i < len(ps) - 1:
            t1, t2 = span_text(*ps[i]), span_text(*ps[i+1])
            near = abs(ps[i][0] - ps[i+1][0]) <= 45.0   # retakes are temporally adjacent;
            # far-apart pieces sharing a phrase (越来越X) are different content, not retakes
            if near and min(len(t1), len(t2)) >= 3 and _ratio(t1, t2) > 0.65:
                later = ps[i] if ps[i][0] >= ps[i+1][0] else ps[i+1]
                dropped = ps[i+1] if later is ps[i] else ps[i]
                msg = (f"DEDUP-WITHIN L{li}: pieces [{ps[i][0]:.2f},{ps[i][1]:.2f}] ~ "
                       f"[{ps[i+1][0]:.2f},{ps[i+1][1]:.2f}] same content "
                       f"(r={_ratio(t1, t2):.2f}) — kept later, dropped "
                       f"[{dropped[0]:.2f},{dropped[1]:.2f}]")
                conflicts.append(msg); print(f"  [dedup] {msg}", flush=True)
                ps[i:i+2] = [later]
                changed = True
            else:
                i += 1
        # SEAM HEALING (re-audit round 2): after excising a duplicate block, re-snap the
        # surviving neighbours' boundaries to energy dips so the seam is not ragged
        if ps and changed:
            ps = rhythm([list(p) for p in ps])
        emitted[li] = ps

def dedup_cross_line(emitted, picks, banned, excl, is_ov, conflicts):
    """FIX A part 1: kills retake loops (v6222 ×4). After per-line picks + conflict
    resolution, two DIFFERENT lines whose emitted raw texts match >0.60 are retakes of
    the SAME spoken block (raw spans differ, content identical). Keep the line whose
    script best matches the content; the other must re-pick non-duplicate content, or
    ship EMPTY (honest hole beats a loop). Script-sibling lines (refrains, script
    ratio>=0.60) are legit and exempt."""
    def ltext(li): return "".join(span_text(a, b) for a, b in (emitted.get(li) or []))
    def near(li, lj, ps=None):
        """retakes of one block are temporally adjacent in the raw (<=45s); far-apart
        similar texts are sibling lines (世界杯…四年后… openers), NOT a loop"""
        a = ps if ps is not None else (emitted.get(li) or [])
        b = emitted.get(lj) or []
        if not a or not b: return False
        return min(abs(p[0] - q[0]) for p in a for q in b) <= 45.0
    def dup_of(li, txt, ps=None):
        """which other line's emitted content duplicates txt (None if none)"""
        for lj in emitted:
            if lj == li: continue
            tj = ltext(lj)
            if min(len(txt), len(tj)) < 6: continue
            if not near(li, lj, ps): continue
            if _ratio(norm(SCRIPT[li]), norm(SCRIPT[lj])) >= 0.60: continue  # legit refrain
            if _ratio(txt, tj) > 0.60: return lj
        return None
    skip = set()
    for guard in range(24):
        pair = None
        lines = sorted(k for k in emitted if k >= 0)
        for x, li in enumerate(lines):
            ti = ltext(li)
            if len(ti) < 6: continue
            for lj in lines[x+1:]:
                if (li, lj) in skip: continue
                tj = ltext(lj)
                if len(tj) < 6: continue
                if not near(li, lj): continue
                if _ratio(norm(SCRIPT[li]), norm(SCRIPT[lj])) >= 0.60: continue
                r = _ratio(ti, tj)
                if r > 0.60: pair = (li, lj, r); break
            if pair: break
        if not pair: return
        li, lj, r = pair
        if is_ov(li) and is_ov(lj):
            msg = f"DEDUP-CROSS L{li}~L{lj} r={r:.2f} BOTH override — kept both (check overrides file)"
            conflicts.append(msg); print(f"  [dedup] ⚠️ {msg}", flush=True)
            skip.add((li, lj))
            continue
        ti, tj = ltext(li), ltext(lj)
        if is_ov(li): win = li
        elif is_ov(lj): win = lj
        else:
            ri = max(_ratio(norm(SCRIPT[li]), ti), _ratio(norm(SCRIPT[li]), tj))
            rj = max(_ratio(norm(SCRIPT[lj]), ti), _ratio(norm(SCRIPT[lj]), tj))
            win = li if ri >= rj else lj
        lose = lj if win == li else li
        msg = (f"DEDUP-CROSS L{li}~L{lj} content r={r:.2f} (retakes of same block) -> "
               f"L{win} keeps, L{lose} re-picks")
        conflicts.append(msg); print(f"  [dedup] {msg}", flush=True)
        # loser re-picks, excluding its duplicated spans (+ everyone else's spans)
        excl_l = excl.setdefault(lose, [])
        excl_l += [list(p) for p in (emitted.get(lose) or [])]
        others = [list(p) for lk in emitted if lk != lose for p in (emitted.get(lk) or [])]
        new_ps = None
        for attempt in range(6):
            rr = pick(lose, SCRIPT[lose], banned, excl_l + others)
            if rr is None: break
            c = rr[4]
            ps = [list(p) for p in c['pieces']] if c['tag'] == "override" else rhythm(c['pieces'])
            txt = "".join(span_text(a, b) for a, b in ps)
            dj = dup_of(lose, txt, ps) if len(txt) >= 6 else None
            if dj is None:
                new_ps = ps; picks[lose] = rr
                print(f"  [dedup] L{lose} re-picked {c['tag']} "
                      f"{[[round(a,2),round(b,2)] for a,b in ps]}", flush=True)
                break
            excl_l += ps
        if new_ps is None:
            msg = (f"🕳️ DEDUP-CROSS: L{lose} has NO non-duplicate candidate — SHIPS EMPTY "
                   f"(honest hole; script: {SCRIPT[lose][:24]})")
            conflicts.append(msg); print(f"  [dedup] ⚠️⚠️ {msg}", flush=True)
            emitted[lose] = []
        else:
            emitted[lose] = new_ps
    print("  [dedup] ⚠️ guard limit hit (24 rounds) — remaining duplicates unresolved", flush=True)

# =============================== FIX B: joint air / room tone ===============================
def head_air_pad(p, can_extend=True, jitter_key=0):
    """Measure real head air inside span p; extend p[0] into raw quiet toward a
    per-joint HUMANIZED target. ROUND-2 SPEC 2026-07-03 (owner: slightly more head
    air): lead target 0.30s, jittered triangular(0.25, 0.40, mode 0.30), preferring
    REAL raw air (extension through quiet, breath included); synth room tone only as
    fallback. Returns synth room-tone pad still needed (s)."""
    import random
    rng = random.Random(7919 * (jitter_key + 1) + int(float(p[0]) * 100))
    target = rng.triangular(0.30, 0.48, 0.36)   # round-6: Jason x3 「太快」— more air
    a = float(p[0])
    k = int(a*100); k1 = int(p[1]*100)
    while k < k1 and DB[k] < FLOOR + QUIET_DB: k += 1
    air = max(0.0, k/100 - a)
    if can_extend:
        while air < target and a >= 0.011 and DB[int(a*100)-1] < FLOOR + QUIET_DB:
            a = round(a - 0.01, 5); air += 0.01
        # EDITOR 2026-07-07「进太快/画面卡卡」: strict-dip extension stalls in
        # ambient footage (KTV music raises the floor) -> almost every joint fell
        # back to synth room tone + tpad FROZEN first frame = visual stutter +
        # ambience jump + slammed entry. Prefer REAL raw footage: keep extending
        # through moderate ambience as long as (a) no ASR word lives there (no
        # speech swallowed — hard gate) and (b) energy stays under FLOOR+18dB
        # (well below on-mic speech). Real motion + real breath > frozen frame.
        if air < target:
            prev_w_end = max((w['e'] for w in words if w['e'] <= a), default=0.0)
            lo = max(0.011, prev_w_end + 0.06)
            while air < target and a - 0.01 >= lo and DB[int(a*100)-1] < FLOOR + 18.0:
                a = round(a - 0.01, 5); air += 0.01
        p[0] = a
    pad = target - air
    return pad if pad >= 1.0/OUTFPS else 0.0

def room_tone(P):
    """quietest 0.5s of the raw wav (loop-safe: 10ms edge fades), cached per video"""
    rt = Path(P['segdir']).parent / f"_rt_{Path(P['segdir']).name}.wav"
    W = 50
    means = np.convolve(DB, np.ones(W)/W, 'valid')
    i = int(np.argmin(means))
    seg = Y[int(i/100*SR):int(i/100*SR)+int(0.5*SR)].copy()
    f = int(0.01*SR)
    seg[:f] *= np.linspace(0, 1, f, dtype="float32")
    seg[-f:] *= np.linspace(1, 0, f, dtype="float32")
    # Level window (re-audit round 2): pads must be REAL room tone, never digital-dead
    # (post-master RMS > -60 dB required) yet still silencedetect-quiet (post-master
    # sample peaks < -35 dB with master gain up to ~+10). RMS-normalize to -60 dBFS
    # pre-master (post ~ -50 RMS) and hard-cap peaks at -40 dBFS (post ~ -30... -38).
    rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
    seg *= 10 ** (-60.0 / 20.0) / rms
    pk = float(np.abs(seg).max())
    cap = 10 ** (-47.0 / 20.0)
    if pk > cap: seg *= cap / pk
    sf.write(rt, seg, SR)
    print(f"[roomtone] quietest 0.5s at {i/100:.2f}s -> RMS "
          f"{20*np.log10(float(np.sqrt(np.mean(seg**2))+1e-12)):.1f} dBFS, peak "
          f"{20*np.log10(float(np.abs(seg).max())+1e-12):.1f} dBFS -> {rt.name}", flush=True)
    return rt

def _contest(li, lj, ua, ub):
    """one-to-one assignment: contested raw span goes to the line whose script text
    best matches the raw ASR words inside it (SequenceMatcher, perfect_v5._rp_assign)."""
    txt = raw_text_in(ua, ub)
    ri = SequenceMatcher(None, norm(SCRIPT[li]), txt, autojunk=False).ratio()
    rj = SequenceMatcher(None, norm(SCRIPT[lj]), txt, autojunk=False).ratio()
    return (li if ri >= rj else lj), ri, rj

def build(max_iter=4, dry=False):
    overrides = load_overrides()
    def is_ov(li):
        o = overrides.get(str(li)); return bool(o and 'spans' in o)
    banned = {}
    _bf = Path(PTH['overrides']).parent / f"_{Path(PTH['segdir']).name.replace('_cg_','').replace('_segs','')}_banned.json"
    try:
        if _bf.exists():
            for _li, _tags in json.load(open(_bf)).items():
                banned[int(_li)] = set(_tags)
            print(f"[build] cross-run bans loaded: { {k: sorted(v) for k, v in banned.items()} }", flush=True)
    except Exception as _e:
        print(f"[build] ban file unreadable ({_e}) — ignored", flush=True)
    rescue_floor = {}   # li -> relaxed CHAR_P70_MIN used to match it (audit vuln #5)
    allspans = []; qc = []; conflicts = []
    for it in range(max_iter):
        print(f"=== ITER {it} ===", flush=True)
        excl = {}; picks = {}; emitted = {}; conflicts = []
        need = list(range(len(SCRIPT)))
        for rnd in range(5):                      # conflict-resolution rounds (cap 5)
            for li in need:
                r = pick(li, SCRIPT[li], banned, excl.get(li))
                if r is None:
                    # ROUND-3 RESCUE (2026-07-08 Jason: 漏句斷 context + 結尾沒收):
                    # a line the strict floors can't match = a hole in the story.
                    # Retry ONCE with relaxed floors — per-line, so matched lines
                    # never shift. The LAST line gets extra slack: a rough ending
                    # beats a missing ending (editor can trim, can't conjure).
                    global CHAR_P70_MIN, PREC_MIN
                    _last = (li == len(SCRIPT) - 1)
                    _sv = (CHAR_P70_MIN, PREC_MIN)
                    for _lvl, (_dp, _pm) in enumerate(
                            [(9.0 if _last else 6.0, 0.28 if _last else 0.36),
                             (12.0, 0.30)]):        # rung 2: quiet sections (女生段 class)
                        CHAR_P70_MIN = _sv[0] - _dp
                        PREC_MIN = _pm
                        r = pick(li, SCRIPT[li], banned, excl.get(li))
                        if r is not None:
                            rescue_floor[li] = CHAR_P70_MIN   # bridge must judge this line at ITS floor
                            print(f"  [rescue] L{li} recovered at rung {_lvl+1}"
                                  f"{' (LAST LINE)' if _last else ''}", flush=True)
                            break
                    CHAR_P70_MIN, PREC_MIN = _sv
                picks[li] = r
                if r is None: emitted[li] = []
                else:
                    c = r[4]
                    # override = VERBATIM emitted spans; others get rhythm trim.
                    # ROUND-2: override tails still get quiet-only tail-air extension
                    # (never shrinks, never crosses voice -> excisions stay intact).
                    _ps = [list(p) for p in c['pieces']]
                    # ROUND-6 (2026-07-09 Jason: 台词讲一半被切走): AAI drops words
                    # mid-sentence -> the piece splice removed REAL speech. If the
                    # gap between two pieces of the SAME line is short and the gap
                    # audio is at IP on-mic loudness, it's the IP still talking —
                    # BRIDGE it (keep the real speech). Silence / whispered director
                    # feed stays spliced out as before.
                    _mg = []
                    for _p in _ps:
                        if (_mg and _p[0] - _mg[-1][1] < 0.80
                                and p70_dbfs(_mg[-1][1], _p[0]) >= rescue_floor.get(li, CHAR_P70_MIN)):
                            print(f"  [bridge] L{li} kept mid-sentence speech "
                                  f"[{_mg[-1][1]:.2f},{_p[0]:.2f}] (IP-loud gap)", flush=True)
                            _mg[-1][1] = _p[1]
                        else:
                            _mg.append(_p)
                    emitted[li] = tail_air_extend(_mg) \
                                  if c['tag'] == "override" else rhythm(_mg)
            # detect raw-span conflicts BETWEEN lines (overlap > 0.10s)
            losers = set()
            for li in range(len(SCRIPT)):
                for lj in range(li+1, len(SCRIPT)):
                    if li in losers: break
                    if lj in losers: continue
                    for a1, b1 in emitted.get(li) or []:
                        if li in losers or lj in losers: break
                        for a2, b2 in emitted.get(lj) or []:
                            if li in losers or lj in losers: break
                            if min(b1, b2) - max(a1, a2) <= 0.10: continue
                            oi, oj = is_ov(li), is_ov(lj)
                            if oi and oj:
                                conflicts.append(f"L{li}[{a1:.2f},{b1:.2f}] vs L{lj}[{a2:.2f},{b2:.2f}] "
                                                 f"BOTH override — kept both (check overrides file)")
                                continue
                            if oi: win, ri, rj = li, 1.0, 0.0
                            elif oj: win, ri, rj = lj, 0.0, 1.0
                            else: win, ri, rj = _contest(li, lj, min(a1, a2), max(b1, b2))
                            lose = lj if win == li else li
                            wspan = [a1, b1] if win == li else [a2, b2]
                            excl.setdefault(lose, []).append(wspan)
                            losers.add(lose)
                            conflicts.append(f"rnd{rnd} L{li}[{a1:.2f},{b1:.2f}] vs L{lj}[{a2:.2f},{b2:.2f}] "
                                             f"-> L{win} wins (r{li}={ri:.2f} r{lj}={rj:.2f}); L{lose} re-picks")
            if not losers: break
            print(f"  [conflict] round {rnd}: re-pick {sorted(losers)}", flush=True)
            need = sorted(losers)
        # safety net: residual conflicts after 5 rounds -> drop the losing piece
        drops = []
        for li in range(len(SCRIPT)):
            for lj in range(li+1, len(SCRIPT)):
                for p1 in emitted.get(li) or []:
                    for p2 in emitted.get(lj) or []:
                        if min(p1[1], p2[1]) - max(p1[0], p2[0]) <= 0.10: continue
                        if is_ov(li) and not is_ov(lj): win = li
                        elif is_ov(lj) and not is_ov(li): win = lj
                        elif is_ov(li) and is_ov(lj): continue
                        else: win, _, _ = _contest(li, lj, min(p1[0], p2[0]), max(p1[1], p2[1]))
                        lose, lp = (lj, p2) if win == li else (li, p1)
                        drops.append((lose, lp))
                        conflicts.append(f"UNRESOLVED after 5 rounds: force-drop L{lose} piece "
                                         f"[{lp[0]:.2f},{lp[1]:.2f}] (L{win} keeps)")
        for lose, lp in drops:
            emitted[lose] = [p for p in emitted[lose] if p != lp]
        # FIX A: content-level duplicate suppression (within-line stutters, cross-line loops)
        dedup_within_line(emitted, is_ov, conflicts)
        dedup_cross_line(emitted, picks, banned, excl, is_ov, conflicts)
        # assemble: qc records the ACTUAL emitted spans + cov on those spans
        # FIX B: per-line first span = line start -> extend into real head air / synth pad
        allspans = []; pads = []; qc = []
        for li, line in enumerate(SCRIPT):
            r = picks[li]; ps = emitted.get(li) or []
            if r is None:
                qc.append(dict(line=li, text=line, tag="NONE", flags=-1, cov=0.0, spans=[]))
                print(f"  {li:2d} NONE", flush=True); continue
            nfl, negcov, _, _, c = r
            C = norm(line)
            cv = cov_of(C, line_matches(C), ps)
            # FRAGMENT GUARD (round-4 2026-07-09, editor's 男生的朋友: L02 shipped
            # 0.65s of a 10-word line as garble): a sub-half-covered line is WORSE
            # than a missing one — it breaks the sentence mid-thought. Never ship
            # it; mark FRAGMENT so the iter loop bans this take and re-picks
            # (rescue fires when all takes are exhausted). Overrides are exempt.
            if cv < 0.50 and not is_ov(li):
                qc.append(dict(line=li, text=line, tag=c['tag'], flags=-1, cov=round(cv, 2), spans=[]))
                print(f"  {li:2d} FRAGMENT({c['tag']}) cov={cv:.2f} < 0.50 — take banned, not shipped", flush=True)
                continue
            for pi, p in enumerate(ps):
                pad = 0.0
                if pi == 0 and allspans:      # line start (not video start)
                    pad = head_air_pad(p, can_extend=not is_ov(li), jitter_key=li)
                allspans.append(p); pads.append(round(pad, 4))
            qc.append(dict(line=li, text=line, tag=c['tag'], flags=nfl, worst=-negcov, cov=round(cv, 2),
                           spans=[[round(a, 2), round(b, 2)] for a, b in ps]))
            print(f"  {li:2d} {c['tag']:10s} flags={nfl} pieces={len(ps)} cov={cv:.2f}", flush=True)
        bad = [q for q in qc if q.get('flags', 0) != 0]
        print(f"iter{it}: {len([q for q in qc if q.get('spans')])}/{len(SCRIPT)} lines, "
              f"{sum(b-a for a, b in allspans):.0f}s, lines-with-flags={[q['line'] for q in bad]}", flush=True)
        if not bad: break
        for q in bad:
            tags = {c['tag'] for c in candidates_for(q['line'], SCRIPT[q['line']])}
            used = banned.setdefault(q['line'], set())
            if len(tags - used) > 1: used.add(q['tag'])
    # out_at = cumulative output timestamps (concat order = qc order, incl. joint-air pads)
    tout = 0.0; si = 0
    for q in qc:
        nps = len(q.get('spans', []))
        if nps: tout += pads[si]                       # line-start pad plays before the line
        q['out_at'] = round(tout, 2)
        tout += sum(b-a for a, b in q.get('spans', []))
        si += nps
    if TAIL_LOG:
        seen = sorted(set(TAIL_LOG))
        print(f"[build] ⚠️ {len(seen)} line-end cuts within 0.15s of raw voice (unextendable):", flush=True)
        for t, msg in seen: print(f"    raw {t:.2f}: {msg}", flush=True)
    suf = "_drycheck" if dry else ""
    json.dump(allspans, open(AN/f"rough_spans{suf}.json", "w"))
    json.dump(pads, open(AN/f"rough_pads{suf}.json", "w"))
    json.dump(qc, open(AN/f"rough_takes{suf}.json", "w"), ensure_ascii=False, indent=1)
    return allspans, qc, conflicts, pads

# =============================== render (asd_v5 block) ===============================
# ROUND-2 SPEC 2026-07-03 (owner: "minimum zoom in, 确保是很center的"):
# palette capped at 1.12, crop CENTERED on the Light-ASD face track (not fixed y*0.35).
ZOOM = [1.00, 1.10, 1.04, 1.12]
# EDITOR 10/10 SPEC 2026-07-07: alternate WIDE / ZOOM-IN on consecutive cuts so
# every jump cut (same speaker, spliced) reads as an intentional push-in, not a
# jarring jump. Even cut = wide (1.00); odd cut = zoom-in, level varied for life.
# Crop stays face-centered (face_center) so the IP never drifts off-centre on zoom.
ZOOM_IN = [1.08, 1.12, 1.10]
PREC_MIN = 0.45     # match precision floor; the NONE-line rescue pass relaxes it per-line

def face_center(a, b):
    """mean face center (raw display px) over span frames; None without track data"""
    if FACE_C is None or NAS == 0: return None
    i0 = max(0, int(a*FPS)); i1 = min(NAS, int(b*FPS)+1)
    if i1 <= i0: return None
    fx = float(np.nanmean(FACE_C[i0:i1, 0])) * FACE_SCALE[0]
    fy = float(np.nanmean(FACE_C[i0:i1, 1])) * FACE_SCALE[1]
    return fx, fy

def check_boundaries(spans):
    """ROUND-2 SPEC: every cut boundary should sit in quiet (energy dip). Nudge tails
    later / heads earlier by <=60ms when the neighbouring frames are quiet; log the rest."""
    fixed = 0; bad = []
    for i, p in enumerate(spans):
        for side in (0, 1):
            t = p[side]; k = int(t*100)
            if k >= len(DB) or DB[min(k, len(DB)-1)] < FLOOR+QUIET_DB: continue
            # conservative nudge (<=60ms): only ever through DECAYING energy, so we can
            # complete a fade but never swallow a new attack (e.g. director onset).
            step = -0.01 if side == 0 else 0.01
            t2 = t; ok = False
            for _ in range(6):
                k2 = int((t2 + step)*100)
                if not (0 <= k2 < len(DB)): break
                if DB[k2] < FLOOR+QUIET_DB: t2 = round(t2 + step, 5); ok = True; break
                if DB[k2] >= DB[int(t2*100)]: break        # rising toward an attack: stop
                t2 = round(t2 + step, 5)
            if not ok:
                # EDITOR SPEC 2026-07-07 ("cut away IP's voice, start/end of sentence,
                # not complete"): the boundary sits mid-word and 60ms of decay can't
                # reach quiet. EXPAND outward (head earlier / tail later) up to 350ms
                # to the nearest real dip — keep the WHOLE word instead of clipping it.
                # 初剪比精剪鬆: extra air is fine, a chopped word is not. Clamped to
                # never cross the midpoint of the gap to the neighbouring span.
                if side == 0:
                    lim = 0.0 if i == 0 else (spans[i-1][1] + t) / 2
                else:
                    lim = len(DB)/100 if i == len(spans)-1 else (t + spans[i+1][0]) / 2
                t2 = t
                # tails get a deeper budget (1.0s): AAI-missed words mean the IP's
                # real sentence often continues well past the last known word.
                for _ in range(35 if side == 0 else 100):
                    nxt = round(t2 + step, 5)
                    if (side == 0 and nxt < lim) or (side == 1 and nxt > lim): break
                    k2 = int(nxt*100)
                    if not (0 <= k2 < len(DB)): break
                    t2 = nxt
                    if DB[k2] < FLOOR+QUIET_DB: ok = True; break
            if ok:
                p[side] = t2; fixed += 1
            else:
                bad.append((i, "head" if side == 0 else "tail", round(t, 2)))
    if fixed: print(f"[render] boundary-dip check: nudged {fixed} boundaries into quiet", flush=True)
    for i, s, t in bad:
        print(f"[render] ⚠️ boundary not in dip (unmovable): span#{i} {s} @raw {t:.2f}", flush=True)
    return fixed, bad

def vad_segments():
    """fsmn-vad speech segments over the FULL raw (cached). The ROUND-7 hard
    gate's signal: energy FLOOR+9dB goes blind under ambient music (audit vuln
    #3); the VAD model is what actually knows where speech is."""
    vf = Path(PTH['segdir']).parent / f"_vad_{Path(PTH['segdir']).name}.json"
    if vf.exists():
        return json.load(open(vf))
    from funasr import AutoModel
    vad = AutoModel(model="fsmn-vad", disable_update=True)
    segs = vad.generate(input=Y, fs=SR)[0]["value"]
    segs = [[a / 1000.0, b / 1000.0] for a, b in segs]
    json.dump(segs, open(vf, "w"))
    return segs


def render(spans, pads=None):
    sd = Path(PTH['segdir']); sd.mkdir(exist_ok=True)
    for p in sd.glob("*.mp4"): p.unlink()
    pads = pads or [0.0]*len(spans)
    check_boundaries(spans)
    # ============ ROUND-7b VOICE-ENVELOPE TAIL GATE (2026-07-10) ============
    # v1 used fsmn-VAD segments — too coarse for a continuous talker (segments
    # merge across his micro-pauses), so nearly every tail read "in-speech",
    # got blind-extended +1.5s and STILL landed on voice (render +36s, chops
    # unchanged). The empirical chopped-voice detector's signal is what matches
    # human ears: 200-3500Hz voice-band envelope at 5ms hop. Rule: the 80ms
    # before a tail must be quiet (< floorV+15dB); if not, walk forward to the
    # first point holding < floorV+12dB for 120ms (cap +2.5s, raw-order-clamped).
    # No quiet point -> KEEP b (extending buys nothing) + loud unsafe flag.
    try:
        from scipy.signal import butter, sosfilt
        _sos = butter(4, [200, 3500], btype="band", fs=SR, output="sos")
        _yb = sosfilt(_sos, Y.astype("float32"))
        _hop = int(0.005 * SR); _win = int(0.010 * SR)
        _n = max(1, (len(_yb) - _win) // _hop)
        _env = np.array([float(np.sqrt(np.mean(_yb[i*_hop:i*_hop+_win]**2)) + 1e-12)
                         for i in range(_n)], dtype="float32")
        _envdb = 20 * np.log10(_env)
        _floorv = float(np.percentile(_envdb, 5))
        def _emax(t0, t1):
            i0x, i1x = max(0, int(t0 / 0.005)), min(len(_envdb), int(t1 / 0.005) + 1)
            return float(_envdb[i0x:i1x].max()) if i1x > i0x else -120.0
    except Exception as _e:
        _envdb = None
        print(f"[render] ⚠️ envelope tail gate unavailable ({_e})", flush=True)
    unsafe = []
    if _envdb is not None:
        _heads = sorted(sp[0] for sp in spans)
        import bisect as _bs
        dur = len(DB) / 100
        moved = 0
        _maxtail = max(sp[1] for sp in spans)
        for p in spans:
            b = p[1]
            _is_last = (b >= _maxtail - 1e-6)
            _quiet_behind = _emax(b - 0.08, b) < _floorv + 15.0
            # ENDING guard (editor: trailing 口頭 tag「係咧」started right AFTER
            # the cut and its onset got clipped): the LAST span must also be
            # quiet 0.5s AHEAD — a voice onset there is the IP still finishing.
            _quiet_ahead = (not _is_last) or _emax(b, b + 0.5) < _floorv + 15.0
            if _quiet_behind and _quiet_ahead:
                continue                          # legal cut
            hi = _bs.bisect_right(_heads, b + 1e-6)
            _last_span = (b >= max(sp[1] for sp in spans) - 1e-6)
            _budget = 4.0 if _last_span else 2.5   # 結尾句給雙倍搜索預算
            lim = min((_heads[hi] - 0.03) if hi < len(_heads) else dur, b + _budget)
            t = b; nb = None
            while t + 0.12 <= lim:
                t += 0.02
                if _emax(t, t + 0.12) < _floorv + 12.0:
                    nb = t + 0.03
                    break
            if nb is not None:
                p[1] = round(min(nb, lim), 5); moved += 1
            else:
                # ROUND-7c fallback (2026-07-10 editor: 結尾最後兩句還是被削):
                # no fully-quiet point = the director replies right after the IP's
                # last word. Cut at the QUIETEST available point in the window —
                # the breath gap between IP finishing and the reply. Clipping the
                # director's onset is fine; clipping the IP's word never is.
                _cands = []
                t = b + 0.02
                while t + 0.12 <= lim:
                    _cands.append((_emax(t, t + 0.12), t))
                    t += 0.02
                if _cands:
                    _v, _t = min(_cands)
                    p[1] = round(_t + 0.03, 5)
                    print(f"[render] tail moved to quietest gap @raw {b:.2f} -> {p[1]:.2f} "
                          f"(min {_v - _floorv:.0f}dB over floor)", flush=True)
                unsafe.append(dict(raw=round(b, 2), pushed=round(p[1], 2)))
                print(f"[render] 🚨 tail_unsafe @raw {b:.2f} (no full-quiet point — cut at "
                      f"quietest gap) — editor should ear this spot", flush=True)
        if moved:
            print(f"[render] envelope tail gate: {moved} tails moved to REAL quiet", flush=True)
        json.dump(unsafe, open(AN / "_tail_unsafe.json", "w"))
    # ========================================================================
    rt = room_tone(PTH) if any(pd > 0 for pd in pads) else None
    # EDITOR 2026-07-07「画面卡卡」: the tpad clone-frame head pad = FROZEN first
    # frame at every synthesized joint — the visible stutter. Move each pad to the
    # PREVIOUS segment's tail instead: after the IP finishes a take he pauses /
    # breathes — real motion, mouth closed, perfect joint material. Audio there is
    # replaced with room tone, so gate on ASR words: if anyone speaks in the
    # borrowed window (lips would flap silently), fall back to the frozen head pad.
    headpads = [pads[i] if i < len(pads) else 0.0 for i in range(len(spans))]
    tailpads = [0.0] * len(spans)
    headborrow = [0.0] * len(spans)
    # Strategy 1 — HEAD-BORROW (v7): take the REAL video right before the take
    # (IP listening to the director's feed / breathing in — natural lead-in
    # motion) and lay room tone under it. The director speaks OFF-camera, so
    # muting him is invisible; the only failure mode is the IP mouthing along —
    # exactly what Light-ASD's on-screen-speaking fraction detects. This is the
    # correct use of spk_frac (is the FACE talking), unlike the removed identity
    # gate (WHO is talking).
    for i in range(len(spans)):
        hp = headpads[i]
        if hp <= 0: continue
        a0 = spans[i][0]
        if a0 - hp < 0.02: continue
        if not NO_ASD and spk_frac(a0 - hp, a0) < 0.40:
            headborrow[i] = hp; headpads[i] = 0.0
    # Strategy 2 — prev-tail real footage (post-take pause), gated on ASR words
    for i in range(1, len(spans)):
        hp = headpads[i]
        if hp <= 0: continue
        pb = spans[i-1][1]
        if pb + hp + 0.05 > len(DB) / 100: continue
        if any(w['s'] < pb + hp + 0.05 and w['e'] > pb - 0.02 for w in words): continue
        tailpads[i-1] += hp; headpads[i] = 0.0
    # ponytail: joints where NO real footage is borrowable (IP himself talking in
    # every nearby window) keep a frozen-frame pad — cap it at 0.12s (3-4 frames,
    # below perception) instead of the full 0.25-0.40s air target. Less air on
    # those joints, zero visible stutter. Upgrade path: Ken-Burns zoom-hold on
    # the still frame would read as an intentional cinematic hold.
    for i in range(len(spans)):
        if headpads[i] > 0.12: headpads[i] = 0.12
    nb = sum(1 for x in headborrow if x > 0); nt = sum(1 for x in tailpads if x > 0)
    nfroz = sum(1 for x in headpads if x > 0)
    if nb or nt or nfroz:
        print(f"[render] joint air: {nb} head-borrow (real pre-roll, muted), "
              f"{nt} prev-tail, {nfroz} frozen-frame fallback", flush=True)
    RW, RH = raw_display_dims(RAW)
    L = []; prev = 0.0
    for i, (a, b) in enumerate(spans):
        # Alternate wide / zoom-in on consecutive cuts (editor 10/10 spec). Odd
        # cuts push in (varied level) so the splice reads as intentional; even cuts
        # stay wide. Single-span cuts (i==0 only) stay wide.
        zoomed = (i % 2 == 1)
        z = ZOOM_IN[(i // 2) % len(ZOOM_IN)] if zoomed else 1.00
        prev = z; d = b-a
        if z > 1.001:
            cw, ch = RW/z, RH/z
            fc_xy = face_center(a, b)
            if fc_xy:
                cx = min(max(fc_xy[0] - cw/2, 0), RW - cw)
                cy = min(max(fc_xy[1] - ch/2, 0), RH - ch)
            else:
                cx, cy = (RW - cw)/2, (RH - ch)*0.35
            vf = (f"crop={cw:.0f}:{ch:.0f}:{cx:.0f}:{cy:.0f},"
                  f"scale=1080:1920:flags=lanczos,setsar=1")
        else:
            vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1"
        p = sd/f"s{i:03d}.mp4"
        hp = headpads[i]                       # frozen-frame head pad (fallback only)
        tp = tailpads[i]                       # REAL trailing footage + room-tone audio
        hb = headborrow[i]                     # REAL pre-roll footage, director muted
        if hp > 0 or tp > 0 or hb > 0:
            ss = a - hb                        # head-borrow starts the video read earlier
            dv = hb + d + tp
            vpart = (f"[0:v]{vf}"
                     + (f",tpad=start_duration={hp:.4f}:start_mode=clone" if hp > 0 else "")
                     + "[v]")
            aparts = []; ins = []
            if hp > 0 or hb > 0:               # both lay room tone under the head air
                aparts.append(f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                              f"atrim=0:{hp + hb:.4f},asetpts=PTS-STARTPTS[rth]")
                ins.append("[rth]")
            aparts.append(f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                          f"atrim={hb:.4f}:{hb + d:.4f},asetpts=PTS-STARTPTS,"
                          f"afade=t=in:st=0:d=0.008,afade=t=out:st={max(0.0, d-0.015):.3f}:d=0.015[a0]")
            ins.append("[a0]")
            if tp > 0:
                aparts.append(f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                              f"atrim=0:{tp:.4f},asetpts=PTS-STARTPTS[rtt]")
                ins.append("[rtt]")
            fc = (vpart + ";" + ";".join(aparts) + ";" + "".join(ins)
                  + f"concat=n={len(ins)}:v=0:a=1,aresample=async=1:first_pts=0[a]")
            cmd = [FF, "-y", "-ss", f"{ss:.4f}", "-t", f"{dv:.4f}", "-i", str(RAW), "-i", str(rt),
                   "-filter_complex", fc, "-map", "[v]", "-map", "[a]"]
        else:
            af = (f"afade=t=in:st=0:d=0.008,afade=t=out:st={max(0.0, d-0.015):.3f}:d=0.015,"
                  f"aresample=async=1:first_pts=0")
            cmd = [FF, "-y", "-ss", f"{a:.4f}", "-i", str(RAW), "-t", f"{d:.4f}",
                   "-map", "0:v:0", "-map", "0:a:0", "-vf", vf, "-af", af]
        subprocess.run(cmd + [
            "-fps_mode", "cfr", "-r", str(OUTFPS), "-video_track_timescale", str(OUTFPS*1000),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-avoid_negative_ts", "make_zero", "-muxpreload", "0", "-muxdelay", "0", str(p)],
            check=True, capture_output=True)
        L.append(f"file '{p}'")
    Path(PTH['listfile']).write_text("\n".join(L))
    cat = Path(PTH['concat'])
    subprocess.run([FF, "-y", "-f", "concat", "-safe", "0", "-i", PTH['listfile'],
                    "-c", "copy", "-fflags", "+genpts", str(cat)], check=True, capture_output=True)
    comp = "acompressor=threshold=-26dB:ratio=3:attack=8:release=180"
    r = subprocess.run([FF, "-y", "-i", str(cat), "-af", f"{comp},loudnorm=I=-13.5:TP=-1.5:LRA=7:print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True)
    tail = "\n".join(r.stderr.splitlines()[-15:])
    mj = json.loads(tail[tail.index("{"):tail.index("}")+1])
    # GUARANTEED-LINEAR master: loudnorm linear=true silently falls back to DYNAMIC when
    # the needed gain exceeds true-peak headroom (v5618: +11.1 needed vs +7.7 headroom)
    # — dynamic re-boosts quiet feeds/room-tone pads (the audit's -35dB-floor failure).
    # Apply a plain linear volume gain clamped by TP instead: floor stays a floor.
    need = -13.5 - float(mj['input_i'])
    head = -1.5 - float(mj['input_tp'])
    gain = min(need, head)
    if gain < need:
        print(f"[render] master gain TP-clamped: {gain:+.1f} dB (target needed {need:+.1f}) "
              f"-> output ~{float(mj['input_i'])+gain:.1f} LUFS (linear, no quiet re-boost)", flush=True)
    out = AN/"ROUGH.mp4"
    subprocess.run([FF, "-y", "-i", str(cat), "-c:v", "copy", "-af", f"{comp},volume={gain:.2f}dB",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)],
                   check=True, capture_output=True)
    print(f"rendered {out}", flush=True)
    return out

# =============================== acceptance: mini verifier + coverage ===============================
def verify_render(target, margin=0.10, dir_min=0.30):
    """dual_verify-style scoring of the RENDER with the bootstrapped prints (2s win, 0.5 hop)."""
    from funasr import AutoModel
    vad = AutoModel(model="fsmn-vad", disable_update=True)
    tmp = tempfile.mktemp(suffix=".wav")
    subprocess.run([FF, "-y", "-v", "error", "-i", str(target), "-ac", "1", "-ar", str(SR), "-vn", tmp], check=True)
    y, _ = sf.read(tmp); os.remove(tmp); y = np.asarray(y, "float32")
    segs = vad.generate(input=y, fs=SR)[0]["value"]
    W = 2.0; H = 0.5; w = int(W*SR); h = int(H*SR)
    ts = []; wavs = []
    for a_ms, b_ms in segs:
        s0 = int(a_ms/1000*SR); s1 = int(b_ms/1000*SR)
        if s1-s0 < int(0.3*SR): continue   # 0.6→0.3: short director interjections must be scored
        if s1-s0 < w:
            ts.append(s0/SR); wavs.append(y[s0:s1])
        else:
            for st in range(s0, s1-w+1, h):
                ts.append(st/SR); wavs.append(y[st:st+w])
    if not wavs:
        print("[verify] no speech windows in render?!"); return False
    E = embed_batch(wavs)
    dc = cosn(E, CHAR); dd = cosn(E, DIRP)
    p05 = float(np.percentile(CHAR_SELFSIM, 5))
    is_dir = (dd > dc + margin) & (dd >= dir_min) & (dc < p05)
    n = int(is_dir.sum())
    print(f"[verify] {Path(target).name}: {n}/{len(ts)} director windows "
          f"(margin={margin} dir_min={dir_min} char_p05={p05:.3f}) "
          f"cos_char mean={dc.mean():.3f} min={dc.min():.3f} | cos_dir mean={dd.mean():.3f} max={dd.max():.3f}", flush=True)
    if n:
        regs = []
        for i in np.where(is_dir)[0]:
            t = ts[i]
            if regs and t <= regs[-1][1]+0.6: regs[-1][1] = t+W; regs[-1][2] = max(regs[-1][2], float(dd[i]-dc[i]))
            else: regs.append([t, t+W, float(dd[i]-dc[i])])
        for a, b, mg in regs:
            print(f"  [verify] FLAG {a:7.2f}-{b:<7.2f} margin=+{mg:.3f}", flush=True)
        json.dump(regs, open(AN / "_verify_flags.json", "w"))
        print(f"[verify] VERDICT: FAIL — {len(regs)} region(s)", flush=True)
        return False
    json.dump([], open(AN / "_verify_flags.json", "w"))
    print("[verify] VERDICT: PASS — 0 director windows", flush=True)
    return True

def coverage_summary(qc):
    print("[coverage] per-line char coverage of shipped spans:", flush=True)
    low = 0
    for q in qc:
        C = norm(q['text']); ms = line_matches(C)
        cv = cov_of(C, ms, q.get('spans', []))
        mark = "" if cv >= 0.85 else (" ⚠️" if cv >= 0.6 else " ⚠️⚠️")
        if cv < 0.85: low += 1
        print(f"  L{q['line']:2d} cov={cv:.2f} {q.get('tag','-'):12s} {q['text'][:24]}{mark}", flush=True)
    print(f"[coverage] {len(qc)-low}/{len(qc)} lines >=0.85", flush=True)

# =============================== nv validation (bootstrap vs editor prints) ===============================
def validate_agreement(P):
    """Embed the same 2s/0.25 grid as _dualcos2_nv.npz with the BOOTSTRAPPED prints;
    compare flagged (director) windows vs the editor-print cache. Report agreement."""
    ed2 = BASE/"_dualcos2_nv.npz"; edvp = BASE/"_dualvp_nv.npz"
    ze = np.load(ed2); ect = ze["ct"]; ecc = ze["cc"]; ecd = ze["cd"]
    boot_cache = BASE/"_dualcos2_nvboot.npz"
    if boot_cache.exists():
        zb = np.load(boot_cache); bct = zb["ct"]; bcc = zb["cc"]; bcd = zb["cd"]
    else:
        W = 2.0; HOP = 0.25; dur = len(Y)/SR
        bct = np.arange(0.0, dur-W, HOP)
        E = []
        for i in range(0, len(bct), 96):
            wavs = [Y[int(t*SR):int(t*SR)+int(W*SR)] for t in bct[i:i+96]]
            E.append(embed_batch(wavs))
            print(f"  nvboot {min(i+96, len(bct))}/{len(bct)}", flush=True)
        E = rownorm(np.vstack(E))
        bcc = E @ vnorm(CHAR); bcd = E @ vnorm(DIRP)
        np.savez(boot_cache, cc=bcc, cd=bcd, ct=bct, win=W)
    n = min(len(ect), len(bct))
    if abs(float(ect[0]-bct[0])) > 1e-6 or abs(float(ect[min(n,100)-1]-bct[min(n,100)-1])) > 1e-6:
        print("[validate] ⚠️ grids differ — comparing on min overlap anyway")
    FE = ((ecd[:n]-ecc[:n]) > 0.0) & (ecd[:n] >= 0.28)     # editor-print DWIN rule
    FB = ((bcd[:n]-bcc[:n]) > 0.0) & (bcd[:n] >= 0.28)     # bootstrap-print DWIN rule
    inter = int((FE & FB).sum()); ne = int(FE.sum()); nb = int(FB.sum())
    union = int((FE | FB).sum())
    # ±1-window (0.25s) tolerant recall: editor-flag counted if boot flags within 1 window
    FBpad = FB.copy()
    FBpad[:-1] |= FB[1:]; FBpad[1:] |= FB[:-1]
    rec_tol = int((FE & FBpad).sum())
    FEpad = FE.copy(); FEpad[:-1] |= FE[1:]; FEpad[1:] |= FE[:-1]
    prec_tol = int((FB & FEpad).sum())
    print("\n=== VALIDATION: bootstrapped prints vs editor prints (newvid, 2s grid) ===")
    print(f"  editor-print flags : {ne}/{n} windows")
    print(f"  boot-print flags   : {nb}/{n} windows")
    print(f"  exact overlap      : {inter}  | recall(ed)={inter/max(1,ne)*100:.1f}%  "
          f"precision(boot)={inter/max(1,nb)*100:.1f}%  jaccard={inter/max(1,union)*100:.1f}%")
    print(f"  ±0.25s tolerant    : recall(ed)={rec_tol/max(1,ne)*100:.1f}%  "
          f"precision(boot)={prec_tol/max(1,nb)*100:.1f}%")
    ok = rec_tol/max(1, ne) > 0.70
    print(f"  VERDICT: {'TRUSTWORTHY (>70% of editor-flagged director windows recovered)' if ok else 'NOT trustworthy (<70%)'}")
    return ok

# =============================== main ===============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--paths-json", default=None)
    ap.add_argument("--no-asd", action="store_true")
    ap.add_argument("--caches-only", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--dry-check", action="store_true",
                    help="regression mode: rebuild spans only (no render, writes *_drycheck.json); "
                         "print per-line spans + conflicts resolved + zero-span lines + cov table")
    ap.add_argument("--max-iter", type=int, default=4)
    ap.add_argument("--validate-agreement", action="store_true")
    ap.add_argument("--p70-slack", type=float, default=4.0,
                    help="CHAR_P70_MIN = char median p70 - slack (newvid hand-cal ≈ 8.5)")
    a = ap.parse_args()
    P = init(a.name, a.paths_json, a.no_asd, need_caches=not a.validate_agreement)
    global CHAR_P70_MIN
    CHAR_P70_MIN = CHAR_P70_MIN + 4.0 - a.p70_slack
    if a.validate_agreement:
        validate_agreement(P); return
    if a.caches_only:
        print(f"[{a.name}] caches + prints done (caches-only). Stopping before build."); return
    if NO_ASD and not a.no_asd:
        print(f"[{a.name}] Light-ASD pywork missing and --no-asd not given — caches are built; "
              f"stopping here. Re-run when pywork exists (or pass --no-asd to force).")
        return
    spans, qc, conflicts, pads = build(a.max_iter, dry=a.dry_check)
    if a.dry_check:
        print(f"\n=== DRY-CHECK [{a.name}] ===")
        for q in qc:
            print(f"  L{q['line']:2d} {q.get('tag','-'):14s} cov={q.get('cov', 0):.2f} "
                  f"spans={q.get('spans', [])}")
        print(f"  conflicts resolved: {len(conflicts)}")
        for msg in conflicts: print(f"    {msg}")
        zero = [q['line'] for q in qc if not q.get('spans')]
        print(f"  zero-span lines: {zero if zero else 'none'}")
        coverage_summary(qc)
        return
    if not spans:
        print(f"[{a.name}] no spans — nothing to render"); return
    if a.no_render:
        coverage_summary(qc); return
    out = render(spans, pads)
    verify_render(out)
    coverage_summary(qc)
    dur = sum(b-a for a, b in spans)
    print(f"[{a.name}] DONE: {len([q for q in qc if q.get('spans')])}/{len(SCRIPT)} lines, "
          f"{len(spans)} spans, {dur:.0f}s -> {out}", flush=True)

if __name__ == "__main__":
    main()
