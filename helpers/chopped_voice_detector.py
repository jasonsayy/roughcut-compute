#!/usr/bin/env python3
"""
chopped_voice_detector.py — deterministic mid-speech hard-cut (chopped voice) detector.

Principle
---------
A voice chopped by an edit = voice-band energy falls off a cliff (> drop_db within
drop_ms) while the preceding ~150 ms still carries sustained audible voice.
Natural sentence endings decay over 100-300 ms and reach room tone BEFORE the cut.
Renderers that fade-through-zero leave a "deep notch" (envelope far below room tone,
often near digital zero) — natural audio in a 10 ms window never gets there, so a
deep-notch landing is treated as hard proof of an edit junction. Shallow landings
must additionally stay quiet >= min_low_ms to reject plosive/stop closures.

Usage
-----
  python chopped_voice_detector.py <input media> [--floor-offset 15]
        [--drop-db 20] [--drop-ms 30] [--pre-ms 150] [--min-low-ms 150]
        [--save-clips DIR] [--ffmpeg PATH]

Prints a JSON list of detections to stdout. Exit code 0 always (QC caller decides).

Tuned/validated 2026-07-09 against editor_v5_ROUGH.mp4 (user-ear-confirmed chop at
~5.5-5.6 s caught with the default thresholds).
"""
import argparse, json, os, subprocess, sys, tempfile

import numpy as np
import soundfile as sf
import librosa

SR = 16000
HOP_S = 0.005      # 5 ms hop
WIN_S = 0.010      # 10 ms analysis window
NFFT = 512
VOICE_LO, VOICE_HI = 200.0, 3500.0   # voice band (Hz)
SMOOTH_S = 0.030   # smoothing for "sustained voice" test
DEEP_NOTCH_DB = 12.0  # this far below room floor = fade-through-zero edit junction
AUDIBLE_START_DB = 8.0  # cliff must start from at least room+8 (audible)
LAND_MAX_DB = 6.0       # cliff must land at/below room+6 (near floor)
MERGE_S = 0.20          # merge detections closer than this


def extract_audio(path, ffmpeg):
    """Return (samples float32 mono 16k, tmp wav path or None)."""
    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        return y, None
    except Exception:
        pass  # not a directly readable audio file -> go through ffmpeg
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    cmd = [ffmpeg, "-y", "-v", "error", "-i", path,
           "-ac", "1", "-ar", str(SR), "-vn", tmp.name]
    subprocess.run(cmd, check=True)
    y, _ = sf.read(tmp.name, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, tmp.name


def voice_band_env_db(y):
    hop = int(HOP_S * SR)
    win = int(WIN_S * SR)
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=hop, win_length=win)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    band = (freqs >= VOICE_LO) & (freqs <= VOICE_HI)
    env = 10.0 * np.log10(S[band].mean(axis=0) + 1e-12)
    t = np.arange(len(env)) * HOP_S
    return env, t


def moving_avg(x, n):
    if n <= 1:
        return x.copy()
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def detect(env, room, floor_offset, drop_db, drop_ms, pre_ms, min_low_ms):
    hop_ms = HOP_S * 1000.0
    dframes = max(1, int(round(drop_ms / hop_ms)))
    pframes = max(1, int(round(pre_ms / hop_ms)))
    lowframes = max(1, int(round(min_low_ms / hop_ms)))
    sm = moving_avg(env, max(1, int(round(SMOOTH_S / HOP_S))))

    voice_thr = room + floor_offset          # "sustained voice" level
    audible_thr = room + AUDIBLE_START_DB    # cliff start must be audible
    land_thr = room + LAND_MAX_DB            # cliff must land near floor
    deep_thr = room - DEEP_NOTCH_DB          # edit-junction fade notch
    low_thr = room + AUDIBLE_START_DB        # "still quiet" level for closure guard

    hits = []
    n = len(env)
    for i in range(pframes, n - dframes - 1):
        e0 = env[i]
        if e0 < audible_thr:
            continue
        seg = env[i + 1: i + 1 + dframes]
        j = int(np.argmin(seg))
        emin = seg[j]
        if e0 - emin < drop_db or emin > land_thr:
            continue
        # sustained voice in the pre window (30 ms-smoothed max)
        pre = sm[i - pframes: i + 1]
        pre_peak = float(pre.max())
        if pre_peak < voice_thr:
            continue
        land_i = i + 1 + j
        # edit-junction test: deep notch within 80 ms after the cliff start
        notch_win = env[i: min(n, i + int(80 / hop_ms))]
        notch_min = float(notch_win.min())
        is_junction = notch_min < deep_thr
        if not is_junction:
            # plosive/stop-closure guard: must stay quiet for min_low_ms
            post = env[land_i: land_i + lowframes]
            if len(post) < lowframes or (post > low_thr).any():
                continue
        # pre-voice: last smoothed frame above room+10 at/before cliff, then its
        # contiguous voiced stretch; gap = how long before the cliff voice ended
        vthr10 = room + 10.0
        j2 = i
        while j2 > 0 and sm[j2] <= vthr10:
            j2 -= 1
        k = j2
        while k > 0 and sm[k - 1] > vthr10:
            k -= 1
        pre_voice_ms = (j2 - k) * hop_ms
        gap_since_voice_ms = (i - j2) * hop_ms
        # drop duration: cliff start -> first frame at/below room+3
        m = i + 1
        while m < n and env[m] > room + 3.0:
            m += 1
        hits.append({
            "time_s": round(i * HOP_S, 3),
            "drop_db": round(float(e0 - emin), 1),
            "drop_ms": round((land_i - i) * hop_ms, 1),
            "fall_to_floor_ms": round((m - i) * hop_ms, 1),
            "pre_voice_ms": round(pre_voice_ms, 1),
            "gap_since_voice_ms": round(gap_since_voice_ms, 1),
            "pre_peak_db_above_floor": round(pre_peak - room, 1),
            "start_level_db_above_floor": round(float(e0 - room), 1),
            "landing_db_above_floor": round(float(emin - room), 1),
            "notch_min_db_above_floor": round(notch_min - room, 1),
            "is_edit_junction": bool(is_junction),
        })

    # merge clusters: keep the hit with the largest drop within MERGE_S
    hits.sort(key=lambda h: h["time_s"])
    merged = []
    for h in hits:
        if merged and h["time_s"] - merged[-1]["time_s"] < MERGE_S:
            if h["drop_db"] > merged[-1]["drop_db"]:
                merged[-1] = h
        else:
            merged.append(h)
    return merged


def junction_census(env, room):
    """All fade-through-zero edit notches (env < room - DEEP_NOTCH_DB), clustered."""
    deep = env < (room - DEEP_NOTCH_DB)
    times = []
    i = 0
    while i < len(deep):
        if deep[i]:
            j = i
            while j < len(deep) and (deep[j] or (j - i) * HOP_S < 0.08 and deep[i:j + 1].any()):
                j += 1
            seg = np.where(deep[i:j])[0]
            mid = i + int(seg.mean()) if len(seg) else i
            times.append(round(mid * HOP_S, 3))
            i = j + int(0.10 / HOP_S)  # skip 100 ms to avoid double-count
        else:
            i += 1
    return times


def main():
    ap = argparse.ArgumentParser(description="Detect mid-speech hard cuts (chopped voice).")
    ap.add_argument("input", help="media file (video or audio)")
    ap.add_argument("--floor-offset", type=float, default=15.0,
                    help="dB above room floor that counts as sustained voice (default 15)")
    ap.add_argument("--drop-db", type=float, default=20.0,
                    help="minimum cliff fall in dB (default 20)")
    ap.add_argument("--drop-ms", type=float, default=30.0,
                    help="window the fall must happen within, ms (default 30)")
    ap.add_argument("--pre-ms", type=float, default=150.0,
                    help="window before the cliff searched for sustained voice (default 150)")
    ap.add_argument("--min-low-ms", type=float, default=150.0,
                    help="post-cliff quiet time required when landing is NOT a deep edit notch (default 150)")
    ap.add_argument("--save-clips", metavar="DIR", default=None,
                    help="save +/-1.5 s review wavs (chop_<sec>.wav) into DIR")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg binary path")
    args = ap.parse_args()

    y, tmp = extract_audio(args.input, args.ffmpeg)
    try:
        env, _ = voice_band_env_db(y)
        room = float(np.percentile(env, 5))
        hits = detect(env, room, args.floor_offset, args.drop_db,
                      args.drop_ms, args.pre_ms, args.min_low_ms)
        if args.save_clips:
            os.makedirs(args.save_clips, exist_ok=True)
            for h in hits:
                t = h["time_s"]
                a = max(0, int((t - 1.5) * SR))
                b = min(len(y), int((t + 1.5) * SR))
                out = os.path.join(args.save_clips, f"chop_{t:.2f}.wav")
                sf.write(out, y[a:b], SR)
                h["review_wav"] = out
        junctions = junction_census(env, room)
        result = {
            "input": os.path.abspath(args.input),
            "duration_s": round(len(y) / SR, 2),
            "room_floor_db": round(room, 1),
            "edit_junctions_total": len(junctions),
            "edit_junction_times_s": junctions,
            "params": {"floor_offset": args.floor_offset, "drop_db": args.drop_db,
                       "drop_ms": args.drop_ms, "pre_ms": args.pre_ms,
                       "min_low_ms": args.min_low_ms},
            "chops": hits,
        }
        print(json.dumps(result, indent=2))
    finally:
        if tmp:
            os.unlink(tmp)


if __name__ == "__main__":
    main()
