"""Transcribe a video with AssemblyAI (Universal-3 Pro) — word-level.

Drop-in alternative to the ElevenLabs Scribe backend (`transcribe.py`), tuned
for Jason's KL / Cantonese / code-switching content. AssemblyAI's U3 Pro is
stronger on Malaysian Chinese + Hokkien + Thai slang than Scribe.

The KEY job of this file is schema translation: AssemblyAI returns a top-level
`words[]` array (text, start ms, end ms, speaker). We emit the SAME Scribe-shaped
JSON that `pack_transcripts.py` / `render.py` already read:

    {"words": [
       {"type":"word",    "text":"九成", "start":2.52, "end":2.88, "speaker_id":"speaker_0"},
       {"type":"spacing",  "text":" ",    "start":2.88, "end":3.40},   # silence/气口 gap
       ...
    ]}

So nothing downstream changes — only the transcript source.

Reuses the KL glossary (`studio/data/kl-glossary.json`) as `keyterms_prompt`,
mirroring studio/lib/stt.ts loadCustomVocab().

Usage:
    python helpers/transcribe_assemblyai.py <video_path>
    python helpers/transcribe_assemblyai.py <video_path> --edit-dir /custom/edit
    python helpers/transcribe_assemblyai.py <video_path> --language zh --num-speakers 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

AAI_BASE = "https://api.assemblyai.com/v2"

# Path to Jason's KL glossary (1000+ Cantonese / Hokkien / Thai / KL terms).
# Override with VIDEO_USE_GLOSSARY if the studio repo lives elsewhere.
DEFAULT_GLOSSARY = Path(
    os.environ.get(
        "VIDEO_USE_GLOSSARY",
        Path.home() / "Downloads" / "jason-agent" / "studio" / "data" / "kl-glossary.json",
    )
)

# Steers U3 Pro toward Jason's typical content language mix (mirrors stt.ts).
KL_PROMPT = (
    "Transcribe this short-form social video. Audio is Malaysian/KL Chinese — "
    "primarily Mandarin and Cantonese, often code-switching with English, "
    "occasional Hokkien, Malay, and Thai. Use 繁體中文 for Chinese segments. "
    "Preserve slang as spoken (e.g. teerak, siambu, tut, lah, lor, meh). "
    "Do not translate or paraphrase. Word-for-word verbatim."
)


def load_api_key() -> str:
    """ASSEMBLYAI_API_KEY from .env at repo root or environment."""
    for candidate in [Path(__file__).resolve().parent.parent / ".env", Path(".env")]:
        if candidate.exists():
            for line in candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "ASSEMBLYAI_API_KEY":
                    return v.strip().strip('"').strip("'")
    v = os.environ.get("ASSEMBLYAI_API_KEY", "")
    if not v:
        sys.exit("ASSEMBLYAI_API_KEY not found in .env or environment")
    return v


def load_keyterms(glossary_path: Path = DEFAULT_GLOSSARY, cap: int = 200) -> list[str]:
    """Collect canonical + alias terms from the KL glossary.

    Mirrors studio/lib/stt.ts loadCustomVocab(): walk every category dict,
    add each canonical key + its aliases (each ≤ 50 chars), dedupe.
    Capped at 200 so a U3-Pro → Universal-2 fallback still validates
    (U2 rejects > 200 keyterms).
    """
    if not glossary_path.exists():
        return []
    try:
        g = json.loads(glossary_path.read_text())
    except Exception:
        return []
    vocab: list[str] = []
    seen: set[str] = set()

    def add(term: object) -> None:
        if isinstance(term, str) and 0 < len(term) <= 50 and term not in seen:
            seen.add(term)
            vocab.append(term)

    for cat_name, cat in g.items():
        # Skip metadata blocks like "_meta" — their keys (version, purpose…) are
        # not vocabulary and would pollute the decoder bias.
        if cat_name.startswith("_") or not isinstance(cat, dict):
            continue
        for canonical, defn in cat.items():
            if canonical.startswith("_"):
                continue
            add(canonical)
            if isinstance(defn, dict):
                for a in defn.get("aliases", []) or []:
                    add(a)
    return vocab[:cap]


def extract_audio(video_path: Path, dest: Path) -> None:
    """Mono 16kHz PCM wav — small upload, lossless for ASR."""
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def upload(audio_path: Path, api_key: str) -> str:
    with open(audio_path, "rb") as f:
        resp = requests.post(
            f"{AAI_BASE}/upload",
            headers={"authorization": api_key},
            data=f,
            timeout=600,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"AssemblyAI upload {resp.status_code}: {resp.text[:300]}")
    return resp.json()["upload_url"]


def submit(
    audio_url: str,
    api_key: str,
    language: str | None,
    num_speakers: int | None,
    keyterms: list[str],
) -> str:
    params: dict = {
        "audio_url": audio_url,
        "speaker_labels": True,
        "speakers_expected": num_speakers or 2,
        "speech_models": ["universal-3-pro", "universal-2"],
        "punctuate": True,
        "format_text": True,
        # Keep fillers (um/uh/false starts) — Hard Rule 8: never normalize fillers,
        # they're editorial signal for cutting 气口.
        "disfluencies": True,
        "prompt": KL_PROMPT,
    }
    if language:
        params["language_code"] = language
    else:
        params["language_detection"] = True
    if keyterms:
        params["keyterms_prompt"] = keyterms

    resp = requests.post(
        f"{AAI_BASE}/transcript",
        headers={"authorization": api_key, "content-type": "application/json"},
        json=params,
        timeout=120,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"AssemblyAI submit {resp.status_code}: {resp.text[:300]}")
    return resp.json()["id"]


def poll(transcript_id: str, api_key: str, timeout_s: int = 1800) -> dict:
    url = f"{AAI_BASE}/transcript/{transcript_id}"
    deadline = time.time() + timeout_s
    while True:
        resp = requests.get(url, headers={"authorization": api_key}, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"AssemblyAI poll {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        status = data.get("status")
        if status == "completed":
            return data
        if status == "error":
            raise RuntimeError(f"AssemblyAI error: {data.get('error', 'unknown')}")
        if time.time() > deadline:
            raise RuntimeError(f"AssemblyAI poll timed out after {timeout_s}s (status={status})")
        time.sleep(3)


def to_scribe_schema(result: dict) -> dict:
    """Translate AssemblyAI `words[]` → Scribe-shaped JSON.

    - ms → seconds
    - speaker "A"/"B"/... → "speaker_0"/"speaker_1"/... (first-seen order)
    - emit a `spacing` entry in every inter-word gap so pack_transcripts.py
      sees the silence (its phrase-break + 气口 signal).
    """
    words = result.get("words") or []
    speaker_map: dict[str, str] = {}

    def speaker_id(raw: object) -> str | None:
        if raw is None:
            return None
        key = str(raw)
        if key not in speaker_map:
            speaker_map[key] = f"speaker_{len(speaker_map)}"
        return speaker_map[key]

    out: list[dict] = []
    prev_end: float | None = None
    for w in words:
        text = (w.get("text") or "").strip()
        if not text:
            continue
        start_ms = w.get("start")
        end_ms = w.get("end")
        # A word with no/non-numeric timestamp can't be placed on the timeline —
        # skip it (matches render.py _words_in_range, which drops null-ts words).
        # Note: don't use `or 0` here — that would coerce a legit 0 ms start AND
        # silently mask a missing key.
        if not isinstance(start_ms, (int, float)) or isinstance(start_ms, bool):
            continue
        if not isinstance(end_ms, (int, float)) or isinstance(end_ms, bool):
            continue
        start = start_ms / 1000.0
        # Clamp reversed/zero-length boundaries so the packer's monotonicity
        # assumption holds even on corrupted AssemblyAI word pairs.
        end = max(end_ms / 1000.0, start)
        # Spacing entry for the gap between previous word and this one.
        if prev_end is not None and start > prev_end:
            out.append({"type": "spacing", "text": " ", "start": prev_end, "end": start})
        out.append({
            "type": "word",
            "text": text,
            "start": start,
            "end": end,
            "speaker_id": speaker_id(w.get("speaker")),
        })
        # Keep the baseline monotonic even if words overlap.
        prev_end = end if prev_end is None else max(prev_end, end)

    return {
        "language_code": result.get("language_code", "unknown"),
        "audio_duration": result.get("audio_duration", 0),
        "text": result.get("text", ""),
        "backend": "assemblyai",
        "words": out,
    }


def transcribe_one(
    video: Path,
    edit_dir: Path,
    api_key: str,
    language: str | None = None,
    num_speakers: int | None = None,
    verbose: bool = True,
) -> Path:
    """Transcribe a single video with AssemblyAI. Returns path to transcript JSON.

    Cached: returns existing path immediately if the transcript already exists.
    Same signature as transcribe.py:transcribe_one so the dispatcher is uniform.
    """
    transcripts_dir = edit_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcripts_dir / f"{video.stem}.json"

    if out_path.exists():
        if verbose:
            print(f"cached: {out_path.name}")
        return out_path

    t0 = time.time()
    keyterms = load_keyterms()
    if verbose and keyterms:
        print(f"  glossary keyterms: {len(keyterms)}")

    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / f"{video.stem}.wav"
        if verbose:
            print(f"  extracting audio from {video.name}", flush=True)
        extract_audio(video, audio)
        size_mb = audio.stat().st_size / (1024 * 1024)
        if verbose:
            print(f"  uploading {video.stem}.wav ({size_mb:.1f} MB)", flush=True)
        audio_url = upload(audio, api_key)

    if verbose:
        print("  submitting to AssemblyAI U3 Pro", flush=True)
    tid = submit(audio_url, api_key, language, num_speakers, keyterms)
    result = poll(tid, api_key)

    payload = to_scribe_schema(result)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    dt = time.time() - t0

    if verbose:
        kb = out_path.stat().st_size / 1024
        word_n = sum(1 for w in payload["words"] if w["type"] == "word")
        spk_n = len({w.get("speaker_id") for w in payload["words"] if w["type"] == "word"})
        print(f"  saved: {out_path.name} ({kb:.1f} KB) in {dt:.1f}s")
        print(f"    words: {word_n}  speakers: {spk_n}  lang: {payload['language_code']}")

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe a video with AssemblyAI (word-level)")
    ap.add_argument("video", type=Path, help="Path to video file")
    ap.add_argument("--edit-dir", type=Path, default=None,
                    help="Edit output directory (default: <video_parent>/edit)")
    ap.add_argument("--language", type=str, default=None,
                    help="Optional ISO language code (e.g. 'zh'). Omit to auto-detect.")
    ap.add_argument("--num-speakers", type=int, default=None,
                    help="Optional number of speakers when known.")
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")

    edit_dir = (args.edit_dir or (video.parent / "edit")).resolve()
    api_key = load_api_key()

    transcribe_one(
        video=video,
        edit_dir=edit_dir,
        api_key=api_key,
        language=args.language,
        num_speakers=args.num_speakers,
    )


if __name__ == "__main__":
    main()
