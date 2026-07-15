# IP Rough-Cut — CI (GitHub Actions) port

Self-contained copy of the validated rough-cut pipeline, adapted to run on a
free CPU cloud runner (GitHub Actions) inside **one** Python 3.11 venv instead of
the Mac's two separate venvs.

## What runs where

The Mac original shells out to TWO venvs (`ai-edit/.venv` for cutgen/qc/transcribe,
`Light-ASD/.venv` for the lip gate) and hardcodes Homebrew ffmpeg. In CI we collapse
both into **one merged env** (`requirements-merged.txt`) and make every launcher path
env-overridable. `roughcut.py` orchestrates phases 0→6; `ci_run.py` is the job wrapper.

```
ci_run.py
  ├─ download RAW_URL -> /tmp/<file>
  ├─ subprocess: python roughcut.py <raw> --headless --status-json status.json   (SAME env)
  │     phase 0 ingest      ffprobe + extract 16k wav
  │     phase 1 preprocess  AssemblyAI transcript + energy/dips + Light-ASD (Columbia_test.py)
  │     phase 2 script      LLM beats via ROUGHCUT_LLM_ENDPOINT (studio)   [CI-LLM-TODO]
  │     phase 3 cut         cutgen.py -> ROUGH.mp4  (CAM++ voiceprint + FSMN-VAD)
  │     phase 4 gates       qc_gates.py + cutgen.verify_render + _measure_gaps.py
  │     phase 5 ear         _gemini_ear.py x3  (needs GEMINI_API_KEY; PENDING if quota)
  │     phase 6 report      ROUGHCUT_STATUS.md
  ├─ tail status.json -> POST STUDIO_URL/api/roughcut/worker/update (x-roughcut-secret)
  └─ exit 0/2 -> upload ROUGH.mp4 to GitHub Release asset (tag job-<JOB_ID>) -> result.roughUrl
        exit 2 -> phase needs_human + flags ;  error -> phase failed
```

## File tree

```
requirements-merged.txt          # single merged pin set (union of the two Mac venvs)
ci_run.py                        # CI job runner (stdlib urllib only)
roughcut.py                      # orchestrator (path constants now env-overridable)
cutgen.py                        # rough-cut engine (CAM++ + FSMN-VAD + render)
qc_gates.py                      # render QC gates B/C/D
_gemini_ear.py                   # Gemini audio QC (2nd opinion)
_measure_gaps.py                 # inter-line pacing measurement
helpers/transcribe_assemblyai.py # AssemblyAI U3-Pro transcript helper
data/kl-glossary.json            # KL/Cantonese keyterms for AssemblyAI
Light-ASD/                       # active-speaker (lip) gate — CODE + MODELS, no venv/demo
    Columbia_test.py ASD.py dataLoader.py loss.py model/ utils/
    weight/finetuning_TalkSet.model  weight/pretrain_AVA_CVPR.model
    model/faceDetector/s3fd/sfd_face.pth   (~90 MB)
    demo/                        # empty at rest; roughcut writes demo/<name>.mp4 at runtime
```

## Environment variables

### `ci_run.py` reads (all required unless noted)
| var | meaning |
|---|---|
| `JOB_ID` | studio job id; GitHub Release tag = `job-<JOB_ID>` |
| `RAW_URL` | presigned / public HTTPS URL of the raw video |
| `STUDIO_URL` | studio origin (progress + result POSTs) |
| `ROUGHCUT_WORKER_SECRET` | shared secret → `x-roughcut-secret` header (also used by phase-2 endpoint) |
| `RESULT_REPO` | `owner/repo` that receives the Release asset |
| `GITHUB_TOKEN` | token with `contents:write` on `RESULT_REPO` |
| `WORKER_ID` | label (optional, default `ci-github-actions`) |

### Pipeline path overrides (set by `ci_run.py` for the child, or set them yourself)
| var | CI value | default (Mac) |
|---|---|---|
| `ROUGHCUT_VPY` | `python` (merged env) | `~/.claude/skills/ai-edit/.venv/bin/python` |
| `ROUGHCUT_ASD_PY` | `python` (merged env) | `Light-ASD/.venv/bin/python` |
| `ROUGHCUT_FFMPEG` | (unset → PATH) | `shutil.which` → `/opt/homebrew/bin/ffmpeg` |
| `ROUGHCUT_FFPROBE` | (unset → PATH) | `shutil.which` → `/opt/homebrew/bin/ffprobe` |
| `ROUGHCUT_AAI_HELPER` | (unset → repo `helpers/…`) | repo-local `helpers/transcribe_assemblyai.py` |
| `ROUGHCUT_STUDIO_ENV` | (unused in CI) | `~/Downloads/jason-agent/studio/.env.local` |

`ci_run.py` sets `ROUGHCUT_VPY = ROUGHCUT_ASD_PY = sys.executable` so the whole
pipeline (including cutgen's `-c` verify import and the Light-ASD subprocess) runs
in the single merged env.

### API keys the orchestrator must provide
| var | phase | notes |
|---|---|---|
| `ASSEMBLYAI_API_KEY` | 1a, 4a | transcript. Helper reads env or a `.env` at the repo root. |
| `VIDEO_USE_GLOSSARY` | 1a | optional; path to `kl-glossary.json` (defaults to Mac studio path → falls back to no keyterms). Set to `data/kl-glossary.json`. |
| `ROUGHCUT_LLM_ENDPOINT` | 2 | studio write-script endpoint (`claude -p` does NOT exist in CI). **CI-LLM-TODO** — coverage of this LLM backend vs the validated claude path still needs a full E2E. |
| `GEMINI_API_KEY` | 5 | Gemini ear; if unset/quota-exhausted phase 5 is marked PENDING and never blocks. |

## CI must install / download

1. **System**: `ffmpeg` + `ffprobe` on PATH (`apt-get install -y ffmpeg`).
2. **Python 3.11** venv: `pip install -r requirements-merged.txt`
   (torch/torchvision resolve to CPU wheels on Linux x86_64).
3. **Runtime model downloads (~1 GB, first run only, auto)**: CAM++ voiceprint
   (`iic/speech_campplus_sv_zh-cn_16k-common`) and FSMN-VAD (`fsmn-vad`) download
   from ModelScope to `~/.cache/modelscope` (`MODELSCOPE_CACHE`, set by cutgen.py).
   These are **not** vendored here. Cache them between runs to avoid re-download.
4. **Vendored models (already in this tree, ~98 MB)**: Light-ASD
   `weight/*.model` + `model/faceDetector/s3fd/sfd_face.pth` — no download needed.

## Notes / caveats

- Pins in `requirements-merged.txt` were captured on macOS arm64; 9 packages had a
  version conflict between the two Mac venvs (resolved in favor of the ai-edit pin —
  see the file header). On Linux CI the same versions must have manylinux wheels;
  the heavy ones (torch 2.12.0, opencv, scipy, numba/llvmlite, funasr/modelscope)
  do, but a fresh Linux resolve should be smoke-tested once in CI.
- Light-ASD is CPU-capable but slow (~15 min for a ~3 min clip). Budget the runner
  timeout accordingly. `--no-asd` (weaker, no lip gate) is available if needed.
- Phase 5 (Gemini ear) is advisory only and never blocks a PASS; safe to skip in CI
  by leaving `GEMINI_API_KEY` unset.
