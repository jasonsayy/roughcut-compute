#!/usr/bin/env python3
"""Inter-line gap distribution on a RENDER = all non-speech runs >=0.12s
(within-line joints are <=0.05s by design, so runs >=0.12s are the line joints).
Usage: _measure_gaps.py <render.mp4>"""
import sys, subprocess, shutil, tempfile, os
import numpy as np, soundfile as sf
FF=os.environ.get("ROUGHCUT_FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
render=sys.argv[1]
tmp=tempfile.mktemp(suffix=".wav")
subprocess.run([FF,"-y","-v","error","-i",render,"-ac","1","-ar","16000","-vn",tmp],check=True)
y,_=sf.read(tmp); os.remove(tmp); y=np.asarray(y,"float32")
rms=np.sqrt(np.convolve(y**2,np.ones(400)/400,'valid'))[::160]
db=20*np.log10(rms+1e-9)
thr=float(np.percentile(db,90))-15.0
quiet=db<thr
runs=[]; i=0; n=len(quiet)
while i<n:
    if quiet[i]:
        j=i
        while j<n and quiet[j]: j+=1
        if 0.12<=(j-i)*0.01 and i>0 and j<n: runs.append(((j-i)*0.01, i*0.01))
        i=j
    else: i+=1
g=np.array([r[0] for r in runs]) if runs else np.array([0.0])
print(f"{render}: joints(>=0.12s)={len(runs)} median={np.median(g):.2f}s mean={g.mean():.2f} p90={np.percentile(g,90):.2f} max={g.max():.2f}")
print("  gaps:", " ".join(f"{t:.0f}s:{d:.2f}" for d,t in runs))
