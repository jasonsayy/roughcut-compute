#!/usr/bin/env python3
"""
qc_gates.py — independent render QC gates (CN/EN research 2026-07-02).
Judges the RENDERED file with criteria orthogonal to the build pipeline:

GATE B — loudness-band assertion: quiet/breathy/far-field director residue lives in the
  voiceprint DEAD ZONE (vocal-effort mismatch destroys embeddings; low cosine != stranger).
  So in quiet zones we switch judges: any energy-VAD speech region whose p70 sits >=BAND_DB
  below the render's own main-voice median = FAIL-flag, voiceprint score irrelevant.
GATE C — text reconciliation ("nothing that shouldn't be there"): re-transcribe the render,
  flag (1) extra content: >=3-char word runs matching NO script line (ratio<0.40),
  (2) consecutive near-duplicate segments (retake/feed leak), (3) director command words
  in quiet regions (好/可以/再来/预备/卡/等一下/OK...).
GATE D — voiced-hole (transcribe-hole × voiced): regions >=0.4s where (a) energy shows
  speech-band activity, (b) librosa pyin voiced_frac >= threshold, (c) NO transcript
  words. Catches off-mic director voice that ASR refuses to transcribe (the 2026-07-02
  audit's live channel). Calibrated on newvid/edited.mov (human clean cut = 0 flags).
Calibration: run with --baseline on a human-accepted clean cut first; thresholds chosen
  so the baseline flags 0. Usage:
  qc_gates.py <render.mp4> --script analysis/<n>/script.json [--transcript <render.json>]
"""
import json, re, argparse, subprocess, shutil, tempfile, os
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np, soundfile as sf
from zhconv import convert

FF=os.environ.get("ROUGHCUT_FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"; SR=16000
BAND_DB=10.0          # region p70 this far below render main-voice median = quiet-voice flag
MIN_REGION=0.35
CMDS=["再来","预备","等一下","可以可以","好好好","卡一下","重来","再讲","再说一次","action","waiting"]

def norm(t): return re.sub(r'[^\w一-鿿]','',convert(t,'zh-cn')).lower()

def wav16(path):
    tmp=tempfile.mktemp(suffix=".wav")
    subprocess.run([FF,"-y","-v","error","-i",str(path),"-ac","1","-ar",str(SR),"-vn",tmp],check=True)
    y,_=sf.read(tmp); os.remove(tmp)
    return np.asarray(y,"float32")

def energy_map(y,hop=160,win=400):
    n=(len(y)-win)//hop
    rms=np.sqrt(np.convolve(y**2,np.ones(win)/win,'valid'))[::hop][:n]
    return 20*np.log10(rms+1e-9)

def gate_b(y,db):
    floor=np.percentile(db,5)
    speech=db>floor+12
    # speech regions
    regs=[]; i=0
    while i<len(speech):
        if speech[i]:
            j=i
            while j<len(speech) and speech[j]: j+=1
            if (j-i)*0.01>=MIN_REGION: regs.append((i*0.01,j*0.01))
            i=j
        else: i+=1
    p70=[float(np.percentile(db[int(a*100):int(b*100)],70)) for a,b in regs]
    med=float(np.median(p70)) if p70 else -30
    flags=[dict(t=[round(a,2),round(b,2)],p70=round(p,1),
                below=round(med-p,1),type="quiet-voice")
           for (a,b),p in zip(regs,p70) if p<med-BAND_DB]
    return flags,med,len(regs)

def gate_c(tr_words,script):
    S=[norm(l) for l in script]
    full="".join(S)
    # segment transcript into utterances by gaps>0.5s
    segs=[]; cur=[]
    for w in tr_words:
        if cur and w['start']-cur[-1]['end']>0.5: segs.append(cur); cur=[]
        cur.append(w)
    if cur: segs.append(cur)
    flags=[]
    prev_txt=""
    for sg in segs:
        txt=norm("".join(w['text'] for w in sg))
        if len(txt)<3: continue
        t0,t1=sg[0]['start'],sg[-1]['end']
        best=max((SequenceMatcher(None,txt,s,autojunk=False).ratio() for s in S),default=0)
        # sub-line match: also try best window inside each line
        if best<0.40:
            best=max((SequenceMatcher(None,txt,s[i:i+len(txt)+4],autojunk=False).ratio()
                      for s in S for i in range(0,max(1,len(s)-3),3)),default=best)
        if best<0.40 and len(txt)>=8:
            # long multi-line segment (tight-joint cuts merge lines): window over FULL script
            L=len(txt)
            best=max([best]+[SequenceMatcher(None,txt,full[i:i+L+6],autojunk=False).ratio()
                             for i in range(0,max(1,len(full)-L//2),max(4,L//6))])
        if best<0.40:
            flags.append(dict(t=[round(t0,2),round(t1,2)],text=txt[:30],ratio=round(best,2),type="extra-content"))
        if prev_txt and SequenceMatcher(None,txt,prev_txt,autojunk=False).ratio()>0.65:
            flags.append(dict(t=[round(t0,2),round(t1,2)],text=txt[:30],type="duplicate-run"))
        for c in CMDS:
            if c in txt: flags.append(dict(t=[round(t0,2),round(t1,2)],text=txt[:30],cmd=c,type="command-word"))
        prev_txt=txt
    return flags

def gate_d(y,db,tr_words,min_dur=0.40,voiced_min=0.50,act_db=12.0,word_pad=0.08):
    """voiced-hole: speech-band-active + pyin-voiced regions with NO transcript words."""
    import librosa
    floor=float(np.percentile(db,5))
    n=len(db)
    covered=np.zeros(n,bool)
    for w in tr_words:
        i0=max(0,int((float(w['start'])-word_pad)*100)); i1=min(n,int((float(w['end'])+word_pad)*100)+1)
        covered[i0:i1]=True
    hole=(db>floor+act_db)&~covered
    # raw hole runs, merged across gaps <=80ms (breath dips inside one utterance)
    regs=[]; i=0
    while i<n:
        if hole[i]:
            j=i
            while j<n and hole[j]: j+=1
            if regs and i-regs[-1][1]<=8 and not covered[regs[-1][1]:i].any(): regs[-1][1]=j
            else: regs.append([i,j])
            i=j
        else: i+=1
    flags=[]
    for i0,j0 in regs:
        if (j0-i0)*0.01<min_dur: continue
        a,b=i0/100,j0/100
        seg=y[int(a*SR):int(b*SR)]
        if len(seg)<int(0.15*SR): continue
        f0,vfl,vpr=librosa.pyin(seg,fmin=65,fmax=400,sr=SR,frame_length=1024,hop_length=256)
        vf=float(np.mean(vfl.astype(float))) if vfl is not None and len(vfl) else 0.0
        pk=float(db[i0:j0].max())
        if vf>=voiced_min:
            flags.append(dict(t=[round(a,2),round(b,2)],dur=round(b-a,2),voiced_frac=round(vf,2),
                              peak_db=round(pk,1),type="voiced-hole"))
    return flags

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("render"); ap.add_argument("--script",default=None)
    ap.add_argument("--transcript",default=None,help="AssemblyAI-schema words json of the RENDER")
    ap.add_argument("--baseline",action="store_true",help="calibration run: report only")
    ap.add_argument("--d-voiced-min",type=float,default=0.50)
    ap.add_argument("--d-act-db",type=float,default=12.0)
    a=ap.parse_args()
    y=wav16(a.render); db=energy_map(y)
    bf,med,nreg=gate_b(y,db)
    print(f"[gateB] regions={nreg} main-voice p70 median={med:.1f}dBFS  quiet-voice flags={len(bf)}")
    for f in bf: print("   ",f)
    cf=[]; df=[]
    if a.transcript:
        ws=[w for w in json.load(open(a.transcript))['words'] if w.get('type')=='word' and norm(w['text'])]
        if a.script:
            cf=gate_c(ws,json.load(open(a.script)))
            print(f"[gateC] flags={len(cf)}")
            for f in cf: print("   ",f)
        df=gate_d(y,db,ws,voiced_min=a.d_voiced_min,act_db=a.d_act_db)
        print(f"[gateD] voiced-hole flags={len(df)} (act_db={a.d_act_db} voiced_min={a.d_voiced_min})")
        for f in df: print("   ",f)
    nf=len(bf)+len(cf)+len(df)
    verdict="PASS" if nf==0 else ("BASELINE" if a.baseline else "FLAGGED")
    print(f"[qc_gates] VERDICT: {verdict} ({len(bf)}+{len(cf)}+{len(df)} flags)")

if __name__=="__main__":
    main()
