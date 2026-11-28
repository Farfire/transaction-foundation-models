"""Nov 28: why some rolling-origin test years score lower. Per year: fraud rate, frauds per victim, first vs later frauds caught in the top 0.1 %. Reads Drive scores; no training."""
import os
import numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score as ap
D = Path(os.environ.get("COLAB_DRIVE_DIR", Path.home() / "colab_drive"))  # synced Colab output folder
z=np.load("data/colab/ibm_events.npz")
fraud,minute,user,merch=z["fraud"].astype(bool),z["minute"],z["user"],z["merchant"]
def report(name,ids,s):
    y=fraud[ids];u=user[ids];m=minute[ids]
    # burst position: index of this fraud among the same user's frauds in this test set, by time
    fi=ids[y];o=np.lexsort((minute[fi],user[fi]));uf=user[fi][o]
    pos=np.empty(len(fi),int);start=np.r_[0,np.flatnonzero(np.diff(uf))+1]
    for a,b in zip(start,np.r_[start[1:],len(uf)]): pos[o[a:b]]=np.arange(b-a)
    # any fraud of this user strictly before test start (seen by the model's history)
    t0=m.min();prior=set(user[fraud&(minute<t0)])
    pf=np.array([x in prior for x in user[fi]])
    sf=s[y];thr=np.sort(s)[::-1][max(1,len(s)//1000)-1]
    caught=sf>=thr
    first=pos==0
    print(f"{name}: rows {len(ids):,} frauds {y.sum():,} rate {y.mean()*100:.3f}% AP {ap(y,s):.3f} | fraud users {len(set(uf))}, frauds/user {y.sum()/len(set(uf)):.1f}")
    print(f"   first fraud of a user: {first.sum()} caught@0.1% {caught[first].mean():.2f} | later frauds: {(~first).sum()} caught {caught[~first].mean():.2f}")
    print(f"   median rank pct of first frauds {np.median((s[None]>sf[first][:,None]).mean(1) if first.sum()<3000 else 0):.4f}; user had fraud before test {pf.mean():.2f}")
for run,tag in [("roll2008","r512"),("roll2011","r512"),("roll2014","r512"),("roll2016","r512")]:
    p=D/"out4a"/run
    report(run,np.load(p/"ids_test.npy"),np.load(p/f"scores_ft2_pre_{tag}_test.npy"))
ids=np.r_[z["test_id"],z["ext_id"]];report("chrono 2.44M",ids,np.load(D/"out/recent/scores_ft2_pre_h512r_test.npy"))
