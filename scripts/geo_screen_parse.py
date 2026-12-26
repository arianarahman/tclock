"""Parses sample characteristics into donors, timepoints and arms.

Author: Ariana Rahman
"""
import json, os, re, csv
accs=json.load(open("cands.json"))
DON=re.compile(r"donor|subject|patient|individual|volunteer|participant|biosample id|replicate id", re.I)
TIM=re.compile(r"\btime|hour|hr\b|\bday|timepoint|duration|post", re.I)
ARM=re.compile(r"treat|condition|genotype|stimul|compound|drug|group|agent|perturb|infect|sirna|shrna|guide|knock|dose|status|inhibitor|vehicle", re.I)
NUM=re.compile(r"(-?\d+(?:\.\d+)?)")
rows=[]
for g in sorted(accs):
    p=f"hdr/{g}.txt"
    if not os.path.exists(p) or os.path.getsize(p)==0: continue
    lines=open(p, encoding="utf8", errors="replace").read().split("\n")
    titles=[]; chars=[]
    for l in lines:
        if l.startswith("!Sample_title"):
            titles=[x.strip('"') for x in l.rstrip("\n").split("\t")[1:]]
        elif l.startswith("!Sample_characteristics_ch1"):
            chars.append([x.strip('"') for x in l.rstrip("\n").split("\t")[1:]])
    if not titles: continue
    n=len(titles)
    fields={}
    for row in chars:
        for i,v in enumerate(row):
            if ":" in v:
                k,val=v.split(":",1); fields.setdefault(k.strip().lower(), [None]*n)[i]=val.strip()
    def uniq(pat):
        best=(0,None,None)
        for k,v in fields.items():
            if pat.search(k):
                u={x for x in v if x not in (None,"","NA","na","none")}
                if len(u)>best[0]: best=(len(u),k,sorted(u))
        return best
    nd,kd,vd=uniq(DON); nt,kt,vt=uniq(TIM); na,ka,va=uniq(ARM)
    # numeric timepoints only
    ntn=0
    if vt: ntn=len({NUM.search(x).group(1) for x in vt if NUM.search(x)})
    rows.append(dict(gse=g, n=accs[g]["n"], donors=nd, donor_field=kd or "",
                     times=ntn, time_field=kt or "", arms=na, arm_field=ka or "",
                     per_cell=round(accs[g]["n"]/max(nd*ntn*na,1),2) if nd and ntn and na else 0,
                     title=accs[g]["title"][:110],
                     time_values=";".join(vt or [])[:90], arm_values=";".join(va or [])[:90]))
rows.sort(key=lambda r:(-(r["donors"]>=5)-(r["times"]>=4)-(r["arms"]>=2), -min(r["donors"],12), -r["times"]))
with open("screen.csv","w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
hit=[r for r in rows if r["donors"]>=5 and r["times"]>=4 and r["arms"]>=2]
print(f"{len(rows)} series parsed; {len(hit)} match 5+ donors, 4+ timepoints, 2+ arms\n")
for r in hit[:30]:
    print(f"{r['gse']:<10s} n={r['n']:<4d} donors={r['donors']:<3d} times={r['times']:<2d} arms={r['arms']:<2d} | {r['title'][:70]}")
    print(f"           times[{r['time_field']}]={r['time_values'][:70]} | arms[{r['arm_field']}]={r['arm_values'][:60]}")
