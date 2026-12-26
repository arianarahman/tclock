"""Screening GEO for experiments with the donor, timepoint and arm structure this method needs.

Author: Ariana Rahman
"""
import urllib.parse, urllib.request, xml.etree.ElementTree as ET, time, json, sys
E="https://www.ncbi.nlm.nih.gov/entrez/eutils/"
def get(url):
    for _ in range(4):
        try: return urllib.request.urlopen(url, timeout=60).read()
        except Exception as e: time.sleep(2)
    return b""
TERMS=[
 '(donor[All Fields] OR donors[All Fields] OR subject[All Fields] OR volunteer[All Fields]) AND ("time course"[All Fields] OR timecourse[All Fields] OR "time points"[All Fields] OR timepoints[All Fields] OR kinetics[All Fields] OR hours[All Fields])',
 '(donors[All Fields]) AND (treated[All Fields] OR treatment[All Fields] OR stimulation[All Fields] OR stimulated[All Fields] OR inhibitor[All Fields] OR knockdown[All Fields] OR knockout[All Fields])  AND (hours[All Fields] OR "0 h"[All Fields] OR "24 h"[All Fields])',
 '("paired"[All Fields] OR "matched"[All Fields]) AND donors[All Fields] AND ("time course"[All Fields] OR timepoints[All Fields])',
 '("healthy donors"[All Fields] OR "healthy volunteers"[All Fields] OR "primary human"[All Fields]) AND (vehicle[All Fields] OR untreated[All Fields] OR control[All Fields]) AND (hours[All Fields] OR days[All Fields])',
]
BASE=' AND "Homo sapiens"[Organism] AND "expression profiling by high throughput sequencing"[DataSet Type] AND 30:300[Number of Samples]'
ids=set()
for t in TERMS:
    q=urllib.parse.urlencode({"db":"gds","term":t+BASE,"retmax":500})
    x=get(E+"esearch.fcgi?"+q)
    try: r=ET.fromstring(x)
    except Exception: continue
    got=[i.text for i in r.findall(".//Id")]
    print(len(got), t[:60], flush=True)
    ids.update(got)
print("unique ids", len(ids))
accs={}
L=sorted(ids)
for i in range(0,len(L),200):
    q=urllib.parse.urlencode({"db":"gds","id":",".join(L[i:i+200])})
    x=get(E+"esummary.fcgi?"+q)
    try: r=ET.fromstring(x)
    except Exception: continue
    for d in r.findall(".//DocSum"):
        f={it.get("Name"):(it.text or "") for it in d.findall("Item")}
        if f.get("entryType")=="GSE" and f.get("Accession","").startswith("GSE"):
            accs[f["Accession"]]=dict(n=int(f.get("n_samples") or 0), title=f.get("title",""))
    time.sleep(0.2)
json.dump(accs, open("cands.json","w"))
print("GSE candidates", len(accs))
