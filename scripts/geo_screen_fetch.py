"""Range-requests and decompresses the header of a GEO series matrix.

Author: Ariana Rahman
"""
import json, zlib, re, urllib.request, concurrent.futures as cf, os, sys
accs=json.load(open("cands.json"))
os.makedirs("hdr", exist_ok=True)
def hdr(g):
    p=os.path.join("hdr", g+".txt")
    if os.path.exists(p): return
    pre=re.sub(r"\d{1,3}$","nnn",g)
    url=f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pre}/{g}/matrix/{g}_series_matrix.txt.gz"
    try:
        req=urllib.request.Request(url, headers={"Range":"bytes=0-600000"})
        raw=urllib.request.urlopen(req, timeout=90).read()
    except Exception as e:
        open(p,"w").write(""); return
    d=zlib.decompressobj(16+zlib.MAX_WBITS)
    try: txt=d.decompress(raw).decode("utf8","replace")
    except Exception: txt=""
    txt=txt.split("!series_matrix_table_begin")[0]
    open(p,"w").write(txt)
L=sorted(accs)
with cf.ThreadPoolExecutor(12) as ex:
    for i,_ in enumerate(ex.map(hdr, L)):
        if i%100==0: print(i, flush=True)
print("done", sum(1 for g in L if os.path.getsize(f"hdr/{g}.txt")>0), "of", len(L))
