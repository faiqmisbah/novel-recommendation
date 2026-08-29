import ast, csv, gzip, json, math, re, time
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASET = BASE / "06_dataset_final"
SPLIT = BASE / "07_train_test_split"
CF_DIR = BASE / "09_collaborative_filtering"
CB_DIR = BASE / "10_content_based"
VALIDATION = BASE / "12_validation"
OUT = BASE / "15b_corrected_analysis"
OUT.mkdir(exist_ok=True)

TRAIN = SPLIT / "train.csv.gz"
TEST = SPLIT / "test.csv.gz"
BOOKS = DATASET / "final_books_corrected.csv"
CF_GRAPH = CF_DIR / "item_neighbors.csv"
CB_GRAPH = CB_DIR / "content_neighbors.csv"
BEST_ALPHA = VALIDATION / "best_alpha.csv"

TOP_K = 10
TOP_CANDIDATES = 100

# Conservative Goodreads genre vocabulary.
GENRES = {
    "fiction","fantasy","paranormal","romance","science fiction",
    "sci-fi","horror","mystery","thriller","crime","historical",
    "historical fiction","history","biography","autobiography",
    "memoir","nonfiction","non-fiction","young adult","ya",
    "children","childrens","middle grade","new adult","contemporary",
    "literary fiction","classics","poetry","drama","comedy","humor",
    "humour","adventure","action","dystopian","utopian","fairy tales",
    "folklore","mythology","magic","vampires","werewolves","witches",
    "angels","demons","steampunk","supernatural","paranormal romance",
    "urban fantasy","dark fantasy","epic fantasy","high fantasy",
    "lgbt","queer","graphic novels","comics","manga","religion",
    "philosophy","psychology","self help","self-help","science",
    "technology","business","economics","politics","travel","cooking",
    "cookbooks","health","medical","art","music","essays","short stories",
    "plays","western","war","military fiction"
}
ALIASES = {
    "sci fi":"science fiction","scifi":"science fiction",
    "non fiction":"nonfiction","childrens":"children",
    "ya fiction":"young adult","young adult fiction":"young adult",
    "paranormal-romance":"paranormal romance",
    "urban-fantasy":"urban fantasy","dark-fantasy":"dark fantasy",
    "high-fantasy":"high fantasy","epic-fantasy":"epic fantasy"
}
EXACT_EXCLUDE = {
    "to-read","to read","currently-reading","currently reading","read",
    "reread","favorites","favourites","books-i-own","books i own",
    "owned","kindle","ebook","ebooks","audiobook","audiobooks",
    "library","my-books","my books","default","want-to-read",
    "want to read","giveaway","book club","book-club"
}

def norm(x):
    return re.sub(r"\s+"," ",str(x).strip().lower().replace("_"," "))

def parse_shelves(value):
    if not value: return []
    text = str(value).strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            obj = parser(text)
            if isinstance(obj,list):
                out=[]
                for item in obj:
                    if isinstance(item,dict):
                        n=item.get("name") or item.get("shelf") or item.get("genre")
                        if n: out.append(str(n))
                    elif isinstance(item,str): out.append(item)
                if out: return out
            if isinstance(obj,dict):
                if obj.get("name"): return [str(obj["name"])]
                return [str(k) for k in obj.keys()]
        except Exception:
            pass
    m=re.findall(r"""['"]name['"]\s*:\s*['"]([^'"]+)['"]""",text)
    if m: return m
    return [x.strip(" '\"[]") for x in re.split(r"\s*,\s*|\s*\|\s*|;",text) if x.strip()]

def clean_genres(value):
    out=[]
    for raw in parse_shelves(value):
        n=norm(raw)
        if not n or n in EXACT_EXCLUDE or re.fullmatch(r"\d{4}",n):
            continue
        n=ALIASES.get(n,n)
        if n in GENRES:
            out.append(n)
        elif any(t in n for t in (
            "fiction","fantasy","romance","paranormal","horror","mystery",
            "thriller","biography","memoir","science fiction","young adult",
            "dystopian","historical","poetry","comics","manga","supernatural",
            "mythology","folklore","adventure","western","war","psychology"
        )):
            out.append(n)
    return list(dict.fromkeys(out))

def load_profiles(path):
    d=defaultdict(dict)
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u=r["user_id"].strip(); b=r["book_id"].strip()
            if u and b: d[u][b]=float(r["rating"])
    return d

def load_test(path):
    d=defaultdict(set)
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u=r["user_id"].strip(); b=r["book_id"].strip()
            if u and b: d[u].add(b)
    return d

def load_graph(path):
    g=defaultdict(list)
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            a=r["book_id"].strip(); b=r["neighbor_book_id"].strip()
            s=float(r["similarity"])
            if a and b and s>0: g[a].append((b,s))
    return g

def find_col(fields, names):
    nf={norm(x).replace(" ","_"):x for x in fields}
    for n in names:
        k=norm(n).replace(" ","_")
        if k in nf: return nf[k]
    for f in fields:
        x=norm(f)
        if any(norm(n) in x for n in names): return f
    return None

def load_books(path):
    books={}
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        rd=csv.DictReader(f); fs=rd.fieldnames or []
        idc=find_col(fs,["book_id","id","work_id","bookid"])
        tc=find_col(fs,["title","book_title","name"])
        ac=find_col(fs,["authors","author","author_name"])
        gc=find_col(fs,["popular_shelves","popular shelves","genres","genre","shelves","tags","categories"])
        if not idc or not gc:
            raise ValueError(f"Metadata column tidak ditemukan. Kolom tersedia: {fs}")
        print("Metadata:",idc,tc,ac,gc)
        with_genre=0
        for r in rd:
            b=str(r.get(idc,"")).strip()
            if not b: continue
            gs=clean_genres(r.get(gc,""))
            if gs: with_genre+=1
            books[b]={
                "title":str(r.get(tc,"")) if tc else "",
                "author":str(r.get(ac,"")) if ac else "",
                "genres":gs
            }
    print(f"Books loaded: {len(books):,}; with recognized genre: {with_genre:,}")
    return books

def alpha():
    with BEST_ALPHA.open("r",encoding="utf-8-sig",newline="") as f:
        return float(next(csv.DictReader(f))["best_alpha"])

def popularity(train):
    c=Counter()
    for p in train.values(): c.update(p.keys())
    return c, [b for b,_ in c.most_common()]

def score(profile,g):
    s=defaultdict(float); known=set(profile)
    for src,rating in profile.items():
        w=max(rating-3.0,0.1)
        for b,sim in g.get(src,[]):
            if b not in known: s[b]+=sim*w
    return dict(sorted(s.items(),key=lambda x:(-x[1],x[0]))[:TOP_CANDIDATES])

def norm_scores(s):
    if not s: return {}
    lo=min(s.values()); hi=max(s.values())
    if lo==hi: return {k:1.0 for k in s}
    return {k:(v-lo)/(hi-lo) for k,v in s.items()}

def rec_pop(p,rank):
    known=set(p); return [b for b in rank if b not in known][:TOP_K]

def rec_graph(p,g):
    s=score(p,g); return [b for b,_ in sorted(s.items(),key=lambda x:(-x[1],x[0]))[:TOP_K]]

def rec_hybrid(p,cf,cb,a):
    x=norm_scores(score(p,cf)); y=norm_scores(score(p,cb))
    cand=(set(x)|set(y))-set(p)
    s={b:a*x.get(b,0)+(1-a)*y.get(b,0) for b in cand}
    return [b for b,_ in sorted(s.items(),key=lambda z:(-z[1],z[0]))[:TOP_K]]

def genre_metrics(recs,books):
    sets=[set(books.get(b,{}).get("genres",[])) for b in recs]
    sets=[s for s in sets if s]
    allg=set().union(*sets) if sets else set()
    total=sum(map(len,sets))
    ratio=len(allg)/total if total else 0
    ds=[]
    for i in range(len(sets)):
        for j in range(i+1,len(sets)):
            u=sets[i]|sets[j]
            if u: ds.append(1-len(sets[i]&sets[j])/len(u))
    pair=sum(ds)/len(ds) if ds else 0
    return len(allg),ratio,pair

def author_metrics(recs,books):
    a=[str(books.get(b,{}).get("author","")).strip() for b in recs]
    a=[x for x in a if x]
    return (len(set(a)),len(set(a))/len(a) if a else 0)

def novelty(recs,pop,total):
    vals=[]
    for b in recs:
        n=pop.get(b,0)
        vals.append(-math.log2(n/total) if n else math.log2(max(total,2)))
    return sum(vals)/len(vals) if vals else 0

def longtail(recs,pop,f=.20):
    rank=[b for b,_ in pop.most_common()]
    head=set(rank[:max(1,int(len(rank)*f))])
    return sum(b not in head for b in recs)/len(recs) if recs else 0

def main():
    t=time.time()
    print("="*70); print("15B - CORRECTED GENRE & DIVERSITY ANALYSIS"); print("="*70)
    print("Tidak membaca ulang raw 55M interactions.")

    train=load_profiles(TRAIN)
    test=load_test(TEST)
    books=load_books(BOOKS)
    cf=load_graph(CF_GRAPH)
    cb=load_graph(CB_GRAPH)
    a=alpha()
    pop,rank=popularity(train)

    models={
        "Popularity":lambda p:rec_pop(p,rank),
        "Item-CF":lambda p:rec_graph(p,cf),
        "Content-Based":lambda p:rec_graph(p,cb),
        f"Hybrid_alpha_{a:.2f}":lambda p:rec_hybrid(p,cf,cb,a)
    }
    names=list(models)
    agg={m:{"u":0,"hits":0,"hit_u":0,"items":set(),"gu":0,"gr":0,"gp":0,
            "au":0,"ar":0,"nov":0,"lt":0} for m in names}
    tops={m:Counter() for m in names}
    per=[]
    evaluated=0

    print(f"Users train: {len(train):,}; test: {len(test):,}; alpha: {a:.2f}")
    print("Menghitung rekomendasi...")

    for idx,u in enumerate(sorted(test),1):
        if u not in train: continue
        evaluated+=1
        p=train[u]; target=test[u]
        for m,fn in models.items():
            rec=fn(p); hits=sum(b in target for b in rec)
            gu,gr,gp=genre_metrics(rec,books)
            au,ar=author_metrics(rec,books)
            nov=novelty(rec,pop,len(train)); lt=longtail(rec,pop)
            x=agg[m]; x["u"]+=1; x["hits"]+=hits; x["hit_u"]+=int(hits>0)
            x["items"].update(rec); x["gu"]+=gu; x["gr"]+=gr; x["gp"]+=gp
            x["au"]+=au; x["ar"]+=ar; x["nov"]+=nov; x["lt"]+=lt
            tops[m].update(rec)
            per.append({
                "user_id":u,"model":m,"hit_count_at_10":hits,
                "hit_at_10":int(hits>0),"unique_genres_at_10":gu,
                "genre_diversity_ratio":gr,"genre_pairwise_diversity":gp,
                "unique_authors_at_10":au,"author_diversity_ratio":ar,
                "novelty_at_10":nov,"long_tail_share_at_10":lt,
                "top_20_percent_popularity_share":1-lt
            })
        if idx%5000==0: print(f"  {idx:,} users | {(time.time()-t)/60:.1f} menit")

    summary=[]
    catalog=len(pop)
    for m in names:
        x=agg[m]; u=x["u"]
        summary.append({
            "model":m,"evaluated_users":u,
            "unique_recommended_items":len(x["items"]),
            "catalog_items_in_train":catalog,
            "catalog_coverage":len(x["items"])/catalog if catalog else 0,
            "hit_rate_at_10":x["hit_u"]/u if u else 0,
            "average_hits_at_10":x["hits"]/u if u else 0,
            "average_unique_genres_at_10":x["gu"]/u if u else 0,
            "average_genre_diversity_ratio":x["gr"]/u if u else 0,
            "average_genre_pairwise_diversity":x["gp"]/u if u else 0,
            "average_unique_authors_at_10":x["au"]/u if u else 0,
            "average_author_diversity_ratio":x["ar"]/u if u else 0,
            "average_novelty_at_10":x["nov"]/u if u else 0,
            "average_long_tail_share_at_10":x["lt"]/u if u else 0,
            "average_top_20_percent_popularity_share":1-(x["lt"]/u if u else 0)
        })

    def write(path,rows):
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    write(OUT/"corrected_quality_summary.csv",summary)
    write(OUT/"per_user_corrected_diversity.csv",per)

    top=[]
    for m in names:
        for r,(b,c) in enumerate(tops[m].most_common(30),1):
            meta=books.get(b,{})
            top.append({
                "model":m,"rank":r,"book_id":b,"recommendation_count":c,
                "recommendation_share":c/(agg[m]["u"]*TOP_K) if agg[m]["u"] else 0,
                "title":meta.get("title",""),"author":meta.get("author",""),
                "corrected_genres":" | ".join(meta.get("genres",[]))
            })
    write(OUT/"top_recommended_books_corrected.csv",top)

    fm=BASE/"13_final_evaluation"/"final_model_metrics.csv"
    if fm.exists():
        with fm.open("r",encoding="utf-8-sig",newline="") as f: perf=list(csv.DictReader(f))
        merged=[]
        for r in perf:
            q=next((z for z in summary if z["model"]==r["model"]),None)
            if q:
                merged.append({**r,**{k:q[k] for k in q if k not in ("model","evaluated_users")}})
        if merged: write(OUT/"final_performance_plus_corrected_quality.csv",merged)

    readme=f"""15B - CORRECTED GENRE & DIVERSITY ANALYSIS
Locked alpha: {a:.2f}

Correction:
Goodreads popular_shelves is parsed as structured shelf data.
Only conservative genre-like shelves are retained. Status,
format, ownership, reading-state, and year shelves are excluded.

No model parameter is tuned. Stage 13 TEST results remain unchanged.

Outputs:
- corrected_quality_summary.csv
- per_user_corrected_diversity.csv
- top_recommended_books_corrected.csv
- final_performance_plus_corrected_quality.csv
- README_corrected_analysis.txt
"""
    (OUT/"README_corrected_analysis.txt").write_text(readme,encoding="utf-8")
    print("="*70); print("15B SELESAI")
    print(f"Output: {OUT}")
    print(f"Waktu: {(time.time()-t)/60:.2f} menit")

if __name__=="__main__":
    main()
