from pathlib import Path
import csv,gzip,math,time
from collections import defaultdict
BASE=Path(__file__).resolve().parent; SPLIT=BASE/'07_train_test_split'; COLD=SPLIT/'cold_start_corrected'; CF=BASE/'09_collaborative_filtering'; CB=BASE/'10_content_based'; OUT=BASE/'11_hybrid_recommendation'; OUT.mkdir(exist_ok=True)
TRAIN=SPLIT/'train.csv.gz'; TEST=SPLIT/'test.csv.gz'; CF_GRAPH=CF/'item_neighbors.csv'; CB_GRAPH=CB/'content_neighbors.csv'; COLD_FILES={k:COLD/f'known_{k}.csv.gz' for k in (1,3,5)}; ALPHAS=[.25,.5,.75,.9]; TOPK=[5,10]; CAND=100
def graph(path):
 d=defaultdict(list)
 if not path.exists(): raise FileNotFoundError(path)
 with path.open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   a,b=r['book_id'].strip(),r['neighbor_book_id'].strip(); s=float(r['similarity'])
   if a and b and s>0:d[a].append((b,s))
 return d
def profiles(path):
 d=defaultdict(dict)
 with gzip.open(path,'rt',encoding='utf-8') as f:
  for r in csv.DictReader(f):
   u,b=r['user_id'].strip(),r['book_id'].strip()
   if u and b:d[u][b]=float(r['rating'])
 return d
def testset():
 d=defaultdict(set)
 with gzip.open(TEST,'rt',encoding='utf-8') as f:
  for r in csv.DictReader(f):
   u,b=r['user_id'].strip(),r['book_id'].strip()
   if u and b:d[u].add(b)
 return d
def norm(d):
 if not d:return {}
 lo,hi=min(d.values()),max(d.values())
 return {k:1.0 for k in d} if hi==lo else {k:(v-lo)/(hi-lo) for k,v in d.items()}
def scores(p,g):
 out=defaultdict(float); known=set(p)
 for b,r in p.items():
  w=max(r-3.0,.1)
  for c,s in g.get(b,[]):
   if c not in known:out[c]+=s*w
 return dict(sorted(out.items(),key=lambda x:(-x[1],x[0]))[:CAND])
def rec(p,cf,cb,a):
 x,y=norm(scores(p,cf)),norm(scores(p,cb)); keys=set(x)|set(y)
 return sorted(keys,key=lambda k:(-(a*x.get(k,0)+(1-a)*y.get(k,0)),k))[:10]
def p_at(r,rel,k):return sum(x in rel for x in r[:k])/k if r else 0
def r_at(r,rel,k):return sum(x in rel for x in r[:k])/len(rel) if rel else 0
def ndcg(r,rel,k):
 if not rel:return 0
 dcg=sum(1/math.log2(i+2) for i,x in enumerate(r[:k]) if x in rel); n=min(k,len(rel)); idcg=sum(1/math.log2(i+2) for i in range(n)); return dcg/idcg if idcg else 0
def evaluate(p,t,cf,cb,a,label):
 s={k:[0.,0.,0.] for k in TOPK}; n=0
 for u,rel in t.items():
  if u not in p:continue
  r=rec(p[u],cf,cb,a)
  if not r:continue
  n+=1
  for k in TOPK:s[k][0]+=p_at(r,rel,k);s[k][1]+=r_at(r,rel,k);s[k][2]+=ndcg(r,rel,k)
 return [{'scenario':label,'alpha':a,'k':k,'evaluated_users':n,'precision_at_k':s[k][0]/n if n else 0,'recall_at_k':s[k][1]/n if n else 0,'ndcg_at_k':s[k][2]/n if n else 0} for k in TOPK]
def save(path,rows):
 fields=['scenario','alpha','k','evaluated_users','precision_at_k','recall_at_k','ndcg_at_k']
 with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
 st=time.time();print('='*70);print('11 - HYBRID RECOMMENDATION');print('='*70)
 cf,cb=graph(CF_GRAPH),graph(CB_GRAPH); train,test=testset() and profiles(TRAIN),testset()
 print(f'CF source items: {len(cf):,}');print(f'CB source items: {len(cb):,}');print(f'Train users: {len(train):,}');print(f'Test users: {len(test):,}')
 standard=[]
 for a in ALPHAS:print(f'Standard alpha={a:.2f}');standard+=evaluate(train,test,cf,cb,a,'standard_train_test')
 cold=[]
 for k,path in COLD_FILES.items():
  p=profiles(path);print(f'Cold-start K={k}: {len(p):,} users')
  for a in ALPHAS:print(f'  alpha={a:.2f}');cold+=evaluate(p,test,cf,cb,a,f'cold_start_{k}_known')
 save(OUT/'hybrid_metrics.csv',standard);save(OUT/'hybrid_cold_start_metrics.csv',cold)
 groups=defaultdict(list)
 for r in standard+cold:groups[(r['scenario'],r['k'])].append(r)
 best=[]
 for (sc,k),rs in sorted(groups.items()):
  x=max(rs,key=lambda z:(z['ndcg_at_k'],z['precision_at_k'],z['recall_at_k']));best.append({'scenario':sc,'k':k,'best_alpha_exploratory':x['alpha'],'precision_at_k':x['precision_at_k'],'recall_at_k':x['recall_at_k'],'ndcg_at_k':x['ndcg_at_k']})
 with (OUT/'best_alpha_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=best[0].keys());w.writeheader();w.writerows(best)
 (OUT/'README_hybrid.txt').write_text('''HYBRID RECOMMENDATION\n\nScore-level weighted hybrid: alpha * normalized CF + (1-alpha) * normalized Content-Based.\nAlpha: 0.25, 0.50, 0.75, 0.90.\nStandard: full TRAIN profile -> SAME TEST.\nCold-start: known_1/3/5 from TRAIN -> SAME TEST.\nCandidate: union of top 100 candidates from each model.\nNormalization: min-max per user.\nIMPORTANT: alpha selection against TEST is exploratory; for strict final reporting select alpha on validation data derived from TRAIN, then evaluate once on TEST.\n''',encoding='utf-8')
 print('='*70);print('11 - HYBRID SELESAI');print(f'Output: {OUT}');print(f'Waktu: {(time.time()-st)/60:.2f} menit')
if __name__=='__main__':main()
