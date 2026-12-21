import pandas as pd, numpy as np, json
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
b=pd.read_csv("experiments/20261219-improve-diagnostics/oof_with_distance.csv")
from src.models.pool import load_pool
pos=load_pool().groupby(["source","group"]).agg(lat=("lat","median"),lon=("lon","median")).reset_index()
b=b.merge(pos,on=["source","group"]).dropna(subset=["lat","lon"]).reset_index(drop=True)
p=pd.read_csv("experiments/20261219-improve-diagnostics/same_place_pairs.csv")  # 200 m run is last written
p=p[p.m<=100]
n=len(b); comp=connected_components(coo_matrix((np.ones(len(p)),(p.i,p.j)),shape=(n,n)),directed=False)[1]
p["loc"]=comp[p.i]
mon=pd.to_datetime(b.day).dt.month.to_numpy(); dm=np.abs(mon[p.i]-mon[p.j]); dm=np.minimum(dm,12-dm)
t=b.pm25.to_numpy(); dt=t[p.i]-t[p.j]
M=["month_hour_mean","weather_xgb","haze_only_xgb","cnn_pretrained_photo","haze_weather_xgb","cnn_pretrained_photo_weather"]
out={}
for name,mask in [("same place <=100 m, any season",np.abs(dt)>=10),("same place <=100 m, within 1 month of year",(np.abs(dt)>=10)&(dm<=1))]:
    q=p[mask].copy(); q["dt"]=dt[mask]
    print(f"\n{name}: pairs {len(q)}, locations {q['loc'].nunique()}, groups {len(set(q.i)|set(q.j))}")
    locs=q["loc"].unique(); rng=np.random.default_rng(1); r={}
    for m in M:
        x=b[m].to_numpy(); q["ok"]=(np.sign(x[q.i]-x[q.j])==np.sign(q.dt)).astype(float)
        # location-weighted concordance: each location counts once
        per=q.groupby("loc").ok.mean(); est=per.mean()
        bs=[per.loc[rng.choice(locs,len(locs))].mean() for _ in range(2000)]
        r[m]={"concordance":round(float(est),3),"ci95":np.percentile(bs,[2.5,97.5]).round(3).tolist()}
        print(f"   {m:30s} {est:.3f}  [{r[m]['ci95'][0]:.3f}, {r[m]['ci95'][1]:.3f}]")
    out[name]={"pairs":len(q),"locations":int(q['loc'].nunique()),"models":r}
json.dump(out,open("experiments/20261219-improve-diagnostics/same_place.json","w"),indent=1)
