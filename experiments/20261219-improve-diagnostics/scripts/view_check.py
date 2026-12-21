import pandas as pd, numpy as np, json
from scipy.stats import spearmanr
from src.models.pool import load_pool
from src.models.photo_baselines import day_bootstrap
b=pd.read_csv("experiments/20261219-improve-diagnostics/oof_with_distance.csv")
v=pd.read_csv("data/interim/view_features.csv",dtype={"image_id":str})
pool=load_pool()[["source","group","image_id"]].merge(v[["image_id","view_far"]],on="image_id")
gv=pool.groupby(["source","group"]).view_far.median().reset_index()
b=b.merge(gv,on=["source","group"],how="left")
print("groups with view score",b.view_far.notna().sum(),"of",len(b))
b["view"]=pd.cut(b.view_far,[-1,0.2,0.6,2],labels=["closed","mixed","open"])
M=["month_hour_mean","weather_xgb","haze_only_xgb","cnn_pretrained_photo","haze_time_xgb","haze_weather_xgb","cnn_pretrained_photo_weather"]
out={}
for k,d in [("all",b)]+[(str(c),b[b.view==c]) for c in ["closed","mixed","open"]]:
    r={"n":len(d),"days":d.day.nunique(),"median_pm":round(d.pm25.median(),1)}
    r.update({x:round((d[x]-d.pm25).abs().mean(),2) for x in M})
    r["rho_cnn_photo"]=round(spearmanr(d.pm25,d.cnn_pretrained_photo).statistic,3); r["rho_calendar"]=round(spearmanr(d.pm25,d.month_hour_mean).statistic,3)
    for a,bb in [("month_hour_mean","cnn_pretrained_photo"),("month_hour_mean","haze_only_xgb"),("weather_xgb","haze_weather_xgb"),("weather_xgb","cnn_pretrained_photo_weather")]:
        r[f"{a}-{bb}"]=day_bootstrap(d,a,bb,seed=1)
    out[k]=r
    print(f"\n{k}: n={r['n']} days={r['days']} medPM={r['median_pm']}  rho photoCNN {r['rho_cnn_photo']} vs calendar {r['rho_calendar']}")
    print("  ","  ".join(f"{x.replace('_xgb','').replace('cnn_pretrained_','cnn_').replace('month_hour_mean','calendar')}={r[x]}" for x in M))
    for t in [x for x in r if "-" in x and isinstance(r[x],dict)]:
        q=r[t]; print(f"   {t:52s} {q['mae_difference']:+.2f} [{q['ci95'][0]:.2f}, {q['ci95'][1]:.2f}]")
print("\nview by mount:\n",pd.crosstab(b["mount"],b.view))
json.dump(out,open("experiments/20261219-improve-diagnostics/view_check.json","w"),indent=1,default=str)
b.to_csv("experiments/20261219-improve-diagnostics/oof_with_distance.csv",index=False)
