import pandas as pd, numpy as np, json
from src.models.photo_baselines import day_bootstrap
c=pd.read_csv("data/processed/coverage_candidates.csv",dtype={"image_id":str})
md=c.groupby("label_group").nearest_km.median()
l=pd.read_csv("data/processed/labels.csv",dtype=str)
ld=l.groupby("label_group").station_distance_km.apply(lambda s: pd.to_numeric(s,errors="coerce").median())
b=pd.read_csv("experiments/20261219-photo-baselines-v3/oof_predictions.csv")
def avg(prefix,col):
    o=[pd.read_csv(f"experiments/{prefix}{i}/oof_predictions.csv") for i in (1,2,3)]
    d=o[0][["source","group"]].copy(); d[col]=sum(x[col] for x in o)/3; return d
b=b.merge(avg("20261219-finetune-v3-photo-seed","cnn_pretrained_photo"),on=["source","group"]).merge(
          avg("20261219-finetune-v3-seed","cnn_pretrained_photo_weather"),on=["source","group"])
b["km"]=np.where(b.source=="mapillary",b.group.map(md),b.group.map(ld))
print("distance known",b.km.notna().sum(),"of",len(b))
M=["month_hour_mean","weather_xgb","haze_only_xgb","cnn_pretrained_photo","haze_time_xgb","haze_weather_xgb","cnn_pretrained_photo_weather"]
subs={"all":b.index==b.index,"<=1km":b.km<=1,"<=2km":b.km<=2,">2km":b.km>2,"tierA<=2km":(b.tier=="A")&(b.km<=2)}
out={}
for k,m in subs.items():
    d=b[m]; r={"n":len(d),"days":d.day.nunique(),"median_pm":round(d.pm25.median(),1)}
    r.update({x:round((d[x]-d.pm25).abs().mean(),2) for x in M})
    r["calendar-cnn_photo"]=day_bootstrap(d,"month_hour_mean","cnn_pretrained_photo",seed=1)
    r["weather-haze_weather"]=day_bootstrap(d,"weather_xgb","haze_weather_xgb",seed=1)
    r["weather-cnn_pw"]=day_bootstrap(d,"weather_xgb","cnn_pretrained_photo_weather",seed=1)
    out[k]=r
    print(f"\n{k}: n={r['n']} days={r['days']} medPM={r['median_pm']}")
    print("  ","  ".join(f"{x.replace('_xgb','').replace('cnn_pretrained_','cnn_')}={r[x]}" for x in M))
    for t in ["calendar-cnn_photo","weather-haze_weather","weather-cnn_pw"]:
        v=r[t]; print(f"   {t:22s} {v['mae_difference']:+.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
json.dump(out,open("experiments/20261219-improve-diagnostics/distance_check.json","w"),indent=1,default=str)
b.to_csv("experiments/20261219-improve-diagnostics/oof_with_distance.csv",index=False)
