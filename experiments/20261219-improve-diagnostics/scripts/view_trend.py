import pandas as pd, numpy as np, yaml, json
import src.models.photo_baselines as pb
from src.models.pool import load_pool
b=pd.read_csv("experiments/20261219-improve-diagnostics/oof_with_distance.csv")
# 1) trend: (calendar-cnn_photo on open) - (same on closed), day bootstrap over all days
e={m:(b[m]-b.pm25).abs() for m in ["month_hour_mean","cnn_pretrained_photo","haze_only_xgb"]}
b["g_cnn"]=e["month_hour_mean"]-e["cnn_pretrained_photo"]; b["g_haze"]=e["month_hour_mean"]-e["haze_only_xgb"]
days=b.day.unique(); by={d:g for d,g in b.groupby("day")}; rng=np.random.default_rng(1)
def trend(x,col): return x.loc[x.view=="open",col].mean()-x.loc[x.view=="closed",col].mean()
res={}
for col in ["g_cnn","g_haze"]:
    bs=[trend(pd.concat([by[d] for d in rng.choice(days,len(days))]),col) for _ in range(2000)]
    res[col]={"open_minus_closed":round(trend(b,col),2),"ci95":np.percentile(bs,[2.5,97.5]).round(2).tolist()}
print("trend open-closed (positive = photo gains more on open views):",res)
# 2) view_far as an input to the XGBoost models
cfg=yaml.safe_load(open("configs/photo_baselines_v3.yaml"))
g=pb.build_table(cfg); g=g[g.role=="train"].dropna(subset=["relative_humidity_2m"]).reset_index(drop=True)
v=pd.read_csv("data/interim/view_features.csv",dtype={"image_id":str})
gv=load_pool()[["source","group","image_id"]].merge(v,on="image_id").groupby(["source","group"]).view_far.median().reset_index()
g=g.merge(gv,on=["source","group"],how="left")
pb.MODELS={"weather_xgb":pb.MODELS["weather_xgb"],"haze_only_xgb":pb.HAZE,"haze_view_xgb":pb.HAZE+["view_far"],
           "haze_weather_xgb":pb.MODELS["haze_weather_xgb"],"haze_view_weather_xgb":pb.MODELS["haze_weather_xgb"]+["view_far"]}
oof=pb.cross_validate(g,cfg)
for m in ["month_hour_mean"]+list(pb.MODELS): print(f"{m:24s} MAE {(oof[m]-oof.pm25).abs().mean():.2f}")
for a,bb in [("haze_only_xgb","haze_view_xgb"),("haze_weather_xgb","haze_view_weather_xgb"),("weather_xgb","haze_view_weather_xgb")]:
    q=pb.day_bootstrap(oof,a,bb,seed=1); print(f"  {a} - {bb}: {q['mae_difference']:+.2f} {q['ci95']}"); res[f"{a}-{bb}"]=q
json.dump(res,open("experiments/20261219-improve-diagnostics/view_trend.json","w"),indent=1)
