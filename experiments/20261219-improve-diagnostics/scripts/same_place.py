import pandas as pd, numpy as np, json
from src.models.pool import load_pool
b=pd.read_csv("experiments/20261219-improve-diagnostics/oof_with_distance.csv")
pos=load_pool().groupby(["source","group"]).agg(lat=("lat","median"),lon=("lon","median")).reset_index()
b=b.merge(pos,on=["source","group"]).dropna(subset=["lat","lon"]).reset_index(drop=True)
lat=np.radians(b.lat.to_numpy()); lon=np.radians(b.lon.to_numpy())
R=6371000; pairs=[]
for i in range(len(b)):
    dl=lat[i+1:]-lat[i]; dn=(lon[i+1:]-lon[i])*np.cos((lat[i+1:]+lat[i])/2)
    d=R*np.hypot(dl,dn)
    for j in np.flatnonzero(d<=float(__import__('sys').argv[1]))+i+1:
        if b.day[i]!=b.day[j]: pairs.append((i,j,d[j-i-1]))
p=pd.DataFrame(pairs,columns=["i","j","m"]); print("radius",__import__('sys').argv[1],"m: pairs",len(p),"groups involved",len(set(p.i)|set(p.j)))
if len(p):
    t=b.pm25.to_numpy(); dt=t[p.i]-t[p.j]; big=np.abs(dt)>=10
    print("pairs with |dPM|>=10:",big.sum(), " days involved:", len(set(b.day[p.i[big]])|set(b.day[p.j[big]])))
    res={}
    for m in ["month_hour_mean","weather_xgb","haze_only_xgb","cnn_pretrained_photo","haze_weather_xgb","cnn_pretrained_photo_weather"]:
        x=b[m].to_numpy(); dp=x[p.i]-x[p.j]
        conc=float((np.sign(dp[big])==np.sign(dt[big])).mean())
        res[m]=round(conc,3)
    print("share of same-place pairs ordered correctly (|dPM|>=10):",res)
    print(p.m.describe().round(1).to_dict())
    b.iloc[sorted(set(p.i)|set(p.j))][["source","group","day","pm25","mount","view_far"]].to_csv("experiments/20261219-improve-diagnostics/same_place_groups.csv",index=False)
    p.to_csv("experiments/20261219-improve-diagnostics/same_place_pairs.csv",index=False)
