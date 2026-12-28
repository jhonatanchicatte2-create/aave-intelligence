import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss
HORIZONS={"1h":1,"24h":24,"7d":168,"30d":720}
FEATURES=["ret1","ret3","ret6","ret12","ret24","ret72","ret168","sma12","sma24","sma72","sma168","vol12","vol24","vol72","rsi","macd","macdsig","atrpct","range_pct","hour","weekday"]
def build_features(raw):
 d=raw.copy().sort_values("time").reset_index(drop=True); c=d.close; d["ret1"]=c.pct_change()
 for n in [3,6,12,24,72,168]: d[f"ret{n}"]=c.pct_change(n)
 for n in [12,24,72,168]: d[f"sma{n}"]=c/c.rolling(n).mean()-1
 for n in [12,24,72]: d[f"vol{n}"]=d.ret1.rolling(n).std()
 delta=c.diff(); up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); dn=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
 rs=up/dn.replace(0,np.nan); d["rsi"]=100-100/(1+rs)
 e1=c.ewm(span=12,adjust=False).mean(); e2=c.ewm(span=26,adjust=False).mean()
 d["macd"]=(e1-e2)/c; d["macdsig"]=(e1-e2).ewm(span=9,adjust=False).mean()/c
 prev=c.shift(1); tr=pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1)
 d["atr"]=tr.rolling(14).mean(); d["atrpct"]=d.atr/c; d["range_pct"]=(d.high-d.low)/c
 d["hour"]=d.time.dt.hour; d["weekday"]=d.time.dt.dayofweek
 return d.replace([np.inf,-np.inf],np.nan)
def train_predict(raw,horizon):
 d=build_features(raw); d["future_return"]=d.close.shift(-horizon)/d.close-1; d["label_end_time"]=d.time.shift(-horizon)
 vol=d.ret1.rolling(48).std(); band=(vol*np.sqrt(horizon)*.35).clip(lower=.00025,upper=.02)
 d["target"]=np.where(d.future_return>band,1,np.where(d.future_return < -band,0,np.nan))
 valid=d.dropna(subset=FEATURES+["target","label_end_time"]).copy()
 if len(valid)<450 or valid.target.nunique()<2: raise ValueError(f"Histórico rotulado insuficiente ({len(valid)} amostras).")
 split=int(len(valid)*.8); test_start=valid.iloc[split].time
 # Purge training labels whose forward-return window overlaps the test period.
 train=valid.loc[valid.label_end_time < test_start]
 test=valid.iloc[split:]
 if len(train)<220 or len(test)<40 or train.target.nunique()<2:
  raise ValueError("Amostra insuficiente após purge temporal; aumente o histórico.")
 X_train=train[FEATURES]; y_train=train.target.astype(int)
 X_test=test[FEATURES]; y_test=test.target.astype(int)
 model=VotingClassifier(estimators=[("rf",RandomForestClassifier(n_estimators=180,max_depth=7,min_samples_leaf=10,class_weight="balanced_subsample",random_state=17,n_jobs=-1)),("et",ExtraTreesClassifier(n_estimators=180,max_depth=8,min_samples_leaf=10,class_weight="balanced",random_state=23,n_jobs=-1)),("hgb",HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=2,learning_rate=.06,random_state=31))],voting="soft")
 model.fit(X_train,y_train); classes=list(model.classes_)
 p=model.predict_proba(X_test)[:,classes.index(1)]; yt=y_test; pred=(p>=.5).astype(int)
 metrics={"accuracy":float(accuracy_score(yt,pred)),"balanced_accuracy":float(balanced_accuracy_score(yt,pred)),"brier":float(brier_score_loss(yt,p)),"test_samples":int(len(yt)),"base_rate":float(yt.mean()),"train_samples":int(len(train)),"purge_hours":int(horizon)}
 # Keep holdout metrics untouched, then refit for the live estimate using all labels
 # that are already observable at the latest candle.
 model.fit(valid[FEATURES],valid.target.astype(int))
 latest=d.dropna(subset=FEATURES).iloc[[-1]]; prob=float(model.predict_proba(latest[FEATURES])[0,classes.index(1)])
 imp=pd.Series(model.named_estimators_["rf"].feature_importances_,index=FEATURES).sort_values(ascending=False).head(10)
 return {"prob_up":prob,"prob_down":1-prob,"price":float(latest.close.iloc[0]),"metrics":metrics,"samples":len(valid),"features":imp,"atr":float(latest.atr.iloc[0])}
def timeframe_trends(raw):
 out={}; idx=raw.set_index("time").sort_index()
 for label,rule in [("1h",None),("4h","4h"),("1D","1D"),("1W","1W")]:
  d=idx if rule is None else idx.resample(rule).agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
  if len(d)<30: out[label]="N/D"; continue
  fast=d.close.ewm(span=20).mean().iloc[-1]; slow=d.close.ewm(span=50).mean().iloc[-1]
  out[label]="ALTA" if fast>slow and d.close.iloc[-1]>slow else ("BAIXA" if fast<slow and d.close.iloc[-1]<slow else "MISTA")
 return out
def make_trade_plan(raw,result,threshold=.66):
 d=build_features(raw).dropna(subset=["atr"])
 if len(d)<30: return {"action":"AGUARDAR","reason":"Histórico insuficiente."}
 last=d.iloc[-1]; price=float(last.close); atr=float(last.atr)
 if not np.isfinite(atr) or atr<=0: return {"action":"AGUARDAR","reason":"ATR indisponível."}
 up=result["prob_up"]; down=result["prob_down"]; m=result["metrics"]
 if m["balanced_accuracy"]<.52 or m["brier"]>.26: return {"action":"AGUARDAR","reason":"Qualidade de validação insuficiente."}
 if max(up,down)<threshold: return {"action":"AGUARDAR","reason":f"Probabilidade abaixo de {threshold:.0%}."}
 side="COMPRA" if up>down else "VENDA"; trends=timeframe_trends(raw)
 aligned=sum(v==("ALTA" if side=="COMPRA" else "BAIXA") for v in trends.values())
 if aligned<2: return {"action":"AGUARDAR","reason":"Tendências de múltiplos períodos não confirmam a direção."}
 recent=d.tail(20); trigger=float(recent.high.max()+.10*atr) if side=="COMPRA" else float(recent.low.min()-.10*atr)
 stop=trigger-1.5*atr if side=="COMPRA" else trigger+1.5*atr; risk=abs(trigger-stop)
 t1=trigger+2*risk if side=="COMPRA" else trigger-2*risk; t2=trigger+3*risk if side=="COMPRA" else trigger-3*risk
 state="AGUARDAR rompimento e fechamento de candle"
 if (side=="COMPRA" and trigger<=price) or (side=="VENDA" and trigger>=price): state="GATILHO ROMPIDO — aguardar novo setup"
 return {"action":side,"state":state,"entry":trigger,"stop":stop,"target1":t1,"target2":t2,"probability":max(up,down),"rr1":2.0,"rr2":3.0,"atr":atr,"aligned":aligned,"reason":f"Probabilidade {max(up,down):.1%}; {aligned}/4 períodos alinhados; validação balanceada {m['balanced_accuracy']:.1%}."}
