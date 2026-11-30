import sys
import os
import json,numpy as np,warnings
warnings.filterwarnings('ignore')
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import StratifiedKFold
V=(os.environ.get('LEGERE_TABLASESC') or sys.exit('Falta la variable de entorno LEGERE_TABLASESC (carpeta validacion/tablasesc).'))+'/'
T=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','validacion','tablas-v2')+'/'
def L(f): return {(r['banco'],r['id']):r for r in map(json.loads,open(f,encoding='utf-8'))}
sen=L(V+'senales.jsonl'); dev=L(V+'vpt_desarrollo.jsonl'); S=L(T+'defecto_r2.jsonl'); X=L(T+'xl_geo.jsonl')
rows=[]
for k,r in sen.items():
    if k in dev and 'error' not in dev[k]: ts,tx,part=dev[k]['v']['s_c']['teds'],dev[k]['v']['x_c']['teds'],'dev'
    elif k in S: ts,tx,part=S[k]['teds'],X[k]['teds'],'pru'
    else: continue
    i,s,x=r['img'],r['s'],r['x']
    f=dict(fondo=i['fondo'],nitidez=i['nitidez'],ruido=i['ruido'],tinta=i['tinta'],rul_h=i['rul_h'],rul_v=i['rul_v'],contraste=i['contraste'],
      alto=i['alto'],ancho=i['ancho'],sf=s['f'],sc=s['c'],sconf=s['conf'],smin=s['min'],smed=s['med'],sntok=s['ntok'],
      xf=x['f'],xc=x['c'],xconf=x['conf'],xmin=x['min'],xmed=x['med'],xntok=x['ntok'],
      dfil=x['f']/max(1,s['f']),dcol=x['c']/max(1,s['c']),dconf=x['conf']-s['conf'],dmin=x['min']-s['min'],
      ncel_s=s['nceld'],ncel_x=x['nceld'],dcel=x['nceld']/max(1,s['nceld']))
    rows.append((k,part,ts,tx,f))
names=list(rows[0][4]); M=np.array([[r[4][n] for n in names] for r in rows]); ts=np.array([r[2] for r in rows]); tx=np.array([r[3] for r in rows])
bank=np.array([r[0][0] for r in rows]); part=np.array([r[1] for r in rows])
B=['fintabnet','pubtabnet','pubtabnet_escaneo','tabrecset']
def rep(sel,mask=None,nm=''):
    t=np.where(sel,tx,ts); out=[t[(bank==b)&mask].mean() for b in B]; return nm,[round(x,3) for x in out],round(float(np.mean(out)),3)
allm=np.ones(len(rows),bool)
print(len(rows),'s',rep(np.zeros(len(rows),bool),part=='pru'),'x',rep(np.ones(len(rows),bool),part=='pru')[1:], )
auto=M[:,names.index('fondo')]<254
for p in ['dev','pru']:
    m=part==p; print(p,rep(np.zeros(len(rows),bool),m,'s'),rep(np.ones(len(rows),bool),m,'x'),rep(auto,m,'auto'),rep(tx>ts,m,'orac'))
y=(tx>ts+0.0).astype(int)
def tree(depth,leaf):
    return DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=0)
# peso por ganancia
w=np.abs(tx-ts)+1e-3
for depth in [1,2,3,4]:
  for leaf in [5,10,20]:
    # train dev -> test pru
    c=tree(depth,leaf).fit(M[part=='dev'],y[part=='dev'],sample_weight=w[part=='dev'])
    sel=c.predict(M).astype(bool)
    a=rep(sel,part=='pru','dev->pru')
    # CV all
    sel2=np.zeros(len(rows),bool)
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=1).split(M,bank+y.astype(str)):
        sel2[te]=tree(depth,leaf).fit(M[tr],y[tr],sample_weight=w[tr]).predict(M[te]).astype(bool)
    b=rep(sel2,allm,'cv5 all')
    print(depth,leaf,a[1:],b[1:])
c=tree(3,10).fit(M,y,sample_weight=w); print(export_text(c,feature_names=names))
