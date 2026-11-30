import json,sys,os
TT = os.environ.get('LEGERE_TECHOS_TMP') or sys.exit('Falta la variable de entorno LEGERE_TECHOS_TMP (carpeta temporal de los techos).')
sys.path.insert(0,os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','fase0')))
import metricas as M
b={i['id']:i for i in json.load(open(os.path.join(TT,'fot','banco2.json'),encoding='utf-8'))}
from collections import defaultdict
e=defaultdict(float);n=defaultdict(float)
for l in open(os.path.join(TT,'fot_legere.jsonl'),encoding='utf-8'):
    r=json.loads(l)
    if 'texto' not in r: print('err',r);continue
    g=open(b[r['id']]['gt'],encoding='utf-8').read()
    L=max(1,len(M.normalizar(g)))
    e[r['cond']]+=M.cer(g,r['texto'])*L;n[r['cond']]+=L
print({c:round(e[c]/n[c],4) for c in e})
