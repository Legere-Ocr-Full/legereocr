import os
import json,sys,itertools
import numpy as np
D=(os.environ.get('LEGERE_TABLASESC') or sys.exit('Falta la variable de entorno LEGERE_TABLASESC (carpeta validacion/tablasesc).'))+'/'
def cargar(p):
    return [r for r in map(json.loads,open(D+p,encoding='utf-8')) if r.get('v') and 'error' not in r]
B=['fintabnet','pubtabnet','pubtabnet_escaneo','tabrecset']
def media(rs,f):
    out=[np.mean([f(r) for r in rs if r['banco']==b]) for b in B]; return [round(x,3) for x in out],round(float(np.mean(out)),3)
if __name__=='__main__':
    for p in sys.argv[1:]:
        rs=cargar(p); print(p,len(rs),{b:sum(r['banco']==b for r in rs) for b in B})
        for v in ['s_c','s_n','x_c','x_n']: print(' ',v,*media(rs,lambda r:r['v'][v]['teds']))
        for c in [('s_c','x_c'),('s_c','x_c','s_n'),('s_c','s_n','x_c','x_n')]:
            print('  orac',c,*media(rs,lambda r:max(r['v'][v]['teds'] for v in c)))
