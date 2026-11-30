import json, os, sys
TT = os.environ.get('LEGERE_TECHOS_TMP') or sys.exit('Falta la variable de entorno LEGERE_TECHOS_TMP (carpeta temporal de los techos).')
b=json.load(open(os.path.join(TT,'fot','banco.json'),encoding='utf-8'))
R=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','fase0','corpus'))
man={i["id"]:i for i in json.load(open(R+r'\manifest.json',encoding='utf-8'))["items"]}
seen={r['base']:r for r in b}
for pid,r in seen.items():
    b.append({"id":pid+"__orig","cond":"orig","base":pid,"img":R+"\\"+man[pid]["variantes"]["limpia"]["archivo"].replace("/","\\"),"gt":r["gt"]})
json.dump(b,open(os.path.join(TT,'fot','banco2.json'),'w'))
print(len(b))
