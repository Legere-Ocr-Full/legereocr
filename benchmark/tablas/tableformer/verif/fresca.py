import json, os, shutil, sys
from pathlib import Path
base = Path(os.environ["LEGERE_DESCARGAS"])
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
dst = base / "muestras_fresca"
for b in ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]:
    viejos = {json.loads(x)["id"] for x in (base/"muestras"/b/"gt.jsonl").read_text(encoding="utf-8").split(chr(10)) if x.strip()}
    nuevos = [json.loads(x) for x in (base/"muestras_verif"/b/"gt.jsonl").read_text(encoding="utf-8").split(chr(10)) if x.strip()]
    nuevos = [i for i in nuevos if i["id"] not in viejos][:N]
    (dst/b).mkdir(parents=True, exist_ok=True)
    for i in nuevos:
        i["particion"] = "prueba"
        shutil.copy(base/"muestras_verif"/b/(i["id"]+".png"), dst/b/(i["id"]+".png"))
    (dst/b/"gt.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in nuevos)+"\n", encoding="utf-8")
    print(b, len(nuevos), "ya vistos:", len([1 for i in nuevos if i["id"] in viejos]))
