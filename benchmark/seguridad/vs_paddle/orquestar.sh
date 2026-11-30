#!/usr/bin/env bash
# Batería de entrada hostil Legere vs PaddleOCR 3.x, en el Docker AISLADO (WSL), un contenedor
# por (caso, motor), con los mismos topes para los dos motores.
#
#   orquestar.sh construir   # imágenes segpaddle-legere / segpaddle-paddle (única fase con red)
#   orquestar.sh correr      # la batería, secuencial; agrega a $SEG_SALIDAS/resultados.jsonl
#
# Variables (obligatorias, sin valor por defecto):
#   SEG_CTX_LEGERE  contexto de la imagen Legere: rueda/*.whl, constraints.txt, modelos/,
#                   Dockerfile.legere, correr_uno.py, trabajador.py
#   SEG_CTX_PADDLE  contexto de la imagen Paddle: Dockerfile.paddle, requisitos_paddle.txt,
#                   precargar_paddle.py, correr_uno.py, trabajador.py
#   SEG_BATERIA     salida de generar_bateria.py (con manifiesto.json)
#   SEG_SALIDAS     carpeta de resultados (se crea)
# Opcionales: SEG_PADDLE_ORT=defecto (ORT sin config, ver trabajador.py), SEG_MOTORES (por defecto "legere paddle_ocr paddle_struct"), SEG_CASOS (filtro
# por expresión regular sobre el nombre del caso), SEG_TIEMPO (120 s por entrada, contados desde que el
# motor quedó cargado y calentado; la carga tiene su propio tope de 600 s), SEG_CPUSET (0-3),
# SEG_IMAGEN_LEGERE (segpaddle-legere). LEGERE_MAX_SEGUNDOS y LEGERE_MAX_PIXELS_DOC, si están definidas, pasan
# tal cual a los contenedores (vacías = el default de Legere).
set -euo pipefail

TIEMPO="${SEG_TIEMPO:-120}"
MOTORES="${SEG_MOTORES:-legere paddle_ocr paddle_struct}"
# --cpuset-cpus además de --cpus: los dos motores VEN 4 núcleos (afinidad) y no solo los tienen
# racionados; sin eso ORT abre un hilo por núcleo del anfitrión y el racionamiento lo frena.
TOPES=(--network none --memory 8g --memory-swap 8g --cpus 4 --cpuset-cpus "${SEG_CPUSET:-0-3}"
       --pids-limit 512
       --read-only --tmpfs /tmp:rw,size=1g,mode=1777
       --cap-drop ALL --security-opt no-new-privileges)

imagen_de() { case "$1" in legere) echo "${SEG_IMAGEN_LEGERE:-segpaddle-legere}" ;; *) echo segpaddle-paddle ;; esac; }

construir() {
  : "${SEG_CTX_LEGERE:?}" "${SEG_CTX_PADDLE:?}"
  docker build -f "$SEG_CTX_LEGERE/Dockerfile.legere" -t segpaddle-legere "$SEG_CTX_LEGERE"
  docker build -f "$SEG_CTX_PADDLE/Dockerfile.paddle" -t segpaddle-paddle "$SEG_CTX_PADDLE"
}

correr_caso() {  # caso archivo motor completo
  local caso="$1" archivo="$2" motor="$3" completo="$4"
  local dir="$SEG_SALIDAS/$caso/$motor" nombre="segpaddle_${motor}_$$"
  rm -rf "$dir"; mkdir -p "$dir"; chmod 777 "$dir"
  local t0=$SECONDS codigo=0
  timeout -k 5 $((TIEMPO + 720)) docker run --name "$nombre" "${TOPES[@]}" \
    -e COMPLETO="$completo" -e SEG_PADDLE_ORT="${SEG_PADDLE_ORT:-}" \
    -e LEGERE_MAX_SEGUNDOS="${LEGERE_MAX_SEGUNDOS:-}" -e LEGERE_MAX_PIXELS_DOC="${LEGERE_MAX_PIXELS_DOC:-}" \
    -v "$SEG_BATERIA:/entrada:ro" -v "$dir:/salida" \
    "$(imagen_de "$motor")" "$motor" "/entrada/$archivo" /salida --tiempo "$TIEMPO" \
    > "$dir/docker.txt" 2>&1 || codigo=$?
  local oomk
  oomk=$(docker inspect -f '{{.State.OOMKilled}}' "$nombre" 2>/dev/null || echo "?")
  docker rm -f "$nombre" > /dev/null 2>&1 || true
  if [ ! -s "$dir/resultado.json" ]; then
    # El proceso 1 murió (o el contenedor no llegó a correr): lo clasifica el orquestador.
    local des=crash; [ "$oomk" = "true" ] && des=oom; [ "$codigo" = 124 ] && des=timeout
    printf '{"motor":"%s","entrada":"%s","desenlace":"%s","codigo":%s,"segundos":%s,"pico_mb":null,"externo":true}\n' \
      "$motor" "$archivo" "$des" "$codigo" "$((SECONDS - t0))" > "$dir/resultado.json"
  fi
  python3 - "$caso" "$dir/resultado.json" "$oomk" >> "$SEG_SALIDAS/resultados.jsonl" <<'PY'
import json, sys
r = json.load(open(sys.argv[2], encoding="utf-8"))
r["caso"] = sys.argv[1]; r["oom_docker"] = sys.argv[3]
print(json.dumps(r, ensure_ascii=False))
PY
  echo "$(date +%H:%M:%S) $caso $motor -> $(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["desenlace"], r.get("tipo",""), r["segundos"], r.get("pico_mb"))' "$dir/resultado.json")"
}

correr() {
  : "${SEG_BATERIA:?}" "${SEG_SALIDAS:?}"
  mkdir -p "$SEG_SALIDAS"
  python3 - "$SEG_BATERIA/manifiesto.json" "${SEG_CASOS:-.}" <<'PY' > "$SEG_SALIDAS/plan.tsv"
import json, re, sys
for caso, d in json.load(open(sys.argv[1], encoding="utf-8")).items():
    if re.search(sys.argv[2], caso):
        print(caso, d["archivo"], d["categoria"], int(d["payload"]), sep="\t")
PY
  while IFS=$'\t' read -r caso archivo categoria payload; do
    for motor in $MOTORES; do
      # PP-StructureV3 comparte la ingesta de PaddleOCR: en los mutantes basta paddle_ocr.
      if [ "$motor" = paddle_struct ] && [[ "$categoria" == fuzz_* ]]; then continue; fi
      correr_caso "$caso" "$archivo" "$motor" "$payload"
    done
  done < "$SEG_SALIDAS/plan.tsv"
  echo "codigo 0"
}

"$@"
