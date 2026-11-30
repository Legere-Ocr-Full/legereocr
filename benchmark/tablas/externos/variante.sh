#!/bin/sh
# Mide una variante del modulo de tablas en los 4 bancos (primeras 60 de prueba): variante.sh <nombre> [VAR=valor ...]
# Corre bajo con_tope (8 GB). Solo imprime el resumen. Salida en benchmark/validacion/tablas-v2/<nombre>.jsonl
nombre="$1"; shift
env "$@" python -I benchmark/con_tope.py --gb 8 -- .venv/Scripts/python.exe -I -X utf8 \
  benchmark/tablas/externos/medir_externos.py --bancos fintabnet pubtabnet pubtabnet_escaneo tabrecset --particion prueba \
  --modo region --escala auto --perfil maximo --max 60 --salida "benchmark/validacion/tablas-v2/$nombre.jsonl" --etiqueta "$nombre" 2>&1 \
  | grep -a "prueba\|con_tope" | cut -c1-160
