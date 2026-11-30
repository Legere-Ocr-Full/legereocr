# Orientación de página: giros falsos y no girados (20-oct-2026)

Alcance: cuánto pasa, causa, arreglo, medida. Sin hacer: Text ED oficial de OmniDocBench (el arreglo cambia 1 sola página de prueba; ver §4) y re-correr la suite lenta.

## 1. Cuánto pasa (código de la versión medida)

OmniDocBench local (191 páginas inglesas, todas derechas; el JSON no marca páginas rotadas a propósito), decisión de `decidir_orientacion`:

| Categoría | Páginas | Giradas sin deber |
|---|---|---|
| book (matrices, álgebra) | 24 | 2 (270→giro 90, página de matrices y página con figura) |
| academic_literature (tabla girada + texto) | 34 | 1 (giro 270; pierde todo el cuerpo) |
| fórmulas/tablas/exámenes/periódicos/revistas/PPT/notas/otras | 133 | 0 |
| Total | 191 | 3 (1.6 %; 2 en ajuste, 1 en prueba) |

GT 172 derechas, XFUND (250 imágenes) y 47 imágenes de los casos reales: 0 giradas sin deber. Pérdida contraria (banco con 4 giros por página; verdad = giro aplicado):
- GT 172 x 4 giros: 674/688. Fallos: 7 páginas "fuerte" (degradadas) no giradas en 90 y 270 (14 casos).
- OmniDocBench x 4 giros (764): 756/764. Fallos: periódico (90 y 270), nota casi vacía (90, 180, 270; sin líneas, no hay evidencia): 5 de 764 tras el arreglo (8 antes contando las 3 falsas).

## 2. Causa

`verificar_giro_lateral` compara la lectura de la página girada al candidato contra su opuesto (candidato+180), pero NUNCA mira la página tal como está. En las 3 falsas, el clasificador daba p(0°) 0.54-0.64 y p(270°) 0.26-0.37; el candidato (columnas de matrices, tabla vertical) tenía líneas anchas, y entre los dos sentidos de ese eje alguno leía bien, así que se giraba. Rasgo discriminante medido: masa de texto = suma del ancho de cajas alargadas (ratio >= 2) en la orientación candidata dividida por la de la orientación actual (m_c/m_0):
- falsas: 0.025, 0.040 y 0.206 (en la actual hay 5 a 40 veces más texto en línea);
- giros correctos (708 casos): mínimo 1.14 en ajuste (0.46 en prueba), mediana > 5000.
Las 7 páginas degradadas no giradas tienen m_0 = 0 y p(candidato) >= 0.86, pero su lectura (0.07-0.48) queda bajo `PISO_LATERAL` 0.50.

## 3. Arreglo (elegido SOLO en ajuste; `legereocr/motores/giro.py`)

1. Compuerta de masa: giro lateral descartado si m_c/(m_0+1) < 0.3 (peor falsa de ajuste 0.206; mejor verdadera 1.14). Una detección extra a 800 px, solo cuando hay candidato lateral.
2. Rescate: si la verificación da 0 pero p(candidato) >= 0.80, m_c/(m_0+1) >= 20 y la lectura directa supera a la girada por el margen, se acepta el giro aunque la lectura sea floja.
Kill-switch `LEGERE_GIRO_MASA=0` (documentado en `docs/CONFIGURACION.md`). Test: `tests/test_giro_verificado.py::test_compuerta_de_masa_lateral`.

## 4. Medida (antes -> después, pareado por página, acierto de orientación medio sobre 4 giros)

| Banco | n págs | Mejoran / empeoran | Dif. acierto por página, IC95 bootstrap pareado |
|---|---|---|---|
| GT 172 ajuste | 89 | 4 / 0 | +0.0225 [0.0056, 0.0449] (significativo) |
| GT 172 prueba | 83 | 3 / 0 | +0.0181 [0.0000, 0.0422] |
| OmniDocBench ajuste | 62 | 2 / 0 | +0.0081 [0.0000, 0.0202] |
| OmniDocBench prueba | 129 | 1 / 0 | +0.0019 [0.0000, 0.0058] |

Total: 688/688 en GT (antes 674) y 759/764 en OmniDocBench (antes 756); en OmniDocBench derechas 191/191 (antes 188). Ninguna página que se giraba bien deja de girarse (0 empeoran). XFUND (250) y 47 imágenes de los casos reales: 0 giradas, igual que antes. Resto pendiente: periódico (m_c/m_0 = 18.5, justo bajo el umbral de rescate 20; no se ajustó a esa página de prueba) y nota casi vacía.

Efecto en texto: como las decisiones sobre las páginas derechas del GT 172 y XFUND no cambian, CER GT y XFUND son idénticos por construcción (decisión idéntica = salida idéntica). En OmniDocBench prueba solo cambia una página (la de matrices): ED de texto contra los bloques de texto de la verdad, medida cruda propia (no el evaluador oficial): 0.854 -> 0.794 (menos es mejor) y 560 -> 704 caracteres leídos. Con una sola página cambiada el IC pareado de la media de prueba es degenerado.

Costo: una detección a 800 px extra solo en páginas con candidato lateral (en OmniDocBench derecha: 7 de 191). No medido con la máquina quieta.

## Veredicto

Adoptado por defecto (sin pérdidas en ningún banco; IC95 incluye 0 en tres de cuatro particiones por tener muy pocas páginas afectadas, significativo en GT ajuste). Kill-switch `LEGERE_GIRO_MASA=0`.

## Reproducir

```
set LEGERE_MODELOS=<modelos> LEGERE_OMNI_BASE=<omnidocbench> LEGERE_GT_IMAGENES=<benchmark/fase0/corpus/imagenes>
benchmark\con_tope.py --gb 8 -- python -I -X utf8 benchmark\orientacion\medir_compuerta.py gt|omni salida.jsonl
benchmark\con_tope.py --gb 8 -- python -I -X utf8 benchmark\orientacion\medir_omni.py omni|dir RUTA salida.jsonl
LEGERE_GIRO_MASA=0 reproduce el comportamiento anterior.
```
