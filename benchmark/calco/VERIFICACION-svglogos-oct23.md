# Verificación independiente: SVG calco con alisado por escala y color neutro (23-oct-2026)

Scripts propios en carpeta temporal (no versionados: leen corpus real).
Todo lo medido con `legereocr/` sin cambios; "antes" = `grandes=False, neutro=False` (reproduce el comportamiento previo).

## Veredicto por pieza

| Pieza | Veredicto |
|---|---|
| Alisado por escala | SE SOSTIENE |
| Color neutro por defecto | NO SE SOSTIENE (pierde color real) |
| Prueba de seguridad aflojada (+12 000 B) | NO: el aflojamiento no hacía falta |

## 1. Alisado (banco propio, 32 formas x 3 niveles de degradación = 96 casos, verdad a 8x; 10 familias tipográficas distintas de las del autor)
- IoU +0.0137 [0.0117, 0.0158]; distancia media de contorno -0.090 px [-0.104, -0.077]; Hausdorff 99 -0.05 (ns); curvas -54 %.
- Empeora levemente solo en degradación suave con puntas finas (engranaje: dist +0.07 px; "Wy3": IoU -0.007): puntas romas.
- Letra chica (6 fuentes serif/sans, regular y negrita, 8/9/10/12/14 pt a 150 dpi, 90 corridas): contornos IDÉNTICOS bit a bit
  (90/90), 0 formas grandes; 18 pt: 17/18 idénticas. De 20 a 40 pt (ya "grandes") los huecos perdidos son iguales a antes
  (e, a, o conservan su contraforma); IoU +0.0001..+0.006; huecos de más +1/+2 a 30-40 pt (ruido).

## 2. Color neutro: tinta de color real que pasa a gris
Detección propia (saturación >= 0.30 tras balancear el papel, >= 50 % de los píxeles del componente), comparando el color que el
calco asigna con y sin neutro. Conteos (componentes de color real que pasan a gris / componentes de color real):
- Corpus real, 72 págs con color (máx. 12 por PDF, 20 PDF): 51 de 1219 (4.2 %); 11 de 72 páginas (15 %) pierden algo.
- DocLayNet, 100 págs con color: 52 de 1477 (3.5 %), 11 imágenes. Fotos: SmartDoc (10) 555 de 664; CORD (24) 183 de 370;
  WildReceipt (24) 41 de 125. En fotos mucho es superficie de fondo y sombras, no tinta: ver 5 peores.
- Corpus real, a la vista (20 peores): escudo verde oscuro de una institución (3 recortes), membretes en azul petróleo y azul
  marino ("MARMA", "ABIL", "SOC"), figura ilustrada en azul marino, texto verde y violeta-índigo sobre fondo de seguridad: TODO
  pasa a gris. Es color de marca que desaparece (formato falso por omisión). Causa: tinta oscura de croma 25-48 (azul marino,
  verde oscuro, petróleo) queda bajo el umbral 40 y p90 < 60.
- Barrido de umbral (sobre 29 164 componentes): ninguno separa limpio; bajar `UMBRAL` a ~20 protege los colores oscuros sin
  perder el negro con tinte cálido (mediana de croma del texto neutro 3.5, p90 20.6). Propuesta: UMBRAL 20 y p90 45, medir
  de nuevo con paneles.

## 3. Prueba de seguridad
- Con el aserto ORIGINAL (`< 20000 + 3*1000`) la prueba pasa en esta versión (3 pasan, 20 746 B vs 23 000). Grandes/neutro
  encendidos o apagados dan los mismos bytes en ese banco: el aflojamiento a +12 000 B no estaba justificado. Reponerlo.
- El exceso queda acotado por UN contorno (el que cruza el tope). Peor caso construido (8 MPx de ruido correlacionado, un
  cluster gigante): contorno mayor 1.07 MB, igual antes y después; con tope de documento 200 KB se pasa 871 KB; serpiente
  gruesa (un solo contorno de página entera): 44 KB (antes 72 KB). El alisado nunca agranda el mayor contorno. Cota teórica:
  `max_curvas` (1.5 M) por ~30 B = decenas de MB.
- Corte estricto (no agregar el contorno que no cabe) + marcar `usados = tope` al cortar: conserva "agotado" (páginas
  siguientes saltadas, probado en 3 semillas x 2 tamaños), pero si el primer contorno no cabe la página sale en blanco (790 B
  de 20 000). Es aceptable solo como decisión explícita; no se necesita para pasar la prueba original.

## 4. Tamaño y tiempo (30 imágenes: 8 corpus real, 6 SmartDoc, 6 WildReceipt, 4 CORD, 4 DocLayNet, 2 fotos reales), A/B intercalado, CON CARGA
- Bytes totales 138.7 MB antes, 136.7 MB después (mediana por imagen 0.997). Tiempo total 880 s vs 944 s (mediana +5 %, ruido de
  carga: sd_00 63 vs 104 s con otra corrida encima). Topan los 180 s: 0 antes, 0 después (2 y 2 con el aviso del tope de
  100 000 manchas). No se reproduce el salto 32 -> 47 MB: la foto más grande medida da 32.24 vs 32.24 MB.

## 5. Peores casos con panel (carpeta temporal de paneles, no versionada)
1. Escudo verde oscuro (corpus real): verde -> gris, 3 recortes.
2. Membrete azul petróleo/marino: letras grises.
3. Ticket SmartDoc con texto impreso azul-violeta: pasa a gris (el fondo de madera también).
4. Foto de ticket sobre escritorio rojo: el entorno rojo oscuro aparece con halos gris-negro.
5. Logotipo azul marino de un ticket CORD: gris.
Sin texto tecleado: no hay renglones inventados. Paneles validados (columnas con las mismas coordenadas; mismo BGR).
