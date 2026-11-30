"""Cirugía determinista del grafo ONNX de los modelos PP-OCR (PP-LCNetV3).

Cada activación de PP-LCNetV3 va envuelta en dos «bloques afines aprendibles»
escalares (``a*x+b``) y cada convolución suma un sesgo por canal. ONNX Runtime no
los funde: cada ``Mul``/``Add`` suelto es una pasada completa por memoria y, en
NCHWc, cada uno rompe la cadena con un par ReorderOutput/ReorderInput. Aquí se
pliegan en la ``Conv`` vecina cuando el pliegue es exacto en aritmética real:

* ``Conv -> Add(cte) -> Mul(cte) -> Add(cte)``  =>  una sola ``Conv``.
* ``X -> Mul(a) -> Add(b) -> Conv``  =>  ``a`` entra en los pesos; ``b`` entra en el
  sesgo si la conv no rellena con ceros, y si rellena queda ``Add(b/a)`` (con
  relleno de ceros, plegar ``b`` en el sesgo sería inexacto en los bordes).

El único cambio numérico es el redondeo de float32. Se aplica sobre bytes ya
verificados por sha256 (``sesiones.py``) y es determinista (mismo ONNX, mismos
bytes), así que su resultado puede cachearse con manifiesto.
"""
from __future__ import annotations

import importlib.util

import numpy as np

_DOMINIOS = ("", "ai.onnx")


def _quitar_identidades(nodos, salidas) -> list:
    alias: dict[str, str] = {}
    quedan = []
    for n in nodos:
        if n.op_type == "Identity" and n.output[0] not in salidas and n.domain in _DOMINIOS:
            alias[n.output[0]] = n.input[0]
        else:
            quedan.append(n)
    for n in quedan:
        for k, i in enumerate(n.input):
            pasos = 0
            while i in alias:
                i = alias[i]
                pasos += 1
                if pasos > len(alias):
                    raise ValueError("ciclo de Identity en el grafo")
            n.input[k] = i
    return quedan


def _consumidores(nodos) -> dict[str, list]:
    m: dict[str, list] = {}
    for n in nodos:
        for i in n.input:
            m.setdefault(i, []).append(n)
    return m


def _vector(ini, nombre, canales):
    """Constante broadcastable a (1,C,1,1) como vector (C,) float64, o None."""
    v = ini.get(nombre)
    if v is None:
        return None
    if v.size == 1:
        return np.full(canales, float(v.ravel()[0]), dtype=np.float64)
    if v.shape == (1, canales, 1, 1):
        return v.reshape(canales).astype(np.float64)
    return None


def _escalar(ini, nombre):
    v = ini.get(nombre)
    if v is None or v.size != 1:
        return None
    return float(v.ravel()[0])


def _sin_relleno(conv) -> bool:
    a = {x.name: x for x in conv.attribute}
    if "pads" in a and any(a["pads"].ints):
        return False
    if "auto_pad" in a and a["auto_pad"].s not in (b"NOTSET", b"VALID", b""):
        return False
    return True


def constantes_a_iniciales(modelo: "onnx.ModelProto") -> int:
    """Nodos ``Constant`` (tensor ``value``) -> inicializadores, para que el pliegue los vea.

    Los rec multilingues (ch, arabic, cyrillic...) exportan asi sus constantes. Equivale al
    plegado de constantes de ORT; no cambia ningun valor."""
    from onnx import numpy_helper

    g = modelo.graph
    quedan, n_cambios = [], 0
    for n in g.node:
        if n.op_type == "Constant" and n.domain in _DOMINIOS and len(n.attribute) == 1                 and n.attribute[0].name == "value" and n.attribute[0].HasField("t"):
            t = n.attribute[0].t
            nuevo = numpy_helper.from_array(numpy_helper.to_array(t), n.output[0])
            g.initializer.append(nuevo)
            n_cambios += 1
        else:
            quedan.append(n)
    if n_cambios:
        del g.node[:]
        g.node.extend(quedan)
    return n_cambios


def reshapes_constantes(modelo: "onnx.ModelProto") -> int:
    """``Reshape(inicializador, forma constante)`` -> inicializador (el sesgo de conv de Paddle2ONNX).

    Los rec multilingues guardan el sesgo de cada conv como ``Reshape(b, [1,C,1,1])`` + ``Add``; ya
    como inicializador, el pliegue lo reconoce."""
    from onnx import numpy_helper

    g = modelo.graph
    ini = {i.name: i for i in g.initializer}
    salidas = {o.name for o in g.output}
    nodos = _quitar_identidades(list(g.node), salidas)
    quedan, n_cambios = [], 0
    for n in nodos:
        if (n.op_type == "Reshape" and n.domain in _DOMINIOS and len(n.input) == 2
                and n.input[0] in ini and n.input[1] in ini and n.output[0] not in salidas
                and not any(a.name == "allowzero" and a.i for a in n.attribute)):
            forma = [int(v) for v in numpy_helper.to_array(ini[n.input[1]]).ravel()]
            a = numpy_helper.to_array(ini[n.input[0]])
            if all(v != 0 for v in forma) and forma.count(-1) <= 1:
                g.initializer.append(numpy_helper.from_array(a.reshape(forma), n.output[0]))
                ini[n.output[0]] = g.initializer[-1]
                n_cambios += 1
                continue
        quedan.append(n)
    del g.node[:]
    g.node.extend(quedan)
    return n_cambios


def plegar_afines(modelo: "onnx.ModelProto", *, pre: bool = True, post: bool = True,
                  add_como_conv: bool = True, add_modo: str | None = None) -> dict:
    """Aplica el pliegue en sitio sobre ``modelo``; devuelve contadores."""
    from onnx import helper, numpy_helper

    # add_modo: "conv" (Conv dw 1x1), "add" (Add escalar), "bn" (BatchNormalization de identidad + sesgo),
    # "inexacto" (pliega el sesgo aun con relleno: solo para medir la cota de velocidad)
    add_modo = add_modo or ("conv" if add_como_conv else "add")
    g = modelo.graph
    salidas = {o.name for o in g.output}
    nodos = _quitar_identidades(list(g.node), salidas)
    ini = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    nuevos: dict[str, np.ndarray] = {}
    stats = {"pre": 0, "post_exacto": 0, "post_add": 0}
    borrar: set[int] = set()

    def unico(cons, nombre):
        c = cons.get(nombre, [])
        return c[0] if len(c) == 1 and nombre not in salidas else None

    def poner(prefijo, arr):
        nombre = f"{prefijo}__plegado{len(nuevos)}"
        with np.errstate(all="ignore"):
            arr = arr.astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("el pliegue desbordaria float32")
        nuevos[nombre] = arr
        ini[nombre] = nuevos[nombre]
        return nombre

    # ---- fase 1: afines DESPUES de la conv -------------------------------------
    cons = _consumidores(nodos)
    for conv in nodos if pre else ():
        if conv.op_type != "Conv" or conv.domain not in _DOMINIOS or conv.input[1] not in ini:
            continue
        if len(conv.input) > 2 and conv.input[2] not in ini:
            continue
        w = ini[conv.input[1]].astype(np.float64)
        cout = w.shape[0]
        b = (ini[conv.input[2]].astype(np.float64) if len(conv.input) > 2 else np.zeros(cout))
        salida, hecho = conv.output[0], 0
        while True:
            n = unico(cons, salida)
            if n is None or n.op_type not in ("Add", "Mul") or n.domain not in _DOMINIOS:
                break
            otro = n.input[1] if n.input[0] == salida else n.input[0]
            c = _vector(ini, otro, cout)
            if c is None or n.input[0] == n.input[1]:
                break
            if n.op_type == "Mul":
                w = w * c.reshape(-1, *([1] * (w.ndim - 1)))
                b = b * c
            else:
                b = b + c
            borrar.add(id(n))
            salida = n.output[0]
            hecho += 1
        if hecho:
            entrada = conv.input[0]
            del conv.input[:]
            conv.input.extend([entrada, poner("w", w), poner("b", b)])
            conv.output[0] = salida
            stats["pre"] += hecho
    nodos = [n for n in nodos if id(n) not in borrar]
    borrar.clear()

    # ---- fase 2: afines ANTES de la conv ---------------------------------------
    cons = _consumidores(nodos)
    for mul in nodos if post else ():
        if mul.op_type != "Mul" or mul.domain not in _DOMINIOS or id(mul) in borrar:
            continue
        a, x = None, None
        for k in (0, 1):
            a = _escalar(ini, mul.input[k])
            if a is not None:
                x = mul.input[1 - k]
                break
        if not a or x in ini:
            continue
        add = unico(cons, mul.output[0])
        if add is None or add.op_type != "Add" or add.domain not in _DOMINIOS or id(add) in borrar:
            continue
        otro = add.input[1] if add.input[0] == mul.output[0] else add.input[0]
        bb = _escalar(ini, otro)
        if bb is None:
            continue
        t = add.output[0]
        if t in salidas:
            continue
        convs = cons.get(t, [])
        if not convs or any(
                c.op_type != "Conv" or c.domain not in _DOMINIOS or c.input[0] != t
                or c.input[1] not in ini or (len(c.input) > 2 and c.input[2] not in ini)
                for c in convs):
            continue
        exacto = add_modo == "inexacto" or all(_sin_relleno(c) for c in convs)
        for c in convs:
            w = ini[c.input[1]].astype(np.float64)
            b = (ini[c.input[2]].astype(np.float64) if len(c.input) > 2 else np.zeros(w.shape[0]))
            if exacto:
                b = b + bb * w.sum(axis=tuple(range(1, w.ndim)))
            entrada = x if exacto else t
            w = w * a
            del c.input[:]
            c.input.extend([entrada, poner("w", w), poner("b", b)])
        borrar.add(id(mul))
        if exacto:
            borrar.add(id(add))
            stats["post_exacto"] += 1
        else:
            if add_modo == "bn":
                canales = ini[convs[0].input[1]].shape[1] * int(next((at.i for at in convs[0].attribute if at.name == "group"), 1))
                add.op_type = "BatchNormalization"
                add.ClearField("attribute")
                add.attribute.extend([helper.make_attribute("epsilon", 0.0)])
                add.input[:] = [x, poner("w", np.ones(canales)), poner("b", np.full(canales, bb / a)),
                                poner("m", np.zeros(canales)), poner("v", np.ones(canales))]
            elif add_modo == "conv":
                # Add escalar no tiene variante NCHWc (rompe la cadena con 2 reordenamientos);
                # una Conv depthwise 1x1 de peso 1 y sesgo b/a sí, y da lo mismo.
                w0 = ini[convs[0].input[1]]
                canales = w0.shape[1] * int(next((at.i for at in convs[0].attribute if at.name == "group"), 1))
                add.op_type = "Conv"
                add.ClearField("attribute")
                add.attribute.extend([helper.make_attribute("group", canales),
                                      helper.make_attribute("kernel_shape", [1, 1])])
                add.input[:] = [x, poner("w", np.ones((canales, 1, 1, 1))),
                                poner("b", np.full(canales, bb / a))]
            else:
                add.input[:] = [x, poner("c", np.array([bb / a]))]
            stats["post_add"] += 1
    nodos = [n for n in nodos if id(n) not in borrar]

    usados = {i for n in nodos for i in n.input} | salidas
    conservar = [i for i in g.initializer if i.name in usados and i.name not in nuevos]
    del g.initializer[:]
    g.initializer.extend(conservar)
    for nombre, arr in nuevos.items():
        if nombre in usados:
            g.initializer.append(numpy_helper.from_array(arr, nombre))
    del g.node[:]
    g.node.extend(nodos)
    del g.value_info[:]
    return stats


def _ct_2x2(n, ini) -> bool:
    """ConvTranspose sin solape (kernel 2, paso 2, sin relleno, grupo 1) con pesos constantes."""
    if n.op_type != "ConvTranspose" or n.domain not in _DOMINIOS or n.input[1] not in ini:
        return False
    if len(n.input) > 2 and n.input[2] not in ini:
        return False
    a = {x.name: x for x in n.attribute}

    def ints(k, defecto):
        return list(a[k].ints) if k in a else defecto
    return (ints("kernel_shape", [2, 2]) == [2, 2] and ints("strides", [1, 1]) == [2, 2]
            and not any(ints("pads", [0] * 4)) and ints("dilations", [1, 1]) == [1, 1]
            and (a["group"].i if "group" in a else 1) == 1
            and not ({"output_padding", "output_shape", "auto_pad"} & set(a))
            and ini[n.input[1]].shape[2:] == (2, 2))


def convtranspose_a_conv(modelo: "onnx.ModelProto", *, cadena: bool = True) -> dict:
    """``ConvTranspose`` k=2 s=2 (cabeza del det) -> ``Conv`` 1x1 + ``DepthToSpace``.

    Sin solape, cada pixel de entrada escribe un bloque 2x2 propio: es una conv 1x1 con 4*Cout canales
    (orden DCR) y un DepthToSpace. En la cabeza ``CT -> [Add sesgo] -> [Relu] -> CT -> [Add sesgo] ->
    [Sigmoid]`` el segundo CT es puntual, conmuta con el DepthToSpace y se aplica en resolucion baja
    (conv por grupos); el mapa solo se reordena al final (dos DepthToSpace). Exacto salvo el redondeo
    de float32."""
    from onnx import helper, numpy_helper

    g = modelo.graph
    ini = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    salidas = {o.name for o in g.output}
    nodos = _quitar_identidades(list(g.node), salidas)
    cons = _consumidores(nodos)
    nuevos: dict[str, np.ndarray] = {}
    stats = {"ct": 0, "cadena": 0}

    def poner(prefijo, arr):
        nombre = f"{prefijo}__ct{len(nuevos)}"
        nuevos[nombre] = np.asarray(arr, dtype=np.float32)
        ini[nombre] = nuevos[nombre]
        return nombre

    def unico(nombre):
        c = cons.get(nombre, [])
        return c[0] if len(c) == 1 and nombre not in salidas else None

    def con_sesgo(n):
        """(sesgo acumulado, Add absorbido o None, tensor de salida) de ``n`` y su Add de sesgo."""
        cout = ini[n.input[1]].shape[1]
        b = ini[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(cout)
        sig = unico(n.output[0])
        if sig is not None and sig.op_type == "Add" and sig.domain in _DOMINIOS and sig.input[0] != sig.input[1]:
            otro = sig.input[1] if sig.input[0] == n.output[0] else sig.input[0]
            c = _vector(ini, otro, cout)
            if c is not None:
                return b + c, sig, sig.output[0]
        return b, None, n.output[0]

    def de_tipo(nombre, op):
        n = unico(nombre)
        return n if n is not None and n.op_type == op and n.domain in _DOMINIOS else None

    sustituye: dict[int, list] = {}
    borrar: set[int] = set()
    for ct in nodos:
        if id(ct) in borrar or not _ct_2x2(ct, ini):
            continue
        w = ini[ct.input[1]].astype(np.float64)               # (Cin, Cout, 2, 2)
        cin, cout = w.shape[:2]
        b1, add1, sal1 = con_sesgo(ct)
        relu = de_tipo(sal1, "Relu")
        ct2 = None
        if cadena and relu is not None:
            c2 = unico(relu.output[0])
            if c2 is not None and _ct_2x2(c2, ini) and c2.input[0] == relu.output[0]                     and ini[c2.input[1]].shape[0] == cout:
                ct2 = c2
        wc = w.transpose(2, 3, 1, 0).reshape(4 * cout, cin, 1, 1)
        conv = helper.make_node("Conv", [ct.input[0], poner("w", wc), poner("b", np.tile(b1, 4))],
                                [ct.output[0] + "__c1"], kernel_shape=[1, 1])
        borrar.add(id(ct))
        if add1 is not None:
            borrar.add(id(add1))
        if ct2 is None:
            sustituye[id(ct)] = [conv, helper.make_node("DepthToSpace", [conv.output[0]], [sal1],
                                                        blocksize=2, mode="DCR")]
            stats["ct"] += 1
            continue
        w2 = ini[ct2.input[1]].astype(np.float64)             # (Cout, Cout2, 2, 2)
        cout2 = w2.shape[1]
        b2, add2, sal2 = con_sesgo(ct2)
        sig = de_tipo(sal2, "Sigmoid")
        w2c = np.tile(w2.transpose(2, 3, 1, 0).reshape(4 * cout2, cout, 1, 1), (4, 1, 1, 1))
        conv2 = helper.make_node("Conv", [relu.output[0], poner("w", w2c), poner("b", np.tile(b2, 16))],
                                 [ct2.output[0] + "__c2"], kernel_shape=[1, 1], group=4)
        lista = [conv, helper.make_node("Relu", [conv.output[0]], [relu.output[0]]), conv2]
        ultimo = conv2.output[0]
        if sig is not None:
            lista.append(helper.make_node("Sigmoid", [ultimo], [sig.output[0] + "__s"]))
            ultimo = sig.output[0] + "__s"
            final = sig.output[0]
            borrar.add(id(sig))
        else:
            final = sal2
        lista.append(helper.make_node("DepthToSpace", [ultimo], [final + "__d"], blocksize=2, mode="DCR"))
        lista.append(helper.make_node("DepthToSpace", [final + "__d"], [final], blocksize=2, mode="DCR"))
        sustituye[id(ct)] = lista
        borrar.update([id(relu), id(ct2)])
        if add2 is not None:
            borrar.add(id(add2))
        stats["cadena"] += 1

    if not sustituye:
        return stats
    salida = []
    for n in nodos:
        if id(n) in sustituye:
            salida.extend(sustituye[id(n)])
        elif id(n) not in borrar:
            salida.append(n)
    usados = {i for n in salida for i in n.input} | salidas
    conservar = [i for i in g.initializer if i.name in usados]
    del g.initializer[:]
    g.initializer.extend(conservar)
    for nombre, arr in nuevos.items():
        g.initializer.append(numpy_helper.from_array(arr, nombre))
    del g.node[:]
    g.node.extend(salida)
    del g.value_info[:]
    return stats


def reducemean_a_gap(modelo: "onnx.ModelProto") -> int:
    """``ReduceMean(axes=[2,3], keepdims=1)`` -> ``GlobalAveragePool`` (misma media espacial).

    GlobalAveragePool sí tiene variante NCHWc en ORT; ReduceMean no, y obliga a un par
    ReorderOutput/ReorderInput en cada bloque de atención por canal (SE).
    """
    n_cambios = 0
    for n in modelo.graph.node:
        if n.op_type != "ReduceMean" or n.domain not in _DOMINIOS or len(n.input) != 1:
            continue
        a = {x.name: x for x in n.attribute}
        if list(a["axes"].ints if "axes" in a else []) != [2, 3]:
            continue
        if "keepdims" in a and a["keepdims"].i != 1:
            continue
        n.op_type = "GlobalAveragePool"
        n.ClearField("attribute")
        n_cambios += 1
    return n_cambios


_OPS_MASCARA = {"Cast", "Mul", "Add", "Where", "Shape", "Slice", "Concat", "Reshape", "Expand"}


def mascara_a_cajas(modelo: "onnx.ModelProto") -> dict:
    """PP-DocLayoutV3: la «caja de la máscara» del grafo se reduce a un ``ReduceMax`` sobre los logits.

    La red exporta, tras la cabeza de máscaras ``[1,300,200,200]``, un bloque de posproceso de Paddle que
    multiplica la máscara binaria por una rejilla de coordenadas (inicializador 200x200, constante por filas o
    por columnas) y reduce con ``ReduceMax`` / ``Where``+``ReduceMin`` sobre las 12 M de posiciones: ~20
    pasadas por 48 MB (38 % de la red). Como la rejilla solo varía en un eje, basta saber qué columnas (o
    filas) tienen algún logit positivo: ``hay = max(logits, eje) > 0`` y las cinco reducciones se hacen sobre
    vectores de 200. Exacto (mismos valores float).

    Además descarta la tercera salida (las máscaras, que nadie lee) y el cono de nodos que solo la
    alimenta. Solo actúa si el cono tiene EXACTAMENTE la forma descrita (cinco reducciones, operadores
    permitidos, nada se fuga); si no, deja el modelo intacto. ``{"v3": 0}`` si no aplica."""
    from onnx import TensorProto, helper, numpy_helper

    g = modelo.graph
    if len(g.output) < 3:
        return {"v3": 0}
    salidas = {o.name for o in g.output}
    nodos = _quitar_identidades(list(g.node), salidas)
    cons = _consumidores(nodos)
    ini = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    productor = {o: n for n in nodos for o in n.output}
    candidatos = [n for n in nodos if n.op_type == "Greater" and len(n.input) == 2 and n.input[1] in ini
                  and ini[n.input[1]].size == 1 and float(ini[n.input[1]].ravel()[0]) == 0.0
                  and n.input[0] in productor and productor[n.input[0]].op_type == "Reshape"]
    for gt in candidatos:
        cono: dict[str, object] = {}
        terminales = []
        pila = [gt]
        ok = True
        while pila and ok:
            n = pila.pop()
            if id(n) in cono:
                continue
            cono[id(n)] = n
            if n.op_type in ("ReduceMax", "ReduceMin"):
                terminales.append(n)
                continue
            if n is not gt and n.op_type not in _OPS_MASCARA:
                ok = False
                break
            for o in n.output:
                if o in salidas:
                    ok = False
                for c in cons.get(o, []):
                    pila.append(c)
        if not ok or len(terminales) != 5:
            continue
        # Expand/Shape del cono nacen de nodos del cono; las constantes y escalares vienen de fuera.
        cono_o = {o for n in cono.values() for o in n.output}
        for n in cono.values():
            if n in terminales:
                continue
            if any(id(c) not in cono for o in n.output for c in cons.get(o, [])):
                ok = False
        if not ok:
            continue
        logits = gt.input[0]
        hay_nodo = [t for t in terminales if t.op_type == "ReduceMax" and
                    [list(a.ints) for a in t.attribute if a.name == "axes"] == [[2, 3]]]
        if len(hay_nodo) != 1:
            continue
        # tipo de la salida «hay»: el Cast que la alimenta
        cast_hay = productor.get(hay_nodo[0].input[0])
        if cast_hay is None or cast_hay.op_type != "Cast":
            continue
        tipo_hay = next((a.i for a in cast_hay.attribute if a.name == "to"), TensorProto.FLOAT)
        otros = [t for t in terminales if t is not hay_nodo[0]]
        plan = []
        for t in otros:
            # escalar = entrada de un Mul del cono que NO es del cono
            subida, vistos, esc, uno_e8 = [t], set(), None, None
            while subida:
                n = subida.pop()
                if id(n) in vistos or id(n) not in cono:
                    continue
                vistos.add(id(n))
                if n.op_type == "Mul":
                    fuera = [i for i in n.input if i not in cono_o]
                    if len(fuera) == 1:
                        esc = fuera[0]
                if n.op_type == "Add":
                    cte = [i for i in n.input if i in ini and ini[i].size == 1 and float(ini[i].ravel()[0]) > 1e7]
                    if cte:
                        uno_e8 = cte[0]
                for i in n.input:
                    if i in productor:
                        subida.append(productor[i])
            if esc is None or (t.op_type == "ReduceMin" and uno_e8 is None):
                ok = False
                break
            plan.append((t, esc, uno_e8))
        if not ok or sum(1 for p in plan if p[0].op_type == "ReduceMax") != 2 or sum(1 for p in plan if p[0].op_type == "ReduceMin") != 2:
            continue
        # orientación de cada rejilla de coordenadas (inicializador (H, W) constante por filas o por columnas)
        orient = {}
        for t, esc, uno_e8 in plan:
            rej = ini.get(esc)
            if rej is None or rej.ndim != 2 or rej.size == 0 or float(rej.min()) < 0 or rej.dtype != np.float32:
                ok = False
                break
            if np.all(rej == rej[0:1, :]):
                orient[esc] = ("x", rej[0, :].copy())
            elif np.all(rej == rej[:, 0:1]):
                orient[esc] = ("y", rej[:, 0].copy())
            else:
                ok = False
                break
        if not ok:
            continue
        # --- reescritura ---
        pref = "v3mask"
        nuevos = []
        hay_b = {}                       # eje -> «alguna posición positiva» por columna/fila, bool
        for eje, ax in (("x", 2), ("y", 3)):
            if not any(o[0] == eje for o in orient.values()):
                continue
            mx, cero = f"{pref}_{eje}max", f"{pref}_cero"
            nuevos.append(helper.make_node("ReduceMax", [logits], [mx], name=f"{pref}_Red{eje}", axes=[ax], keepdims=0))
            if cero not in {i.name for i in g.initializer}:
                g.initializer.append(numpy_helper.from_array(np.zeros((), np.float32), cero))
            hay_b[eje] = f"{pref}_{eje}hay"
            nuevos.append(helper.make_node("Greater", [mx, cero], [hay_b[eje]], name=f"{pref}_Gt{eje}"))
        hay_f = {}
        for k, (t, esc, uno_e8) in enumerate(plan):
            eje, vec = orient[esc]
            vn = f"{pref}_vec{k}"
            g.initializer.append(numpy_helper.from_array(vec, vn))
            if eje not in hay_f:
                hay_f[eje] = f"{pref}_{eje}hayf"
                nuevos.append(helper.make_node("Cast", [hay_b[eje]], [hay_f[eje]], name=f"{pref}_Cast{eje}", to=TensorProto.FLOAT))
            if t.op_type == "ReduceMax":
                pm = f"{pref}_prod{k}"
                nuevos.append(helper.make_node("Mul", [vn, hay_f[eje]], [pm], name=f"{pref}_Mul{k}"))
                nuevos.append(helper.make_node("ReduceMax", [pm], [t.output[0]], name=f"{pref}_RMax{k}", axes=[-1], keepdims=0))
            else:
                wh = f"{pref}_wh{k}"
                nuevos.append(helper.make_node("Where", [hay_b[eje], vn, uno_e8], [wh], name=f"{pref}_Where{k}"))
                nuevos.append(helper.make_node("ReduceMin", [wh], [t.output[0]], name=f"{pref}_RMin{k}", axes=[-1], keepdims=0))
        # «hay máscara»: alguna columna positiva
        eje0 = next(iter(hay_f))
        hm = f"{pref}_hayfm"
        nuevos.append(helper.make_node("ReduceMax", [hay_f[eje0]], [hm], name=f"{pref}_Redhay", axes=[-1], keepdims=0))
        nuevos.append(helper.make_node("Cast", [hm], [hay_nodo[0].output[0]], name=f"{pref}_Casthay", to=tipo_hay))
        quedan = [n for n in nodos if id(n) not in cono]
        # la tercera salida y su cono exclusivo
        n_quitados = _quitar_salida(g, quedan + nuevos, 2)
        return {"v3": 1, "v3_nodos_cono": len(cono), "v3_nodos_salida": n_quitados}
    return {"v3": 0}


def _quitar_salida(g, nodos, indice: int) -> int:
    """Quita la salida ``indice`` del grafo y los nodos que ya no alimentan ninguna otra. Reemplaza
    ``g.node`` por ``nodos`` podado; devuelve cuántos nodos cayeron por la poda."""
    del g.output[indice]
    productor = {o: n for n in nodos for o in n.output}
    vivos: set[str] = set()
    pila = [o.name for o in g.output]
    while pila:
        t = pila.pop()
        n = productor.get(t)
        if n is None or id(n) in vivos:
            continue
        vivos.add(id(n))
        pila.extend(n.input)
    quedan = [n for n in nodos if id(n) in vivos]
    del g.node[:]
    g.node.extend(quedan)
    usados = {i for n in quedan for i in n.input}
    sobran = [k for k, i in enumerate(g.initializer) if i.name not in usados]
    for k in reversed(sobran):
        del g.initializer[k]
    return len(nodos) - len(quedan)


VAR_GRAFO = "LEGERE_GRAFO"
VERSION_GRAFO = 4   # sube si cambia CUALQUIER transformación: invalida los grafos cacheados


def activo() -> bool:
    """``LEGERE_GRAFO``: ausente o ``1`` = transformar; ``0`` = usar el ONNX tal cual.

    Una errata no lo desactiva (queda activo)."""
    import os
    return os.environ.get(VAR_GRAFO, "").strip() != "0"


VAR_CT = "LEGERE_GRAFO_CT"


def ct_activo() -> bool:
    """``LEGERE_GRAFO_CT=0`` deja los ConvTranspose del det sin reescribir."""
    import os
    return os.environ.get(VAR_CT, "").strip() != "0"


VAR_V3 = "LEGERE_GRAFO_V3"


def v3_activo() -> bool:
    """``LEGERE_GRAFO_V3=0`` deja PP-DocLayoutV3 sin la reducción del bloque de máscaras."""
    import os
    return os.environ.get(VAR_V3, "").strip() != "0"


def disponible() -> bool:
    return importlib.util.find_spec("onnx") is not None


def sufijo_cache() -> str:
    """Marca para la clave/manifiesto del caché de grafos optimizados ('' si no se transforma)."""
    return f"+grafo{VERSION_GRAFO}{'' if ct_activo() else 'sct'}{'' if v3_activo() else 'sv3'}" if activo() and disponible() else ""


def transformar_bytes(datos: bytes) -> tuple[bytes, dict]:
    """Aplica el pliegue de afines a un ONNX YA verificado por sha256.

    Determinista. Ante cualquier fallo devuelve los bytes originales (es una optimización,
    no un requisito)."""
    try:
        import onnx

        modelo = onnx.load_from_string(datos)
        if any(i.domain not in _DOMINIOS for i in modelo.opset_import):
            return datos, {}
        constantes_a_iniciales(modelo)
        reshapes_constantes(modelo)
        stats = plegar_afines(modelo)
        # reducemean_a_gap(modelo) NO se aplica: en el det v6 tiny gana <= 11 % en el minimo y se
        # pierde en el ruido (benchmark/velocidad/RESULTADOS-grafo-oct20.md); queda disponible.
        if ct_activo():
            stats.update(convtranspose_a_conv(modelo))
        if v3_activo():
            stats.update(mascara_a_cajas(modelo))
        if not (stats["post_exacto"] or stats["post_add"] or stats.get("ct") or stats.get("cadena") or stats.get("v3")):
            # sin el patron de afines de PP-LCNetV3 (solo sesgos que ORT ya funde): se deja intacto
            return datos, stats
        return modelo.SerializeToString(deterministic=True), stats
    except Exception:
        return datos, {}
