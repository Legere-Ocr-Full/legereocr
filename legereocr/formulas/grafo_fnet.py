"""Cirugía determinista del grafo ONNX de FormulaNet (exportado por ``paddle2onnx``).

``dividir`` (H3) es lo que usa ``formulanet.py``. ``optimizar`` (H2, quitar Identity y código muerto) deja el LaTeX
idéntico pero NO acelera (razón ~0.98 con carga; ORT ya las despacha barato): queda solo para reproducir la medida.

H2:

El cuerpo del ``Loop`` corre por token y trae miles de ``Identity`` y nodos muertos de la exportación; ONNX Runtime
no los quita dentro de subgrafos. Aquí, en aritmética exacta (solo se reconectan tensores, ningún valor cambia):

* ``Identity`` fuera: sus consumidores leen la entrada directo (salvo si la salida es salida de su grafo).
* Nodos sin consumidores (código muerto, también dentro de las ramas de los ``If``) fuera.

Determinista (mismo ONNX -> mismos bytes) para fijar el resultado con sha256. Nunca modifica ONNX Runtime.
"""
from __future__ import annotations


def _subgrafos(nodo):
    for a in nodo.attribute:
        if a.HasField("g"):
            yield a.g
        for g in a.graphs:
            yield g


def _todos(grafo):
    yield grafo
    for n in grafo.node:
        for s in _subgrafos(n):
            yield from _todos(s)


def _quitar_identidades(grafo, visibles: dict[str, str]) -> int:
    """Una pasada en orden topológico, con alias por ÁMBITO: los subgrafos reusan nombres de afuera (la entrada del
    cuerpo del ``Loop`` se llama como el tensor que la inicializa), así que un nombre redefinido adentro oculta el alias."""
    definidos = {i.name for i in grafo.input} | {o for n in grafo.node for o in n.output}
    alias = {k: v for k, v in visibles.items() if k not in definidos}
    salidas = {o.name for o in grafo.output}
    quitados = 0
    quedan = []
    for n in grafo.node:
        for k, i in enumerate(n.input):
            if i in alias:
                n.input[k] = alias[i]
        if n.op_type == "Identity" and n.domain in ("", "ai.onnx") and n.output[0] not in salidas and n.input[0]:
            alias[n.output[0]] = n.input[0]
            quitados += 1
            continue
        for sub in _subgrafos(n):
            quitados += _quitar_identidades(sub, dict(alias))
        quedan.append(n)
    del grafo.node[:]
    grafo.node.extend(quedan)
    return quitados


def _usados(grafo, acum: set[str]) -> None:
    for n in grafo.node:
        acum.update(i for i in n.input if i)
        for s in _subgrafos(n):
            _usados(s, acum)
    acum.update(o.name for o in grafo.output)


def _podar(grafo, vivos_fuera: set[str]) -> int:
    """Quita nodos cuyas salidas nadie lee (ni este grafo ni los de abajo ni las salidas)."""
    total = 0
    while True:
        usados: set[str] = set(vivos_fuera)
        _usados(grafo, usados)
        quedan = [n for n in grafo.node if any(o in usados for o in n.output) or not n.output]
        quitados = len(grafo.node) - len(quedan)
        if quitados == 0:
            break
        total += quitados
        del grafo.node[:]
        grafo.node.extend(quedan)
    for n in grafo.node:
        for s in _subgrafos(n):
            usados = set()
            _usados(grafo, usados)
            total += _podar(s, usados)
    return total


def optimizar(modelo) -> dict:
    """Quita ``Identity`` y código muerto de todo el grafo (subgrafos incluidos). Devuelve conteos antes/después."""
    antes = sum(len(g.node) for g in _todos(modelo.graph))
    ident = _quitar_identidades(modelo.graph, {})
    muertos = _podar(modelo.graph, set())
    despues = sum(len(g.node) for g in _todos(modelo.graph))
    return {"nodos_antes": antes, "nodos_despues": despues, "identity": ident, "muertos": muertos}


def _libres(gr) -> list[str]:
    definidos = {i.name for i in gr.input} | {i.name for i in gr.initializer}
    usados: list[str] = []
    for n in gr.node:
        usados += [i for i in n.input if i and i not in definidos]
        for s in _subgrafos(n):
            usados += [i for i in _libres(s) if i not in definidos]
        definidos.update(n.output)
    return list(dict.fromkeys(usados))


def dividir(modelo) -> tuple[bytes, bytes, dict]:
    """H3: saca la generación del ``Loop``. Devuelve (codificador, paso, meta) como bytes ONNX.

    * codificador: todo lo de afuera del ``Loop``; sus salidas son los valores iniciales de las variables que viajan
      entre pasos, la condición inicial y la memoria del codificador.
    * paso: el cuerpo del ``Loop`` como grafo propio (con sus pesos como ``Constant``); entradas (iter, cond,
      variables, memoria) y salidas (cond, variables). Sin formas declaradas (el cuerpo declara rangos que el
      arranque no cumple; el ``Loop`` no los verifica y la sesión suelta sí).
    El llamador repite el paso desde Python (lotes dinámicos: se sueltan las filas que ya emitieron EOS).
    """
    from onnx import TensorProto, helper

    g = modelo.graph
    bucle = g.node[-1]
    if bucle.op_type != "Loop":
        raise ValueError("el último nodo del grafo no es el Loop de generación")
    cuerpo = next(a.g for a in bucle.attribute if a.name == "body")
    produce = {o: n for n in g.node for o in n.output}
    libres = _libres(cuerpo)
    memoria = next(x for x in libres if produce[x].op_type != "Constant")
    pesos = [produce[x] for x in libres if x != memoria]
    if any(n.op_type != "Constant" for n in pesos):
        raise ValueError("el cuerpo del Loop depende de más de una salida no constante")
    ids_pesos = {id(n) for n in pesos}
    tipo = {i.name: i.type.tensor_type.elem_type for i in cuerpo.input}
    ini = list(bucle.input[2:])
    salidas_e = ([helper.make_tensor_value_info(bucle.input[1], TensorProto.BOOL, None)]
                 + [helper.make_tensor_value_info(n, tipo[b.name], None) for n, b in zip(ini, list(cuerpo.input)[2:])]
                 + [helper.make_tensor_value_info(memoria, TensorProto.FLOAT, None)])
    ge = helper.make_graph([n for n in g.node[:-1] if id(n) not in ids_pesos], "codificador", list(g.input), salidas_e)
    ent_p = ([helper.make_tensor_value_info(i.name, i.type.tensor_type.elem_type, None) for i in cuerpo.input]
             + [helper.make_tensor_value_info(memoria, TensorProto.FLOAT, None)])
    sal_p = [helper.make_tensor_value_info(o.name, o.type.tensor_type.elem_type, None) for o in cuerpo.output]
    gp = helper.make_graph(pesos + list(cuerpo.node), "paso", ent_p, sal_p)
    out = []
    for gr in (ge, gp):
        mo = helper.make_model(gr, opset_imports=modelo.opset_import)
        mo.ir_version = modelo.ir_version
        out.append(mo.SerializeToString(deterministic=True))
    ids_idx = next(i for i, o in enumerate(bucle.output) if o == g.output[0].name)
    meta = {"cond0": bucle.input[1], "carried0": ini, "body_in": [i.name for i in cuerpo.input],
            "memoria": memoria, "ids": ids_idx}
    return out[0], out[1], meta
