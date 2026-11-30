"""Compara dos JSONL de comparar.py: python benchmark/relectura/diff.py A.jsonl B.jsonl"""
import json, sys


def diff(a, b):
    A = [json.loads(l) for l in open(a, encoding="utf8")]; B = [json.loads(l) for l in open(b, encoding="utf8")]
    assert [x["doc"] for x in A] == [x["doc"] for x in B]
    dist = [x["doc"] for x, y in zip(A, B) if x["huella"] != y["huella"]]
    vol = [x["doc"] for x, y in zip(A, B) if x["volt"] != y["volt"]]
    ra, rb = sum(x["relecturas"] for x in A), sum(x["relecturas"] for x in B)
    pa = sum(x["pasadas"] for x in A)
    ta, tb = sum(x["t_rec"] for x in A), sum(x["t_rec"] for x in B)
    wa, wb = sum(x["t_rel"] for x in A), sum(x["t_rel"] for x in B)
    print(f"docs {len(A)} pasadas {pa} | huellas distintas {len(dist)} | volteadas distintas {len(vol)} (A {sum(x['volt'] for x in A)} B {sum(x['volt'] for x in B)})")
    print(f"relecturas A {ra} ({ra/max(1,pa):.2f}/pág) B {rb} ({rb/max(1,pa):.2f}/pág) | t_rec A {ta:.1f}s B {tb:.1f}s ({100*(ta-tb)/ta:.1f}% menos) | t_relectura A {wa:.2f}s B {wb:.2f}s")
    if dist: print("DIFIEREN:", dist[:10])


diff(sys.argv[1], sys.argv[2])
