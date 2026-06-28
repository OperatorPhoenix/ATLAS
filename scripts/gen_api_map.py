#!/usr/bin/env python3
"""Generate engine/API_MAP.md from engine/exact_atlas.py — DO NOT hand-edit the map.

The map is DERIVED FROM THE CODE (AST), so it cannot rot the way a hand-maintained count does
(the lesson of the stale "63 checks"): each CLI flag -> its handler function -> native/deprecated
status -> (best-effort) self-test check + result doc -> one-line purpose. Re-run after any CLI change:

    python scripts/gen_api_map.py            # writes engine/API_MAP.md
    python scripts/gen_api_map.py --check     # exit 1 if the committed map is stale (for CI)

Heuristics (intentionally simple, and labelled in the output so any slip is visibly a generation
artifact): the handler is the LAST top-level call in a flag's dispatch block to a function defined
in the file; status comes from the in-code `_GATED_CMDS` table (default NATIVE); the self-test check
and result doc are scanned from the handler's docstring ("check NN", "results/<name>.md") and left
blank when not stated there.
"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "engine", "exact_atlas.py")
OUT = os.path.join(ROOT, "engine", "API_MAP.md")


def build():
    src = open(SRC, encoding="utf-8").read()
    tree = ast.parse(src)

    # 1. every function name -> its docstring
    docs = {n.name: (ast.get_docstring(n) or "")
            for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    # 2. the _GATED_CMDS table (flag -> (status, native_replacement, canon_section))
    gated = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_GATED_CMDS" for t in node.targets):
            if isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(k, ast.Constant) and isinstance(v, (ast.Tuple, ast.List)):
                        vals = [e.value for e in v.elts if isinstance(e, ast.Constant)]
                        gated[k.value] = vals

    # 3. the dispatch chain inside `if __name__ == "__main__":`
    main = next((n for n in tree.body if isinstance(n, ast.If)
                 and isinstance(n.test, ast.Compare)
                 and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__"), None)
    if main is None:
        raise SystemExit("could not find the __main__ block in exact_atlas.py")

    def flag_of(test):
        if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.In)
                and isinstance(test.left, ast.Constant) and isinstance(test.left.value, str)
                and test.left.value.startswith("--")):
            return test.left.value
        return None

    def handler_of(body):
        cands = []                                   # (lineno, col, name) of every in-file call in the block
        for n in ast.walk(ast.Module(body=list(body), type_ignores=[])):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in docs:
                cands.append((getattr(n, "lineno", 0), getattr(n, "col_offset", 0), n.func.id))
        return max(cands)[2] if cands else None      # SOURCE-last in-file call = the real handler, not a helper

    rows = []
    for node in ast.walk(main):
        if isinstance(node, ast.If):
            flag = flag_of(node.test)
            if flag:
                rows.append((flag, handler_of(node.body)))

    def first_sentence(doc):
        if not doc:
            return ""
        line = doc.strip().splitlines()[0].strip()
        line = re.sub(r"^--[\w-]+(?:\s+<[^>]+>| \[[^\]]+\])*\s*[:.\-]\s*", "", line)  # drop a leading "--flag <..>: "
        cut = re.split(r"(?<=[.;])\s", line, maxsplit=1)[0]
        return (cut[:160] + "…") if len(cut) > 161 else cut

    def check_of(doc):
        m = re.search(r"\bcheck\s+(\d+)\b", doc, re.I)
        return m.group(1) if m else ""

    def resultdoc_of(doc):
        m = re.search(r"results/[\w./-]+\.md", doc)
        return m.group(0) if m else ""

    out = []
    for flag, fn in rows:
        doc = docs.get(fn, "")
        if flag in gated:
            status = gated[flag][0]
            repl = gated[flag][1] if len(gated[flag]) > 1 else ""
        else:
            status, repl = "NATIVE", ""
        out.append({"flag": flag, "fn": fn or "(inline)", "status": status, "repl": repl,
                    "check": check_of(doc), "doc": resultdoc_of(doc), "purpose": first_sentence(doc)})
    return out


def render(rows):
    order = {"NATIVE": 0, "DEPRECATED-ABLATION": 1, "SHADOW-RETIRED": 2}
    L = []
    L.append("# `exact_atlas.py` — API MAP (generated)")
    L.append("")
    L.append("> **GENERATED — do not hand-edit.** Produced by `scripts/gen_api_map.py` from the AST of")
    L.append("> `engine/exact_atlas.py`, so it cannot rot. Regenerate after any CLI change:")
    L.append("> `python scripts/gen_api_map.py`. For the full per-command detail (data files, runtimes,")
    L.append("> model dependency) see `COMMAND_MATRIX.md`; for the native/deprecated rules see")
    L.append("> `docs/ATLAS_TOOLS.md`. Columns: flag → handler → status → self-test check → result")
    L.append("> doc → purpose. *Handler is the last in-file call in the dispatch block; check/doc are")
    L.append("> scanned from the handler docstring and blank when not stated there.*")
    L.append("")
    for status in sorted(set(r["status"] for r in rows), key=lambda s: order.get(s, 9)):
        group = [r for r in rows if r["status"] == status]
        banner = {"NATIVE": "NATIVE — the acceptable reads",
                  "DEPRECATED-ABLATION": "DEPRECATED-ABLATION — field-legible certificate only (refuse without `--field-legible`)",
                  "SHADOW-RETIRED": "SHADOW-RETIRED — superseded by an exact native read (refuse without `--field-legible`)"}.get(status, status)
        L.append("## %s" % banner)
        L.append("")
        L.append("| flag | handler | self-test check | result doc | native replacement | purpose |")
        L.append("|---|---|---|---|---|---|")
        for r in sorted(group, key=lambda x: x["flag"]):
            L.append("| `%s` | `%s` | %s | %s | %s | %s |" % (
                r["flag"], r["fn"], r["check"] or "—",
                ("`%s`" % r["doc"]) if r["doc"] else "—",
                ("`%s`" % r["repl"]) if r["repl"] else "—",
                r["purpose"] or "—"))
        L.append("")
    L.append("_%d commands mapped._" % len(rows))
    L.append("")
    return "\n".join(L)


def main():
    rows = build()
    text = render(rows)
    if "--check" in sys.argv:
        cur = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if cur.strip() != text.strip():
            print("API_MAP.md is STALE — run: python scripts/gen_api_map.py")
            sys.exit(1)
        print("API_MAP.md is current.")
        return
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote %s (%d commands)" % (os.path.relpath(OUT, ROOT), len(rows)))


if __name__ == "__main__":
    main()
