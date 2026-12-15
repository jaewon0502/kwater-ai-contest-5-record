"""실험 A: frozen vision-encoder embeddings + per-code linear probe over the 8 major codes. Dev-only (not shipped).

    .venv/bin/python -m kw.expa.embed run --encoder <name> --source val     # step 1, one encoder at a time
    .venv/bin/python -m kw.expa.run                                          # step 2, everything from the cache
    .venv/bin/python -m kw.expa.report                                       # step 3, markdown tables
"""
