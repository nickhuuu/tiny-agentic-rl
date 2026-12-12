# ShopSimulator

This directory contains the embedded ShopSimulator environment used for
in-process multi-turn rollouts and deterministic evaluation. The snapshot
includes the compressed product catalog, Environment v2.1, Reward v3, and the
structured `/api/shop_agent` interface.

Do not install or launch this directory manually. From the repository root, run:

```powershell
python -X utf8 run.py prepare-env
```

Generated product JSON, search indexes, virtual environments, and runtime logs
are excluded from version control.
