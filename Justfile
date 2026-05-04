replication: sim_exps proc_sim_exps
    python scripts/plot_evolution.py  # Figure 1 (a)

sim_exps:
    bash scripts/all_sim.sh

proc_sim_exps:
    bash scripts/all_proc.sh

docs:
    quarto render README.qmd
    quarto render docs/quarto/quickstart.qmd --output-dir ../source
    quarto render docs/quarto/aggregation.qmd --output-dir ../source
    quarto render docs/quarto/examples.py --output-dir ../source
    quarto render docs/quarto/theory.qmd --output-dir ../source
    cp README.md docs/source
    sphinx-build -E -b html docs/source docs/build

pypi:
    rm dist/* || true
    uv build
    uv publish -t $(pass pypi-token) \
       --publish-url https://upload.pypi.org/legacy/

testpypi:
    rm dist/* 
    uv build
    uv publish -t $(pass testpypi-token) \
        --publish-url https://test.pypi.org/legacy/
