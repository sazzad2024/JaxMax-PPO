
#!/bin/bash
export CHEX_DISABLE_ASSERTIONS=1
./venv/bin/python -u train_jax.py > train_output.log 2>&1
