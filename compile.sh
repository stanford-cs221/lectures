#!/bin/bash
# Build one or more lecture traces, e.g.: ./compile.sh welcome search.py mdp
# Uses the local edtrace clone in editable mode so hot changes there are picked up.
if [ $# -eq 0 ]; then
  echo "Usage: $0 <lecture> [<lecture> ...]" >&2
  exit 1
fi
modules=()
for f in "$@"; do
  modules+=("${f%.py}")
done
# The editable edtrace depends on torch, which would otherwise be resolved on its own to the latest CUDA build
# (several GB of libraries).  So ask for the same CPU-only torch as in pyproject.toml.
overlay=(--with-editable edtrace/backend --with "torch>=2.9.0,<2.10" --index https://download.pytorch.org/whl/cpu)
# Run offline (from uv's cache) if everything is cached, so that no internet access is needed; otherwise go online.
offline=--offline
if ! uv run --offline "${overlay[@]}" python -c "" 2>/dev/null; then
  echo "Not everything is cached; using network access..." >&2
  offline=
fi
uv run $offline "${overlay[@]}" python -m edtrace.execute -m "${modules[@]}"
