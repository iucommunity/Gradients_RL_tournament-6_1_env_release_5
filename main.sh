#!/bin/bash
export PYTHONUTF8=1
export TRL_EXPERIMENTAL_SILENCE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

source venv/bin/activate
python -m main "$@"
deactivate