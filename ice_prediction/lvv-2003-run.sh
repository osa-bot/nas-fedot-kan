#!/bin/bash

source ~/nas-fedot-kan/venv/bin/activate

# Add /app and /app/cases/ice_prediction to PYTHONPATH
export PYTHONPATH="$PYTHONPATH:~/nas-fedot-kan/:~/nas-fedot-kan/cases/mnist"

# Run the Python script
python ~/nas-fedot-kan/cases/ice_prediction/mnist_classification.py


