#!/bin/bash

# Add /app and /app/cases/ice_prediction to PYTHONPATH
export PYTHONPATH="$PYTHONPATH:/app:/app/cases/mnist"

# Run the Python script
python /app/cases/ice_prediction/ice_prediction.py

