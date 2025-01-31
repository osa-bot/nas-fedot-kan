#!/bin/bash

# Add /app and /app/cases/image_classification to PYTHONPATH
export PYTHONPATH="$PYTHONPATH:/app:/app/cases/mnist"

# Run the Python script
python /app/cases/image_classification/mnist_classification.py

