#!/bin/bash

#SBATCH -A class_eee59838068spring2026
#SBATCH --output=logs/pipeline_%j.out      # Standard output log
#SBATCH --error=logs/pipeline_%j.err       # Standard error log
#SBATCH --nodes=1                          # Run all processes on a single node
#SBATCH --ntasks=1                         # Run a single task
#SBATCH --cpus-per-task=4                  # Number of CPU cores per task
#SBATCH --mem=32G                          # Total memory limit
#SBATCH --partition=gpu                    # Request a GPU partition
#SBATCH -q class
#SBATCH --gres=gpu:1                       # Request 1 GPU
#SBATCH --time=04:00:00                    # Time limit hrs:min:sec
#SBATCH --mail-type=ALL
#SBATCH --mail-user=%u@asu.edu

module purge
module load mamba/latest
source activate pytorch-gpu-2.3.1-cuda-12.1

set -e

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting Data Mining Pipeline on GPU..."
nvidia-smi

# Execute the pipeline
echo "Preprocessing..."
python -u data_preprocessing.py

echo "Feature Extraction..."
python -u feature_extraction.py

echo "Baseline Models..."
python -u baseline_models.py

echo "Proposed ST-GNN Model..."
python -u proposed_model.py

echo "Evaluation and Visualization..."
python -u evaluation_and_viz.py

echo "Pipeline execution finished successfully."
