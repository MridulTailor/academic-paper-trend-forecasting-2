# Academic Paper Trend Forecasting

Pipeline for forecasting academic paper trends.

## Hypothesis

A Spatio-Temporal Graph Neural Network (ST-GNN) will outperform basic sequential models (LSTM) and traditional baselines (Random Forest) by capturing both the temporal dynamics and the topological/semantic relationships between different academic topics.

## Components

- `data_preprocessing.py`: Handles raw data parsing, filtering, and metadata extraction.
- `feature_extraction.py`: Computes semantic embeddings, clustering, and generates time-series features.
- `baseline_models.py`: Implementation of baseline forecasting models.
- `proposed_model.py`: Implementation of the proposed advanced forecasting models (LSTM).
- `evaluation_and_viz.py`: Evaluates model performance and generates visualization reports.
- `run_pipeline.sbatch`: SLURM batch execution script.

## Results

Final evaluation metrics for predicting the next 12 months of topic volume:

| Model | RMSE | MAE | MAPE |
| :--- | :--- | :--- | :--- |
| Random Forest | 402.82 | 246.39 | 48.96% |
| Basic LSTM | 883.51 | 649.74 | 75.32% |
| Proposed ST-GNN | 845.68 | 612.38 | 71.96% |

*Note: The Random Forest baseline significantly outperformed the deep learning models (LSTM, ST-GNN) on this dataset.*

### Error Rates Comparison

![Error Rates Comparison](results/error_comparison.png)

### Top 5 Fastest Growing Topics

![Top 5 Fastest Growing Topics](results/top5_trends.png)

## Dataset

The raw dataset is too large to be hosted on GitHub. Before running the pipeline, please download the arXiv dataset from Kaggle and place it in the appropriate data directory.

Download link: https://www.kaggle.com/datasets/Cornell-University/arxiv

## Usage

Execute the full pipeline on a SLURM cluster:

```bash
sbatch run_pipeline.sbatch
```

Or run scripts sequentially:

```bash
python data_preprocessing.py
python feature_extraction.py
python baseline_models.py
python proposed_model.py
python evaluation_and_viz.py
```
