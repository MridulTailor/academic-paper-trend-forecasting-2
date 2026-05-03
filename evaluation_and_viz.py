import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
from baseline_models import calculate_metrics

def main():
    print("Loading test data and predictions...")
    Y_test = np.load("/scratch/mtailor1/arxiv/results/Y_test.npy")
    rf_preds = np.load("/scratch/mtailor1/arxiv/results/rf_preds.npy")
    lstm_preds = np.load("/scratch/mtailor1/arxiv/results/lstm_preds.npy")
    stgnn_preds = np.load("/scratch/mtailor1/arxiv/results/stgnn_preds.npy")
    months = np.load("/scratch/mtailor1/arxiv/features/months.npy", allow_pickle=True)
    
    test_months = months[-12:]
    
    os.makedirs('results', exist_ok=True)
    
    models = ['Random Forest', 'Basic LSTM', 'Proposed ST-GNN']
    preds = [rf_preds, lstm_preds, stgnn_preds]
    
    metrics_data = []
    for model_name, pred in zip(models, preds):
        rmse, mae, mape = calculate_metrics(Y_test, pred)
        metrics_data.append({'Model': model_name, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape})
        
    metrics_df = pd.DataFrame(metrics_data)
    print("\n--- Final Evaluation Metrics ---")
    print(metrics_df)
    
    plt.figure(figsize=(10, 6))
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, metrics_df['RMSE'], width, label='RMSE', color='skyblue')
    rects2 = ax.bar(x + width/2, metrics_df['MAE'], width, label='MAE', color='salmon')
    
    ax.set_ylabel('Error Score')
    ax.set_title('Overall Error Rates Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('results/error_comparison.png', dpi=300)
    print("\nSaved error comparison chart to results/error_comparison.png")
    
    growth = Y_test[-1, :] - Y_test[0, :]
    top_5_topics = np.argsort(growth)[-5:][::-1]
    
    print(f"Top 5 Fastest Growing Topics (Indices): {top_5_topics}")
    
    plt.figure(figsize=(15, 10))
    for i, topic_idx in enumerate(top_5_topics):
        plt.subplot(3, 2, i+1)
        
        plt.plot(test_months, Y_test[:, topic_idx], marker='o', label='Actual', color='black', linewidth=2)
        
        plt.plot(test_months, rf_preds[:, topic_idx], linestyle='--', label='RF')
        plt.plot(test_months, lstm_preds[:, topic_idx], linestyle='-.', label='LSTM')
        plt.plot(test_months, stgnn_preds[:, topic_idx], linestyle=':', label='ST-GNN', color='red', linewidth=2)
        
        plt.title(f"Trend for Topic {topic_idx}")
        plt.ylabel("Volume")
        plt.xticks(rotation=45)
        if i == 0:
            plt.legend()
            
    plt.tight_layout()
    plt.savefig('results/top5_trends.png', dpi=300)
    print("Saved trend charts to results/top5_trends.png")
    
    print("\nEvaluation and Visualization completed successfully!")

if __name__ == "__main__":
    main()
