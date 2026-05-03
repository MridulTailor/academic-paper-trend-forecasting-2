import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

def create_dataset(volumes, lookback=6):
    X, Y = [], []
    for i in range(len(volumes) - lookback):
        X.append(volumes[i:(i+lookback), :])
        Y.append(volumes[i+lookback, :])
    return np.array(X), np.array(Y)

def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-5))) * 100
    return rmse, mae, mape

class BasicLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1):
        super(BasicLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def run_baselines():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading features...")
    volumes = np.load("/scratch/mtailor1/arxiv/features/topic_volumes.npy")
    
    lookback = 6
    test_size = 12
    
    print(f"Total time steps: {volumes.shape[0]}, Topics: {volumes.shape[1]}")
    
    X, Y = create_dataset(volumes, lookback)
    train_size = len(X) - test_size
    X_train, X_test = X[:train_size], X[train_size:]
    Y_train, Y_test = Y[:train_size], Y[train_size:]
    
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    print("\n--- Training Random Forest Regressor ---")
    X_train_rf = X_train.reshape(X_train.shape[0], -1)
    X_test_rf = X_test.reshape(X_test.shape[0], -1)
    
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_rf, Y_train)
    rf_preds = rf.predict(X_test_rf)
    
    rf_rmse, rf_mae, rf_mape = calculate_metrics(Y_test, rf_preds)
    print(f"RF - RMSE: {rf_rmse:.4f}, MAE: {rf_mae:.4f}, MAPE: {rf_mape:.4f}%")
    
    print("\n--- Training Basic LSTM ---")
    X_train_t = torch.FloatTensor(X_train)
    Y_train_t = torch.FloatTensor(Y_train)
    X_test_t = torch.FloatTensor(X_test)
    Y_test_t = torch.FloatTensor(Y_test)
    
    train_dataset = TensorDataset(X_train_t, Y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    num_topics = volumes.shape[1]
    lstm_model = BasicLSTM(input_dim=num_topics, hidden_dim=64, output_dim=num_topics).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(lstm_model.parameters(), lr=0.01)
    
    epochs = 100
    for epoch in range(epochs):
        lstm_model.train()
        epoch_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = lstm_model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.4f}")
            
    lstm_model.eval()
    with torch.no_grad():
        lstm_preds = lstm_model(X_test_t.to(device)).cpu().numpy()
        
    lstm_rmse, lstm_mae, lstm_mape = calculate_metrics(Y_test, lstm_preds)
    print(f"LSTM - RMSE: {lstm_rmse:.4f}, MAE: {lstm_mae:.4f}, MAPE: {lstm_mape:.4f}%")
    
    print("\nSaving predictions...")
    os.makedirs('/scratch/mtailor1/arxiv/results', exist_ok=True)
    np.save("/scratch/mtailor1/arxiv/results/Y_test.npy", Y_test)
    np.save("/scratch/mtailor1/arxiv/results/rf_preds.npy", rf_preds)
    np.save("/scratch/mtailor1/arxiv/results/lstm_preds.npy", lstm_preds)
    print("Baseline models complete!")

if __name__ == "__main__":
    run_baselines()
