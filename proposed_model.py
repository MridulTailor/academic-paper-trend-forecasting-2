import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from baseline_models import create_dataset, calculate_metrics

class STGNN(nn.Module):
    """
    Spatio-Temporal Graph Neural Network
    Combines a Graph Convolutional Network (GCN) for spatial dependencies 
    with a GRU for temporal dependencies.
    """
    def __init__(self, num_topics, gcn_hidden=16, gru_hidden=64):
        super(STGNN, self).__init__()
        self.num_topics = num_topics
        self.gcn_hidden = gcn_hidden
        
        # GCN weight matrix (node_features=1 -> gcn_hidden)
        self.gcn_weight = nn.Parameter(torch.Tensor(1, gcn_hidden))
        nn.init.xavier_uniform_(self.gcn_weight)
        
        # GRU processes the flattened spatial embeddings
        self.gru = nn.GRU(num_topics * gcn_hidden, gru_hidden, batch_first=True)
        
        # Final prediction layer
        self.fc = nn.Linear(gru_hidden, num_topics)
        
    def forward(self, x, adj):
        batch_size, seq_len, _ = x.size()
        
        x = x.unsqueeze(-1)
        
        support = torch.matmul(x, self.gcn_weight)
        
        support_reshaped = support.view(-1, self.num_topics, self.gcn_hidden)
        spatial_emb = torch.matmul(adj, support_reshaped) 
        
        spatial_emb = torch.relu(spatial_emb)
        
        spatial_emb = spatial_emb.view(batch_size, seq_len, self.num_topics * self.gcn_hidden)
        
        out, _ = self.gru(spatial_emb)
        
        last_out = out[:, -1, :]
        
        preds = self.fc(last_out)
        
        return preds

def run_proposed_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading features and adjacency matrix...")
    volumes = np.load("/scratch/mtailor1/arxiv/features/topic_volumes.npy")
    adj_matrix = np.load("/scratch/mtailor1/arxiv/features/topic_similarity.npy")
    
    adj_matrix = adj_matrix + np.eye(adj_matrix.shape[0])
    rowsum = np.array(adj_matrix.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = np.diag(r_inv)
    adj_normalized = r_mat_inv.dot(adj_matrix)
    
    adj_t = torch.FloatTensor(adj_normalized).to(device)
    
    lookback = 6
    test_size = 12
    
    X, Y = create_dataset(volumes, lookback)
    
    train_size = len(X) - test_size
    X_train, X_test = X[:train_size], X[train_size:]
    Y_train, Y_test = Y[:train_size], Y[train_size:]
    
    X_train_t = torch.FloatTensor(X_train)
    Y_train_t = torch.FloatTensor(Y_train)
    X_test_t = torch.FloatTensor(X_test)
    Y_test_t = torch.FloatTensor(Y_test)
    
    train_dataset = TensorDataset(X_train_t, Y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    print("\n--- Training Spatio-Temporal GNN (Proposed Method) ---")
    num_topics = volumes.shape[1]
    stgnn = STGNN(num_topics=num_topics, gcn_hidden=16, gru_hidden=64).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(stgnn.parameters(), lr=0.01)
    
    epochs = 100
    for epoch in range(epochs):
        stgnn.train()
        epoch_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = stgnn(batch_x, adj_t)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.4f}")
            
    stgnn.eval()
    with torch.no_grad():
        stgnn_preds = stgnn(X_test_t.to(device), adj_t).cpu().numpy()
        
    stgnn_rmse, stgnn_mae, stgnn_mape = calculate_metrics(Y_test, stgnn_preds)
    print(f"STGNN - RMSE: {stgnn_rmse:.4f}, MAE: {stgnn_mae:.4f}, MAPE: {stgnn_mape:.4f}%")
    
    print("\nSaving proposed model predictions...")
    np.save("/scratch/mtailor1/arxiv/results/stgnn_preds.npy", stgnn_preds)
    print("Proposed model complete!")

if __name__ == "__main__":
    run_proposed_model()
