import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from torch.utils.data import Dataset, DataLoader
import mlflow
import warnings
warnings.filterwarnings("ignore")


class TFTDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_length: int = 20):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
        self.seq_length = seq_length

    def __len__(self):
        return len(self.features) - self.seq_length

    def __getitem__(self, idx):
        return (
            self.features[idx:idx + self.seq_length],
            self.targets[idx + self.seq_length - 1]
        )


class TemporalFusionTransformer(nn.Module):
    """Simplified TFT implementation with LSTM encoder + attention."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.1,
        attention_head_size: int = 4,
        output_size: int = 3,  # prob_up, volatility, regime
    ):
        super().__init__()
        self.hidden_size = hidden_size
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            dropout=dropout,
            batch_first=True,
            bidirectional=True,
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=attention_head_size,
            dropout=dropout,
            batch_first=True,
        )
        
        self.grn = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size * 2),
        )
        
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
        )
    
    def forward(self, x):
        lstm_out, (h, c) = self.lstm(x)
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        grn_out = self.grn(lstm_out)
        gated = torch.sigmoid(grn_out) * lstm_out + (1 - torch.sigmoid(grn_out)) * attn_out
        output = self.output_layer(gated[:, -1, :])
        return output, attn_weights


class TFTTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.feature_names = []
    
    def build_model(self, input_size: int):
        tft_cfg = self.config["models"]["tft"]
        self.model = TemporalFusionTransformer(
            input_size=input_size,
            hidden_size=tft_cfg["hidden_size"],
            lstm_layers=tft_cfg["lstm_layers"],
            dropout=tft_cfg["dropout"],
            attention_head_size=tft_cfg["attention_head_size"],
            output_size=3,
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray,
              feature_names: list) -> Dict:
        self.feature_names = feature_names
        input_size = X_train.shape[1]
        self.build_model(input_size)
        
        seq_length = 20
        train_dataset = TFTDataset(X_train, y_train, seq_length)
        val_dataset = TFTDataset(X_val, y_val, seq_length)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.config["models"]["tft"]["learning_rate"])
        criterion = nn.MSELoss()
        
        mlflow.set_experiment("tft_model")
        with mlflow.start_run(run_name="tft_training") as run:
            mlflow.log_params(self.config["models"]["tft"])
            
            for epoch in range(self.config["models"]["tft"]["max_epochs"]):
                self.model.train()
                train_loss = 0
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    output, _ = self.model(batch_X)
                    loss = criterion(output[:, 0], batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    train_loss += loss.item()
                
                self.model.eval()
                val_loss = 0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        output, _ = self.model(batch_X)
                        loss = criterion(output[:, 0], batch_y)
                        val_loss += loss.item()
                
                if epoch % 10 == 0:
                    mlflow.log_metrics({
                        "train_loss": train_loss / len(train_loader),
                        "val_loss": val_loss / len(val_loader),
                    }, step=epoch)
                    print(f"TFT Epoch {epoch}: train_loss={train_loss/len(train_loader):.4f}, val_loss={val_loss/len(val_loader):.4f}")
        
        return {"run_id": run.info.run_id, "val_loss": val_loss / len(val_loader)}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        seq_length = 20
        dataset = TFTDataset(X, np.zeros(len(X)), seq_length)
        loader = DataLoader(dataset, batch_size=64, shuffle=False)
        predictions = []
        with torch.no_grad():
            for batch_X, _ in loader:
                output, attention = self.model(batch_X)
                predictions.append(output[:, 0].numpy())
        return np.concatenate(predictions)
    
    def save(self, path: str):
        torch.save(self.model.state_dict(), f"{path}/tft_model.pth")
        with open(f"{path}/tft_features.txt", "w") as f:
            f.write("\n".join(self.feature_names))
    
    def load(self, path: str, input_size: int):
        self.build_model(input_size)
        self.model.load_state_dict(torch.load(f"{path}/tft_model.pth"))
        with open(f"{path}/tft_features.txt", "r") as f:
            self.feature_names = [line.strip() for line in f.readlines()]
