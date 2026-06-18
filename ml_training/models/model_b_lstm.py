import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict
from torch.utils.data import Dataset, DataLoader
import mlflow


class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_length: int = 60):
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


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM for sequence classification."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.direction = 2 if bidirectional else 1
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size * self.direction)
        self.dropout = nn.Dropout(dropout)
        
        self.fc1 = nn.Linear(hidden_size * self.direction, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        if self.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        
        out = self.layer_norm(hidden)
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = torch.sigmoid(self.fc2(out))
        return out.squeeze()


class GRUNetwork(nn.Module):
    """GRU alternative for sequence analysis."""
    
    def __init__(self, input_size: int, hidden_size: int = 256, num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        gru_out, hidden = self.gru(x)
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(hidden).squeeze()


class LSTMTrainer:
    def __init__(self, config: dict, model_type: str = "lstm"):
        self.config = config
        self.model_type = model_type
        self.model = None
    
    def build_model(self, input_size: int):
        lstm_cfg = self.config["models"]["lstm"]
        if self.model_type == "gru":
            self.model = GRUNetwork(
                input_size=input_size,
                hidden_size=lstm_cfg["hidden_size"],
                num_layers=lstm_cfg["num_layers"],
                dropout=lstm_cfg["dropout"],
            )
        else:
            self.model = BiLSTMClassifier(
                input_size=input_size,
                hidden_size=lstm_cfg["hidden_size"],
                num_layers=lstm_cfg["num_layers"],
                dropout=lstm_cfg["dropout"],
                bidirectional=lstm_cfg["bidirectional"],
            )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        lstm_cfg = self.config["models"]["lstm"]
        input_size = X_train.shape[1]
        self.build_model(input_size)
        
        seq_length = lstm_cfg["sequence_length"]
        train_dataset = SequenceDataset(X_train, y_train, seq_length)
        val_dataset = SequenceDataset(X_val, y_val, seq_length)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        optimizer = optim.Adam(self.model.parameters(), lr=lstm_cfg["learning_rate"])
        criterion = nn.BCELoss()
        
        mlflow.set_experiment(f"{self.model_type}_model")
        with mlflow.start_run(run_name=f"{self.model_type}_training") as run:
            mlflow.log_params(lstm_cfg)
            
            best_val_loss = float("inf")
            patience = 10
            patience_counter = 0
            
            for epoch in range(lstm_cfg["max_epochs"]):
                self.model.train()
                train_loss = 0
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    output = self.model(batch_X)
                    loss = criterion(output, batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    train_loss += loss.item()
                
                self.model.eval()
                val_loss = 0
                predictions = []
                actuals = []
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        output = self.model(batch_X)
                        loss = criterion(output, batch_y)
                        val_loss += loss.item()
                        predictions.extend(output.numpy())
                        actuals.extend(batch_y.numpy())
                
                val_loss /= len(val_loader)
                predictions = np.array(predictions)
                actuals = np.array(actuals)
                accuracy = ((predictions > 0.5) == actuals).mean()
                
                if epoch % 10 == 0:
                    mlflow.log_metrics({
                        "train_loss": train_loss / len(train_loader),
                        "val_loss": val_loss,
                        "accuracy": accuracy,
                    }, step=epoch)
                    print(f"{self.model_type.upper()} Epoch {epoch}: loss={val_loss:.4f}, acc={accuracy:.4f}")
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch}")
                        break
        
        return {"run_id": run.info.run_id, "val_loss": best_val_loss}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        lstm_cfg = self.config["models"]["lstm"]
        seq_length = lstm_cfg["sequence_length"]
        dataset = SequenceDataset(X, np.zeros(len(X)), seq_length)
        loader = DataLoader(dataset, batch_size=64, shuffle=False)
        predictions = []
        with torch.no_grad():
            for batch_X, _ in loader:
                output = self.model(batch_X)
                predictions.extend(output.numpy())
        return np.array(predictions)
    
    def save(self, path: str):
        torch.save(self.model.state_dict(), f"{path}/{self.model_type}_model.pth")
    
    def load(self, path: str, input_size: int):
        self.build_model(input_size)
        self.model.load_state_dict(torch.load(f"{path}/{self.model_type}_model.pth"))
