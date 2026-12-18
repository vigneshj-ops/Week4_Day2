
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time

np.random.seed(0)
torch.manual_seed(0)

# Create dataset
def create_data(size):
    X = []
    y = []

    for i in range(size):
        digits = np.random.randint(0, 10, 8)

        if i % 2 == 0:
            digits = np.sort(digits)
            label = 1
        else:
            while np.all(digits[:-1] <= digits[1:]):
                digits = np.random.randint(0, 10, 8)
            label = 0

        X.append(digits)
        y.append(label)

    return torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)


X_train, y_train = create_data(3000)
X_test, y_test = create_data(600)

train_data = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)

# LSTM model
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 32)
        self.lstm = nn.LSTM(32, 32, batch_first=True)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        x = self.embedding(x)
        output, (hidden, cell) = self.lstm(x)
        return self.fc(hidden[-1])


# Transformer model
class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 32)
        self.position = nn.Embedding(8, 32)

        layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=2
        )

        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        positions = torch.arange(8, device=x.device)
        x = self.embedding(x) + self.position(positions)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.fc(x)


# Training and evaluation
def train_model(model, name):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    start = time.time()

    for epoch in range(10):
        model.train()

        for inputs, labels in train_data:
            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

    training_time = time.time() - start

    model.eval()
    correct = 0

    with torch.no_grad():
        outputs = model(X_test)
        predictions = torch.argmax(outputs, dim=1)
        correct = (predictions == y_test).sum().item()

    accuracy = correct / len(y_test) * 100

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training Time: {training_time:.2f} seconds")

    return accuracy, training_time


# Compare both models
lstm = LSTMModel()
transformer = TransformerModel()

print("TRANSFORMERS VS RNNs")

lstm_accuracy, lstm_time = train_model(lstm, "LSTM")

transformer_accuracy, transformer_time = train_model(
    transformer,
    "Transformer Encoder"
)

print("\nCOMPARISON")
print("--------------------------------")
print(f"LSTM Accuracy: {lstm_accuracy:.2f}%")
print(f"Transformer Accuracy: {transformer_accuracy:.2f}%")
print(f"LSTM Training Time: {lstm_time:.2f} seconds")
print(f"Transformer Training Time: {transformer_time:.2f} seconds")
