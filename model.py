import torch
from torch import nn
from torch.utils.data import Dataset


# wraps X and Y so DataLoader can batch them
class SleepDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


# 2 hidden layers, 1 output (the score)
class Net(nn.Module):

    def __init__(self, n_features, hidden, dropout):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, hidden // 2)
        self.out = nn.Linear(hidden // 2, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop(torch.relu(self.fc1(x)))
        x = self.drop(torch.relu(self.fc2(x)))
        return self.out(x)


# quick check of shapes, runs only with: python model.py
if __name__ == "__main__":
    from data import X, device

    net = Net(X.shape[1], hidden=16, dropout=0.1).to(device)
    x = X[:8].to(device)
    print("input ", x.shape)
    x = torch.relu(net.fc1(x))
    print("fc1   ", x.shape, " weights", net.fc1.weight.shape, " bias", net.fc1.bias.shape)
    x = torch.relu(net.fc2(x))
    print("fc2   ", x.shape)
    print("output", net.out(x).shape)
    print("parameters:", sum(p.numel() for p in net.parameters()))
