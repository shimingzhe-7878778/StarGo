# MIT License
# 
# Copyright (c) 2026 GoAI Project
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

class AGSDataset(Dataset):
    """Dataset for AGS training."""
    def __init__(self, boards, scores):
        self.boards = torch.FloatTensor(np.array(boards))
        self.scores = torch.FloatTensor(np.array(scores))

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, idx):
        return self.boards[idx], self.scores[idx]

class AGSNetwork(nn.Module):
    """Simple CNN for AGS evaluation."""
    def __init__(self, board_size=19):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * board_size * board_size, 256)
        self.fc2 = nn.Linear(256, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x))

class AGSTrainer:
    """Trainer for AGS model."""
    def __init__(self, board_size=19, batch_size=128, lr=1e-3):
        self.device = torch.device('cpu')
        self.model = AGSNetwork(board_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.batch_size = batch_size

    def train_epoch(self, dataset, num_epochs=1, log_interval=100):
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        self.model.train()
        total_loss = 0
        steps = 0
        for epoch in range(num_epochs):
            for i, (boards, scores) in enumerate(loader):
                boards, scores = boards.to(self.device), scores.to(self.device)
                self.optimizer.zero_grad()
                outputs = self.model(boards).squeeze()
                loss = self.criterion(outputs, scores)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                steps += 1
                if steps % log_interval == 0:
                    print(f"  Epoch {epoch+1}, Step {steps}, Loss: {loss.item():.4f}")
        return total_loss / max(steps, 1)

    def save_checkpoint(self, name="ags_latest"):
        os.makedirs("../models/ags", exist_ok=True)
        path = f"../models/ags/{name}.pth"
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"[✓] AGS model saved to {path}")
