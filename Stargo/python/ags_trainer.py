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
    """CNN for AGS evaluation (Standard 3-channel input: Black, White, Empty)."""
    def __init__(self, board_size=19, input_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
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
    """Trainer for AGS model with resume support."""
    def __init__(self, board_size=19, batch_size=128, lr=1e-3, model_name="ags_latest"):
        self.device = torch.device('cpu')
        self.model = AGSNetwork(board_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.batch_size = batch_size
        self.model_name = model_name
        self.start_game_count = 0
        
        self._try_load_checkpoint()

    def _try_load_checkpoint(self):
        """Try to load existing checkpoint for resume training / 尝试加载已有检查点以支持续训"""
        model_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "ags")
        path = os.path.join(model_root, f"{self.model_name}.pth")
        
        if os.path.exists(path):
            print(f"[+] Loading existing AGS model: {path} / 加载已有 AGS 模型")
            try:
                checkpoint = torch.load(path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.start_game_count = checkpoint.get('game_count', 0)
                print(f"[✓] Model loaded. Resuming from game {self.start_game_count} / 模型已加载，从第 {self.start_game_count} 局继续")
            except Exception as e:
                print(f"[!] Failed to load model: {e} / 加载模型失败")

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
                # Ensure dimensions match for MSE loss / 确保维度匹配以计算 MSE
                loss = self.criterion(outputs, scores.view_as(outputs))
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                steps += 1
                if steps % log_interval == 0:
                    print(f"  Epoch {epoch+1}, Step {steps}, Loss: {loss.item():.4f}")
        return total_loss / max(steps, 1)

    def save_checkpoint(self, name=None, game_count=0):
        """Save model checkpoint with progress tracking / 保存包含进度信息的模型检查点"""
        save_name = name or self.model_name
        model_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "ags")
        os.makedirs(model_root, exist_ok=True)
        path = os.path.join(model_root, f"{save_name}.pth")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'game_count': game_count
        }, path)
        print(f"[✓] AGS model saved to {path} (Games: {game_count}) / 模型已保存")
