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
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
from policy_network import PolicyNetwork

class PolicyTrainer:
    def __init__(self, board_size=19, input_dim=1083, lr=1e-3):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = PolicyNetwork(board_size, input_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.NLLLoss()

    def train_epoch(self, states, moves, epochs=5, batch_size=64):
        

        states_t = torch.FloatTensor(states).to(self.device)
        

        move_indices = moves[:, 0] * 19 + moves[:, 1]
        moves_t = torch.LongTensor(move_indices).to(self.device)

        dataset = TensorDataset(states_t, moves_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        total_loss = 0
        
        for epoch in range(epochs):
            for batch_states, batch_moves in loader:
                self.optimizer.zero_grad()
                log_probs = self.model(batch_states)
                loss = self.criterion(log_probs, batch_moves)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                
        avg_loss = total_loss / (len(loader) * epochs)
        print(f"[Policy Trainer] Epochs: {epochs}, Avg Loss: {avg_loss:.4f}")
        return avg_loss

    def save_checkpoint(self, path, iteration=0):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'iteration': iteration
        }, path)
        print(f"[✓] 策略模型已保存: {path}")

    def load_checkpoint(self, path):
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"[+] 策略模型已加载: {path}")
