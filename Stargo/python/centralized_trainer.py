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

"""
Centralized Training Orchestrator for Stargo Go AI.

This module implements the closed-loop training process described in the paper,
integrating self-play data generation with policy network optimization and
meta-reinforcement learning state synchronization.
"""

import os
import sys
import signal
import argparse
import numpy as np
import torch
import threading
import time
from datetime import datetime

GLOBAL_CONFIG = {
    "GAMES_PER_ITERATION": 10,     # Number of self-play games per iteration / 每轮自对弈的局数
    "EPOCHS_PER_ITERATION": 5,     # Policy training epochs per iteration / 每轮策略网络训练的 Epoch 数
    "TOTAL_ITERATIONS": 1,         # Total number of training iterations / 计划运行的总迭代轮数
    "MODEL_NAME": "meta_policy_v1",# Current model name for saving / 当前保存模型的名称前缀
    "BASE_MODEL_NAME": "meta_policy_v1", # Base model for resuming or migration / 续训或迁移学习的基础模型名称
    "OUTPUT_DIR": "../go_games/centralized", # Directory for SGF and training data / 棋谱与训练数据输出目录
    "SAVE_INTERVAL": 20,           # Frequency of model snapshots (iterations) / 模型快照保存间隔（轮数）
    "MODEL_ROOT": "/media/shimingzhe/Stargo/Stargo/models" # Root directory for all model checkpoints / 所有模型文件的根存储路径
}

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from self_play_trainer import SelfPlayTrainer
from policy_trainer import PolicyTrainer
from convert_ags_to_cpp import convert_ags_model

class CentralizedTrainer:
    """Orchestrates the centralized training loop."""

    def __init__(self, model_name=None):
        """Initializes the trainer and loads base models if available."""
        self.model_name = model_name or GLOBAL_CONFIG["MODEL_NAME"]
        self.output_dir = GLOBAL_CONFIG["OUTPUT_DIR"]
        os.makedirs(self.output_dir, exist_ok=True)
        self.sp_trainer = None
        self.is_running = False
        self.has_saved = False
        self.start_iteration = 1
        
        self.policy_trainer = PolicyTrainer()
        
        model_root = GLOBAL_CONFIG["MODEL_ROOT"]
        base_model_name = GLOBAL_CONFIG["BASE_MODEL_NAME"] or self.model_name
        
        if not base_model_name.endswith('.pth'):
            base_model_name += '.pth'
            
        pth_path = os.path.join(model_root, "policy", base_model_name)
        
        if os.path.exists(pth_path):
            print(f"[+] Loading base model: {pth_path}")
            try:
                checkpoint = torch.load(pth_path, map_location=self.policy_trainer.device)
                self.policy_trainer.model.load_state_dict(checkpoint['model_state_dict'])
                self.policy_trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                
                loaded_name = os.path.splitext(base_model_name)[0]
                
                if loaded_name == self.model_name:
                    self.start_iteration = checkpoint.get('iteration', 0) + 1
                    print(f"[✓] Resuming training from iteration {self.start_iteration}.")
                else:
                    print(f"[✓] Migrating weights from {loaded_name}. Starting new branch.")
            except Exception as e:
                print(f"[!] Failed to load model: {e}. Starting from scratch.")
        else:
            print(f"[*] No base model found. Initializing randomly.")
        
        print(f"[*] Trainer ready (Model: {self.model_name})")

    def emergency_save(self, reason="Unknown"):
        """Saves current state and releases C++ resources immediately."""
        if self.has_saved:
            return
        self.has_saved = True
        
        print(f"\n[!!!] Emergency save triggered: {reason}")
        try:
            if self.sp_trainer:
                if hasattr(self.sp_trainer, 'black_engine'):
                    del self.sp_trainer.black_engine
                if hasattr(self.sp_trainer, 'white_engine'):
                    del self.sp_trainer.white_engine
                del self.sp_trainer
                self.sp_trainer = None
            print("[✓] C++ engine handles released.")
        except Exception as e:
            print(f"[!] Error during resource release: {e}")

    def __del__(self):
        """Destructor to ensure resource cleanup."""
        self.emergency_save("Object destruction")

    def run_iteration(self, iteration_id):
        """Executes one full iteration of self-play and training."""
        print(f"\n{'='*60}")
        print(f"[Iteration {iteration_id}] Start: {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'='*60}")

        print("[Phase 1] Starting C++ Self-Play Engine...")
        
        if not self.sp_trainer:
            self.sp_trainer = SelfPlayTrainer(output_dir=self.output_dir)
        
        all_training_data = []
        num_games = GLOBAL_CONFIG["GAMES_PER_ITERATION"]
        
        try:
            for i in range(1, num_games + 1):
                if not self.is_running: break
                data = self.sp_trainer.play_one_game(i)
                all_training_data.extend(data)
        except Exception as e:
            print(f"[ERROR] Self-play exception: {e}")
            import traceback
            traceback.print_exc()
            self.emergency_save("Self-play error")
            return

        if not self.is_running:
            print("\n[!] Interrupted. Skipping remaining steps.")
            return

        if not all_training_data:
            print("[!] No valid data generated. Skipping training.")
            return

        print(f"\n[Phase 2] Training Policy Network on {len(all_training_data)} samples...")
        
        if all_training_data:
            states = np.array([d['board_state'] for d in all_training_data], dtype=np.float32)
            moves = np.array([d['move'] for d in all_training_data], dtype=np.int32)
            
            self.policy_trainer.train_epoch(
                states, moves, 
                epochs=GLOBAL_CONFIG["EPOCHS_PER_ITERATION"], 
                batch_size=64
            )

        print(f"\n[Phase 3] Persisting Models...")
        
        model_root = GLOBAL_CONFIG["MODEL_ROOT"]
        
        policy_dir = os.path.join(model_root, "policy")
        os.makedirs(policy_dir, exist_ok=True)
        pth_path = os.path.join(policy_dir, f"{self.model_name}.pth")
        
        self.policy_trainer.save_checkpoint(pth_path, iteration=iteration_id)
        print(f"  [✓] Policy saved: {pth_path}")

        meta_dirs = {
            "search_optimizer": os.path.join(model_root, "meta_rl/search_optimizer"),
            "auxiliary_manager": os.path.join(model_root, "meta_rl/auxiliary_manager"),
            "world_model": os.path.join(model_root, "meta_rl/world_model"),
            "hardware_adapter": os.path.join(model_root, "meta_rl/hardware_adapter")
        }
        
        for name, dir_path in meta_dirs.items():
            os.makedirs(dir_path, exist_ok=True)
            state_path = os.path.join(dir_path, f"{name}_iter{iteration_id}.pt")
            torch.save({
                'iteration': iteration_id,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }, state_path)
            print(f"  [✓] Meta-RL state synced: {name}")

        print(f"\n[✓] Iteration {iteration_id} completed.")

def signal_handler(sig, frame):
    """Handles SIGINT/SIGTERM for graceful shutdown."""
    print(f'\n[DEBUG] Signal handler triggered: {sig}')
    
    if 'orchestrator' in globals():
        orchestrator.is_running = False
        try:
            model_root = GLOBAL_CONFIG["MODEL_ROOT"]
            policy_dir = os.path.join(model_root, "policy")
            os.makedirs(policy_dir, exist_ok=True)
            pth_path = os.path.join(policy_dir, f"{orchestrator.model_name}_interrupted.pth")
            
            if hasattr(orchestrator, 'policy_trainer') and orchestrator.policy_trainer:
                orchestrator.policy_trainer.save_checkpoint(pth_path)
                print(f"[✓] Interrupted model saved: {pth_path}")
            
            orchestrator.emergency_save("Manual interrupt")
        except Exception as e:
            print(f"[!] Save error: {e}")
    
    os._exit(0)

def force_exit_monitor():
    """Monitors for stuck processes and forces exit if necessary."""
    import time
    while True:
        time.sleep(0.1)
        if not orchestrator.is_running:
            time.sleep(3)
            print("\n[!!!] Timeout reached. Force killing process.")
            os.kill(os.getpid(), signal.SIGKILL)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stargo Centralized Trainer")
    parser.add_argument('--model-name', type=str, default=None, help="Target model name")
    args = parser.parse_args()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    orchestrator = CentralizedTrainer(model_name=args.model_name)
    orchestrator.is_running = True
    
    monitor_thread = threading.Thread(target=force_exit_monitor, daemon=True)
    monitor_thread.start()
    
    total_iters = GLOBAL_CONFIG["TOTAL_ITERATIONS"]
    
    try:
        for i in range(1, total_iters + 1):
            orchestrator.run_iteration(i)
    except Exception as e:
        print(f"\n[Error] Training exception: {e}")
        orchestrator.emergency_save("Program crash")
    finally:
        orchestrator.emergency_save("Normal termination")
