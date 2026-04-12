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



import argparse
import os
import sys
import mmap
import numpy as np
from pathlib import Path
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ags_trainer import AGSTrainer, AGSDataset
from universal_game_parser import SGFParser
from generate_ags_data_from_sgf import SimpleRuleBasedEvaluator

def stream_train_ags(input_file: str, output_model_name: str = "ags_latest", epochs_per_batch: int = 1, max_games: int = None):
    
    print(f"[*] 启动流式训练模式，目标文件: {input_file}")
    if max_games:
        print(f"[*] 限制处理前 {max_games} 局棋谱（快速验证模式）")
    

    trainer = AGSTrainer(board_size=19, batch_size=512)
    evaluator = SimpleRuleBasedEvaluator(board_size=19)
    parser = SGFParser()
    

    try:
        with open(input_file, 'r+b') as f:

            mm = mmap.mmap(f.fileno(), 0)
            content = mm.read().decode('utf-8', errors='ignore')
            mm.close()
            
        print("[+] 文件已通过 mmap 加载，开始解析对局...")
        
        depth = 0
        start_idx = None
        processed_games = 0
        total_samples = 0
        
        for i, char in enumerate(content):
            if char == '(':
                if depth == 0:
                    start_idx = i
                depth += 1
            elif char == ')':
                depth -= 1
                if depth == 0 and start_idx is not None:
                    game_str = content[start_idx:i+1]
                    

                    try:
                        game_data = parser._parse_content(game_str)
                        boards = game_data['board_states']
                        
                        if len(boards) < 2: continue


                        batch_boards = []
                        batch_scores = []
                        

                        for board in boards:

                            black_count = np.count_nonzero(board == 1)
                            white_count = np.count_nonzero(board == 2)
                            score = (black_count - white_count) / (19 * 19)
                            
                            batch_boards.append(board)
                            batch_scores.append(score)
                        
                        if batch_boards:

                            dataset = AGSDataset(batch_boards, batch_scores)
                            trainer.train_epoch(dataset, num_epochs=epochs_per_batch, log_interval=100)
                            
                            total_samples += len(batch_boards)
                            processed_games += 1
                            
                            if processed_games % 10 == 0:
                                print(f"\n[Progress] 已处理 {processed_games} 局, 累计样本 {total_samples}")
                                

                            if max_games and processed_games >= max_games:
                                print(f"\n[✓] 已达到限制局数 {max_games}，停止训练。")
                                trainer.save_checkpoint(output_model_name)
                                return
                                
                    except Exception as e:
                        import traceback
                        print(f"[!] 解析对局失败: {e}")

                        
                    start_idx = None
                    
    except MemoryError:
        print("[!] 内存不足！建议增加 Swap 空间或使用 mmap 方式读取。")
        return


    trainer.save_checkpoint(output_model_name)
    print(f"\n[✓] 训练全部完成！共处理 {processed_games} 局对弈。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="../go_games/all_1M.sgf")
    parser.add_argument("--model_name", type=str, default="ags_latest")
    parser.add_argument("--max_games", type=int, default=None)
    args = parser.parse_args()
    
    stream_train_ags(args.input_file, args.model_name, max_games=args.max_games)
