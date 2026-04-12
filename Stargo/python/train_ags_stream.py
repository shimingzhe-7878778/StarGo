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
import gc
import signal
import numpy as np
from pathlib import Path
import torch

# Global state for signal handling / 用于信号处理的全局状态
global_trainer = None
global_processed_games = 0
global_model_name = ""

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully / 优雅地处理 Ctrl+C 中断"""
    print("\n\n[!] 接收到中断信号！正在保存模型并释放资源... / Interrupt received! Saving model and releasing resources...")
    if global_trainer:
        try:
            global_trainer.save_checkpoint(global_model_name, game_count=global_processed_games)
            print("[✓] 模型已紧急保存。 / Model emergency saved.")
        except Exception as e:
            print(f"[!] 保存失败: {e} / Save failed: {e}")
    
    # Force garbage collection / 强制垃圾回收
    gc.collect()
    print("[✓] 资源已释放，程序即将退出。 / Resources released. Exiting...")
    sys.exit(0)

# Register signal handlers / 注册信号处理器
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# Global Configuration / 全局配置
GLOBAL_CONFIG = {
    "MAX_GAMES_LIMIT": 10000,       # Maximum games to process in one run / 单次运行处理的最大棋谱局数限制
    "EPOCHS_PER_GAME": 1,          # Training epochs per game / 每局棋的训练轮次
    "BATCH_SIZE": 128,             # Training batch size / 训练批次大小
    "MODEL_OUTPUT_DIR": "../models/ags" # Directory for saving AGS models / AGS 模型保存目录
}

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ags_trainer import AGSTrainer, AGSDataset
from universal_game_parser import SGFParser
from generate_ags_data_from_sgf import SimpleRuleBasedEvaluator

def stream_train_ags(input_file: str, output_model_name: str = "ags_latest", epochs_per_batch: int = 1, max_games: int = None):
    global global_trainer, global_processed_games, global_model_name
    global_model_name = output_model_name
    """
    Stream training for AGS model from SGF file.
    从 SGF 文件流式训练 AGS 模型。
    
    Args:
        input_file: Path to the SGF file / SGF 文件路径
        output_model_name: Name of the output model / 输出模型的名称
        epochs_per_batch: Training epochs per game batch / 每批棋谱的训练轮次
        max_games: Max games to process (None for unlimited) / 最大处理局数（None 为不限制）
    """
    
    print(f"[*] 启动流式训练模式，目标文件: {input_file}")
    if max_games:
        print(f"[*] 限制处理前 {max_games} 局棋谱（快速验证模式）")
    

    trainer = AGSTrainer(board_size=19, batch_size=GLOBAL_CONFIG["BATCH_SIZE"], model_name=output_model_name)
    global_trainer = trainer  # Assign to global variable / 赋值给全局变量
    evaluator = SimpleRuleBasedEvaluator(board_size=19)
    parser = SGFParser()
    
    processed_games = trainer.start_game_count
    total_samples = 0
    

    try:
        with open(input_file, 'r+b') as f:

            mm = mmap.mmap(f.fileno(), 0)
            content = mm.read().decode('utf-8', errors='ignore')
            mm.close()
            
        print("[+] 文件已通过 mmap 加载，开始解析对局...")
        
        depth = 0
        start_idx = None
        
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
                        
                        if len(boards) < 2: 
                            start_idx = None
                            continue

                        batch_boards = []
                        batch_scores = []
                        
                        for board in boards:
                            # Encode board into 3 channels: Black, White, Empty
                            black_plane = (board == 1).astype(np.float32)
                            white_plane = (board == 2).astype(np.float32)
                            empty_plane = (board == 0).astype(np.float32)
                            encoded_board = np.stack([black_plane, white_plane, empty_plane], axis=0)
                            
                            black_count = np.count_nonzero(board == 1)
                            white_count = np.count_nonzero(board == 2)
                            score = (black_count - white_count) / (19 * 19)
                            
                            batch_boards.append(encoded_board)
                            batch_scores.append(score)
                        
                        if batch_boards:
                            # Convert to tensors and train / 转换为张量并训练
                            dataset = AGSDataset(batch_boards, batch_scores)
                            trainer.train_epoch(dataset, num_epochs=GLOBAL_CONFIG["EPOCHS_PER_GAME"], log_interval=500)
                            
                            total_samples += len(batch_boards)
                            processed_games += 1
                            global_processed_games = processed_games  # Update global state / 更新全局状态
                            
                            # Explicitly free memory every 50 games / 每50局显式释放一次内存
                            if processed_games % 50 == 0:
                                del dataset
                                gc.collect()
                            
                            if processed_games % 10 == 0:
                                print(f"\n[Progress] Processed {processed_games} games, Total samples {total_samples} / 已处理 {processed_games} 局, 累计样本 {total_samples}")
                                
                            if max_games and processed_games >= max_games:
                                print(f"\n[✓] Reached game limit {max_games}. Stopping. / 已达到限制局数 {max_games}，停止训练。")
                                trainer.save_checkpoint(output_model_name, game_count=processed_games)
                                return
                            
                            # Save intermediate checkpoint every 100 games / 每100局保存一次中间检查点
                            if processed_games % 100 == 0:
                                trainer.save_checkpoint(output_model_name, game_count=processed_games)
                                
                    except Exception as e:
                        import traceback
                        print(f"[!] Failed to parse game: {e} / 解析对局失败")

                        
                    start_idx = None
                    
    except MemoryError:
        print("[!] 内存不足！建议增加 Swap 空间或使用 mmap 方式读取。")
        return


    trainer.save_checkpoint(output_model_name, game_count=processed_games)
    print(f"\n[✓] Training completed! Total games: {processed_games} / 训练全部完成！共处理 {processed_games} 局对弈。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stargo AGS Stream Trainer")
    parser.add_argument("--input_file", type=str, default="../go_games/all_1M.sgf", help="Path to SGF file / SGF 文件路径")
    parser.add_argument("--model_name", type=str, default="ags_latest", help="Output model name / 输出模型名称")
    parser.add_argument("--max_games", type=int, default=GLOBAL_CONFIG["MAX_GAMES_LIMIT"], help="Max games limit / 最大处理局数限制")
    args = parser.parse_args()
    
    stream_train_ags(args.input_file, args.model_name, max_games=args.max_games)
