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



import sys
import os
import time
import multiprocessing
from datetime import datetime


sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cpp', 'python'))

from go_ai import GoEngine, GoBoard

class SelfPlayTrainer:
    def __init__(self, output_dir="../go_games/self_play"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        

        print("[*] 初始化自对弈引擎...")
        self.black_engine = GoEngine.create_with_inference()
        self.white_engine = GoEngine.create_with_inference()
        

        model_name = "ags_latest"
        self.black_engine.load_neural_network(model_name)
        self.white_engine.load_neural_network(model_name)
        
        print(f"[+] 自对弈训练器已就绪，棋谱将保存至: {output_dir}")

    def _get_board_array(self, board):
        

        state = [0.0] * (19 * 19 * 3)
        
        for y in range(19):
            for x in range(19):
                idx = y * 19 + x
                color = board.get_color(x, y)

                if color == 1:
                    state[idx] = 1.0

                elif color == 2:
                    state[19*19 + idx] = 1.0

                else:
                    state[2*19*19 + idx] = 1.0
                    
        return state

    def _run_game_logic(self, game_id):
        
        board = GoBoard()
        move_history = []
        training_data = []
        start_time = time.time()
        
        print(f"\n[Game {game_id}] 开始自对弈 (PID: {os.getpid()})...")
        
        while not board.is_game_over():
            current_player = board.get_current_player()
            engine = self.black_engine if current_player == 1 else self.white_engine
            

            score = engine.evaluate_position(board)
            phase = engine.detect_phase(board)
            pressure = engine.get_pressure_level(board)
            

            move = engine.full_inference(board, time_budget_ms=1000)
            
            if move is None: break
            
            x, y = move
            if not board.play_move(x, y, current_player): break
                

            move_history.append((x, y, current_player))
            training_data.append({
                'board_state': self._get_board_array(board),
                'move': (x, y),
                'ags_score': score,
                'phase': phase,
                'pressure': pressure
            })
            
            if len(move_history) % 20 == 0:
                print(f"  已进行 {len(move_history)} 手...", end='\r')

        duration = time.time() - start_time
        winner = 1 if current_player == 2 else 2
        print(f"\n[Game {game_id}] 结束！胜者: {'黑' if winner==1 else '白'}, 耗时 {duration:.1f}s")
        

        self.save_sgf(game_id, move_history, winner, duration)
        self.save_training_data(game_id, training_data, winner)
        return training_data

    def play_one_game_safe(self, game_id, output_dir, return_dict):
        
        try:

            trainer = SelfPlayTrainer(output_dir=output_dir)
            data = trainer._run_game_logic(game_id)
            return_dict['data'] = data
            return_dict['success'] = True
        except Exception as e:
            import traceback
            return_dict['error'] = str(e) + "\n" + traceback.format_exc()
            return_dict['success'] = False

    def play_one_game(self, game_id):
        
        manager = multiprocessing.Manager()
        return_dict = manager.dict()
        

        p = multiprocessing.Process(target=self.play_one_game_safe, args=(game_id, self.output_dir, return_dict))
        p.start()
        

        while p.is_alive():
            p.join(timeout=0.5)


            import sys
            if hasattr(sys.modules['__main__'], 'orchestrator'):
                if not sys.modules['__main__'].orchestrator.is_running:
                    print("\n[!] 检测到中断信号，强制终止自对弈子进程...")
                    p.terminate()
                    p.join()
                    return []
        
        if return_dict.get('success'):
            return return_dict['data']
        else:
            print(f"[ERROR] Game {game_id} failed in subprocess: {return_dict.get('error')}")
            return []

    def save_sgf(self, game_id, moves, winner, duration):
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"game_{game_id}_{timestamp}.sgf"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("(;FF[4]GM[1]SZ[19]\n")
            f.write(f"PB[GoAI_Black]\nPW[GoAI_White]\n")
            f.write(f"RE[{winner}+Resign]\n")
            f.write(f"DT[{timestamp}]\n")
            
            for x, y, color in moves:

                sx = chr(ord('a') + x) if x != -1 else ''
                sy = chr(ord('a') + y) if y != -1 else ''
                tag = "B" if color == 1 else "W"
                f.write(f";{tag}[{sx}{sy}]\n")
            
            f.write(")\n")
        
        print(f"[✓] 棋谱已保存: {filename}")

    def save_training_data(self, game_id, data, winner):
        
        import numpy as np
        

        states = []
        moves_x = []
        moves_y = []
        scores = []
        phases = []
        pressures = []
        
        for sample in data:
            states.append(sample['board_state'])
            moves_x.append(sample['move'][0])
            moves_y.append(sample['move'][1])
            scores.append(sample['ags_score'])
            phases.append(sample['phase'])
            pressures.append(sample['pressure'])
            

        states_np = np.array(states, dtype=np.float32)
        moves_np = np.array(list(zip(moves_x, moves_y)), dtype=np.int32)
        scores_np = np.array(scores, dtype=np.float32)
        meta_np = np.array(list(zip(phases, pressures)), dtype=np.int32)
        

        filepath = os.path.join(self.output_dir, f"train_data_{game_id}.npz")
        np.savez(filepath, 
                 states=states_np, 
                 moves=moves_np, 
                 scores=scores_np,
                 meta=meta_np,
                 winner=np.array([winner], dtype=np.int32))
        print(f"[✓] 训练数据已保存: train_data_{game_id}.npz")

    def start_training(self, num_games=10):
        
        for i in range(1, num_games + 1):
            self.play_one_game(i)


if __name__ == "__main__":
    trainer = SelfPlayTrainer()
    trainer.start_training(num_games=5)
