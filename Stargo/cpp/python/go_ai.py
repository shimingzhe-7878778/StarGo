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


import ctypes
import os
import sys
from typing import List, Tuple, Optional


def _load_library():
    
    system = sys.platform
    

    current_dir = os.path.dirname(os.path.abspath(__file__))
    cpp_dir = os.path.dirname(current_dir)
    project_root = os.path.dirname(cpp_dir)
    
    if system == 'win32':

        lib_names = ['goai.dll', 'libgoai.dll']
        lib_paths = [
            os.path.join(project_root, 'Release', 'goai.dll'),
            os.path.join(project_root, 'goai.dll'),
            os.path.join(cpp_dir, 'Release', 'goai.dll'),
            os.path.join(cpp_dir, 'goai.dll'),
        ]
    elif system == 'darwin':

        lib_names = ['libgoai.dylib', 'libgoai.1.dylib']
        lib_paths = [
            os.path.join(project_root, 'libgoai.dylib'),
            os.path.join(cpp_dir, 'libgoai.dylib'),
            '/usr/local/lib/libgoai.dylib',
        ]
    else:

        lib_names = ['libgoai.so', 'libgoai.so.1']
        lib_paths = [
            os.path.join(project_root, 'libgoai.so'),
            os.path.join(cpp_dir, 'libgoai.so'),
            '/usr/local/lib/libgoai.so',
        ]
    

    for lib_path in lib_paths:
        if os.path.exists(lib_path):
            try:
                return ctypes.CDLL(lib_path)
            except Exception as e:
                print(f"警告: 无法加载 {lib_path}: {e}")
                continue
    

    for lib_name in lib_names:
        try:
            return ctypes.CDLL(lib_name)
        except Exception:
            continue
    
    raise FileNotFoundError(
        f"无法找到Go AI库文件。\n"
        f" searched paths:\n" +
        "\n".join(f"  - {p}" for p in lib_paths + lib_names) +
        f"\n\n请先编译项目:\n" +
        f"  Ubuntu/macOS: ./build_ubuntu.sh 或 ./build_macos.sh\n" +
        f"  Windows: build_windows.bat"
    )


lib = _load_library()


BOARD_SIZE = 19
BOARD_AREA = BOARD_SIZE * BOARD_SIZE


lib.go_board_create.restype = ctypes.c_void_p
lib.go_board_destroy.argtypes = [ctypes.c_void_p]

lib.go_board_play_move.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.go_board_play_move.restype = ctypes.c_int

lib.go_board_is_legal_move.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.go_board_is_legal_move.restype = ctypes.c_int

lib.go_board_get_color.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.go_board_get_color.restype = ctypes.c_int

lib.go_board_get_current_player.argtypes = [ctypes.c_void_p]
lib.go_board_get_current_player.restype = ctypes.c_int

lib.go_board_get_legal_moves.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), 
                                         ctypes.POINTER(ctypes.c_int), ctypes.c_int]
lib.go_board_get_legal_moves.restype = ctypes.c_int

lib.go_board_clone.argtypes = [ctypes.c_void_p]
lib.go_board_clone.restype = ctypes.c_void_p

lib.go_board_get_hash.argtypes = [ctypes.c_void_p]
lib.go_board_get_hash.restype = ctypes.c_ulonglong

lib.go_board_is_game_over.argtypes = [ctypes.c_void_p]
lib.go_board_is_game_over.restype = ctypes.c_int


lib.go_engine_create.restype = ctypes.c_void_p
lib.go_engine_create_with_inference.restype = ctypes.c_void_p
lib.go_engine_destroy.argtypes = [ctypes.c_void_p]

lib.go_engine_initialize.argtypes = [ctypes.c_void_p]
lib.go_engine_initialize.restype = ctypes.c_int

lib.go_engine_mcts_search.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
lib.go_engine_mcts_search.restype = ctypes.c_int

lib.go_engine_ags_evaluate.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.go_engine_ags_evaluate.restype = ctypes.c_float

lib.go_engine_detect_phase.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.go_engine_detect_phase.restype = ctypes.c_int

lib.go_engine_get_pressure_level.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.go_engine_get_pressure_level.restype = ctypes.c_int


lib.go_engine_ags_quick_score.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.go_engine_ags_quick_score.restype = ctypes.c_float

lib.go_engine_assess_risk.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.go_engine_assess_risk.restype = ctypes.c_float

lib.go_engine_check_life_death.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.go_engine_check_life_death.restype = ctypes.c_int


lib.go_engine_nn_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.POINTER(ctypes.c_float),
                                     ctypes.POINTER(ctypes.c_float),
                                     ctypes.POINTER(ctypes.c_int),
                                     ctypes.POINTER(ctypes.c_float),
                                     ctypes.c_int]
lib.go_engine_nn_forward.restype = ctypes.c_int

lib.go_engine_load_nn_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.go_engine_load_nn_weights.restype = ctypes.c_int

lib.go_engine_save_nn_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.go_engine_save_nn_weights.restype = ctypes.c_int


lib.go_engine_set_mcts_params.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_float, ctypes.c_float]


lib.go_engine_get_resource_allocation.argtypes = [ctypes.c_void_p,
                                                   ctypes.POINTER(ctypes.c_float),
                                                   ctypes.POINTER(ctypes.c_float),
                                                   ctypes.POINTER(ctypes.c_float)]


lib.go_engine_load_opening_model.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.go_engine_load_opening_model.restype = ctypes.c_int


lib.go_engine_switch_to_training.argtypes = [ctypes.c_void_p]
lib.go_engine_switch_to_inference.argtypes = [ctypes.c_void_p]


class GoBoard:
    
    
    def __init__(self):
        self.handle = lib.go_board_create()
    
    def __del__(self):
        if hasattr(self, 'handle'):
            lib.go_board_destroy(self.handle)
    
    def play_move(self, x: int, y: int, color: int) -> bool:
        
        return lib.go_board_play_move(self.handle, x, y, color) == 1
    
    def is_legal_move(self, x: int, y: int, color: int) -> bool:
        
        return lib.go_board_is_legal_move(self.handle, x, y, color) == 1
    
    def get_color(self, x: int, y: int) -> int:
        
        return lib.go_board_get_color(self.handle, x, y)
    
    def get_current_player(self) -> int:
        
        return lib.go_board_get_current_player(self.handle)
    
    def get_legal_moves(self) -> List[Tuple[int, int]]:
        
        max_moves = 400
        moves_x = (ctypes.c_int * max_moves)()
        moves_y = (ctypes.c_int * max_moves)()
        
        count = lib.go_board_get_legal_moves(self.handle, moves_x, moves_y, max_moves)
        
        return [(moves_x[i], moves_y[i]) for i in range(count)]
    
    def clone(self) -> 'GoBoard':
        
        new_board = GoBoard.__new__(GoBoard)
        new_board.handle = lib.go_board_clone(self.handle)
        return new_board
    
    def get_hash(self) -> int:
        
        return lib.go_board_get_hash(self.handle)
    
    def is_game_over(self) -> bool:
        
        return lib.go_board_is_game_over(self.handle) == 1


class GoEngine:
    
    
    def __init__(self):
        self.handle = lib.go_engine_create()
        self.initialized = False
    
    @staticmethod
    def create_with_inference():
        
        engine = GoEngine.__new__(GoEngine)
        engine.handle = lib.go_engine_create_with_inference()
        engine.initialized = True
        return engine
    
    def __del__(self):
        if hasattr(self, 'handle'):
            lib.go_engine_destroy(self.handle)
    
    def initialize(self) -> bool:
        
        result = lib.go_engine_initialize(self.handle) == 0
        if result:
            self.initialized = True
        return result
    
    def mcts_search(self, board: GoBoard, time_budget_ms: int = 3000) -> Optional[Tuple[int, int]]:
        
        best_x = ctypes.c_int()
        best_y = ctypes.c_int()
        
        result = lib.go_engine_mcts_search(self.handle, board.handle, 
                                          time_budget_ms, 
                                          ctypes.byref(best_x), 
                                          ctypes.byref(best_y))
        
        if result == 0:
            return (best_x.value, best_y.value)
        return None
    
    def evaluate_position(self, board: GoBoard) -> float:
        
        return lib.go_engine_ags_evaluate(self.handle, board.handle)
    
    def detect_phase(self, board: GoBoard) -> int:
        
        return lib.go_engine_detect_phase(self.handle, board.handle)
    
    def get_pressure_level(self, board: GoBoard) -> int:
        
        return lib.go_engine_get_pressure_level(self.handle, board.handle)
    

    def quick_score(self, board: GoBoard, x: int, y: int) -> float:
        
        return lib.go_engine_ags_quick_score(self.handle, board.handle, x, y)
    
    def assess_risk(self, board: GoBoard, x: int, y: int) -> float:
        
        return lib.go_engine_assess_risk(self.handle, board.handle, x, y)
    
    def check_life_death(self, board: GoBoard, x: int, y: int) -> bool:
        
        return lib.go_engine_check_life_death(self.handle, board.handle, x, y) == 1
    

    def nn_forward(self, board: GoBoard, top_k: int = 5):
        
        max_moves = BOARD_SIZE * BOARD_SIZE
        policy = (ctypes.c_float * max_moves)()
        value = ctypes.c_float()
        top_moves_x = (ctypes.c_int * top_k)()
        top_moves_y = (ctypes.c_int * top_k)()
        top_moves_score = (ctypes.c_float * top_k)()
        
        result = lib.go_engine_nn_forward(
            self.handle, board.handle,
            policy, ctypes.byref(value),
            top_moves_x, top_moves_score,
            top_k
        )
        
        if result != 0:
            return None
        

        policy_list = []
        for i in range(max_moves):
            if policy[i] > 0.001:
                x = i // BOARD_SIZE
                y = i % BOARD_SIZE
                policy_list.append((x, y, policy[i]))
        

        top_moves = []
        for i in range(top_k):
            if top_moves_x[i] >= 0:
                top_moves.append((top_moves_x[i], top_moves_y[i], top_moves_score[i]))
        
        return {
            'policy': policy_list,
            'value': value.value,
            'top_moves': top_moves
        }
    
    def load_nn_weights(self, filepath: str) -> bool:
        
        return lib.go_engine_load_nn_weights(self.handle, filepath.encode()) == 0
    
    def save_nn_weights(self, filepath: str) -> bool:
        
        return lib.go_engine_save_nn_weights(self.handle, filepath.encode()) == 0
    

    def set_mcts_params(self, depth: int = 20, width: int = 40, 
                       exploration_rate: float = 1.0, virtual_loss: float = 3.0):
        
        lib.go_engine_set_mcts_params(self.handle, depth, width, 
                                     exploration_rate, virtual_loss)
    

    def get_resource_allocation(self):
        
        mcts = ctypes.c_float()
        nn = ctypes.c_float()
        auxiliary = ctypes.c_float()
        
        lib.go_engine_get_resource_allocation(
            self.handle,
            ctypes.byref(mcts),
            ctypes.byref(nn),
            ctypes.byref(auxiliary)
        )
        
        return {
            'mcts': mcts.value,
            'nn': nn.value,
            'auxiliary': auxiliary.value
        }
    

    def predict_opponent(self, board: GoBoard, opponent_color: int, top_k: int = 5):
        
        max_moves = top_k
        moves_x = (ctypes.c_int * max_moves)()
        moves_y = (ctypes.c_int * max_moves)()
        probabilities = (ctypes.c_float * max_moves)()
        threat_levels = (ctypes.c_float * max_moves)()
        
        count = lib.go_engine_predict_opponent(
            self.handle, board.handle,
            opponent_color, top_k,
            moves_x, moves_y,
            probabilities, threat_levels
        )
        
        predictions = []
        for i in range(count):
            predictions.append({
                'move': (moves_x[i], moves_y[i]),
                'probability': probabilities[i],
                'threat_level': threat_levels[i]
            })
        
        return predictions
    
    def plan_strategy(self, board: GoBoard, horizon: int = 10):
        
        expected_outcome = ctypes.c_float()
        desc_buffer = ctypes.create_string_buffer(256)
        
        key_states_count = lib.go_engine_plan_strategy(
            self.handle, board.handle,
            horizon,
            ctypes.byref(expected_outcome),
            desc_buffer, len(desc_buffer)
        )
        
        return {
            'expected_outcome': expected_outcome.value,
            'strategy_description': desc_buffer.value.decode('utf-8'),
            'key_states_count': key_states_count
        }
    
    def imagine_future(self, board: GoBoard, moves: List[Tuple[int, int]]):
        
        if not moves:
            return {'final_value': 0.0, 'cumulative_reward': 0.0}
        
        move_count = len(moves)
        moves_x = (ctypes.c_int * move_count)(*[m[0] for m in moves])
        moves_y = (ctypes.c_int * move_count)(*[m[1] for m in moves])
        final_value = ctypes.c_float()
        cumulative_reward = ctypes.c_float()
        
        result = lib.go_engine_imagine_future(
            self.handle, board.handle,
            moves_x, moves_y, move_count,
            ctypes.byref(final_value),
            ctypes.byref(cumulative_reward)
        )
        
        if result == 0:
            return {
                'final_value': final_value.value,
                'cumulative_reward': cumulative_reward.value
            }
        return None
    
    def load_world_model(self, filepath: str) -> bool:
        
        return lib.go_engine_load_world_model(self.handle, filepath.encode()) == 0
    
    def save_world_model(self, filepath: str) -> bool:
        
        return lib.go_engine_save_world_model(self.handle, filepath.encode()) == 0
    

    def full_inference(self, board: GoBoard, time_budget_ms: int = 3000):
        
        best_x = ctypes.c_int()
        best_y = ctypes.c_int()
        
        result = lib.go_engine_full_inference(
            self.handle, board.handle,
            time_budget_ms,
            ctypes.byref(best_x),
            ctypes.byref(best_y)
        )
        
        if result == 0:
            if best_x.value == -1 and best_y.value == -1:
                return None
            return (best_x.value, best_y.value)
        return None
    

    def load_neural_network(self, model_name: str = "latest_nn") -> bool:
        
        name_ptr = model_name.encode() if model_name else None
        return lib.go_engine_load_nn_model(self.handle, name_ptr) == 0
    
    def load_world_model_by_name(self, model_name: str = "latest_wm") -> bool:
        
        name_ptr = model_name.encode() if model_name else None
        return lib.go_engine_load_wm_model(self.handle, name_ptr) == 0
    
    def list_models(self, model_type: str = "") -> List[str]:
        
        max_count = 100
        models_array = (ctypes.c_char_p * max_count)()
        type_ptr = model_type.encode() if model_type else None
        
        count = lib.go_engine_list_models(
            self.handle, type_ptr, models_array, max_count
        )
        
        result = []
        for i in range(count):
            if models_array[i]:

                result.append(models_array[i].decode('utf-8'))
        
        return result
    
    def load_opening_model(self, model_name: str = "opening_v1") -> bool:
        
        name_ptr = model_name.encode() if model_name else None
        return lib.go_engine_load_opening_model(self.handle, name_ptr) == 0
    
    def switch_to_training_mode(self):
        
        lib.go_engine_switch_to_training(self.handle)
    
    def switch_to_inference_mode(self):
        
        lib.go_engine_switch_to_inference(self.handle)


if __name__ == "__main__":
    print("=== 围棋AI Python调用示例 ===\n")
    

    engine = GoEngine()
    if not engine.initialize():
        print("引擎初始化失败!")
        exit(1)
    
    print("✓ 引擎初始化成功\n")
    

    board = GoBoard()
    

    print(f"当前玩家: {'黑方' if board.get_current_player() == 1 else '白方'}")
    print(f"合法移动数: {len(board.get_legal_moves())}")
    print(f"局面评估: {engine.evaluate_position(board):.3f}")
    print(f"对局阶段: {engine.detect_phase(board)}")
    print()
    

    moves_to_play = [(9, 9, 1), (16, 3, 2), (3, 15, 1)]
    
    for i, (x, y, color) in enumerate(moves_to_play, 1):
        if board.is_legal_move(x, y, color):
            board.play_move(x, y, color)
            print(f"第{i}步: ({x}, {y}) - {'黑方' if color == 1 else '白方'}")
    
    print()
    

    print("AI思考中...")
    best_move = engine.mcts_search(board, time_budget_ms=2000)
    
    if best_move:
        x, y = best_move
        print(f"✓ 最佳落子: ({x}, {y})")
    else:
        print("✗ 搜索失败")
    
    print("\n=== 测试完成 ===")
