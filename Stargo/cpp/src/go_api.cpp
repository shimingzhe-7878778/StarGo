// MIT License
// 
// Copyright (c) 2026 GoAI Project
// 
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// 
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// 
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.




#include "go_api.h"
#include "board.h"
#include "go_engine.h"
#include <cstring>
#include <algorithm>
#include <map>
#include <memory>

using namespace GoAI;

extern "C" {

GoBoardHandle go_board_create() {
    return new Board();
}

void go_board_destroy(GoBoardHandle board) {
    delete static_cast<Board*>(board);
}

int go_board_play_move(GoBoardHandle board, int x, int y, int color) {
    Board* b = static_cast<Board*>(board);
    Color c = static_cast<Color>(color);
    return b->playMove(x, y, c) ? 1 : 0;
}

int go_board_is_legal_move(GoBoardHandle board, int x, int y, int color) {
    Board* b = static_cast<Board*>(board);
    Color c = static_cast<Color>(color);
    return b->isLegalMove(x, y, c) ? 1 : 0;
}

int go_board_get_color(GoBoardHandle board, int x, int y) {
    Board* b = static_cast<Board*>(board);
    return static_cast<int>(b->getColor(x, y));
}

int go_board_get_current_player(GoBoardHandle board) {
    Board* b = static_cast<Board*>(board);
    return static_cast<int>(b->getCurrentPlayer());
}

int go_board_get_legal_moves(GoBoardHandle board, int* moves_x, int* moves_y, int max_moves) {
    Board* b = static_cast<Board*>(board);
    auto moves = b->getLegalMoves();
    
    int count = std::min(static_cast<int>(moves.size()), max_moves);
    for (int i = 0; i < count; ++i) {
        moves_x[i] = moves[i].x;
        moves_y[i] = moves[i].y;
    }
    
    return count;
}

GoBoardHandle go_board_clone(GoBoardHandle board) {
    Board* b = static_cast<Board*>(board);
    return new Board(b->clone());
}

unsigned long long go_board_get_hash(GoBoardHandle board) {
    Board* b = static_cast<Board*>(board);
    return static_cast<unsigned long long>(b->getHash());
}

int go_board_is_game_over(GoBoardHandle board) {
    Board* b = static_cast<Board*>(board);
    return b->isGameOver() ? 1 : 0;
}

GoEngineHandle go_engine_create() {
    return new GoEngine();
}

static std::map<GoEngineHandle, std::shared_ptr<GoEngine>> engine_map;

GoEngineHandle go_engine_create_with_inference() {
    auto engine = GoEngine::createWithInference();
    GoEngineHandle handle = engine.get();
    
    engine_map[handle] = engine;
    return handle;
}

void go_engine_destroy(GoEngineHandle engine) {
    
    auto it = engine_map.find(engine);
    if (it != engine_map.end()) {
        engine_map.erase(it);  
    } else {
        delete static_cast<GoEngine*>(engine);  
    }
}

int go_engine_initialize(GoEngineHandle engine) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        eng->initialize();
        return 0;
    } catch (...) {
        return -1;
    }
}

int go_engine_mcts_search(GoEngineHandle engine, GoBoardHandle board,
                          int time_budget_ms, int* best_x, int* best_y) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        
        
        Move move = eng->think(*b, time_budget_ms);
        
        if (move.isValid()) {
            *best_x = move.x;
            *best_y = move.y;
            return 0;
        }
        return -1;
    } catch (...) {
        return -1;
    }
}

int go_engine_nn_forward(GoEngineHandle engine, GoBoardHandle board,
                         float* policy, float* value,
                         int* top_moves_x, int* top_moves_y, int top_k) {
    try {
        
        
        return -1;
    } catch (...) {
        return -1;
    }
}

float go_engine_ags_evaluate(GoEngineHandle engine, GoBoardHandle board) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        return eng->evaluatePosition(*b);
    } catch (...) {
        return 0.5f;
    }
}

float go_engine_ags_quick_score(GoEngineHandle engine, GoBoardHandle board, int x, int y) {
    try {
        
        return 0.5f;
    } catch (...) {
        return 0.5f;
    }
}

float go_engine_assess_risk(GoEngineHandle engine, GoBoardHandle board, int x, int y) {
    try {
        
        return 0.5f;
    } catch (...) {
        return 0.5f;
    }
}

int go_engine_detect_phase(GoEngineHandle engine, GoBoardHandle board) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        return eng->detectPhase(*b);
    } catch (...) {
        return 0;
    }
}

int go_engine_get_pressure_level(GoEngineHandle engine, GoBoardHandle board) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        return eng->getPressureLevel(*b);
    } catch (...) {
        return 1;
    }
}

int go_engine_check_life_death(GoEngineHandle engine, GoBoardHandle board, int x, int y) {
    try {
        return 1;  
    } catch (...) {
        return 0;
    }
}

void go_engine_set_mcts_params(GoEngineHandle engine, int depth, int width,
                               float exploration_rate, float prune_threshold) {
    
}

void go_engine_get_resource_allocation(GoEngineHandle engine,
                                       float* mcts_alloc, float* nn_alloc, float* aux_alloc) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        auto info = eng->getEngineInfo();
        *mcts_alloc = info.mctsAllocation;
        *nn_alloc = info.nnAllocation;
        *aux_alloc = info.auxiliaryAllocation;
    } catch (...) {
        *mcts_alloc = 0.45f;
        *nn_alloc = 0.15f;
        *aux_alloc = 0.35f;
    }
}

int go_engine_load_nn_weights(GoEngineHandle engine, const char* filepath) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        return eng->loadNeuralNetwork(filepath) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int go_engine_save_nn_weights(GoEngineHandle engine, const char* filepath) {
    try {
        
        return -1;
    } catch (...) {
        return -1;
    }
}

int go_engine_predict_opponent(GoEngineHandle engine, GoBoardHandle board,
                               int opponent_color, int top_k,
                               int* moves_x, int* moves_y,
                               float* probabilities, float* threat_levels) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        Color opp = static_cast<Color>(opponent_color);
        
        auto predictions = eng->predictOpponent(*b, opp, top_k);
        
        int count = std::min(top_k, static_cast<int>(predictions.size()));
        for (int i = 0; i < count; ++i) {
            moves_x[i] = predictions[i].move.x;
            moves_y[i] = predictions[i].move.y;
            probabilities[i] = predictions[i].probability;
            threat_levels[i] = predictions[i].threat_level;
        }
        
        return count;
    } catch (...) {
        return 0;
    }
}

int go_engine_plan_strategy(GoEngineHandle engine, GoBoardHandle board,
                            int horizon, float* expected_outcome,
                            char* strategy_desc, int desc_size) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        
        auto plan = eng->planStrategy(*b, horizon);
        
        if (expected_outcome) {
            *expected_outcome = plan.expected_outcome;
        }
        
        if (strategy_desc && desc_size > 0) {
            strncpy(strategy_desc, plan.strategy_description.c_str(), desc_size - 1);
            strategy_desc[desc_size - 1] = '\0';
        }
        
        return static_cast<int>(plan.key_states.size());
    } catch (...) {
        return 0;
    }
}

int go_engine_imagine_future(GoEngineHandle engine, GoBoardHandle board,
                             const int* moves_x, const int* moves_y,
                             int move_count, float* final_value,
                             float* cumulative_reward) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        
        std::vector<Move> moves;
        for (int i = 0; i < move_count; ++i) {
            moves.emplace_back(moves_x[i], moves_y[i]);
        }
        
        auto result = eng->imagineFuture(*b, moves);
        
        if (final_value) {
            *final_value = result.value_estimate;
        }
        if (cumulative_reward) {
            *cumulative_reward = result.cumulative_reward;
        }
        
        return 0;
    } catch (...) {
        return -1;
    }
}

int go_engine_load_world_model(GoEngineHandle engine, const char* filepath) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        return eng->loadWorldModel(filepath) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int go_engine_save_world_model(GoEngineHandle engine, const char* filepath) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        return eng->saveWorldModel(filepath) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int go_engine_full_inference(GoEngineHandle engine, GoBoardHandle board,
                             int time_budget_ms, int* best_x, int* best_y) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        Board* b = static_cast<Board*>(board);
        
        Move move = eng->fullInference(*b, time_budget_ms);
        
        if (move.isValid()) {
            *best_x = move.x;
            *best_y = move.y;
            return 0;
        } else {
            *best_x = -1;
            *best_y = -1;
            return 0;  
        }
    } catch (...) {
        return -1;
    }
}

int go_engine_load_nn_model(GoEngineHandle engine, const char* model_name) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        std::string name = model_name ? model_name : "latest_nn";
        return eng->loadNeuralNetwork(name) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int go_engine_load_wm_model(GoEngineHandle engine, const char* model_name) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        std::string name = model_name ? model_name : "latest_wm";
        return eng->loadWorldModelByName(name) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int go_engine_list_models(GoEngineHandle engine, const char* model_type,
                          char** models, int max_count) {
    try {
        GoEngine* eng = static_cast<GoEngine*>(engine);
        std::string type = model_type ? model_type : "";
        
        auto model_list = eng->listModels(type);
        int count = std::min(max_count, static_cast<int>(model_list.size()));
        
        for (int i = 0; i < count; ++i) {
            
            models[i] = strdup(model_list[i].c_str());
        }
        
        return count;
    } catch (...) {
        return 0;
    }
}

int go_engine_load_opening_model(GoEngineHandle engine, const char* model_name) {
    try {
        GoAI::GoEngine* eng = static_cast<GoAI::GoEngine*>(engine);
        std::string name = model_name ? model_name : "opening_v1";
        return eng->loadOpeningModel(name) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

void go_engine_switch_to_training(GoEngineHandle engine) {
    try {
        GoAI::GoEngine* eng = static_cast<GoAI::GoEngine*>(engine);
        eng->switchToTrainingMode();
    } catch (...) {
        
    }
}

void go_engine_switch_to_inference(GoEngineHandle engine) {
    try {
        GoAI::GoEngine* eng = static_cast<GoAI::GoEngine*>(engine);
        eng->switchToInferenceMode();
    } catch (...) {
        
    }
}

} 
