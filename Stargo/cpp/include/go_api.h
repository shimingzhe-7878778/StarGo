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




#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef void* GoBoardHandle;
typedef void* GoEngineHandle;

GoBoardHandle go_board_create();

void go_board_destroy(GoBoardHandle board);

int go_board_play_move(GoBoardHandle board, int x, int y, int color);

int go_board_is_legal_move(GoBoardHandle board, int x, int y, int color);

int go_board_get_color(GoBoardHandle board, int x, int y);

int go_board_get_current_player(GoBoardHandle board);

int go_board_get_legal_moves(GoBoardHandle board, int* moves_x, int* moves_y, int max_moves);

GoBoardHandle go_board_clone(GoBoardHandle board);

unsigned long long go_board_get_hash(GoBoardHandle board);

int go_board_is_game_over(GoBoardHandle board);

GoEngineHandle go_engine_create();

GoEngineHandle go_engine_create_with_inference();

void go_engine_destroy(GoEngineHandle engine);

int go_engine_initialize(GoEngineHandle engine);

int go_engine_mcts_search(GoEngineHandle engine, GoBoardHandle board, 
                          int time_budget_ms, int* best_x, int* best_y);

int go_engine_nn_forward(GoEngineHandle engine, GoBoardHandle board,
                         float* policy, float* value,
                         int* top_moves_x, int* top_moves_y, int top_k);

float go_engine_ags_evaluate(GoEngineHandle engine, GoBoardHandle board);

float go_engine_ags_quick_score(GoEngineHandle engine, GoBoardHandle board, int x, int y);

float go_engine_assess_risk(GoEngineHandle engine, GoBoardHandle board, int x, int y);

int go_engine_detect_phase(GoEngineHandle engine, GoBoardHandle board);

int go_engine_get_pressure_level(GoEngineHandle engine, GoBoardHandle board);

int go_engine_check_life_death(GoEngineHandle engine, GoBoardHandle board, int x, int y);

void go_engine_set_mcts_params(GoEngineHandle engine, int depth, int width,
                               float exploration_rate, float prune_threshold);

void go_engine_get_resource_allocation(GoEngineHandle engine, 
                                       float* mcts_alloc, float* nn_alloc, float* aux_alloc);

int go_engine_load_nn_weights(GoEngineHandle engine, const char* filepath);

int go_engine_save_nn_weights(GoEngineHandle engine, const char* filepath);

int go_engine_predict_opponent(GoEngineHandle engine, GoBoardHandle board,
                               int opponent_color, int top_k,
                               int* moves_x, int* moves_y,
                               float* probabilities, float* threat_levels);

int go_engine_plan_strategy(GoEngineHandle engine, GoBoardHandle board,
                            int horizon, float* expected_outcome,
                            char* strategy_desc, int desc_size);

int go_engine_imagine_future(GoEngineHandle engine, GoBoardHandle board,
                             const int* moves_x, const int* moves_y,
                             int move_count, float* final_value,
                             float* cumulative_reward);

int go_engine_load_world_model(GoEngineHandle engine, const char* filepath);

int go_engine_save_world_model(GoEngineHandle engine, const char* filepath);

int go_engine_full_inference(GoEngineHandle engine, GoBoardHandle board,
                             int time_budget_ms, int* best_x, int* best_y);

int go_engine_load_nn_model(GoEngineHandle engine, const char* model_name);

int go_engine_load_wm_model(GoEngineHandle engine, const char* model_name);

int go_engine_list_models(GoEngineHandle engine, const char* model_type,
                          char** models, int max_count);

int go_engine_load_opening_model(GoEngineHandle engine, const char* model_name);

void go_engine_switch_to_training(GoEngineHandle engine);

void go_engine_switch_to_inference(GoEngineHandle engine);

#ifdef __cplusplus
}
#endif
