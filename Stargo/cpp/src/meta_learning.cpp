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




#include "meta_learning.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <iostream>
#include <fstream>

namespace GoAI {

MetaLearningModule::MetaLearningModule() 
    : is_training_mode_(false) {
    initializeDefaultParams();
    
    
    hw_state_.learning_rate = 0.01f;
    hw_state_.allocation_weights = {
        {"mcts", 0.45f},
        {"auxiliary", 0.35f},
        {"nn", 0.15f},
        {"reserve", 0.05f}
    };
    
    
    decision_state_.exploration_bonus = 1.414f;  
    
    
    param_state_.adaptation_rate = 0.005f;
}

MetaLearningModule::~MetaLearningModule() {}

void MetaLearningModule::initializeDefaultParams() {
    current_params_ = {
        .search_depth = 20,
        .search_width = 40,
        .exploration_rate = 1.414f,
        .prune_threshold = 0.3f,
        .aggressive_search = false
    };
}

std::map<std::string, float> MetaLearningModule::adaptResourceAllocation(
    const HardwareMetrics& metrics, bool is_training) {
    
    std::map<std::string, float> allocation;
    
    if (is_training) {
        
        allocation["mcts"] = 0.50f;
        allocation["auxiliary"] = 0.30f;
        allocation["nn"] = 0.15f;
        allocation["reserve"] = 0.05f;
    } else {
        
        float total_load = (metrics.cpu_usage + metrics.gpu_usage + metrics.memory_usage) / 3.0f;
        
        if (total_load > 0.9f) {
            
            allocation["mcts"] = 0.50f;
            allocation["auxiliary"] = 0.25f;
            allocation["nn"] = 0.15f;
            allocation["reserve"] = 0.10f;
        } else if (total_load > 0.7f) {
            
            allocation["mcts"] = 0.45f;
            allocation["auxiliary"] = 0.35f;
            allocation["nn"] = 0.15f;
            allocation["reserve"] = 0.05f;
        } else {
            
            allocation["mcts"] = 0.45f;
            allocation["auxiliary"] = 0.35f;
            allocation["nn"] = 0.15f;
            allocation["reserve"] = 0.05f;
        }
    }
    
    
    float current_load = (metrics.cpu_usage + metrics.gpu_usage) / 2.0f;
    hw_state_.historical_load.push_back(current_load);
    if (hw_state_.historical_load.size() > 100) {
        hw_state_.historical_load.erase(hw_state_.historical_load.begin());
    }
    
    return allocation;
}

float MetaLearningModule::predictFutureLoad(int look_ahead_steps) {
    if (hw_state_.historical_load.empty()) {
        return 0.5f;
    }
    
    
    int n = hw_state_.historical_load.size();
    if (n < 2) {
        return hw_state_.historical_load.back();
    }
    
    
    float sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;
    for (int i = 0; i < n; ++i) {
        sum_x += i;
        sum_y += hw_state_.historical_load[i];
        sum_xy += i * hw_state_.historical_load[i];
        sum_x2 += i * i;
    }
    
    float slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x + 1e-6f);
    float intercept = (sum_y - slope * sum_x) / n;
    
    
    float predicted = intercept + slope * (n + look_ahead_steps);
    return std::clamp(predicted, 0.0f, 1.0f);
}

int MetaLearningModule::emergencyDepthRollback(int current_depth, float load_percentage) {
    if (load_percentage > 0.95f) {
        return std::max(5, current_depth - 5);
    } else if (load_percentage > 0.85f) {
        return std::max(5, current_depth - 3);
    } else if (load_percentage > 0.75f) {
        return std::max(5, current_depth - 2);
    }
    return current_depth;
}

MetaLearningModule::BoardFeatures MetaLearningModule::extractBoardFeatures(const Board& board) {
    BoardFeatures features;
    
    
    int black_count = 0, white_count = 0;
    for (int x = 0; x < BOARD_SIZE; ++x) {
        for (int y = 0; y < BOARD_SIZE; ++y) {
            Color c = board.getColor(x, y);
            if (c == Color::BLACK) black_count++;
            else if (c == Color::WHITE) white_count++;
        }
    }
    
    features.global_features.resize(10);
    features.global_features[0] = static_cast<float>(black_count) / 361.0f;
    features.global_features[1] = static_cast<float>(white_count) / 361.0f;
    features.global_features[2] = static_cast<float>(black_count - white_count) / 361.0f;
    
    
    features.local_features.resize(20);
    
    
    features.position_score = 0.5f + (black_count - white_count) * 0.001f;
    
    
    int total_moves = black_count + white_count;
    if (total_moves < 50) features.game_phase = 0;      
    else if (total_moves < 150) features.game_phase = 1; 
    else if (total_moves < 250) features.game_phase = 2; 
    else features.game_phase = 3;                         
    
    return features;
}

std::map<Move, float> MetaLearningModule::optimizeMoveStrategy(
    const Board& board, const BoardFeatures& features) {
    
    std::map<Move, float> move_scores;
    
    auto legal_moves = board.getLegalMoves();
    
    for (const auto& move : legal_moves) {
        float score = features.position_score;
        
        
        if (features.game_phase == 0) {
            
            int dist_to_corner = std::min(move.x, BOARD_SIZE - 1 - move.x) + 
                                std::min(move.y, BOARD_SIZE - 1 - move.y);
            score += (dist_to_corner <= 3) ? 0.1f : 0.0f;
        } else if (features.game_phase == 1 || features.game_phase == 2) {
            
            int dist_to_center = std::abs(move.x - BOARD_SIZE/2) + 
                                std::abs(move.y - BOARD_SIZE/2);
            score += (1.0f - dist_to_center / 18.0f) * 0.05f;
        }
        
        move_scores[move] = score;
    }
    
    return move_scores;
}

void MetaLearningModule::updateDecisionPolicy(const Board& , 
                                               const Move& , 
                                               float reward) {
    
    float lr = 0.01f;
    decision_state_.exploration_bonus += lr * reward * 0.1f;
    decision_state_.exploration_bonus = std::clamp(decision_state_.exploration_bonus, 0.5f, 3.0f);
}

MetaLearningModule::MCTSParams MetaLearningModule::learnOptimalParams(
    const Board& , 
    PressureLevel pressure_level,
    GamePhase game_phase) {
    
    MCTSParams params = current_params_;
    
    
    switch (pressure_level) {
        case PressureLevel::ADVANTAGE:
            params.search_depth = static_cast<int>(current_params_.search_depth * 0.7f);
            params.search_width = static_cast<int>(current_params_.search_width * 0.8f);
            params.exploration_rate = 1.0f;
            params.aggressive_search = false;
            break;
            
        case PressureLevel::BALANCED:
            params = current_params_;
            break;
            
        case PressureLevel::CRITICAL:
            params.search_depth = static_cast<int>(current_params_.search_depth * 1.5f);
            params.search_width = static_cast<int>(current_params_.search_width * 1.3f);
            params.exploration_rate = 2.0f;
            params.aggressive_search = true;
            break;
            
        case PressureLevel::DISADVANTAGE:
            params.search_depth = static_cast<int>(current_params_.search_depth * 1.3f);
            params.search_width = static_cast<int>(current_params_.search_width * 1.5f);
            params.exploration_rate = 2.5f;
            params.aggressive_search = true;
            break;
    }
    
    
    if (game_phase == GamePhase::OPENING) {
        params.search_depth = std::max(10, params.search_depth - 5);
        params.search_width = static_cast<int>(params.search_width * 1.2f);
    } else if (game_phase == GamePhase::ENDGAME) {
        params.search_depth = static_cast<int>(params.search_depth * 1.2f);
        params.search_width = std::max(20, params.search_width - 10);
    }
    
    return params;
}

void MetaLearningModule::updateParamStrategy(const MCTSParams& params, float outcome) {
    
    param_state_.param_history["depth"].push_back(static_cast<float>(params.search_depth));
    param_state_.param_history["width"].push_back(static_cast<float>(params.search_width));
    param_state_.param_history["exploration"].push_back(params.exploration_rate);
    
    
    for (auto& pair : param_state_.param_history) {
        if (pair.second.size() > 100) {
            pair.second.erase(pair.second.begin());
        }
    }
    
    
    float lr = param_state_.adaptation_rate;
    if (outcome > 0) {
        
        current_params_.exploration_rate += lr * 0.1f;
    } else {
        
        current_params_.exploration_rate -= lr * 0.2f;
        current_params_.exploration_rate = std::max(0.5f, current_params_.exploration_rate);
    }
}

void MetaLearningModule::switchToTrainingMode() {
    is_training_mode_ = true;
    std::cout << "[MetaLearning] 切换到训练模式" << std::endl;
}

void MetaLearningModule::switchToInferenceMode() {
    is_training_mode_ = false;
    std::cout << "[MetaLearning] 切换到推理模式" << std::endl;
}

bool MetaLearningModule::saveLearnedPolicies(const std::string& filepath) {
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        std::cerr << "[MetaLearning] 无法打开文件: " << filepath << std::endl;
        return false;
    }
    
    
    ofs.write(reinterpret_cast<const char*>(&current_params_), sizeof(current_params_));
    
    
    ofs.write(reinterpret_cast<const char*>(&decision_state_.exploration_bonus), sizeof(float));
    
    
    ofs.write(reinterpret_cast<const char*>(&param_state_.adaptation_rate), sizeof(float));
    
    ofs.close();
    std::cout << "[MetaLearning] 策略已保存到: " << filepath << std::endl;
    return true;
}

bool MetaLearningModule::loadLearnedPolicies(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        std::cerr << "[MetaLearning] 无法打开文件: " << filepath << std::endl;
        return false;
    }
    
    
    ifs.read(reinterpret_cast<char*>(&current_params_), sizeof(current_params_));
    
    
    ifs.read(reinterpret_cast<char*>(&decision_state_.exploration_bonus), sizeof(float));
    
    
    ifs.read(reinterpret_cast<char*>(&param_state_.adaptation_rate), sizeof(float));
    
    ifs.close();
    std::cout << "[MetaLearning] 策略已从加载: " << filepath << std::endl;
    return true;
}

void MetaLearningModule::onlineUpdateWeights(std::vector<float>& weights,
                                              const std::vector<float>& gradient,
                                              float learning_rate) {
    for (size_t i = 0; i < weights.size() && i < gradient.size(); ++i) {
        weights[i] += learning_rate * gradient[i];
    }
}

} 
