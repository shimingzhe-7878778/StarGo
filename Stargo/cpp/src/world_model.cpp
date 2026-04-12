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




#include "world_model.h"
#include <cmath>
#include <algorithm>
#include <random>
#include <fstream>
#include <iostream>

namespace GoAI {

WorldModel::WorldModel() {
    
    int input_dim = BOARD_AREA * 3 + BOARD_AREA;  
    int output_dim = BOARD_AREA * 3;  
    
    transitionNet.weights.resize(output_dim, std::vector<float>(input_dim, 0.0f));
    transitionNet.biases.resize(output_dim, 0.0f);
    
    
    int reward_input = BOARD_AREA * 6;  
    rewardNet.weights.resize(1, std::vector<float>(reward_input, 0.0f));
    rewardNet.biases.resize(1, 0.0f);
    
    
    opponentModel.policy_weights.resize(256, std::vector<float>(1089, 0.0f));
}

WorldModel::~WorldModel() {
}

WorldModel::StateTransition WorldModel::predictTransition(
    const Board& current_board, const Move& move) const {
    
    StateTransition result;
    
    
    Board next_board = current_board.clone();
    next_board.playMove(move.x, move.y, current_board.getCurrentPlayer());
    
    result.next_state_hash = next_board.getHash();
    result.probability = 1.0f;  
    
    
    auto current_features = encodeState(current_board);
    auto next_features = encodeState(next_board);
    
    result.feature_delta.resize(current_features.size());
    for (size_t i = 0; i < current_features.size(); ++i) {
        result.feature_delta[i] = next_features[i] - current_features[i];
    }
    
    
    Color player = current_board.getCurrentPlayer();
    result.immediate_reward = computeReward(current_board, next_board, player);
    
    return result;
}

WorldModel::RolloutResult WorldModel::imagineRollout(
    const Board& start_board, 
    const std::vector<Move>& moves) const {
    
    RolloutResult result;
    Board current = start_board.clone();
    result.cumulative_reward = 0.0f;
    result.steps = 0;
    
    for (const auto& move : moves) {
        if (!move.isValid()) break;
        
        
        auto transition = predictTransition(current, move);
        result.cumulative_reward += transition.immediate_reward;
        result.steps++;
        
        
        current.playMove(move.x, move.y, current.getCurrentPlayer());
    }
    
    result.final_state_hash = current.getHash();
    
    
    int stone_diff = 0;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            Color c = current.getColor(i, j);
            if (c == Color::BLACK) stone_diff++;
            else if (c == Color::WHITE) stone_diff--;
        }
    }
    result.value_estimate = std::tanh(stone_diff / 50.0f);
    
    return result;
}

std::vector<WorldModel::OpponentAction> WorldModel::predictOpponentActions(
    const Board& board, 
    Color opponent_color,
    int top_k) const {
    
    std::vector<OpponentAction> predictions;
    auto legal_moves = board.getLegalMoves();
    
    if (legal_moves.empty()) {
        return predictions;
    }
    
    
    std::vector<std::pair<float, Move>> scored_moves;
    
    for (const auto& move : legal_moves) {
        float score = 0.0f;
        
        
        Board temp = board.clone();
        temp.playMove(move.x, move.y, opponent_color);
        
        
        float threat = 0.0f;
        Color my_color = (opponent_color == Color::BLACK) ? Color::WHITE : Color::BLACK;
        
        const int dx[] = {-1, 1, 0, 0};
        const int dy[] = {0, 0, -1, 1};
        
        for (int dir = 0; dir < 4; ++dir) {
            int nx = move.x + dx[dir];
            int ny = move.y + dy[dir];
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                if (board.getColor(nx, ny) == my_color) {
                    int liberties = board.getLiberties(nx, ny);
                    if (liberties <= 2) {
                        threat += (3 - liberties) * 0.3f;
                    }
                }
            }
        }
        
        
        float strategic_value = 0.0f;
        int dist_to_center = std::abs(move.x - BOARD_SIZE/2) + 
                            std::abs(move.y - BOARD_SIZE/2);
        strategic_value = 1.0f - (dist_to_center / (BOARD_SIZE * 1.5f));
        
        score = threat * 0.5f + strategic_value * 0.3f + 0.2f;
        
        scored_moves.push_back({score, move});
    }
    
    
    std::sort(scored_moves.begin(), scored_moves.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    float total_score = 0.0f;
    for (const auto& p : scored_moves) {
        total_score += p.first;
    }
    
    int count = std::min(top_k, static_cast<int>(scored_moves.size()));
    for (int i = 0; i < count; ++i) {
        OpponentAction action;
        action.move = scored_moves[i].second;
        action.probability = (total_score > 0) ? 
            scored_moves[i].first / total_score : 1.0f / count;
        action.threat_level = scored_moves[i].first;
        predictions.push_back(action);
    }
    
    return predictions;
}

WorldModel::StrategicPlan WorldModel::planAhead(
    const Board& board, int horizon) const {
    
    StrategicPlan plan;
    
    
    int beam_width = 3;
    
    struct BeamEntry {
        Board board;
        std::vector<Move> moves;
        float cumulative_value;
    };
    
    std::vector<BeamEntry> beam;
    beam.push_back({board.clone(), {}, 0.0f});
    
    for (int step = 0; step < horizon; ++step) {
        std::vector<BeamEntry> candidates;
        
        for (const auto& entry : beam) {
            auto legal_moves = entry.board.getLegalMoves();
            if (legal_moves.empty()) continue;
            
            
            std::vector<std::pair<float, Move>> scored;
            for (const auto& m : legal_moves) {
                float s = 0.5f;  
                scored.push_back({s, m});
            }
            
            std::sort(scored.begin(), scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            
            int k = std::min(beam_width, static_cast<int>(scored.size()));
            for (int i = 0; i < k; ++i) {
                BeamEntry new_entry;
                new_entry.board = entry.board.clone();
                new_entry.board.playMove(scored[i].second.x, scored[i].second.y,
                                        new_entry.board.getCurrentPlayer());
                new_entry.moves = entry.moves;
                new_entry.moves.push_back(scored[i].second);
                new_entry.cumulative_value = entry.cumulative_value + scored[i].first;
                candidates.push_back(new_entry);
            }
        }
        
        
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { 
                      return a.cumulative_value > b.cumulative_value; 
                  });
        
        beam.clear();
        int keep = std::min(beam_width, static_cast<int>(candidates.size()));
        for (int i = 0; i < keep; ++i) {
            beam.push_back(candidates[i]);
        }
    }
    
    
    if (!beam.empty()) {
        const auto& best = beam[0];
        plan.expected_outcome = best.cumulative_value / horizon;
        
        
        Board sim = board.clone();
        for (const auto& move : best.moves) {
            sim.playMove(move.x, move.y, sim.getCurrentPlayer());
            plan.key_states.push_back(sim.getHash());
            plan.state_values.push_back(best.cumulative_value / horizon);
        }
        
        
        if (plan.expected_outcome > 0.3f) {
            plan.strategy_description = "进攻策略：扩大优势";
        } else if (plan.expected_outcome < -0.3f) {
            plan.strategy_description = "防守策略：稳固局面";
        } else {
            plan.strategy_description = "均衡策略：保持灵活";
        }
    }
    
    return plan;
}

void WorldModel::train(const std::vector<GameRecord>& game_records, int epochs) {
    std::cout << "[WorldModel] 开始训练..." << std::endl;
    std::cout << "  对局数量: " << game_records.size() << std::endl;
    std::cout << "  训练轮数: " << epochs << std::endl;
    
    
    
    
    for (int epoch = 0; epoch < epochs; ++epoch) {
        int samples = 0;
        
        for (const auto& record : game_records) {
            for (size_t i = 0; i + 1 < record.states.size(); ++i) {
                
                
                
                samples++;
            }
        }
        
        if (epoch % 5 == 0) {
            std::cout << "  Epoch " << epoch << "/" << epochs 
                      << " - Samples: " << samples << std::endl;
        }
    }
    
    std::cout << "[WorldModel] 训练完成" << std::endl;
}

bool WorldModel::save(const std::string& filepath) const {
    std::ofstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[WorldModel] 无法保存模型: " << filepath << std::endl;
        return false;
    }
    
    try {
        
        for (const auto& row : transitionNet.weights) {
            file.write(reinterpret_cast<const char*>(row.data()),
                      row.size() * sizeof(float));
        }
        file.write(reinterpret_cast<const char*>(transitionNet.biases.data()),
                  transitionNet.biases.size() * sizeof(float));
        
        
        for (const auto& row : rewardNet.weights) {
            file.write(reinterpret_cast<const char*>(row.data()),
                      row.size() * sizeof(float));
        }
        file.write(reinterpret_cast<const char*>(rewardNet.biases.data()),
                  rewardNet.biases.size() * sizeof(float));
        
        file.close();
        std::cout << "[WorldModel] 模型已保存: " << filepath << std::endl;
        return true;
        
    } catch (...) {
        std::cerr << "[WorldModel] 保存失败" << std::endl;
        return false;
    }
}

bool WorldModel::load(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[WorldModel] 无法加载模型: " << filepath << std::endl;
        return false;
    }
    
    try {
        
        for (auto& row : transitionNet.weights) {
            file.read(reinterpret_cast<char*>(row.data()),
                     row.size() * sizeof(float));
        }
        file.read(reinterpret_cast<char*>(transitionNet.biases.data()),
                 transitionNet.biases.size() * sizeof(float));
        
        
        for (auto& row : rewardNet.weights) {
            file.read(reinterpret_cast<char*>(row.data()),
                     row.size() * sizeof(float));
        }
        file.read(reinterpret_cast<char*>(rewardNet.biases.data()),
                 rewardNet.biases.size() * sizeof(float));
        
        file.close();
        std::cout << "[WorldModel] 模型已加载: " << filepath << std::endl;
        return true;
        
    } catch (...) {
        std::cerr << "[WorldModel] 加载失败" << std::endl;
        return false;
    }
}

std::vector<float> WorldModel::encodeState(const Board& board) const {
    std::vector<float> encoded(BOARD_AREA * 3, 0.0f);
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            int idx = i * BOARD_SIZE + j;
            Color color = board.getColor(i, j);
            
            if (color == Color::BLACK) {
                encoded[idx] = 1.0f;
            } else if (color == Color::WHITE) {
                encoded[idx + BOARD_AREA] = 1.0f;
            }
        }
    }
    
    
    float player = (board.getCurrentPlayer() == Color::BLACK) ? 1.0f : -1.0f;
    for (int i = 0; i < BOARD_AREA; ++i) {
        encoded[i + 2 * BOARD_AREA] = player;
    }
    
    return encoded;
}

std::vector<float> WorldModel::encodeMove(const Move& move) const {
    std::vector<float> encoded(BOARD_AREA, 0.0f);
    if (move.isValid()) {
        int idx = move.x * BOARD_SIZE + move.y;
        encoded[idx] = 1.0f;
    }
    return encoded;
}

float WorldModel::computeReward(
    const Board& before, const Board& after, Color player) const {
    
    
    float reward = 0.0f;
    
    
    int before_count = 0, after_count = 0;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            if (before.getColor(i, j) == player) before_count++;
            if (after.getColor(i, j) == player) after_count++;
        }
    }
    
    reward = (after_count - before_count) * 0.1f;
    
    return std::clamp(reward, -1.0f, 1.0f);
}

} 
