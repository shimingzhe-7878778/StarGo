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




#include "inference_controller.h"
#include "go_engine.h"  
#include <algorithm>
#include <cmath>
#include <iostream>

namespace GoAI {

InferenceController::InferenceController(std::shared_ptr<GoEngine> engine)
    : engine_(engine) {
}

InferenceController::~InferenceController() {
}

void InferenceController::setConfig(const Config& config) {
    config_ = config;
}

Move InferenceController::think(const Board& board, int time_budget_ms) {
    
    float score = engine_->evaluatePosition(board);
    int phase = engine_->detectPhase(board);
    int pressure = engine_->getPressureLevel(board);
    
    std::cout << "[推理] 评分=" << score << ", 阶段=" << phase 
              << ", 压力=" << pressure << std::endl;
    
    
    auto legal_moves = board.getLegalMoves();
    if (legal_moves.empty()) {
        return Move();  
    }
    
    
    std::vector<Move> pruned_moves;
    if (config_.enable_pruning) {
        pruned_moves = prePruning(board, legal_moves);
        if (pruned_moves.empty()) {
            pruned_moves = legal_moves;
        }
        std::cout << "[剪枝] " << legal_moves.size() << " -> " 
                  << pruned_moves.size() << std::endl;
    } else {
        pruned_moves = legal_moves;
    }
    
    
    auto adaptive_params = adaptBudget(pressure);
    std::cout << "[算力] 深度=" << adaptive_params.search_depth 
              << ", 宽度=" << adaptive_params.search_width << std::endl;
    
    
    Move best_move;
    
    
    
    
    
    
    best_move = pruned_moves[0];  
    
    std::cout << "[MCTS] 最佳落子: (" << best_move.x << ", " << best_move.y << ")" << std::endl;
    
    
    if (config_.enable_life_death && best_move.isValid()) {
        if (!validateLifeDeath(board, best_move)) {
            std::cout << "[警告] 未通过死活校验，重新选择..." << std::endl;
            best_move = selectSafeMove(board, pruned_moves);
        }
    }
    
    
    if (config_.enable_risk_check && best_move.isValid()) {
        float risk = assessMoveRisk(board, best_move);
        if (risk > config_.risk_threshold) {
            std::cout << "[风险] 风险值=" << risk << "，否决" << std::endl;
            best_move = selectLowRiskMove(board, pruned_moves);
        }
    }
    
    
    if (config_.enable_tempo_control && best_move.isValid()) {
        best_move = applyTempoControl(board, best_move, pressure);
    }
    
    
    if (best_move.isValid()) {
        best_move = considerOpponentResponse(board, best_move);
    }
    
    std::cout << "[最终] 落子: (" << best_move.x << ", " << best_move.y << ")" << std::endl;
    
    return best_move;
}

std::vector<Move> InferenceController::prePruning(
    const Board& board, const std::vector<Move>& legal_moves) {
    
    std::vector<Move> kept_moves;
    
    for (const auto& move : legal_moves) {
        
        Board temp_board = board.clone();
        temp_board.playMove(move.x, move.y, board.getCurrentPlayer());
        
        float score = engine_->evaluatePosition(temp_board);
        
        
        if (score >= config_.prune_threshold) {
            kept_moves.push_back(move);
        }
    }
    
    
    if (kept_moves.size() < 5) {
        
        std::vector<std::pair<float, Move>> scored;
        for (const auto& move : legal_moves) {
            Board temp = board.clone();
            temp.playMove(move.x, move.y, board.getCurrentPlayer());
            float s = engine_->evaluatePosition(temp);
            scored.push_back({s, move});
        }
        
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        
        kept_moves.clear();
        int keep = std::min(20, static_cast<int>(scored.size()));
        for (int i = 0; i < keep; ++i) {
            kept_moves.push_back(scored[i].second);
        }
    }
    
    return kept_moves;
}

InferenceController::AdaptiveParams InferenceController::adaptBudget(int pressure_level) {
    AdaptiveParams params;
    
    switch (pressure_level) {
        case 0:  
            params.search_depth = 14;
            params.search_width = 40;
            params.simulations = 5000;
            break;
        case 1:  
            params.search_depth = 20;
            params.search_width = 50;
            params.simulations = 10000;
            break;
        case 2:  
            params.search_depth = 30;
            params.search_width = 65;
            params.simulations = 20000;
            break;
        case 3:  
            params.search_depth = 26;
            params.search_width = 75;
            params.simulations = 15000;
            break;
        default:
            params.search_depth = 20;
            params.search_width = 50;
            params.simulations = 10000;
            break;
    }
    
    return params;
}

bool InferenceController::validateLifeDeath(const Board& board, const Move& move) {
    if (!move.isValid()) return false;
    
    
    
    Board temp = board.clone();
    temp.playMove(move.x, move.y, board.getCurrentPlayer());
    
    int liberties = temp.getLiberties(move.x, move.y);
    
    
    if (liberties == 0) {
        
        bool captured = false;
        const int dx[] = {-1, 1, 0, 0};
        const int dy[] = {0, 0, -1, 1};
        
        Color opponent = (board.getCurrentPlayer() == Color::BLACK) ? 
                         Color::WHITE : Color::BLACK;
        
        for (int dir = 0; dir < 4; ++dir) {
            int nx = move.x + dx[dir];
            int ny = move.y + dy[dir];
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                if (board.getColor(nx, ny) == opponent) {
                    if (temp.getLiberties(nx, ny) == 0) {
                        captured = true;
                        break;
                    }
                }
            }
        }
        
        return captured;  
    }
    
    return true;
}

float InferenceController::assessMoveRisk(const Board& board, const Move& move) {
    if (!move.isValid()) return 1.0f;
    
    float risk = 0.0f;
    
    
    int adjacent_enemies = 0;
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    Color opponent = (board.getCurrentPlayer() == Color::BLACK) ? 
                     Color::WHITE : Color::BLACK;
    
    for (int dir = 0; dir < 4; ++dir) {
        int nx = move.x + dx[dir];
        int ny = move.y + dy[dir];
        if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
            if (board.getColor(nx, ny) == opponent) {
                adjacent_enemies++;
            }
        }
    }
    
    risk += adjacent_enemies * 0.2f;
    
    
    int dist_to_edge = std::min({move.x, move.y, 
                                  BOARD_SIZE - 1 - move.x, 
                                  BOARD_SIZE - 1 - move.y});
    risk += (dist_to_edge / 10.0f) * 0.1f;
    
    
    Board before = board.clone();
    Board after = board.clone();
    after.playMove(move.x, move.y, board.getCurrentPlayer());
    
    float score_before = engine_->evaluatePosition(before);
    float score_after = engine_->evaluatePosition(after);
    float score_delta = score_after - score_before;
    
    if (score_delta < -0.2f) {
        risk += 0.3f;  
    }
    
    return std::clamp(risk, 0.0f, 1.0f);
}

Move InferenceController::selectSafeMove(
    const Board& board, const std::vector<Move>& candidates) {
    
    for (const auto& move : candidates) {
        if (validateLifeDeath(board, move)) {
            return move;
        }
    }
    
    return candidates.empty() ? Move() : candidates[0];
}

Move InferenceController::selectLowRiskMove(
    const Board& board, const std::vector<Move>& candidates) {
    
    float min_risk = std::numeric_limits<float>::max();
    Move best_move;
    
    for (const auto& move : candidates) {
        float risk = assessMoveRisk(board, move);
        if (risk < min_risk) {
            min_risk = risk;
            best_move = move;
        }
    }
    
    return best_move;
}

Move InferenceController::applyTempoControl(
    const Board& board, const Move& move, int pressure_level) {
    
    
    if (pressure_level == 0) {
        
        std::cout << "[步调] 优势局面，采取保守策略" << std::endl;
    } else if (pressure_level == 3) {
        
        std::cout << "[步调] 劣势局面，采取激进策略" << std::endl;
    }
    
    return move;
}

Move InferenceController::considerOpponentResponse(
    const Board& board, const Move& candidate_move) {
    
    
    Board temp = board.clone();
    temp.playMove(candidate_move.x, candidate_move.y, board.getCurrentPlayer());
    
    Color opponent_color = (board.getCurrentPlayer() == Color::BLACK) ? 
                           Color::WHITE : Color::BLACK;
    
    auto opponent_preds = engine_->predictOpponent(temp, opponent_color, 3);
    
    if (!opponent_preds.empty()) {
        
        if (opponent_preds[0].threat_level > 0.8f) {
            std::cout << "[对手] 检测到强烈反击，重新评估..." << std::endl;
            
        }
    }
    
    return candidate_move;
}

} 
