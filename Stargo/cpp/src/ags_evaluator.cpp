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




#include "ags_evaluator.h"
#include <cmath>
#include <algorithm>
#include <iostream>

namespace GoAI {

AGSEvaluator::AGSEvaluator() {
    
    neural_network_ = std::make_unique<NeuralNetwork>();
    use_neural_network_ = false;  
}

AGSEvaluator::~AGSEvaluator() {
    
}

bool AGSEvaluator::loadNeuralNetwork(const std::string& model_path) {
    try {
        if (neural_network_->loadWeights(model_path)) {
            use_neural_network_ = true;
            std::cout << "[AGS] ✓ 神经网络模型加载成功: " << model_path << std::endl;
            std::cout << "[AGS]   模型信息: " << neural_network_->getModelInfo() << std::endl;
            return true;
        }
    } catch (const std::exception& e) {
        std::cerr << "[AGS] ✗ 神经网络模型加载失败: " << e.what() << std::endl;
    }
    
    use_neural_network_ = false;
    std::cerr << "[AGS] ⚠ 切换到fallback启发式评估" << std::endl;
    return false;
}

float AGSEvaluator::calibrateWithWorldModel(const Board& board, 
                                           const WorldModel& world_model,
                                           int horizon) const {
    
    float base_score = evaluatePosition(board);
    
    
    try {
        auto plan = world_model.planAhead(board, horizon);
        
        
        float long_term_value = plan.expected_outcome;
        
        
        float calibrated = 0.6f * base_score + 0.4f * long_term_value;
        
        std::cout << "[AGS-WM] 校准: " << base_score << " -> " << calibrated 
                  << " (长期=" << long_term_value << ")" << std::endl;
        
        return std::clamp(calibrated, 0.0f, 1.0f);
        
    } catch (...) {
        std::cerr << "[AGS-WM] 世界模型校准异常，使用基础评分" << std::endl;
        return base_score;
    }
}

float AGSEvaluator::evaluatePosition(const Board& board) const {
    float raw_score;
    
    
    if (use_neural_network_ && neural_network_->isLoaded()) {
        try {
            raw_score = neural_network_->evaluateValue(board);
        } catch (...) {
            std::cerr << "[AGS] 神经网络推理异常，切换到fallback" << std::endl;
            raw_score = heuristicEvaluate(board);
        }
    } else {
        
        raw_score = heuristicEvaluate(board);
    }
    
    
    float smoothed_score = smoothScore(raw_score);
    
    return smoothed_score;
}

float AGSEvaluator::quickScore(const Board& board, const Move& move) const {
    if (!move.isValid()) {
        return 0.0f;
    }
    
    
    Board tempBoard = board.clone();
    tempBoard.playMove(move.x, move.y, board.getCurrentPlayer());
    
    auto features = extractFeatures(tempBoard);
    float baseScore = scoreFromFeatures(features);
    
    
    int liberties = tempBoard.getLiberties(move.x, move.y);
    float libertyBonus = std::min(liberties / 10.0f, 0.1f);
    
    
    int capturedStones = 0;
    Color opponent = (board.getCurrentPlayer() == Color::BLACK) ? Color::WHITE : Color::BLACK;
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    for (int dir = 0; dir < 4; ++dir) {
        int nx = move.x + dx[dir];
        int ny = move.y + dy[dir];
        if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
            if (tempBoard.getColor(nx, ny) == opponent) {
                if (tempBoard.getLiberties(nx, ny) == 0) {
                    capturedStones++;
                }
            }
        }
    }
    
    float captureBonus = capturedStones * 0.2f;
    
    return std::clamp(baseScore + libertyBonus + captureBonus, 0.0f, 1.0f);
}

float AGSEvaluator::assessRisk(const Board& board, const Move& move) const {
    if (!move.isValid()) {
        return 1.0f;  
    }
    
    float risk = 0.0f;
    
    
    Board tempBoard = board.clone();
    tempBoard.playMove(move.x, move.y, board.getCurrentPlayer());
    int liberties = tempBoard.getLiberties(move.x, move.y);
    
    if (liberties <= 1) {
        risk += 0.5f;  
    }
    
    
    Color opponent = (board.getCurrentPlayer() == Color::BLACK) ? Color::WHITE : Color::BLACK;
    int enemyStonesNearby = 0;
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            int nx = move.x + dx, ny = move.y + dy;
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                if (board.getColor(nx, ny) == opponent) {
                    enemyStonesNearby++;
                }
            }
        }
    }
    
    if (enemyStonesNearby > 4) {
        risk += 0.3f;
    }
    
    return std::min(risk, 1.0f);
}

PressureLevel AGSEvaluator::getPressureLevel(const Board& board, float idealScore) const {
    float currentScore = evaluatePosition(board);
    float diff = std::abs(currentScore - idealScore);
    
    if (diff < 0.1f) {
        return PressureLevel::BALANCED;
    } else if (diff < 0.25f) {
        return PressureLevel::CRITICAL;
    } else if (currentScore > idealScore) {
        return PressureLevel::ADVANTAGE;
    } else {
        return PressureLevel::DISADVANTAGE;
    }
}

GamePhase AGSEvaluator::detectGamePhase(const Board& board) const {
    int stoneCount = 0;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            if (board.getColor(i, j) != Color::EMPTY) {
                stoneCount++;
            }
        }
    }
    
    
    if (stoneCount < 30) {
        return GamePhase::OPENING;
    } else if (stoneCount < 80) {
        return GamePhase::MIDDLEGAME;
    } else if (stoneCount < 120) {
        return GamePhase::FIGHTING;
    } else {
        return GamePhase::ENDGAME;
    }
}

bool AGSEvaluator::checkLifeAndDeath(const Board& board, const Move& move) const {
    if (!move.isValid()) {
        return false;
    }
    
    
    Board tempBoard = board.clone();
    tempBoard.playMove(move.x, move.y, board.getCurrentPlayer());
    
    
    int liberties = tempBoard.getLiberties(move.x, move.y);
    if (liberties == 0) {
        return false;  
    }
    
    
    Color opponent = (board.getCurrentPlayer() == Color::BLACK) ? Color::WHITE : Color::BLACK;
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    for (int dir = 0; dir < 4; ++dir) {
        int nx = move.x + dx[dir];
        int ny = move.y + dy[dir];
        if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
            if (tempBoard.getColor(nx, ny) == opponent) {
                int oppLiberties = tempBoard.getLiberties(nx, ny);
                if (oppLiberties == 1) {
                    
                    return true;
                }
            }
        }
    }
    
    return liberties >= 2;  
}

bool AGSEvaluator::isCriticalNode(float currentScore, float previousScore, float threshold) const {
    return std::abs(currentScore - previousScore) > threshold;
}

float AGSEvaluator::smoothScore(float current_score) const {
    
    score_history_.push_back(current_score);
    if (score_history_.size() > HISTORY_SIZE) {
        score_history_.pop_front();
    }
    
    
    float weighted_sum = 0.0f;
    float weight_total = 0.0f;
    
    size_t i = 0;
    for (auto it = score_history_.rbegin(); it != score_history_.rend(); ++it, ++i) {
        float weight = 1.0f / (1.0f + i * 0.5f);  
        weighted_sum += (*it) * weight;
        weight_total += weight;
    }
    
    float smoothed = weighted_sum / weight_total;
    last_score_ = smoothed;
    
    return smoothed;
}

float AGSEvaluator::heuristicEvaluate(const Board& board) const {
    auto features = extractFeatures(board);
    return scoreFromFeatures(features);
}

AGSEvaluator::PositionFeatures AGSEvaluator::extractFeatures(const Board& board) const {
    PositionFeatures features{};
    features.stoneCountBlack = 0;
    features.stoneCountWhite = 0;
    features.territoryBlack = 0.0f;
    features.territoryWhite = 0.0f;
    features.mobility = 0.0f;
    
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            Color color = board.getColor(i, j);
            if (color == Color::BLACK) {
                features.stoneCountBlack++;
                features.territoryBlack += 1.0f;
            } else if (color == Color::WHITE) {
                features.stoneCountWhite++;
                features.territoryWhite += 1.0f;
            }
        }
    }
    
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            features.influence[i][j] = 0;
            
            Color color = board.getColor(i, j);
            if (color != Color::EMPTY) {
                int influence = (color == Color::BLACK) ? 1 : -1;
                
                
                for (int dx = -2; dx <= 2; ++dx) {
                    for (int dy = -2; dy <= 2; ++dy) {
                        int nx = i + dx, ny = j + dy;
                        if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                            float dist = std::sqrt(dx*dx + dy*dy);
                            if (dist > 0) {
                                features.influence[nx][ny] += influence / (dist * dist);
                            }
                        }
                    }
                }
            }
        }
    }
    
    
    auto legalMoves = board.getLegalMoves();
    features.mobility = static_cast<float>(legalMoves.size()) / BOARD_AREA;
    
    return features;
}

float AGSEvaluator::scoreFromFeatures(const PositionFeatures& features) const {
    float totalStones = features.stoneCountBlack + features.stoneCountWhite;
    if (totalStones == 0) {
        return 0.5f;  
    }
    
    
    
    
    float territoryDiff = (features.territoryBlack - features.territoryWhite) / BOARD_AREA;
    
    
    float stoneDiff = static_cast<float>(features.stoneCountBlack - features.stoneCountWhite) / totalStones;
    
    
    float influenceSum = 0.0f;
    int count = 0;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            influenceSum += features.influence[i][j];
            count++;
        }
    }
    float influenceAdvantage = influenceSum / (count * 2.0f);  
    
    
    float mobilityScore = features.mobility - 0.5f;  
    
    
    float score = 0.5f + 
                  0.35f * territoryDiff +
                  0.20f * stoneDiff +
                  0.25f * influenceAdvantage +
                  0.20f * mobilityScore;
    
    return std::clamp(score, 0.0f, 1.0f);
}

} 
