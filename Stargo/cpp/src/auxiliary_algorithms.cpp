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




#include "auxiliary_algorithms.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace GoAI {

AuxiliaryAlgorithms::AuxiliaryAlgorithms() {}

AuxiliaryAlgorithms::~AuxiliaryAlgorithms() {}

float AuxiliaryAlgorithms::recognizeLocalShape(const Board& board, int x, int y) const {
    
    Color center = board.getColor(x, y);
    if (center == Color::EMPTY) return 0.0f;
    
    int friendlyCount = 0;
    int enemyCount = 0;
    
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                Color c = board.getColor(nx, ny);
                if (c == center) friendlyCount++;
                else if (c != Color::EMPTY) enemyCount++;
            }
        }
    }
    
    
    float ratio = static_cast<float>(friendlyCount) / (friendlyCount + enemyCount + 1);
    return ratio;
}

bool AuxiliaryAlgorithms::quickLifeDeathCheck(const Board& board, int x, int y) const {
    Color color = board.getColor(x, y);
    if (color == Color::EMPTY) return false;
    
    
    int liberties = board.getLiberties(x, y);
    if (liberties > 0) return true;
    
    
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    Color opponent = (color == Color::BLACK) ? Color::WHITE : Color::BLACK;
    
    for (int d = 0; d < 4; ++d) {
        int nx = x + dx[d], ny = y + dy[d];
        if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
            if (board.getColor(nx, ny) == opponent) {
                if (board.getLiberties(nx, ny) == 0) {
                    return true;  
                }
            }
        }
    }
    
    return false;
}

bool AuxiliaryAlgorithms::checkHashCollision(const Board& board) const {
    uint64_t hash = computeZobristHash(board);
    
    for (auto cached : hashCache_) {
        if (cached == hash) {
            return true;
        }
    }
    
    
    if (hashCache_.size() >= MAX_CACHE_SIZE) {
        hashCache_.erase(hashCache_.begin());
    }
    hashCache_.push_back(hash);
    
    return false;
}

float AuxiliaryAlgorithms::evaluateBranchStability(
    const Board& , const std::vector<float>& scoreHistory) const {
    
    if (scoreHistory.size() < 3) return 0.5f;
    
    
    float mean = std::accumulate(scoreHistory.begin(), scoreHistory.end(), 0.0f) / scoreHistory.size();
    float variance = 0.0f;
    for (float s : scoreHistory) {
        variance += (s - mean) * (s - mean);
    }
    variance /= scoreHistory.size();
    
    
    float stability = 1.0f / (1.0f + variance * 10.0f);
    return stability;
}

float AuxiliaryAlgorithms::calculateGroupValue(const Board& board, int x, int y) const {
    Color color = board.getColor(x, y);
    if (color == Color::EMPTY) return 0.0f;
    
    
    int liberties = board.getLiberties(x, y);
    int groupSize = 1;
    
    
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    for (int d = 0; d < 4; ++d) {
        int nx = x + dx[d], ny = y + dy[d];
        if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
            if (board.getColor(nx, ny) == color) {
                groupSize++;
            }
        }
    }
    
    float value = liberties * 0.3f + groupSize * 0.2f;
    return std::clamp(value, 0.0f, 1.0f);
}

float AuxiliaryAlgorithms::calculateAreaControl(
    const Board& board, int centerX, int centerY, int radius) const {
    
    int friendlyCount = 0;
    int totalCount = 0;
    Color player = board.getCurrentPlayer();
    
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            int nx = centerX + dx, ny = centerY + dy;
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                totalCount++;
                if (board.getColor(nx, ny) == player) {
                    friendlyCount++;
                }
            }
        }
    }
    
    return static_cast<float>(friendlyCount) / totalCount;
}

bool AuxiliaryAlgorithms::detectKoThreat(const Board& board) const {
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            Color color = board.getColor(i, j);
            if (color != Color::EMPTY) {
                int liberties = board.getLiberties(i, j);
                if (liberties == 1) {
                    
                    return true;
                }
            }
        }
    }
    return false;
}

float AuxiliaryAlgorithms::calculateEndgameValue(const Board& board, int x, int y) const {
    
    
    
    int blackInfluence = 0, whiteInfluence = 0;
    
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                Color c = board.getColor(nx, ny);
                if (c == Color::BLACK) blackInfluence++;
                else if (c == Color::WHITE) whiteInfluence++;
            }
        }
    }
    
    float value = std::abs(blackInfluence - whiteInfluence) * 0.5f;
    return std::clamp(value, 0.0f, 10.0f);  
}

bool AuxiliaryAlgorithms::rejectHighRiskPath(
    const Board& , const std::vector<Move>& path) const {
    
    if (path.empty()) return true;
    
    
    for (const auto& move : path) {
        if (!move.isValid()) return true;
        
        
        int distToEdge = std::min({move.x, move.y, 
                                   BOARD_SIZE - 1 - move.x, 
                                   BOARD_SIZE - 1 - move.y});
        if (distToEdge == 0) {
            
            return true;
        }
    }
    
    return false;
}

bool AuxiliaryAlgorithms::detectBasicBlunder(const Board& board, const Move& move) const {
    if (!move.isValid()) return true;
    
    
    Board temp = board.clone();
    temp.playMove(move.x, move.y, board.getCurrentPlayer());
    
    int liberties = temp.getLiberties(move.x, move.y);
    if (liberties == 0) {
        
        bool captures = false;
        const int dx[] = {-1, 1, 0, 0};
        const int dy[] = {0, 0, -1, 1};
        Color opponent = (board.getCurrentPlayer() == Color::BLACK) ? 
                         Color::WHITE : Color::BLACK;
        
        for (int d = 0; d < 4; ++d) {
            int nx = move.x + dx[d], ny = move.y + dy[d];
            if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                if (board.getColor(nx, ny) == opponent) {
                    if (temp.getLiberties(nx, ny) == 0) {
                        captures = true;
                        break;
                    }
                }
            }
        }
        
        if (!captures) {
            return true;  
        }
    }
    
    return false;
}

float AuxiliaryAlgorithms::markCriticalNode(const Board& , float scoreVariance) const {
    
    float criticality = std::min(scoreVariance * 5.0f, 1.0f);
    return criticality;
}

bool AuxiliaryAlgorithms::shouldAvoidTrap(const Board& , float currentScore) const {
    
    return currentScore < 0.2f;
}

float AuxiliaryAlgorithms::predictHardwareLoad(int ) const {
    
    return 0.6f;
}

int AuxiliaryAlgorithms::suggestDepthRollback(int currentDepth, float loadPercentage) const {
    if (loadPercentage > 0.9f) {
        return std::max(5, currentDepth - 5);
    } else if (loadPercentage > 0.8f) {
        return std::max(5, currentDepth - 3);
    }
    return currentDepth;
}

AuxiliaryAlgorithms::ResourceAllocation 
AuxiliaryAlgorithms::suggestResourceAllocation(int pressureLevel, bool isTraining) const {
    
    ResourceAllocation alloc;
    
    if (isTraining) {
        
        alloc.mctsRatio = 0.50f;
        alloc.nnRatio = 0.15f;
        alloc.auxiliaryRatio = 0.30f;
        alloc.reserveRatio = 0.05f;
    } else {
        
        switch (pressureLevel) {
            case 0:  
                alloc.mctsRatio = 0.40f;
                alloc.nnRatio = 0.15f;
                alloc.auxiliaryRatio = 0.40f;
                alloc.reserveRatio = 0.05f;
                break;
            case 1:  
                alloc.mctsRatio = 0.45f;
                alloc.nnRatio = 0.15f;
                alloc.auxiliaryRatio = 0.35f;
                alloc.reserveRatio = 0.05f;
                break;
            case 2:  
                alloc.mctsRatio = 0.50f;
                alloc.nnRatio = 0.15f;
                alloc.auxiliaryRatio = 0.30f;
                alloc.reserveRatio = 0.05f;
                break;
            case 3:  
                alloc.mctsRatio = 0.45f;
                alloc.nnRatio = 0.15f;
                alloc.auxiliaryRatio = 0.35f;
                alloc.reserveRatio = 0.05f;
                break;
            default:
                alloc.mctsRatio = 0.45f;
                alloc.nnRatio = 0.15f;
                alloc.auxiliaryRatio = 0.35f;
                alloc.reserveRatio = 0.05f;
        }
    }
    
    return alloc;
}

std::vector<std::string> AuxiliaryAlgorithms::scheduleAlgorithmPriority(
    const Board& board, int phase) const {
    
    std::vector<std::string> priority;
    
    
    if (phase == 0) {
        priority = {"shape_recognition", "area_control", "opening_risk_check"};
    }
    
    else if (phase == 1) {
        priority = {"life_death", "group_value", "ko_detection", "critical_node"};
    }
    
    else if (phase == 2) {
        priority = {"life_death", "blunder_check", "high_risk_reject", "critical_node"};
    }
    
    else {
        priority = {"endgame_value", "area_control", "blunder_check"};
    }
    
    return priority;
}

uint64_t AuxiliaryAlgorithms::computeZobristHash(const Board& board) const {
    
    uint64_t hash = 0;
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            Color color = board.getColor(i, j);
            if (color != Color::EMPTY) {
                
                hash ^= static_cast<uint64_t>(i * BOARD_SIZE + j + static_cast<int>(color)) * 2654435761ULL;
            }
        }
    }
    
    return hash;
}

} 
