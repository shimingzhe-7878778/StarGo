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




#include "inference_optimizer.h"
#include "ags_evaluator.h"
#include "hardware_adapter.h"
#include <algorithm>
#include <chrono>
#include <iostream>

namespace GoAI {

InferenceOptimizer::InferenceOptimizer() {
    
}

std::vector<Move> InferenceOptimizer::prePruning(const Board& board,
                                                   const std::vector<Move>& candidates,
                                                   AGSEvaluator& evaluator,
                                                   float threshold) const {
    std::vector<Move> pruned;
    
    for (const auto& move : candidates) {
        float score = evaluator.quickScore(board, move);
        
        if (score >= threshold) {
            Move prunedMove = move;
            prunedMove.score = score;
            pruned.push_back(prunedMove);
        }
    }
    
    return pruned;
}

InferenceOptimizer::AdaptiveBudget InferenceOptimizer::adaptBudget(
    PressureLevel level, int baseDepth, int baseWidth) const {
    
    AdaptiveBudget budget;
    
    switch (level) {
        case PressureLevel::ADVANTAGE:
            
            budget.searchDepth = baseDepth * 0.7f;
            budget.searchWidth = baseWidth * 0.8f;
            budget.explorationRate = 1.0f;
            budget.aggressiveSearch = false;
            break;
            
        case PressureLevel::BALANCED:
            
            budget.searchDepth = baseDepth;
            budget.searchWidth = baseWidth;
            budget.explorationRate = 1.414f;
            budget.aggressiveSearch = false;
            break;
            
        case PressureLevel::CRITICAL:
            
            budget.searchDepth = baseDepth * 1.5f;
            budget.searchWidth = baseWidth * 1.3f;
            budget.explorationRate = 2.0f;
            budget.aggressiveSearch = true;
            break;
            
        case PressureLevel::DISADVANTAGE:
            
            budget.searchDepth = baseDepth * 1.3f;
            budget.searchWidth = baseWidth * 1.5f;
            budget.explorationRate = 2.5f;
            budget.aggressiveSearch = true;
            break;
    }
    
    return budget;
}

bool InferenceOptimizer::shouldPromoteBranch(float currentScore, int consecutiveCount,
                                              int requiredCount, float highThreshold) const {
    return currentScore >= highThreshold && consecutiveCount >= requiredCount;
}

bool InferenceOptimizer::validateLifeAndDeath(const Board& board, const Move& move,
                                               AGSEvaluator& evaluator) const {
    return evaluator.checkLifeAndDeath(board, move);
}

Move InferenceOptimizer::riskVeto(const Board& board, 
                                   const std::vector<Move>& topCandidates,
                                   AGSEvaluator& evaluator,
                                   float riskThreshold) const {
    for (const auto& candidate : topCandidates) {
        float risk = evaluator.assessRisk(board, candidate);
        
        if (risk < riskThreshold) {
            return candidate;  
        }
    }
    
    
    return topCandidates.empty() ? Move() : topCandidates[0];
}

InferenceOptimizer::SearchModeInfo InferenceOptimizer::getSearchMode(GamePhase phase) const {
    SearchModeInfo info;
    
    switch (phase) {
        case GamePhase::OPENING:
            info.depth = 10;
            info.width = 80;
            info.explorationRate = 2.0f;
            info.description = "布局模式：宽搜浅搜，快速把握全局方向";
            break;
            
        case GamePhase::MIDDLEGAME:
            info.depth = 20;
            info.width = 50;
            info.explorationRate = 1.414f;
            info.description = "中盘模式：均衡搜索，平衡深度与宽度";
            break;
            
        case GamePhase::FIGHTING:
            info.depth = 40;
            info.width = 20;
            info.explorationRate = 0.7f;
            info.description = "攻杀模式：窄搜极深，聚焦局部对杀";
            break;
            
        case GamePhase::ENDGAME:
            info.depth = 30;
            info.width = 30;
            info.explorationRate = 1.0f;
            info.description = "收官模式：极小范围精算，聚焦官子价值";
            break;
    }
    
    return info;
}

int InferenceOptimizer::adjustDepthForCriticalNode(int baseDepth, bool isCritical,
                                                    float boostFactor) const {
    if (isCritical) {
        return static_cast<int>(baseDepth * boostFactor);
    }
    return baseDepth;
}

bool InferenceOptimizer::shouldReuseCache(const Board& board, float currentScore,
                                           std::unordered_map<BoardHash, CacheEntry>& cache) const {
    BoardHash hash = board.getHash();
    
    auto it = cache.find(hash);
    if (it == cache.end()) {
        return false;  
    }
    
    const auto& entry = it->second;
    
    
    if (!entry.scoreHistory.empty()) {
        float avgHistoricalScore = 0.0f;
        for (float s : entry.scoreHistory) {
            avgHistoricalScore += s;
        }
        avgHistoricalScore /= entry.scoreHistory.size();
        
        
        if (currentScore >= avgHistoricalScore - 0.05f) {
            return true;
        }
    }
    
    return false;
}

void InferenceOptimizer::updateCache(const Board& board, float score, float value,
                                      std::unordered_map<BoardHash, CacheEntry>& cache) const {
    BoardHash hash = board.getHash();
    
    auto it = cache.find(hash);
    if (it == cache.end()) {
        CacheEntry entry;
        entry.hash = hash;
        entry.agsScore = score;
        entry.visits = 1;
        entry.value = value;
        entry.scoreHistory.push_back(score);
        entry.lastAccess = std::chrono::steady_clock::now();
        cache[hash] = entry;
    } else {
        it->second.visits++;
        it->second.value = value;
        it->second.scoreHistory.push_back(score);
        it->second.lastAccess = std::chrono::steady_clock::now();
        
        
        if (it->second.scoreHistory.size() > 10) {
            it->second.scoreHistory.pop_front();
        }
    }
}

std::vector<Move> InferenceOptimizer::filterDesperateMoves(
    const Board& board, const std::vector<Move>& candidates,
    AGSEvaluator& evaluator, PressureLevel level) const {
    
    if (level != PressureLevel::DISADVANTAGE) {
        return candidates;  
    }
    
    std::vector<std::pair<float, Move>> scoredMoves;
    
    for (const auto& move : candidates) {
        float score = evaluator.quickScore(board, move);
        float complexity = 0.0f;
        
        
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                int nx = move.x + dx, ny = move.y + dy;
                if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                    if (board.getColor(nx, ny) != Color::EMPTY) {
                        complexity += 1.0f;
                    }
                }
            }
        }
        
        
        float desperateScore = score * 0.3f + complexity * 0.7f;
        scoredMoves.push_back({desperateScore, move});
    }
    
    
    std::sort(scoredMoves.begin(), scoredMoves.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    
    std::vector<Move> filtered;
    int count = std::min(10, static_cast<int>(scoredMoves.size()));
    for (int i = 0; i < count; ++i) {
        filtered.push_back(scoredMoves[i].second);
    }
    
    return filtered;
}

Move InferenceOptimizer::selectWithTempo(const std::vector<Move>& candidates,
                                          PressureLevel level,
                                          AGSEvaluator& evaluator) const {
    if (candidates.empty()) {
        return Move();
    }
    
    std::vector<std::pair<float, Move>> scoredMoves;
    
    for (const auto& move : candidates) {
        float score = evaluator.quickScore(Board(), move);  
        float tempoScore = 0.0f;
        
        switch (level) {
            case PressureLevel::ADVANTAGE:
                
                tempoScore = score - evaluator.assessRisk(Board(), move);
                break;
                
            case PressureLevel::BALANCED:
            case PressureLevel::CRITICAL:
                
                tempoScore = score;
                break;
                
            case PressureLevel::DISADVANTAGE:
                
                tempoScore = score + (1.0f - evaluator.assessRisk(Board(), move));
                break;
        }
        
        scoredMoves.push_back({tempoScore, move});
    }
    
    
    auto best = std::max_element(scoredMoves.begin(), scoredMoves.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first < b.first;
                                  });
    
    return best->second;
}

int InferenceOptimizer::autoAdjustDepth(int currentDepth, bool isStable,
                                         HardwareAdapter& adapter,
                                         int maxDepth) const {
    
    if (isStable && currentDepth > 5) {
        currentDepth -= 2;
    }
    
    
    if (adapter.shouldDegrade()) {
        currentDepth = std::max(5, currentDepth - 5);
    }
    
    
    return std::min(currentDepth, maxDepth);
}

BoardHash InferenceOptimizer::computeHash(const Board& board) const {
    return board.getHash();
}

} 
