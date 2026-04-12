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
#include "types.h"
#include "board.h"
#include <unordered_map>
#include <deque>
#include <string>
#include <chrono>

namespace GoAI {

class AGSEvaluator;
class HardwareAdapter;

struct CacheEntry {
    BoardHash hash;
    float agsScore;
    int visits;
    float value;
    std::deque<float> scoreHistory;  
    std::chrono::steady_clock::time_point lastAccess;
};

class InferenceOptimizer {
public:
    InferenceOptimizer();
    
    
    std::vector<Move> prePruning(const Board& board, 
                                  const std::vector<Move>& candidates,
                                  class AGSEvaluator& evaluator,
                                  float threshold = 0.3f) const;
    
    
    struct AdaptiveBudget {
        int searchDepth;
        int searchWidth;
        float explorationRate;
        bool aggressiveSearch;  
    };
    
    AdaptiveBudget adaptBudget(PressureLevel level, int baseDepth, int baseWidth) const;
    
    
    bool shouldPromoteBranch(float currentScore, int consecutiveCount, 
                             int requiredCount = 3, float highThreshold = 0.7f) const;
    
    
    bool validateLifeAndDeath(const Board& board, const Move& move,
                              class AGSEvaluator& evaluator) const;
    
    
    Move riskVeto(const Board& board, const std::vector<Move>& topCandidates,
                  class AGSEvaluator& evaluator, float riskThreshold = 0.8f) const;
    
    struct SearchModeInfo {
        int depth;
        int width;
        float explorationRate;
        std::string description;
    };
    
    
    SearchModeInfo getSearchMode(GamePhase phase) const;
    
    
    int adjustDepthForCriticalNode(int baseDepth, bool isCritical, 
                                   float boostFactor = 1.5f) const;
    
    
    bool shouldReuseCache(const Board& board, float currentScore,
                          std::unordered_map<BoardHash, CacheEntry>& cache) const;
    
    void updateCache(const Board& board, float score, float value,
                     std::unordered_map<BoardHash, CacheEntry>& cache) const;
    
    
    std::vector<Move> filterDesperateMoves(const Board& board,
                                            const std::vector<Move>& candidates,
                                            class AGSEvaluator& evaluator,
                                            PressureLevel level) const;
    
    
    Move selectWithTempo(const std::vector<Move>& candidates,
                         PressureLevel level,
                         class AGSEvaluator& evaluator) const;
    
    
    int autoAdjustDepth(int currentDepth, bool isStable,
                        class HardwareAdapter& adapter,
                        int maxDepth = 20) const;
    
private:
    
    BoardHash computeHash(const Board& board) const;
};

} 
