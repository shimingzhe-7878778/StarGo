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
#include <vector>
#include <string>
#include <functional>

namespace GoAI {

class AuxiliaryAlgorithms {
public:
    AuxiliaryAlgorithms();
    ~AuxiliaryAlgorithms();
    
    
    
    
    float recognizeLocalShape(const Board& board, int x, int y) const;
    
    
    bool quickLifeDeathCheck(const Board& board, int x, int y) const;
    
    
    bool checkHashCollision(const Board& board) const;
    
    
    float evaluateBranchStability(const Board& board, const std::vector<float>& scoreHistory) const;
    
    
    
    
    float calculateGroupValue(const Board& board, int x, int y) const;
    
    
    float calculateAreaControl(const Board& board, int centerX, int centerY, int radius = 3) const;
    
    
    bool detectKoThreat(const Board& board) const;
    
    
    float calculateEndgameValue(const Board& board, int x, int y) const;
    
    
    
    
    bool rejectHighRiskPath(const Board& board, const std::vector<Move>& path) const;
    
    
    bool detectBasicBlunder(const Board& board, const Move& move) const;
    
    
    float markCriticalNode(const Board& board, float scoreVariance) const;
    
    
    bool shouldAvoidTrap(const Board& board, float currentScore) const;
    
    
    
    
    float predictHardwareLoad(int lookAheadSteps = 3) const;
    
    
    int suggestDepthRollback(int currentDepth, float loadPercentage) const;
    
    
    struct ResourceAllocation {
        float mctsRatio;
        float nnRatio;
        float auxiliaryRatio;
        float reserveRatio;
    };
    
    ResourceAllocation suggestResourceAllocation(int pressureLevel, bool isTraining = false) const;
    
    
    std::vector<std::string> scheduleAlgorithmPriority(
        const Board& board, int phase) const;

private:
    
    mutable std::vector<uint64_t> hashCache_;
    static constexpr size_t MAX_CACHE_SIZE = 10000;
    
    
    uint64_t computeZobristHash(const Board& board) const;
};

} 
