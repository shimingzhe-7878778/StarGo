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
#include "ags_evaluator.h"
#include <vector>
#include <memory>
#include <atomic>

namespace GoAI {

struct MCTSNode {
    Board board;
    Move move;  
    Color player;  
    
    int visits;
    float valueSum;  
    float priorProbability;  
    
    std::vector<std::unique_ptr<MCTSNode>> children;
    MCTSNode* parent;
    
    bool isTerminal;  
    bool fullyExpanded;  
    
    
    float agsScore;  
    int consecutiveHighScores;  
    
    MCTSNode(const Board& b, const Move& m, Color p, MCTSNode* par = nullptr);
    
    float getValue() const;  
    float getUCB(float explorationConstant) const;  
};

class MCTSEngine {
public:
    MCTSEngine(std::shared_ptr<AGSEvaluator> evaluator);
    
    
    Move search(const Board& board, int timeBudgetMs, float cpuAllocation = 0.45f);
    
    
    void setSearchParams(int depth, int width, float explorationRate, float pruneThreshold);
    
    
    struct SearchStats {
        int totalSimulations;
        int prunedNodes;
        int expandedNodes;
        float averageDepth;
    };
    SearchStats getStats() const { return stats; }
    
private:
    std::shared_ptr<AGSEvaluator> agsEvaluator;
    
    
    int maxDepth;
    int maxWidth;
    float explorationConstant;
    float pruneThreshold;
    
    
    SearchStats stats;
    
    
    MCTSNode* select(MCTSNode* node);
    std::unique_ptr<MCTSNode> expand(MCTSNode* node);
    float simulate(const Board& board, int depth);
    void backpropagate(MCTSNode* node, float value);
    
    
    MCTSNode* bestChild(MCTSNode* node, float explorationConstant);
    std::vector<Move> getCandidateMoves(const Board& board);
    
    
    enum class SearchMode {
        OPENING_WIDE,      
        MIDDLE_BALANCED,   
        FIGHTING_DEEP,     
        ENDGAME_PRECISE    
    };
    
    SearchMode detectSearchMode(const Board& board);
    void adaptSearchStrategy(SearchMode mode);
};

} 
