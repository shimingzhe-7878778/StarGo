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
#include <memory>
#include <string>

namespace GoAI {

class GoEngine;

class InferenceController {
public:
    InferenceController(std::shared_ptr<GoEngine> engine);
    ~InferenceController();
    
    
    Move think(const Board& board, int time_budget_ms = 3000);
    
    
    struct Config {
        float prune_threshold = 0.3f;        
        float risk_threshold = 0.8f;         
        int consecutive_high = 3;            
        float high_score_threshold = 0.7f;   
        bool enable_pruning = true;          
        bool enable_risk_check = true;       
        bool enable_life_death = true;       
        bool enable_tempo_control = true;    
    };
    
    void setConfig(const Config& config);
    const Config& getConfig() const { return config_; }
    
private:
    std::shared_ptr<GoEngine> engine_;
    Config config_;
    
    
    
    
    std::vector<Move> prePruning(const Board& board, 
                                 const std::vector<Move>& legal_moves);
    
    
    struct AdaptiveParams {
        int search_depth;
        int search_width;
        int simulations;
    };
    
    AdaptiveParams adaptBudget(int pressure_level);
    
    
    bool validateLifeDeath(const Board& board, const Move& move);
    
    
    float assessMoveRisk(const Board& board, const Move& move);
    
    
    Move selectSafeMove(const Board& board, const std::vector<Move>& candidates);
    
    
    Move selectLowRiskMove(const Board& board, const std::vector<Move>& candidates);
    
    
    Move applyTempoControl(const Board& board, const Move& move, int pressure_level);
    
    
    Move considerOpponentResponse(const Board& board, const Move& candidate_move);
};

} 
