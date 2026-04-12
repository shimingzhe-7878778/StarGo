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
#include "neural_network.h"
#include "world_model.h"
#include <vector>
#include <memory>
#include <deque>

namespace GoAI {

class AGSEvaluator {
public:
    AGSEvaluator();
    ~AGSEvaluator();
    
    
    bool loadNeuralNetwork(const std::string& model_path);
    
    
    float calibrateWithWorldModel(const Board& board, 
                                  const WorldModel& world_model,
                                  int horizon = 5) const;
    
    
    float evaluatePosition(const Board& board) const;
    
    
    float quickScore(const Board& board, const Move& move) const;
    
    
    float assessRisk(const Board& board, const Move& move) const;
    
    
    PressureLevel getPressureLevel(const Board& board, float idealScore = 0.5f) const;
    
    
    GamePhase detectGamePhase(const Board& board) const;
    
    
    bool checkLifeAndDeath(const Board& board, const Move& move) const;
    
    
    bool isCriticalNode(float currentScore, float previousScore, float threshold = 0.1f) const;
    
private:
    
    std::unique_ptr<NeuralNetwork> neural_network_;
    bool use_neural_network_ = false;
    
    
    mutable std::deque<float> score_history_;
    static constexpr size_t HISTORY_SIZE = 5;  
    mutable float last_score_ = 0.5f;
    
    
    float smoothScore(float current_score) const;
    
    
    float heuristicEvaluate(const Board& board) const;
    
    struct PositionFeatures {
        float territoryBlack;  
        float territoryWhite;  
        int influence[BOARD_SIZE][BOARD_SIZE];  
        int stoneCountBlack;
        int stoneCountWhite;
        float mobility;  
    };
    
    PositionFeatures extractFeatures(const Board& board) const;
    
    
    float scoreFromFeatures(const PositionFeatures& features) const;
};

} 
