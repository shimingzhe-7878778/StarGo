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
#include <map>

namespace GoAI {

class WorldModel {
public:
    WorldModel();
    ~WorldModel();
    
    
    struct StateTransition {
        BoardHash next_state_hash;    
        float probability;             
        std::vector<float> feature_delta; 
        float immediate_reward;        
    };
    
    StateTransition predictTransition(const Board& current_board, const Move& move) const;
    
    
    struct RolloutResult {
        BoardHash final_state_hash;
        float cumulative_reward;      
        float value_estimate;         
        int steps;                    
    };
    
    RolloutResult imagineRollout(const Board& start_board, 
                                 const std::vector<Move>& moves) const;
    
    
    struct OpponentAction {
        Move move;
        float probability;
        float threat_level;  
    };
    
    std::vector<OpponentAction> predictOpponentActions(
        const Board& board, 
        Color opponent_color, 
        int top_k = 5
    ) const;
    
    
    struct StrategicPlan {
        std::vector<BoardHash> key_states;  
        std::vector<float> state_values;    
        float expected_outcome;             
        std::string strategy_description;   
    };
    
    StrategicPlan planAhead(const Board& board, int horizon = 10) const;
    
    
    struct GameRecord {
        std::vector<Board> states;
        std::vector<Move> actions;
        std::vector<float> rewards;
    };
    
    void train(const std::vector<GameRecord>& game_records, int epochs = 10);
    
    
    bool save(const std::string& filepath) const;
    bool load(const std::string& filepath);
    
private:
    
    
    
    struct TransitionNetwork {
        std::vector<std::vector<float>> weights;
        std::vector<float> biases;
    };
    
    TransitionNetwork transitionNet;
    
    
    struct RewardNetwork {
        std::vector<std::vector<float>> weights;
        std::vector<float> biases;
    };
    
    RewardNetwork rewardNet;
    
    
    struct OpponentModel {
        std::vector<std::vector<float>> policy_weights;
        std::map<BoardHash, std::vector<Move>> opening_book; 
    };
    
    OpponentModel opponentModel;
    
    
    std::vector<float> encodeState(const Board& board) const;
    std::vector<float> encodeMove(const Move& move) const;
    float computeReward(const Board& before, const Board& after, Color player) const;
};

} 
