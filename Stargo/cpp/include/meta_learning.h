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
#include <map>
#include <string>
#include <functional>

namespace GoAI {

class MetaLearningModule {
public:
    MetaLearningModule();
    ~MetaLearningModule();
    
    
    
    struct HardwareMetrics {
        float cpu_usage;           
        float gpu_usage;           
        float memory_usage;        
        float temperature;         
        int available_threads;     
        size_t available_memory;   
    };
    
    
    std::map<std::string, float> adaptResourceAllocation(
        const HardwareMetrics& metrics, bool is_training);
    
    
    float predictFutureLoad(int look_ahead_steps = 3);
    
    
    int emergencyDepthRollback(int current_depth, float load_percentage);
    
    
    
    struct BoardFeatures {
        std::vector<float> global_features;    
        std::vector<float> local_features;     
        float position_score;                  
        int game_phase;                        
    };
    
    
    std::map<Move, float> optimizeMoveStrategy(
        const Board& board, const BoardFeatures& features);
    
    
    void updateDecisionPolicy(const Board& state, const Move& action, float reward);
    
    
    BoardFeatures extractBoardFeatures(const Board& board);
    
    
    
    struct MCTSParams {
        int search_depth;          
        int search_width;          
        float exploration_rate;    
        float prune_threshold;     
        bool aggressive_search;    
    };
    
    
    MCTSParams learnOptimalParams(const Board& board, 
                                   PressureLevel pressure_level,
                                   GamePhase game_phase);
    
    
    void updateParamStrategy(const MCTSParams& params, float outcome);
    
    
    MCTSParams getCurrentParams() const { return current_params_; }
    
    
    
    
    void switchToTrainingMode();
    
    
    void switchToInferenceMode();
    
    
    bool saveLearnedPolicies(const std::string& filepath);
    
    
    bool loadLearnedPolicies(const std::string& filepath);
    
private:
    
    struct HardwareState {
        std::vector<float> historical_load;  
        float learning_rate;                 
        std::map<std::string, float> allocation_weights;  
    };
    
    
    struct DecisionState {
        std::vector<std::vector<float>> policy_network;  
        std::vector<float> value_network;                
        float exploration_bonus;                         
    };
    
    
    struct ParamState {
        std::map<std::string, std::vector<float>> param_history;  
        std::map<std::string, float> param_gradients;             
        float adaptation_rate;                                    
    };
    
    HardwareState hw_state_;
    DecisionState decision_state_;
    ParamState param_state_;
    
    MCTSParams current_params_;
    bool is_training_mode_;
    
    
    void initializeDefaultParams();
    void onlineUpdateWeights(std::vector<float>& weights, 
                            const std::vector<float>& gradient,
                            float learning_rate);
};

} 
