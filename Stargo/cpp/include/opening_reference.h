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
#include <array>

namespace GoAI {

class OpeningReferenceModel {
public:
    OpeningReferenceModel();
    ~OpeningReferenceModel();
    
    
    std::vector<std::pair<Move, float>> getOpeningMoves(const Board& board, int max_moves = 10);
    
    
    bool shouldUseOpening(const Board& board) const;
    
    
    void setMaxOpeningMoves(int max_opening_moves);
    
    
    int getCurrentMoveCount(const Board& board) const;
    
    
    bool loadModel(const std::string& filepath);
    
    
    bool saveModel(const std::string& filepath) const;
    
    
    void updateFromSelfPlay(
        const std::vector<std::vector<Move>>& opening_sequences,
        float learning_rate = 0.001);
    
    
    float evaluateOpeningQuality(const Board& board) const;
    
    
    bool matchesKnownJoseki(const Board& board) const;
    
private:
    
    struct OpeningNetwork {
        
        std::vector<std::vector<std::vector<float>>> conv1_filters;  
        std::vector<float> conv1_bias;                               
        
        
        std::vector<std::vector<std::vector<float>>> conv2_filters;  
        std::vector<float> conv2_bias;                               
        
        
        std::vector<std::vector<float>> fc1_weights;                 
        std::vector<float> fc1_bias;                                 
        
        
        std::vector<std::vector<float>> output_weights;              
        std::vector<float> output_bias;                              
    };
    
    OpeningNetwork network_;
    bool model_loaded_;
    int max_opening_moves_;  
    
    
    struct JosekiPattern {
        std::vector<Move> moves;
        std::string name;
        float popularity;  
    };
    
    std::vector<JosekiPattern> joseki_database_;
    
    
    std::vector<float> encodeBoardForOpening(const Board& board) const;
    std::vector<float> convolve(const std::vector<float>& input,
                                const std::vector<std::vector<std::vector<float>>>& filters,
                                const std::vector<float>& bias,
                                int in_channels, int out_channels,
                                int height, int width) const;
    std::vector<float> relu(const std::vector<float>& input) const;
    std::vector<float> softmax(const std::vector<float>& input) const;
    
    void initializeNetwork();
    void loadDefaultJoseki();
};

} 
