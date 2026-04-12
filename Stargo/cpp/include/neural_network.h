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
#include <array>
#include <string>

namespace GoAI {

class NeuralNetwork {
public:
    NeuralNetwork();
    ~NeuralNetwork();
    
    
    struct NNOutput {
        std::array<float, BOARD_AREA> policy;  
        float value;  
        std::vector<Move> topMoves;  
    };
    
    NNOutput forward(const Board& board) const;
    
    
    float evaluateValue(const Board& board) const;
    
    
    float evaluateMove(const Board& board, const Move& move) const;
    
    
    bool loadWeights(const std::string& filepath);
    
    
    bool saveWeights(const std::string& filepath) const;
    
    
    bool isLoaded() const { return weights_loaded_; }
    
    
    std::string getModelInfo() const;
    
    
    struct BoardFeatures {
        
        std::array<std::array<int, BOARD_SIZE>, BOARD_SIZE> last8Moves[2];
        
        
        std::array<std::array<int, BOARD_SIZE>, BOARD_SIZE> opponentLast8Moves[2];
        
        
        int currentPlayerColor;
        
        
        std::array<std::array<int, BOARD_SIZE>, BOARD_SIZE> liberties;  
        std::array<std::array<int, BOARD_SIZE>, BOARD_SIZE> influence;  
        std::array<std::array<bool, BOARD_SIZE>, BOARD_SIZE> eyeShape;  
        std::array<std::array<float, BOARD_SIZE>, BOARD_SIZE> thickness; 
    };
    
    BoardFeatures extractFeatures(const Board& board) const;
    
    
    std::vector<Move> getIntuitiveMoves(const Board& board, int topK = 5) const;
    
private:
    
    struct Layer {
        std::vector<std::vector<float>> weights;  
        std::vector<float> biases;                 
        std::vector<float> output;                 
    };
    
    
    Layer inputLayer;      
    Layer hiddenLayer1;    
    Layer policyHead;      
    Layer valueHead;       
    
    
    static std::vector<float> matmul(const std::vector<std::vector<float>>& weights,
                                     const std::vector<float>& input,
                                     const std::vector<float>& biases);
    static std::vector<float> relu(const std::vector<float>& input);
    static std::vector<float> softmax(const std::vector<float>& input);
    static float tanh(float x);
    
    
    std::vector<float> encodeBoard(const Board& board) const;
    
    
    bool weights_loaded_ = false;
    std::string model_version_ = "v0.0";
    std::string model_path_ = "";
};

} 
