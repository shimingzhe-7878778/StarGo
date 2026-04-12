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




#include "neural_network.h"
#include <cmath>
#include <algorithm>
#include <random>
#include <fstream>
#include <iostream>

namespace GoAI {

NeuralNetwork::NeuralNetwork() {
    
    
    
    const int INPUT_DIM = BOARD_SIZE * BOARD_SIZE * 3;  
    
    
    inputLayer.weights.resize(512, std::vector<float>(INPUT_DIM));
    inputLayer.biases.resize(512, 0.0f);
    inputLayer.output.resize(512, 0.0f);
    
    
    hiddenLayer1.weights.resize(256, std::vector<float>(512));
    hiddenLayer1.biases.resize(256, 0.0f);
    hiddenLayer1.output.resize(256, 0.0f);
    
    
    policyHead.weights.resize(361, std::vector<float>(256));
    policyHead.biases.resize(361, 0.0f);
    policyHead.output.resize(361, 0.0f);
    
    
    valueHead.weights.resize(1, std::vector<float>(256));
    valueHead.biases.resize(1, 0.0f);
    valueHead.output.resize(1, 0.0f);
    
    
    std::mt19937 rng(42);  
    
    auto xavierInit = [&](std::vector<std::vector<float>>& weights, int fanIn, int fanOut) {
        float limit = std::sqrt(6.0f / (fanIn + fanOut));
        std::uniform_real_distribution<float> dist(-limit, limit);
        
        for (auto& row : weights) {
            for (auto& w : row) {
                w = dist(rng);
            }
        }
    };
    
    xavierInit(inputLayer.weights, INPUT_DIM, 512);
    xavierInit(hiddenLayer1.weights, 512, 256);
    xavierInit(policyHead.weights, 256, 361);
    xavierInit(valueHead.weights, 256, 1);
}

NeuralNetwork::~NeuralNetwork() {
    
}

bool NeuralNetwork::loadWeights(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[NN] 无法打开权重文件: " << filepath << std::endl;
        return false;
    }
    
    
    std::streamsize expectedSize = 0;
    auto calcLayerSize = [&](const Layer& layer) {
        return (layer.weights.size() * layer.weights[0].size() + layer.biases.size()) * sizeof(float);
    };
    expectedSize += calcLayerSize(inputLayer);
    expectedSize += calcLayerSize(hiddenLayer1);
    expectedSize += calcLayerSize(policyHead);
    expectedSize += calcLayerSize(valueHead);
    
    std::streamsize actualSize = file.tellg();
    file.seekg(0, std::ios::beg);
    
    if (actualSize != expectedSize) {
        std::cerr << "[NN] 警告: 权重文件大小不匹配! 期望: " << expectedSize 
                  << " 字节, 实际: " << actualSize << " 字节" << std::endl;
        
    }
    
    try {
        
        auto readLayer = [&](Layer& layer) {
            for (auto& row : layer.weights) {
                if (!file.read(reinterpret_cast<char*>(row.data()), 
                         row.size() * sizeof(float))) {
                    throw std::runtime_error("读取权重行失败");
                }
            }
            if (!file.read(reinterpret_cast<char*>(layer.biases.data()),
                     layer.biases.size() * sizeof(float))) {
                throw std::runtime_error("读取偏置失败");
            }
        };
        
        readLayer(inputLayer);
        readLayer(hiddenLayer1);
        readLayer(policyHead);
        readLayer(valueHead);
        
        file.close();
        
        weights_loaded_ = true;
        model_path_ = filepath;
        model_version_ = "v1.0";  
        
        std::cout << "[NN] 成功加载权重: " << filepath << std::endl;
        return true;
        
    } catch (...) {
        std::cerr << "[NN] 权重加载失败" << std::endl;
        return false;
    }
}

bool NeuralNetwork::saveWeights(const std::string& filepath) const {
    std::ofstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[NN] 无法创建权重文件: " << filepath << std::endl;
        return false;
    }
    
    try {
        auto writeLayer = [&](const Layer& layer) {
            for (const auto& row : layer.weights) {
                file.write(reinterpret_cast<const char*>(row.data()),
                          row.size() * sizeof(float));
            }
            file.write(reinterpret_cast<const char*>(layer.biases.data()),
                      layer.biases.size() * sizeof(float));
        };
        
        writeLayer(inputLayer);
        writeLayer(hiddenLayer1);
        writeLayer(policyHead);
        writeLayer(valueHead);
        
        file.close();
        std::cout << "[NN] 成功保存权重: " << filepath << std::endl;
        return true;
        
    } catch (...) {
        std::cerr << "[NN] 权重保存失败" << std::endl;
        return false;
    }
}

NeuralNetwork::NNOutput NeuralNetwork::forward(const Board& board) const {
    NNOutput output;
    
    
    auto encoded = encodeBoard(board);
    
    
    auto hidden1 = matmul(inputLayer.weights, encoded, inputLayer.biases);
    hidden1 = relu(hidden1);
    
    
    auto hidden2 = matmul(hiddenLayer1.weights, hidden1, hiddenLayer1.biases);
    hidden2 = relu(hidden2);
    
    
    auto policyLogits = matmul(policyHead.weights, hidden2, policyHead.biases);
    
    
    auto policyProbs = softmax(policyLogits);
    
    
    for (int i = 0; i < BOARD_AREA; ++i) {
        output.policy[i] = policyProbs[i];
    }
    
    
    auto valueLogit = matmul(valueHead.weights, hidden2, valueHead.biases);
    output.value = tanh(valueLogit[0]);  
    
    
    std::vector<std::pair<float, int>> policyWithIndex;
    for (int i = 0; i < BOARD_AREA; ++i) {
        if (output.policy[i] > 0.001f) {
            policyWithIndex.push_back({output.policy[i], i});
        }
    }
    
    std::sort(policyWithIndex.begin(), policyWithIndex.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    int topK = std::min(5, static_cast<int>(policyWithIndex.size()));
    for (int i = 0; i < topK; ++i) {
        int idx = policyWithIndex[i].second;
        int x = idx / BOARD_SIZE;
        int y = idx % BOARD_SIZE;
        output.topMoves.emplace_back(x, y, output.policy[i]);
    }
    
    return output;
}

float NeuralNetwork::evaluateValue(const Board& board) const {
    if (!weights_loaded_) {
        return 0.5f;  
    }
    
    try {
        
        auto encoded = encodeBoard(board);
        
        
        auto hidden1 = matmul(inputLayer.weights, encoded, inputLayer.biases);
        hidden1 = relu(hidden1);
        
        auto hidden2 = matmul(hiddenLayer1.weights, hidden1, hiddenLayer1.biases);
        hidden2 = relu(hidden2);
        
        
        auto valueLogit = matmul(valueHead.weights, hidden2, valueHead.biases);
        float value = tanh(valueLogit[0]);  
        
        
        return (value + 1.0f) / 2.0f;
        
    } catch (...) {
        std::cerr << "[NN] 价值评估异常" << std::endl;
        return 0.5f;
    }
}

float NeuralNetwork::evaluateMove(const Board& board, const Move& move) const {
    if (!move.isValid()) {
        return 0.5f;
    }
    
    
    Board tempBoard = board.clone();
    tempBoard.playMove(move.x, move.y, board.getCurrentPlayer());
    
    return evaluateValue(tempBoard);
}

std::string NeuralNetwork::getModelInfo() const {
    if (!weights_loaded_) {
        return "未加载模型";
    }
    
    return model_version_ + " (" + model_path_ + ")";
}

std::vector<float> NeuralNetwork::encodeBoard(const Board& board) const {
    
    const int NUM_CHANNELS = 3;
    const int INPUT_DIM = BOARD_AREA * NUM_CHANNELS; 
    std::vector<float> encoded(INPUT_DIM, 0.0f);
    
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            int idx = i * BOARD_SIZE + j;
            if (board.getColor(i, j) == Color::BLACK) {
                encoded[idx] = 1.0f;
            }
        }
    }
    
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            int idx = BOARD_AREA + i * BOARD_SIZE + j;
            if (board.getColor(i, j) == Color::WHITE) {
                encoded[idx] = 1.0f;
            }
        }
    }
    
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            int idx = 2 * BOARD_AREA + i * BOARD_SIZE + j;
            if (board.getColor(i, j) == Color::EMPTY) {
                encoded[idx] = 1.0f;
            }
        }
    }
    
    return encoded;
}

std::vector<float> NeuralNetwork::matmul(
    const std::vector<std::vector<float>>& weights,
    const std::vector<float>& input,
    const std::vector<float>& biases) {
    
    int outSize = weights.size();
    if (outSize == 0) return {};
    
    
    if (input.size() != weights[0].size()) {
        std::cerr << "[NN Error] Matmul dimension mismatch! Input: " << input.size() 
                  << ", Weights cols: " << weights[0].size() << std::endl;
        return std::vector<float>(outSize, 0.0f); 
    }

    std::vector<float> output(outSize);
    
    for (int i = 0; i < outSize; ++i) {
        float sum = biases[i];
        for (size_t j = 0; j < input.size(); ++j) {
            sum += weights[i][j] * input[j];
        }
        output[i] = sum;
    }
    
    return output;
}

std::vector<float> NeuralNetwork::relu(const std::vector<float>& input) {
    std::vector<float> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = std::max(0.0f, input[i]);
    }
    return output;
}

std::vector<float> NeuralNetwork::softmax(const std::vector<float>& input) {
    
    float maxVal = *std::max_element(input.begin(), input.end());
    
    std::vector<float> expVals(input.size());
    float sum = 0.0f;
    
    for (size_t i = 0; i < input.size(); ++i) {
        expVals[i] = std::exp(input[i] - maxVal);
        sum += expVals[i];
    }
    
    
    for (auto& val : expVals) {
        val /= sum;
    }
    
    return expVals;
}

float NeuralNetwork::tanh(float x) {
    return std::tanh(x);
}

NeuralNetwork::BoardFeatures NeuralNetwork::extractFeatures(const Board& board) const {
    BoardFeatures features{};
    
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            Color color = board.getColor(i, j);
            
            
            features.liberties[i][j] = (color != Color::EMPTY) ? board.getLiberties(i, j) : 0;
            
            
            features.influence[i][j] = 0;
            if (color != Color::EMPTY) {
                int sign = (color == Color::BLACK) ? 1 : -1;
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        int nx = i + dx, ny = j + dy;
                        if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                            features.influence[nx][ny] += sign;
                        }
                    }
                }
            }
            
            
            features.eyeShape[i][j] = false;
            if (color != Color::EMPTY) {
                bool sameColor = true;
                const int dx[] = {-1, 1, 0, 0};
                const int dy[] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    int nx = i + dx[d], ny = j + dy[d];
                    if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                        if (board.getColor(nx, ny) != color && board.getColor(nx, ny) != Color::EMPTY) {
                            sameColor = false;
                            break;
                        }
                    }
                }
                features.eyeShape[i][j] = sameColor;
            }
            
            
            features.thickness[i][j] = 0.0f;
            int friendlyCount = 0;
            for (int dx = -2; dx <= 2; ++dx) {
                for (int dy = -2; dy <= 2; ++dy) {
                    int nx = i + dx, ny = j + dy;
                    if (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE) {
                        if (board.getColor(nx, ny) == color) {
                            friendlyCount++;
                        }
                    }
                }
            }
            features.thickness[i][j] = static_cast<float>(friendlyCount) / 25.0f;
        }
    }
    
    return features;
}

std::vector<Move> NeuralNetwork::getIntuitiveMoves(const Board& board, int topK) const {
    auto output = forward(board);
    
    std::vector<Move> moves;
    for (int i = 0; i < std::min(topK, static_cast<int>(output.topMoves.size())); ++i) {
        moves.push_back(output.topMoves[i]);
    }
    
    return moves;
}

} 
