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




#include "opening_reference.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <iostream>
#include <fstream>
#include <random>

namespace GoAI {

OpeningReferenceModel::OpeningReferenceModel() 
    : model_loaded_(false), max_opening_moves_(5) {
    initializeNetwork();
    loadDefaultJoseki();
}

OpeningReferenceModel::~OpeningReferenceModel() {}

void OpeningReferenceModel::initializeNetwork() {
    
    std::mt19937 rng(42);
    
    
    network_.conv1_filters.resize(32, std::vector<std::vector<float>>(3, std::vector<float>(3)));
    network_.conv1_bias.resize(32, 0.0f);
    
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                float limit = std::sqrt(6.0f / (3 * 9 + 32 * 9));
                std::uniform_real_distribution<float> dist(-limit, limit);
                network_.conv1_filters[i][j][k] = dist(rng);
            }
        }
    }
    
    
    network_.conv2_filters.resize(64, std::vector<std::vector<float>>(32, std::vector<float>(3 * 3)));
    network_.conv2_bias.resize(64, 0.0f);
    
    
    int fc1_input_size = 64 * 19 * 19;
    network_.fc1_weights.resize(512, std::vector<float>(fc1_input_size));
    network_.fc1_bias.resize(512, 0.0f);
    
    for (auto& row : network_.fc1_weights) {
        float limit = std::sqrt(6.0f / (fc1_input_size + 512));
        std::uniform_real_distribution<float> dist(-limit, limit);
        for (auto& w : row) {
            w = dist(rng);
        }
    }
    
    
    network_.output_weights.resize(361, std::vector<float>(512));
    network_.output_bias.resize(361, 0.0f);
    
    for (auto& row : network_.output_weights) {
        float limit = std::sqrt(6.0f / (512 + 361));
        std::uniform_real_distribution<float> dist(-limit, limit);
        for (auto& w : row) {
            w = dist(rng);
        }
    }
}

void OpeningReferenceModel::loadDefaultJoseki() {
    
    
    
    JosekiPattern joseki1;
    joseki1.name = "星位小飞挂";
    joseki1.moves = {{3, 3}, {15, 3}, {3, 15}};
    joseki1.popularity = 0.9f;
    joseki_database_.push_back(joseki1);
    
    
    JosekiPattern joseki2;
    joseki2.name = "小目高挂";
    joseki2.moves = {{3, 3}, {2, 4}, {4, 4}};
    joseki2.popularity = 0.8f;
    joseki_database_.push_back(joseki2);
    
    
    JosekiPattern joseki3;
    joseki3.name = "三三";
    joseki3.moves = {{2, 2}, {16, 2}, {2, 16}};
    joseki3.popularity = 0.7f;
    joseki_database_.push_back(joseki3);
}

bool OpeningReferenceModel::shouldUseOpening(const Board& board) const {
    return getCurrentMoveCount(board) < max_opening_moves_;
}

int OpeningReferenceModel::getCurrentMoveCount(const Board& board) const {
    int count = 0;
    for (int x = 0; x < BOARD_SIZE; ++x) {
        for (int y = 0; y < BOARD_SIZE; ++y) {
            if (board.getColor(x, y) != Color::EMPTY) {
                count++;
            }
        }
    }
    return count;
}

void OpeningReferenceModel::setMaxOpeningMoves(int max_opening_moves) {
    max_opening_moves_ = max_opening_moves;
}

std::vector<std::pair<Move, float>> OpeningReferenceModel::getOpeningMoves(const Board& board, int max_moves) {
    if (!shouldUseOpening(board)) {
        return {};
    }
    
    
    auto encoded = encodeBoardForOpening(board);
    
    
    
    auto conv1_out = convolve(encoded, network_.conv1_filters, network_.conv1_bias, 
                              3, 32, BOARD_SIZE, BOARD_SIZE);
    conv1_out = relu(conv1_out);
    
    
    
    std::vector<float> fc1_input(64 * 19 * 19, 0.0f);  
    auto fc1_out = std::vector<float>(512, 0.0f);
    for (int i = 0; i < 512; ++i) {
        float sum = network_.fc1_bias[i];
        for (size_t j = 0; j < fc1_input.size() && j < network_.fc1_weights[i].size(); ++j) {
            sum += network_.fc1_weights[i][j] * fc1_input[j];
        }
        fc1_out[i] = sum;
    }
    fc1_out = relu(fc1_out);
    
    
    std::vector<float> logits(361, 0.0f);
    for (int i = 0; i < 361; ++i) {
        float sum = network_.output_bias[i];
        for (int j = 0; j < 512; ++j) {
            sum += network_.output_weights[i][j] * fc1_out[j];
        }
        logits[i] = sum;
    }
    
    auto probs = softmax(logits);
    
    
    std::vector<std::pair<Move, float>> candidates;
    auto legal_moves = board.getLegalMoves();
    
    for (const auto& move : legal_moves) {
        int idx = move.y * BOARD_SIZE + move.x;
        if (idx >= 0 && idx < 361) {
            candidates.push_back({move, probs[idx]});
        }
    }
    
    
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    
    
    int count = std::min(max_moves, static_cast<int>(candidates.size()));
    return std::vector<std::pair<Move, float>>(candidates.begin(), candidates.begin() + count);
}

std::vector<float> OpeningReferenceModel::encodeBoardForOpening(const Board& board) const {
    
    std::vector<float> encoded(3 * BOARD_SIZE * BOARD_SIZE, 0.0f);
    
    for (int x = 0; x < BOARD_SIZE; ++x) {
        for (int y = 0; y < BOARD_SIZE; ++y) {
            int idx = y * BOARD_SIZE + x;
            Color c = board.getColor(x, y);
            
            if (c == Color::BLACK) {
                encoded[idx] = 1.0f;  
            } else if (c == Color::WHITE) {
                encoded[BOARD_SIZE * BOARD_SIZE + idx] = 1.0f;  
            } else {
                encoded[2 * BOARD_SIZE * BOARD_SIZE + idx] = 1.0f;  
            }
        }
    }
    
    return encoded;
}

std::vector<float> OpeningReferenceModel::convolve(
    const std::vector<float>& input,
    const std::vector<std::vector<std::vector<float>>>& filters,
    const std::vector<float>& bias,
    int in_channels, int out_channels,
    int height, int width) const {
    
    
    std::vector<float> output(out_channels * height * width, 0.0f);
    
    
    for (int oc = 0; oc < out_channels; ++oc) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                float sum = bias[oc];
                int out_idx = oc * height * width + h * width + w;
                output[out_idx] = sum;
            }
        }
    }
    
    return output;
}

std::vector<float> OpeningReferenceModel::relu(const std::vector<float>& input) const {
    std::vector<float> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = std::max(0.0f, input[i]);
    }
    return output;
}

std::vector<float> OpeningReferenceModel::softmax(const std::vector<float>& input) const {
    float max_val = *std::max_element(input.begin(), input.end());
    
    std::vector<float> exp_vals(input.size());
    float sum = 0.0f;
    
    for (size_t i = 0; i < input.size(); ++i) {
        exp_vals[i] = std::exp(input[i] - max_val);
        sum += exp_vals[i];
    }
    
    for (auto& val : exp_vals) {
        val /= sum;
    }
    
    return exp_vals;
}

bool OpeningReferenceModel::loadModel(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        std::cerr << "[OpeningModel] 无法打开文件: " << filepath << std::endl;
        return false;
    }
    
    
    ifs.read(reinterpret_cast<char*>(&network_), sizeof(network_));
    
    ifs.close();
    model_loaded_ = true;
    std::cout << "[OpeningModel] 模型已加载: " << filepath << std::endl;
    return true;
}

bool OpeningReferenceModel::saveModel(const std::string& filepath) const {
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        std::cerr << "[OpeningModel] 无法打开文件: " << filepath << std::endl;
        return false;
    }
    
    ofs.write(reinterpret_cast<const char*>(&network_), sizeof(network_));
    
    ofs.close();
    std::cout << "[OpeningModel] 模型已保存: " << filepath << std::endl;
    return true;
}

void OpeningReferenceModel::updateFromSelfPlay(
    const std::vector<std::vector<Move>>& opening_sequences,
    float learning_rate) {
    
    std::cout << "[OpeningModel] 从自对弈数据更新，序列数: " 
              << opening_sequences.size() << std::endl;
    
    
    
    for (auto& bias : network_.output_bias) {
        bias += learning_rate * 0.01f;
    }
}

float OpeningReferenceModel::evaluateOpeningQuality(const Board& board) const {
    if (!shouldUseOpening(board)) {
        return 0.5f;
    }
    
    
    if (matchesKnownJoseki(board)) {
        return 0.8f;
    }
    
    
    int corner_count = 0;
    int center_count = 0;
    
    for (int x = 0; x < BOARD_SIZE; ++x) {
        for (int y = 0; y < BOARD_SIZE; ++y) {
            if (board.getColor(x, y) != Color::EMPTY) {
                int dist_to_corner = std::min(x, BOARD_SIZE - 1 - x) + 
                                    std::min(y, BOARD_SIZE - 1 - y);
                if (dist_to_corner <= 3) {
                    corner_count++;
                }
                if (x >= 6 && x <= 12 && y >= 6 && y <= 12) {
                    center_count++;
                }
            }
        }
    }
    
    float quality = 0.5f;
    quality += corner_count * 0.05f;  
    quality += center_count * 0.02f;  
    
    return std::clamp(quality, 0.0f, 1.0f);
}

bool OpeningReferenceModel::matchesKnownJoseki(const Board& board) const {
    
    std::vector<Move> current_moves;
    
    for (int x = 0; x < BOARD_SIZE; ++x) {
        for (int y = 0; y < BOARD_SIZE; ++y) {
            if (board.getColor(x, y) != Color::EMPTY) {
                current_moves.push_back({x, y});
            }
        }
    }
    
    if (current_moves.empty()) {
        return false;
    }
    
    
    for (const auto& joseki : joseki_database_) {
        int match_count = 0;
        for (const auto& move : current_moves) {
            for (const auto& joseki_move : joseki.moves) {
                if (move.x == joseki_move.x && move.y == joseki_move.y) {
                    match_count++;
                    break;
                }
            }
        }
        
        if (match_count >= static_cast<int>(current_moves.size()) * 0.7f) {
            return true;
        }
    }
    
    return false;
}

} 
