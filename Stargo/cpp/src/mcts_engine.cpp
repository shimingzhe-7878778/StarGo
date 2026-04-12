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




#include "mcts_engine.h"
#include <random>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

namespace GoAI {

MCTSNode::MCTSNode(const Board& b, const Move& m, Color p, MCTSNode* par)
    : board(b), move(m), player(p), visits(0), valueSum(0.0f), 
      priorProbability(1.0f), parent(par), isTerminal(false), 
      fullyExpanded(false), agsScore(0.0f), consecutiveHighScores(0) {
}

float MCTSNode::getValue() const {
    return visits > 0 ? valueSum / visits : 0.0f;
}

float MCTSNode::getUCB(float explorationConstant) const {
    if (visits == 0) {
        return std::numeric_limits<float>::infinity();
    }
    
    float exploitation = getValue();
    float exploration = explorationConstant * 
                       std::sqrt(std::log(parent->visits) / visits);
    
    return exploitation + exploration + priorProbability * 0.1f;
}

MCTSEngine::MCTSEngine(std::shared_ptr<AGSEvaluator> evaluator)
    : agsEvaluator(evaluator), maxDepth(20), maxWidth(50), 
      explorationConstant(1.414f), pruneThreshold(0.3f) {
    stats = {0, 0, 0, 0.0f};
}

Move MCTSEngine::search(const Board& board, int timeBudgetMs, float cpuAllocation) {
    auto startTime = std::chrono::steady_clock::now();
    
    
    auto root = std::make_unique<MCTSNode>(board, Move(), board.getCurrentPlayer());
    
    
    SearchMode mode = detectSearchMode(board);
    adaptSearchStrategy(mode);
    
    int simulations = 0;
    float totalDepth = 0.0f;
    
    
    while (true) {
        auto currentTime = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            currentTime - startTime).count();
        
        if (elapsed >= timeBudgetMs) {
            break;
        }
        
        
        
        MCTSNode* selected = select(root.get());
        
        
        std::unique_ptr<MCTSNode> newNode;
        if (!selected->isTerminal && !selected->fullyExpanded) {
            newNode = expand(selected);
            if (newNode) {
                selected = newNode.get();
            }
        }
        
        
        float value = simulate(selected->board, 0);
        
        
        backpropagate(selected, value);
        
        simulations++;
        totalDepth += static_cast<float>(selected->move.isValid() ? 1 : 0);
        
        
        if (simulations > 100000) {
            break;
        }
    }
    
    
    stats.totalSimulations = simulations;
    stats.averageDepth = simulations > 0 ? totalDepth / simulations : 0.0f;
    
    
    MCTSNode* bestChild = nullptr;
    int maxVisits = -1;
    
    for (auto& child : root->children) {
        if (child->visits > maxVisits) {
            maxVisits = child->visits;
            bestChild = child.get();
        }
    }
    
    if (bestChild && bestChild->move.isValid()) {
        return bestChild->move;
    }
    
    
    return Move(-1, -1);
}

void MCTSEngine::setSearchParams(int depth, int width, float explorationRate, float pruneThreshold) {
    maxDepth = depth;
    maxWidth = width;
    explorationConstant = explorationRate;
    this->pruneThreshold = pruneThreshold;
}

MCTSNode* MCTSEngine::select(MCTSNode* node) {
    while (!node->children.empty() && node->fullyExpanded) {
        MCTSNode* best = nullptr;
        float bestUCB = -std::numeric_limits<float>::infinity();
        
        for (auto& child : node->children) {
            float ucb = child->getUCB(explorationConstant);
            if (ucb > bestUCB) {
                bestUCB = ucb;
                best = child.get();
            }
        }
        
        if (best) {
            node = best;
        } else {
            break;
        }
    }
    
    return node;
}

std::unique_ptr<MCTSNode> MCTSEngine::expand(MCTSNode* node) {
    auto legalMoves = getCandidateMoves(node->board);
    
    if (legalMoves.empty()) {
        node->isTerminal = true;
        node->fullyExpanded = true;
        return nullptr;
    }
    
    
    for (auto& move : legalMoves) {
        bool alreadyExpanded = false;
        for (auto& child : node->children) {
            if (child->move == move) {
                alreadyExpanded = true;
                break;
            }
        }
        
        if (!alreadyExpanded) {
            Board newBoard = node->board.clone();
            newBoard.playMove(move.x, move.y, node->player);
            
            Color nextPlayer = (node->player == Color::BLACK) ? Color::WHITE : Color::BLACK;
            auto newNode = std::make_unique<MCTSNode>(newBoard, move, nextPlayer, node);
            
            
            newNode->agsScore = agsEvaluator->quickScore(node->board, move);
            
            
            if (newNode->agsScore > 0.7f) {
                newNode->consecutiveHighScores = node->consecutiveHighScores + 1;
            }
            
            node->children.push_back(std::move(newNode));
            
            
            if (node->children.size() >= legalMoves.size()) {
                node->fullyExpanded = true;
            }
            
            stats.expandedNodes++;
            return nullptr;  
        }
    }
    
    node->fullyExpanded = true;
    return nullptr;
}

float MCTSEngine::simulate(const Board& board, int depth) {
    if (depth > maxDepth || board.isGameOver()) {
        
        return agsEvaluator->evaluatePosition(board);
    }
    
    auto legalMoves = board.getLegalMoves();
    if (legalMoves.empty()) {
        return agsEvaluator->evaluatePosition(board);
    }
    
    
    std::random_device rd;
    std::mt19937 gen(rd());
    
    
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    Move selectedMove;
    if (dist(gen) < 0.8f) {
        
        std::vector<std::pair<float, size_t>> scoredMoves;
        for (size_t i = 0; i < legalMoves.size(); ++i) {
            float score = agsEvaluator->quickScore(board, legalMoves[i]);
            scoredMoves.push_back({score, i});
        }
        
        std::sort(scoredMoves.begin(), scoredMoves.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        
        
        int topK = std::min(3, static_cast<int>(scoredMoves.size()));
        std::uniform_int_distribution<int> topDist(0, topK - 1);
        selectedMove = legalMoves[scoredMoves[topDist(gen)].second];
    } else {
        
        std::uniform_int_distribution<size_t> dis(0, legalMoves.size() - 1);
        selectedMove = legalMoves[dis(gen)];
    }
    
    Board simBoard = board.clone();
    simBoard.playMove(selectedMove.x, selectedMove.y, board.getCurrentPlayer());
    
    return simulate(simBoard, depth + 1);
}

void MCTSEngine::backpropagate(MCTSNode* node, float value) {
    while (node != nullptr) {
        node->visits++;
        node->valueSum += value;
        node = node->parent;
    }
}

MCTSNode* MCTSEngine::bestChild(MCTSNode* node, float explorationConstant) {
    MCTSNode* best = nullptr;
    float bestValue = -std::numeric_limits<float>::infinity();
    
    for (auto& child : node->children) {
        float value = child->getUCB(explorationConstant);
        if (value > bestValue) {
            bestValue = value;
            best = child.get();
        }
    }
    
    return best;
}

std::vector<Move> MCTSEngine::getCandidateMoves(const Board& board) {
    return board.getLegalMoves();
}

MCTSEngine::SearchMode MCTSEngine::detectSearchMode(const Board& board) {
    auto phase = agsEvaluator->detectGamePhase(board);
    
    switch (phase) {
        case GamePhase::OPENING:
            return SearchMode::OPENING_WIDE;
        case GamePhase::MIDDLEGAME:
            return SearchMode::MIDDLE_BALANCED;
        case GamePhase::FIGHTING:
            return SearchMode::FIGHTING_DEEP;
        case GamePhase::ENDGAME:
            return SearchMode::ENDGAME_PRECISE;
        default:
            return SearchMode::MIDDLE_BALANCED;
    }
}

void MCTSEngine::adaptSearchStrategy(SearchMode mode) {
    switch (mode) {
        case SearchMode::OPENING_WIDE:
            maxDepth = 10;
            maxWidth = 80;
            explorationConstant = 2.0f;
            break;
        case SearchMode::MIDDLE_BALANCED:
            maxDepth = 20;
            maxWidth = 50;
            explorationConstant = 1.414f;
            break;
        case SearchMode::FIGHTING_DEEP:
            maxDepth = 40;
            maxWidth = 20;
            explorationConstant = 0.7f;
            break;
        case SearchMode::ENDGAME_PRECISE:
            maxDepth = 30;
            maxWidth = 30;
            explorationConstant = 1.0f;
            break;
    }
}

} 
