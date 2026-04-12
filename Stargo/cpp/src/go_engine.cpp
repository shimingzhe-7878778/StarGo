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




#include "go_engine.h"
#include <algorithm>
#include <iostream>
#include <chrono>

namespace GoAI {

GoEngine::GoEngine()
    : mctsAllocation(0.45f), nnAllocation(0.15f), auxiliaryAllocation(0.35f) {
}

std::shared_ptr<GoEngine> GoEngine::createWithInference() {
    auto engine = std::shared_ptr<GoEngine>(new GoEngine());
    engine->initialize();
    
    
    engine->inferenceController = std::make_unique<InferenceController>(engine);
    
    return engine;
}

void GoEngine::initialize() {
    
    agsEvaluator = std::make_shared<AGSEvaluator>();
    mctsEngine = std::make_unique<MCTSEngine>(agsEvaluator);
    neuralNetwork = std::make_unique<NeuralNetwork>();
    hardwareAdapter = std::make_unique<HardwareAdapter>();
    optimizer = std::make_unique<InferenceOptimizer>();
    worldModel = std::make_unique<WorldModel>();  
    openingReference = std::make_unique<OpeningReferenceModel>();  
    auxiliaryAlgorithms = std::make_unique<AuxiliaryAlgorithms>();  
    metaLearning = std::make_unique<MetaLearningModule>();  
    
    
    
    
    hardwareAdapter->initialize();
}

Move GoEngine::think(const Board& board, int timeBudgetMs) {
    
    boardTree.getActiveTree() = board;
    
    
    Move bestMove = executeInference(board, timeBudgetMs);
    
    
    boardTree.syncToStandby();
    
    return bestMove;
}

GoEngine::EngineInfo GoEngine::getEngineInfo() const {
    EngineInfo info;
    info.mctsAllocation = mctsAllocation;
    info.nnAllocation = nnAllocation;
    info.auxiliaryAllocation = auxiliaryAllocation;
    info.currentDepth = 20;  
    info.pressure = PressureLevel::BALANCED;
    info.phase = GamePhase::MIDDLEGAME;
    return info;
}

void GoEngine::setResourceAllocation(float mcts, float nn, float auxiliary) {
    mctsAllocation = mcts;
    nnAllocation = nn;
    auxiliaryAllocation = auxiliary;
}

Move GoEngine::executeInference(const Board& board, int timeBudgetMs) {
    
    auto resources = hardwareAdapter->allocateResources();
    int adjustedTimeBudget = hardwareAdapter->getTimeBudget(timeBudgetMs);
    
    
    float currentPositionScore = agsEvaluator->evaluatePosition(board);
    PressureLevel pressure = agsEvaluator->getPressureLevel(board);
    
    
    scoreHistory.push_back(currentPositionScore);
    if (scoreHistory.size() > 10) {
        scoreHistory.pop_front();
    }
    
    
    auto legalMoves = board.getLegalMoves();
    if (legalMoves.empty()) {
        return Move(-1, -1);
    }
    
    
    auto prunedMoves = optimizer->prePruning(board, legalMoves, *agsEvaluator, 0.3f);
    
    if (prunedMoves.empty()) {
        prunedMoves = legalMoves;
    }
    
    
    auto adaptiveBudget = optimizer->adaptBudget(pressure, 20, 50);
    
    
    mctsEngine->setSearchParams(
        adaptiveBudget.searchDepth,
        adaptiveBudget.searchWidth,
        adaptiveBudget.explorationRate,
        0.3f
    );
    
    Move mctsBestMove = mctsEngine->search(board, adjustedTimeBudget * resources.mctsBudget);
    
    
    auto nnOutput = neuralNetwork->forward(board);
    auto nnCandidates = neuralNetwork->getIntuitiveMoves(board, 5);
    
    
    std::vector<Move> finalCandidates = {mctsBestMove};
    finalCandidates.insert(finalCandidates.end(), nnCandidates.begin(), nnCandidates.end());
    
    Move finalMove = collaborativeDecision(board, {mctsBestMove}, nnCandidates);
    
    
    if (!optimizer->validateLifeAndDeath(board, finalMove, *agsEvaluator)) {
        for (const auto& candidate : finalCandidates) {
            if (optimizer->validateLifeAndDeath(board, candidate, *agsEvaluator)) {
                finalMove = candidate;
                break;
            }
        }
    }
    
    
    finalMove = optimizer->riskVeto(board, {finalMove}, *agsEvaluator, 0.8f);
    
    
    finalMove = optimizer->selectWithTempo({finalMove}, pressure, *agsEvaluator);
    
    return finalMove;
}

Move GoEngine::collaborativeDecision(const Board& board,
                                      const std::vector<Move>& mctsCandidates,
                                      const std::vector<Move>& nnCandidates) {
    if (mctsCandidates.empty()) {
        return nnCandidates.empty() ? Move() : nnCandidates[0];
    }
    
    Move bestMove = mctsCandidates[0];
    
    
    for (const auto& nnMove : nnCandidates) {
        if (nnMove == bestMove) {
            return bestMove;
        }
    }
    
    return bestMove;
}

std::vector<WorldModel::OpponentAction> GoEngine::predictOpponent(
    const Board& board, Color opponent_color, int top_k) {
    return worldModel->predictOpponentActions(board, opponent_color, top_k);
}

WorldModel::StrategicPlan GoEngine::planStrategy(const Board& board, int horizon) {
    return worldModel->planAhead(board, horizon);
}

WorldModel::RolloutResult GoEngine::imagineFuture(
    const Board& board, const std::vector<Move>& moves) {
    return worldModel->imagineRollout(board, moves);
}

bool GoEngine::loadWorldModel(const std::string& filepath) {
    return worldModel->load(filepath);
}

bool GoEngine::saveWorldModel(const std::string& filepath) const {
    return worldModel->save(filepath);
}

Move GoEngine::fullInference(const Board& board, int time_budget_ms) {
    if (!inferenceController) {
        
        return think(board, time_budget_ms);
    }
    
    return inferenceController->think(board, time_budget_ms);
}

void GoEngine::setInferenceConfig(const InferenceController::Config& config) {
    if (inferenceController) {
        inferenceController->setConfig(config);
    }
}

float GoEngine::evaluatePosition(const Board& board) const {
    return agsEvaluator->evaluatePosition(board);
}

int GoEngine::detectPhase(const Board& board) const {
    int move_count = 0;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            if (board.getColor(i, j) != Color::EMPTY) {
                move_count++;
            }
        }
    }
    
    if (move_count < 50) return 0;  
    else if (move_count < 150) return 1;  
    else if (move_count < 280) return 2;  
    else return 3;  
}

int GoEngine::getPressureLevel(const Board& board) const {
    float score = agsEvaluator->evaluatePosition(board);
    
    if (score > 0.6f) return 0;  
    else if (score > 0.4f) return 1;  
    else if (score > 0.2f) return 2;  
    else return 3;  
}

bool GoEngine::loadNeuralNetwork(const std::string& model_name) {
    std::string model_path = ModelPathManager::getModelPath(model_name, "nn");
    
    if (!ModelPathManager::modelExists(model_name, "nn")) {
        std::cerr << "[GoEngine] 神经网络模型不存在: " << model_path << std::endl;
        return false;
    }
    
    bool success = neuralNetwork->loadWeights(model_path);
    if (success) {
        std::cout << "[GoEngine] ✓ 神经网络模型加载成功: " << model_path << std::endl;
    } else {
        std::cerr << "[GoEngine] ✗ 神经网络模型加载失败: " << model_path << std::endl;
    }
    
    return success;
}

bool GoEngine::loadWorldModelByName(const std::string& model_name) {
    std::string model_path = ModelPathManager::getModelPath(model_name, "world_model");
    
    if (!ModelPathManager::modelExists(model_name, "world_model")) {
        std::cerr << "[GoEngine] 世界模型不存在: " << model_path << std::endl;
        return false;
    }
    
    bool success = worldModel->load(model_path);
    if (success) {
        std::cout << "[GoEngine] ✓ 世界模型加载成功: " << model_path << std::endl;
    } else {
        std::cerr << "[GoEngine] ✗ 世界模型加载失败: " << model_path << std::endl;
    }
    
    return success;
}

std::vector<std::string> GoEngine::listModels(const std::string& model_type) {
    return ModelPathManager::listAvailableModels(model_type);
}

bool GoEngine::loadOpeningModel(const std::string& model_name) {
    std::string model_path = ModelPathManager::getModelPath(model_name, "opening");
    
    if (!ModelPathManager::modelExists(model_name, "opening")) {
        std::cerr << "[GoEngine] 开局模型不存在: " << model_path << std::endl;
        return false;
    }
    
    bool success = openingReference->loadModel(model_path);
    if (success) {
        std::cout << "[GoEngine] ✓ 开局模型加载成功: " << model_path << std::endl;
    } else {
        std::cerr << "[GoEngine] ✗ 开局模型加载失败: " << model_path << std::endl;
    }
    
    return success;
}

void GoEngine::switchToTrainingMode() {
    if (metaLearning) {
        metaLearning->switchToTrainingMode();
    }
}

void GoEngine::switchToInferenceMode() {
    if (metaLearning) {
        metaLearning->switchToInferenceMode();
    }
}

MetaLearningModule::MCTSParams GoEngine::getLearnedMCTSParams() const {
    if (metaLearning) {
        return metaLearning->getCurrentParams();
    }
    return MetaLearningModule::MCTSParams{};
}

} 
