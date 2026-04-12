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
#include "ags_evaluator.h"
#include "mcts_engine.h"
#include "neural_network.h"
#include "hardware_adapter.h"
#include "inference_optimizer.h"
#include "dual_isolation_tree.h"
#include "world_model.h"
#include "inference_controller.h"
#include "model_path_manager.h"
#include "opening_reference.h"
#include "auxiliary_algorithms.h"
#include "meta_learning.h"
#include <memory>
#include <vector>

namespace GoAI {

class GoEngine : public std::enable_shared_from_this<GoEngine> {
public:
    GoEngine();
    
    static std::shared_ptr<GoEngine> createWithInference();
    void initialize();
    
    Move think(const Board& board, int timeBudgetMs = 3000);
    
    struct EngineInfo {
        float mctsAllocation;
        float nnAllocation;
        float auxiliaryAllocation;
        int currentDepth;
        PressureLevel pressure;
        GamePhase phase;
    };
    
    EngineInfo getEngineInfo() const;
    void setResourceAllocation(float mcts, float nn, float auxiliary);
    
    std::vector<WorldModel::OpponentAction> predictOpponent(
        const Board& board, Color opponent_color, int top_k = 5);
    
    WorldModel::StrategicPlan planStrategy(const Board& board, int horizon = 10);
    WorldModel::RolloutResult imagineFuture(
        const Board& board, const std::vector<Move>& moves);
    
    bool loadWorldModel(const std::string& filepath);
    bool saveWorldModel(const std::string& filepath) const;
    
    Move fullInference(const Board& board, int time_budget_ms = 3000);
    void setInferenceConfig(const InferenceController::Config& config);
    
    float evaluatePosition(const Board& board) const;
    int detectPhase(const Board& board) const;
    int getPressureLevel(const Board& board) const;
    
    bool loadNeuralNetwork(const std::string& model_name = "latest_nn");
    bool loadWorldModelByName(const std::string& model_name = "latest_wm");
    std::vector<std::string> listModels(const std::string& model_type = "");
    bool loadOpeningModel(const std::string& model_name = "opening_v1");
    
    AuxiliaryAlgorithms* getAuxiliaryAlgorithms() const { return auxiliaryAlgorithms.get(); }
    
    void switchToTrainingMode();
    void switchToInferenceMode();
    MetaLearningModule::MCTSParams getLearnedMCTSParams() const;
    
private:
    std::shared_ptr<AGSEvaluator> agsEvaluator;
    std::unique_ptr<MCTSEngine> mctsEngine;
    std::unique_ptr<NeuralNetwork> neuralNetwork;
    std::unique_ptr<HardwareAdapter> hardwareAdapter;
    std::unique_ptr<InferenceOptimizer> optimizer;
    std::unique_ptr<WorldModel> worldModel;
    std::unique_ptr<InferenceController> inferenceController;
    std::unique_ptr<OpeningReferenceModel> openingReference;
    std::unique_ptr<AuxiliaryAlgorithms> auxiliaryAlgorithms;
    std::unique_ptr<MetaLearningModule> metaLearning;
    
    DualIsolationTree<Board> boardTree;
    
    float mctsAllocation;
    float nnAllocation;
    float auxiliaryAllocation;
    
    std::deque<float> scoreHistory;
    
    Move executeInference(const Board& board, int timeBudgetMs);
    Move collaborativeDecision(const Board& board, 
                                const std::vector<Move>& mctsCandidates,
                                const std::vector<Move>& nnCandidates);
};

} 
