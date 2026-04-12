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




#include "model_path_manager.h"
#include <filesystem>
#include <algorithm>
#include <iostream>

namespace GoAI {

const std::string ModelPathManager::DEFAULT_MODEL_ROOT = "/media/shimingzhe/Stargo/Stargo/models";
std::string ModelPathManager::model_root_ = DEFAULT_MODEL_ROOT;

const std::map<std::string, std::string> ModelPathManager::MODEL_EXTENSIONS = {
    {"nn", ".bin"},              
    {"neural_network", ".bin"},
    {"world_model", ".bin"},     
    {"wm", ".bin"},
    {"opening", ".bin"},         
    {"ags", ".dat"},             
    {"evaluator", ".dat"},
    {"mcts", ".json"},           
    {"config", ".json"}          
};

std::string ModelPathManager::getModelPath(const std::string& model_name, 
                                          const std::string& model_type) {
    
    auto it = MODEL_EXTENSIONS.find(model_type);
    std::string ext = (it != MODEL_EXTENSIONS.end()) ? it->second : ".bin";
    
    
    std::filesystem::path root_path(model_root_);
    std::filesystem::path direct_path = root_path / (model_name + ext);
    if (std::filesystem::exists(direct_path)) {
        return direct_path.string();
    }
    
    
    try {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(
                model_root_, 
                std::filesystem::directory_options::skip_permission_denied)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().filename().string();
                std::string stem = entry.path().stem().string();
                
                if (stem == model_name && entry.path().extension() == ext) {
                    return entry.path().string();
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[ModelPathManager] 警告: 搜索子目录失败: " << e.what() << std::endl;
    }
    
    
    return direct_path.string();
}

bool ModelPathManager::modelExists(const std::string& model_name,
                                  const std::string& model_type) {
    std::string path = getModelPath(model_name, model_type);
    return std::filesystem::exists(path);
}

std::vector<std::string> ModelPathManager::listAvailableModels(
    const std::string& model_type) {
    
    std::vector<std::string> models;
    
    if (!std::filesystem::exists(model_root_)) {
        std::cerr << "[ModelPathManager] 警告: 模型目录不存在: " << model_root_ << std::endl;
        return models;
    }
    
    
    std::vector<std::string> extensions;
    if (model_type.empty()) {
        
        for (const auto& pair : MODEL_EXTENSIONS) {
            extensions.push_back(pair.second);
        }
    } else {
        auto it = MODEL_EXTENSIONS.find(model_type);
        if (it != MODEL_EXTENSIONS.end()) {
            extensions.push_back(it->second);
        }
    }
    
    
    try {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(
                model_root_,
                std::filesystem::directory_options::skip_permission_denied)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().filename().string();
                std::string ext = entry.path().extension().string();
                
                
                if (std::find(extensions.begin(), extensions.end(), ext) != extensions.end()) {
                    
                    std::string name = entry.path().stem().string();
                    models.push_back(name);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[ModelPathManager] 错误: 无法列出模型目录: " << e.what() << std::endl;
    }
    
    
    std::sort(models.begin(), models.end());
    
    return models;
}

void ModelPathManager::setModelRoot(const std::string& path) {
    model_root_ = path;
    std::cout << "[ModelPathManager] 模型根目录设置为: " << path << std::endl;
}

const std::string& ModelPathManager::getModelRoot() {
    return model_root_;
}

} 
