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
#include <string>
#include <map>
#include <vector>

namespace GoAI {

class ModelPathManager {
public:
    
    static const std::string DEFAULT_MODEL_ROOT;
    
    
    static std::string getModelPath(const std::string& model_name, 
                                   const std::string& model_type = "nn");
    
    
    static bool modelExists(const std::string& model_name,
                           const std::string& model_type = "nn");
    
    
    static std::vector<std::string> listAvailableModels(
        const std::string& model_type = "");
    
    
    static void setModelRoot(const std::string& path);
    
    
    static const std::string& getModelRoot();
    
private:
    static std::string model_root_;
    
    
    static const std::map<std::string, std::string> MODEL_EXTENSIONS;
};

} 
