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
#include <memory>
#include <mutex>

namespace GoAI {

template<typename T>
class DualIsolationTree {
public:
    DualIsolationTree() : activeTreeIndex(0) {
        trees[0] = std::make_unique<T>();
        trees[1] = std::make_unique<T>();
    }
    
    
    T& getActiveTree() {
        std::lock_guard<std::mutex> lock(treeMutex);
        return *trees[activeTreeIndex];
    }
    
    
    T& getStandbyTree() {
        std::lock_guard<std::mutex> lock(treeMutex);
        return *trees[1 - activeTreeIndex];
    }
    
    
    void rollback() {
        std::lock_guard<std::mutex> lock(treeMutex);
        activeTreeIndex = 1 - activeTreeIndex;
    }
    
    
    void syncToStandby() {
        std::lock_guard<std::mutex> lock(treeMutex);
        *trees[1 - activeTreeIndex] = *trees[activeTreeIndex];
    }
    
    
    bool shouldRollback() const {
        
        return false;
    }
    
private:
    std::unique_ptr<T> trees[2];
    int activeTreeIndex;
    mutable std::mutex treeMutex;
};

} 
