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
#include <chrono>
#include <thread>
#include <mutex>

namespace GoAI {

class HardwareAdapter {
public:
    HardwareAdapter();
    
    
    void initialize();
    
    
    struct ResourceUsage {
        float cpuUsage;      
        float gpuUsage;      
        float memoryUsage;   
        int availableThreads; 
    };
    
    ResourceUsage getCurrentUsage() const;
    
    
    struct AllocatedResources {
        float mctsBudget;     
        float auxiliaryBudget; 
        float nnBudget;       
        float schedulerBudget; 
    };
    
    AllocatedResources allocateResources() const;
    
    
    void adjustForOverload(float threshold = 0.95f);
    
    
    int getTimeBudget(int baseBudgetMs) const;
    
    
    void onlineTuning();
    
    
    bool shouldDegrade() const;
    
private:
    mutable std::mutex resourceMutex;
    ResourceUsage lastUsage;
    std::chrono::steady_clock::time_point lastCheckTime;
    
    
    ResourceUsage monitorResources() const;
    
    
    static constexpr int HISTORY_SIZE = 10;
    mutable std::vector<ResourceUsage> usageHistory;
};

} 
