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




#include "hardware_adapter.h"
#include <random>
#include <iostream>

namespace GoAI {

HardwareAdapter::HardwareAdapter() {
    lastUsage = {0.0f, 0.0f, 0.0f, 8};
    lastCheckTime = std::chrono::steady_clock::now();
}

void HardwareAdapter::initialize() {
    
    lastUsage = monitorResources();
    usageHistory.push_back(lastUsage);
}

HardwareAdapter::ResourceUsage HardwareAdapter::getCurrentUsage() const {
    std::lock_guard<std::mutex> lock(resourceMutex);
    return lastUsage;
}

HardwareAdapter::AllocatedResources HardwareAdapter::allocateResources() const {
    
    AllocatedResources resources;
    resources.mctsBudget = 0.45f;        
    resources.auxiliaryBudget = 0.35f;   
    resources.nnBudget = 0.15f;          
    resources.schedulerBudget = 0.05f;   
    
    return resources;
}

void HardwareAdapter::adjustForOverload(float threshold) {
    std::lock_guard<std::mutex> lock(resourceMutex);
    
    auto current = monitorResources();
    
    lastUsage = current;
    usageHistory.push_back(current);
    
    if (usageHistory.size() > HISTORY_SIZE) {
        usageHistory.erase(usageHistory.begin());
    }
}

int HardwareAdapter::getTimeBudget(int baseBudgetMs) const {
    std::lock_guard<std::mutex> lock(resourceMutex);
    
    
    float cpuLoad = lastUsage.cpuUsage;
    
    if (cpuLoad > 0.9f) {
        
        return static_cast<int>(baseBudgetMs * 0.7f);
    } else if (cpuLoad > 0.7f) {
        
        return static_cast<int>(baseBudgetMs * 0.85f);
    } else {
        
        return baseBudgetMs;
    }
}

void HardwareAdapter::onlineTuning() {
    
    
    
    if (usageHistory.size() < 3) {
        return;
    }
    
    
    float recentAvg = 0.0f;
    size_t count = std::min(static_cast<size_t>(3), usageHistory.size());
    
    for (size_t i = usageHistory.size() - count; i < usageHistory.size(); ++i) {
        recentAvg += usageHistory[i].cpuUsage;
    }
    recentAvg /= static_cast<float>(count);
    
    
    if (recentAvg > 0.8f) {
        
    }
}

bool HardwareAdapter::shouldDegrade() const {
    std::lock_guard<std::mutex> lock(resourceMutex);
    
    
    return lastUsage.cpuUsage > 0.95f || lastUsage.memoryUsage > 0.95f;
}

HardwareAdapter::ResourceUsage HardwareAdapter::monitorResources() const {
    
    ResourceUsage usage;
    
    
    static std::mt19937 rng(42);
    static std::uniform_real_distribution<float> cpuDist(0.3f, 0.7f);
    static std::uniform_real_distribution<float> memDist(0.4f, 0.6f);
    
    usage.cpuUsage = cpuDist(rng);
    usage.gpuUsage = cpuDist(rng) * 0.8f;  
    usage.memoryUsage = memDist(rng);
    usage.availableThreads = 8;  
    
    return usage;
}

} 
