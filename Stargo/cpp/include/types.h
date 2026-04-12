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
#include <cstdint>

namespace GoAI {

constexpr int BOARD_SIZE = 19;
constexpr int BOARD_AREA = BOARD_SIZE * BOARD_SIZE;

enum class Color {
    EMPTY = 0,
    BLACK = 1,
    WHITE = 2,
    BORDER = 3  
};

enum class GamePhase {
    OPENING,    
    MIDDLEGAME, 
    FIGHTING,   
    ENDGAME     
};

enum class PressureLevel {
    ADVANTAGE,      
    BALANCED,       
    CRITICAL,       
    DISADVANTAGE    
};

struct Move {
    int x;
    int y;
    float score;  
    
    Move() : x(-1), y(-1), score(0.0f) {}
    Move(int x, int y, float s = 0.0f) : x(x), y(y), score(s) {}
    
    bool isValid() const { return x >= 0 && x < BOARD_SIZE && y >= 0 && y < BOARD_SIZE; }
    bool operator==(const Move& other) const { return x == other.x && y == other.y; }
    bool operator<(const Move& other) const { 
        return (x < other.x) || (x == other.x && y < other.y); 
    }
};

using BoardHash = uint64_t;

} 
