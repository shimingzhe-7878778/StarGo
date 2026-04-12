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
#include <array>
#include <vector>
#include <cstdint>

namespace GoAI {

class Board {
public:
    Board();
    
    
    bool playMove(int x, int y, Color color);
    
    
    void undoMove();
    
    
    bool isLegalMove(int x, int y, Color color) const;
    
    
    Color getColor(int x, int y) const;
    
    
    Color getCurrentPlayer() const { return currentPlayer; }
    
    
    BoardHash getHash() const;
    
    
    std::vector<Move> getLegalMoves() const;
    
    
    bool isGameOver() const;
    
    
    int getLiberties(int x, int y) const;
    
    
    Board clone() const;
    
private:
    
    std::array<std::array<Color, BOARD_SIZE + 2>, BOARD_SIZE + 2> board;
    
    
    Color currentPlayer;
    
    
    int koX, koY;
    
    
    struct MoveRecord {
        int x, y;
        Color captured;  
        Color player;
    };
    std::vector<MoveRecord> history;
    
    
    void removeGroup(int x, int y);
    bool hasLiberty(int x, int y, Color color, 
                    std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2>& visited) const;
    void floodFill(int x, int y, Color color,
                   std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2>& visited,
                   std::vector<std::pair<int,int>>& group) const;
};

} 
