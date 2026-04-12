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




#include "board.h"
#include <cstring>
#include <random>
#include <set>

namespace GoAI {

Board::Board() : currentPlayer(Color::BLACK), koX(-1), koY(-1) {
    
    for (int i = 0; i < BOARD_SIZE + 2; ++i) {
        for (int j = 0; j < BOARD_SIZE + 2; ++j) {
            if (i == 0 || i == BOARD_SIZE + 1 || j == 0 || j == BOARD_SIZE + 1) {
                board[i][j] = Color::BORDER;
            } else {
                board[i][j] = Color::EMPTY;
            }
        }
    }
}

bool Board::playMove(int x, int y, Color color) {
    if (!isLegalMove(x, y, color)) {
        return false;
    }
    
    
    int bx = x + 1, by = y + 1;
    board[bx][by] = color;
    
    
    Color opponent = (color == Color::BLACK) ? Color::WHITE : Color::BLACK;
    std::vector<std::pair<int,int>> capturedStones;
    
    
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    for (int dir = 0; dir < 4; ++dir) {
        int nx = bx + dx[dir], ny = by + dy[dir];
        if (board[nx][ny] == opponent) {
            std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2> visited{};
            std::vector<std::pair<int,int>> group;
            floodFill(nx, ny, opponent, visited, group);
            
            
            bool hasLib = false;
            for (auto& stone : group) {
                for (int d = 0; d < 4; ++d) {
                    int checkX = stone.first + dx[d];
                    int checkY = stone.second + dy[d];
                    if (board[checkX][checkY] == Color::EMPTY) {
                        hasLib = true;
                        break;
                    }
                }
                if (hasLib) break;
            }
            
            
            if (!hasLib) {
                capturedStones.insert(capturedStones.end(), group.begin(), group.end());
            }
        }
    }
    
    
    Color capturedPos = Color::EMPTY;
    for (auto& stone : capturedStones) {
        board[stone.first][stone.second] = Color::EMPTY;
        capturedPos = static_cast<Color>(stone.first * 100 + stone.second);
    }
    
    
    if (capturedStones.size() == 1) {
        koX = capturedStones[0].first - 1;
        koY = capturedStones[0].second - 1;
    } else {
        koX = koY = -1;
    }
    
    
    history.push_back({x, y, capturedPos, color});
    
    
    currentPlayer = opponent;
    
    return true;
}

void Board::undoMove() {
    if (history.empty()) return;
    
    auto& record = history.back();
    int bx = record.x + 1, by = record.y + 1;
    
    
    if (record.captured != Color::EMPTY) {
        int cx = static_cast<int>(record.captured) / 100;
        int cy = static_cast<int>(record.captured) % 100;
        board[cx][cy] = (record.player == Color::BLACK) ? Color::WHITE : Color::BLACK;
    }
    
    
    board[bx][by] = Color::EMPTY;
    
    
    currentPlayer = record.player;
    
    history.pop_back();
}

bool Board::isLegalMove(int x, int y, Color color) const {
    if (x < 0 || x >= BOARD_SIZE || y < 0 || y >= BOARD_SIZE) {
        return false;
    }
    
    int bx = x + 1, by = y + 1;
    
    
    if (board[bx][by] != Color::EMPTY) {
        return false;
    }
    
    
    if (x == koX && y == koY) {
        return false;
    }
    
    
    Color opponent = (color == Color::BLACK) ? Color::WHITE : Color::BLACK;
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    
    auto tempBoard = const_cast<Board*>(this)->board;
    const_cast<Board*>(this)->board[bx][by] = color;
    
    bool suicide = true;
    
    
    for (int dir = 0; dir < 4; ++dir) {
        int nx = bx + dx[dir], ny = by + dy[dir];
        if (const_cast<Board*>(this)->board[nx][ny] == opponent) {
            std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2> visited{};
            std::vector<std::pair<int,int>> group;
            const_cast<Board*>(this)->floodFill(nx, ny, opponent, visited, group);
            
            bool hasLib = false;
            for (auto& stone : group) {
                for (int d = 0; d < 4; ++d) {
                    int checkX = stone.first + dx[d];
                    int checkY = stone.second + dy[d];
                    if (const_cast<Board*>(this)->board[checkX][checkY] == Color::EMPTY) {
                        hasLib = true;
                        break;
                    }
                }
                if (hasLib) break;
            }
            
            if (!hasLib) {
                suicide = false;  
                break;
            }
        }
    }
    
    
    if (suicide) {
        std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2> visited{};
        suicide = !hasLiberty(bx, by, color, visited);
    }
    
    
    const_cast<Board*>(this)->board = tempBoard;
    
    return !suicide;
}

Color Board::getColor(int x, int y) const {
    if (x < 0 || x >= BOARD_SIZE || y < 0 || y >= BOARD_SIZE) {
        return Color::BORDER;
    }
    return board[x + 1][y + 1];
}

BoardHash Board::getHash() const {
    
    BoardHash hash = 0;
    std::mt19937_64 rng(12345);  
    
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            if (board[i+1][j+1] != Color::EMPTY) {
                
                BoardHash posHash = static_cast<BoardHash>(i * BOARD_SIZE + j + 1);
                BoardHash colorHash = (board[i+1][j+1] == Color::BLACK) ? 0x123456789ABCDEFULL 
                                                                         : 0xFEDCBA987654321ULL;
                hash ^= (posHash * colorHash);
            }
        }
    }
    
    
    if (currentPlayer == Color::WHITE) {
        hash ^= 0xAAAAAAAAAAAAAAAAULL;
    }
    
    return hash;
}

std::vector<Move> Board::getLegalMoves() const {
    std::vector<Move> moves;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        for (int j = 0; j < BOARD_SIZE; ++j) {
            if (isLegalMove(i, j, currentPlayer)) {
                moves.emplace_back(i, j);
            }
        }
    }
    return moves;
}

bool Board::isGameOver() const {
    
    
    return getLegalMoves().empty();
}

int Board::getLiberties(int x, int y) const {
    if (x < 0 || x >= BOARD_SIZE || y < 0 || y >= BOARD_SIZE) {
        return 0;
    }
    
    int bx = x + 1, by = y + 1;
    Color color = board[bx][by];
    if (color == Color::EMPTY || color == Color::BORDER) {
        return 0;
    }
    
    std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2> visited{};
    std::vector<std::pair<int,int>> group;
    const_cast<Board*>(this)->floodFill(bx, by, color, visited, group);
    
    
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    std::set<std::pair<int,int>> libertySet;
    for (auto& stone : group) {
        for (int d = 0; d < 4; ++d) {
            int nx = stone.first + dx[d];
            int ny = stone.second + dy[d];
            if (board[nx][ny] == Color::EMPTY) {
                libertySet.insert({nx, ny});
            }
        }
    }
    
    return static_cast<int>(libertySet.size());
}

Board Board::clone() const {
    Board newBoard;
    newBoard.board = this->board;
    newBoard.currentPlayer = this->currentPlayer;
    newBoard.koX = this->koX;
    newBoard.koY = this->koY;
    newBoard.history = this->history;
    return newBoard;
}

void Board::removeGroup(int x, int y) {
    Color color = board[x][y];
    if (color == Color::EMPTY || color == Color::BORDER) return;
    
    std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2> visited{};
    std::vector<std::pair<int,int>> group;
    floodFill(x, y, color, visited, group);
    
    for (auto& stone : group) {
        board[stone.first][stone.second] = Color::EMPTY;
    }
}

bool Board::hasLiberty(int x, int y, Color color,
                       std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2>& visited) const {
    if (board[x][y] != color || visited[x][y]) {
        return false;
    }
    
    visited[x][y] = true;
    
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    for (int d = 0; d < 4; ++d) {
        int nx = x + dx[d], ny = y + dy[d];
        if (board[nx][ny] == Color::EMPTY) {
            return true;
        }
        if (board[nx][ny] == color && hasLiberty(nx, ny, color, visited)) {
            return true;
        }
    }
    
    return false;
}

void Board::floodFill(int x, int y, Color color,
                      std::array<std::array<bool, BOARD_SIZE + 2>, BOARD_SIZE + 2>& visited,
                      std::vector<std::pair<int,int>>& group) const {
    if (board[x][y] != color || visited[x][y]) {
        return;
    }
    
    visited[x][y] = true;
    group.push_back({x, y});
    
    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};
    
    for (int d = 0; d < 4; ++d) {
        floodFill(x + dx[d], y + dy[d], color, visited, group);
    }
}

} 
