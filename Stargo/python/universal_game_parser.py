# MIT License
# 
# Copyright (c) 2026 GoAI Project

import re
import numpy as np

class SGFParser:
    """Simple SGF parser for Stargo."""
    
    def _parse_content(self, content):
        """Parse SGF content and return a list of board states."""
        moves = re.findall(r';([BW])\[([a-z]{2})\]', content)
        board_states = []
        board = np.zeros((19, 19), dtype=np.int8)
        
        for player_char, move in moves:
            if len(move) == 2:
                x = ord(move[0]) - ord('a')
                y = ord(move[1]) - ord('a')
                if 0 <= x < 19 and 0 <= y < 19:
                    player = 1 if player_char == 'B' else 2
                    board[y][x] = player
                    board_states.append(board.copy())
        
        return {'board_states': board_states}

class SimpleRuleBasedEvaluator:
    """Simple rule-based evaluator for AGS training labels."""
    def __init__(self, board_size=19):
        self.board_size = board_size
