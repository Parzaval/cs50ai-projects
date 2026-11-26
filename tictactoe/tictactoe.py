"""
Tic Tac Toe Player
"""

import copy
import math

X = "X"
O = "O"
EMPTY = None


def initial_state():
    """
    Returns starting state of the board.
    """
    return [[EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY]]


def player(board):
    """
    Returns player who has the next turn on a board.
    """
    x_count = sum(row.count(X) for row in board)
    o_count = sum(row.count(O) for row in board)

    # X moves first, so whenever the counts are equal it is X's turn
    return X if x_count == o_count else O


def actions(board):
    """
    Returns set of all possible actions (i, j) available on the board.
    """
    return {
        (i, j)
        for i in range(3)
        for j in range(3)
        if board[i][j] == EMPTY
    }


def result(board, action):
    """
    Returns the board that results from making move (i, j) on the board.
    """
    if action not in actions(board):
        raise ValueError("Invalid action")

    i, j = action
    new_board = copy.deepcopy(board)
    new_board[i][j] = player(board)
    return new_board


def winner(board):
    """
    Returns the winner of the game, if there is one.
    """
    lines = []

    # Rows and columns
    for k in range(3):
        lines.append([board[k][0], board[k][1], board[k][2]])
        lines.append([board[0][k], board[1][k], board[2][k]])

    # Diagonals
    lines.append([board[0][0], board[1][1], board[2][2]])
    lines.append([board[0][2], board[1][1], board[2][0]])

    for line in lines:
        if line[0] != EMPTY and line[0] == line[1] == line[2]:
            return line[0]

    return None


def terminal(board):
    """
    Returns True if game is over, False otherwise.
    """
    if winner(board) is not None:
        return True

    # No winner: the game is over only if every cell is filled
    return all(cell != EMPTY for row in board for cell in row)


def utility(board):
    """
    Returns 1 if X has won the game, -1 if O has won, 0 otherwise.
    """
    win = winner(board)
    if win == X:
        return 1
    if win == O:
        return -1
    return 0


def minimax(board):
    """
    Returns the optimal action for the current player on the board.
    """
    if terminal(board):
        return None

    if player(board) == X:
        # X is the maximising player: pick the move with the highest value
        best_value = -math.inf
        best_action = None
        for action in actions(board):
            value = min_value(result(board, action), best_value, math.inf)
            if value > best_value:
                best_value = value
                best_action = action
        return best_action

    # O is the minimising player: pick the move with the lowest value
    best_value = math.inf
    best_action = None
    for action in actions(board):
        value = max_value(result(board, action), -math.inf, best_value)
        if value < best_value:
            best_value = value
            best_action = action
    return best_action


def max_value(board, alpha, beta):
    """
    Returns the best score X can force from this board (alpha-beta pruning).
    """
    if terminal(board):
        return utility(board)

    value = -math.inf
    for action in actions(board):
        value = max(value, min_value(result(board, action), alpha, beta))
        alpha = max(alpha, value)
        if alpha >= beta:
            # O already has a better option elsewhere, so stop searching here
            break
    return value


def min_value(board, alpha, beta):
    """
    Returns the best score O can force from this board (alpha-beta pruning).
    """
    if terminal(board):
        return utility(board)

    value = math.inf
    for action in actions(board):
        value = min(value, max_value(result(board, action), alpha, beta))
        beta = min(beta, value)
        if alpha >= beta:
            # X already has a better option elsewhere, so stop searching here
            break
    return value
