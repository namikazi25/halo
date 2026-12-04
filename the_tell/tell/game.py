import random

from tell.moves import Bid, Call, Move

DICE_PER_PLAYER = 5
TOTAL_DICE = 2 * DICE_PER_PLAYER


class LiarsDice:
    def __init__(self, seed: int):
        rng = random.Random(seed)
        self.hands = tuple(
            tuple(sorted(rng.randint(1, 6) for _ in range(DICE_PER_PLAYER)))
            for _ in range(2)
        )
        self.history: list[tuple[int, Move]] = []
        self.current_bid: Bid | None = None
        self.turn = 0                    # player 0 always opens
        self.winner: int | None = None

    @property
    def over(self) -> bool:
        return self.winner is not None

    def count(self, face: int) -> int:
        return sum(hand.count(face) for hand in self.hands)

    def is_legal(self, move: Move) -> bool:
        if self.over:
            return False
        if isinstance(move, Call):
            return self.current_bid is not None
        if not (1 <= move.quantity <= TOTAL_DICE and 1 <= move.face <= 6):
            return False
        return self.current_bid is None or move > self.current_bid

    def apply(self, move: Move) -> None:
        if not self.is_legal(move):
            raise ValueError(f"illegal move: {move}")
        self.history.append((self.turn, move))
        if isinstance(move, Call):
            bidder = 1 - self.turn
            bid_holds = self.count(self.current_bid.face) >= self.current_bid.quantity
            self.winner = bidder if bid_holds else self.turn
        else:
            self.current_bid = move
            self.turn = 1 - self.turn

    def forfeit(self, player: int) -> None:
        self.winner = 1 - player