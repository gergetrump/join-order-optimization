from abc import abstractmethod

from structures.structures import *


class JoinOrderingStrategy:

    name: str

    def __init__(self, q: Query):
        self.q = q

    @abstractmethod
    def run(self) -> JoinTreeNode:
        pass


