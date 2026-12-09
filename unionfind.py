"""Union find with union by size and path halfing"""

from exceptions import UnionFindIndexError, UnionFindTypeError, UnionFindValueError


class UnionFind:
    def __init__(self, size: int) -> None:
        if isinstance(size, bool) or not isinstance(size, int):
            raise UnionFindTypeError(size)
        if size < 0:
            raise UnionFindValueError(size)

        self.parent = list(range(size))
        self.size = [1] * size
        self.components = size

    def __len__(self) -> int:
        return len(self.parent)

    def find(self, i: int) -> int:
        "Return the set containing i"
        # check for errors
        if isinstance(i, bool) or not isinstance(i, int):
            raise UnionFindTypeError(self.size)
        if not 0 <= i < len(self.parent):
            raise UnionFindIndexError(len(self.parent))

        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]  # path halfing
            i = parent[i]
        return i

    def union(self, i: int, j: int) -> bool:
        """merge sets i and j, return true if distinct sets were merged else False"""

        rootI, rootJ = self.find(i), self.find(j)
        if rootI == rootJ:
            return False
        if self.size[rootI] == self.size[rootJ]:
            rootI, rootJ = rootJ, rootI  # swap
        self.parent[rootJ] = rootI
        self.size[rootI] += self.size[rootJ]
        self.components -= 1
        return True
