class StationNotFoundError(Exception):
    """Raised when a station is not found in the graph."""

    def __str__(self) -> str:
        return f"unknown station ID: {self.args[0]}"


class WeightNotFoundError(Exception):
    """Raised when a connection has no weight."""

    def __str__(self) -> str:
        from_id, to_id = self.args
        return f"connection has no weight: {from_id} -> {to_id}"


class UnionFindTypeError(Exception):
    """Raised when the union find is initialized with a non-integer size."""

    def __str__(self) -> str:
        return f"union find size must be an integer, got: {self.args[0]}"


class UnionFindValueError(Exception):
    """Raised when the union find is initialized with a negative size."""

    def __str__(self) -> str:
        return f"union find size must be non-negative, got: {self.args[0]}"


class UnionFindIndexError(Exception):
    """Raised when an index is out of bounds in the union find."""

    def __str__(self) -> str:
        return f"union find index out of bounds: {self.args[0]}"
