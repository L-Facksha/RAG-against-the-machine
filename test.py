from functools import lru_cache
from typing import Callable


def my_deroctor(func: Callable[[int], int]) -> Callable[[int], int]:
    def test(number: int) -> int:
        print("hi piziga")
        print("**********")
        print(func(number))
        print("**********")
        print("by piziga")
        return func(number)
    return test


@lru_cache
@my_deroctor
def calculate(number: int) -> int:
    print("Calculating...")
    return number * number


print(calculate(4))
print(calculate(5))
print(calculate(4))
print(calculate(6))
print(calculate(5))
