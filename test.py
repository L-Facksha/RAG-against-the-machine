from functools import lru_cache


def my_deroctor(func):
    def test(number):
        print("hi piziga")
        print("**********")
        print(func(number))
        print("**********")
        print("by piziga")
        return func(number)
    return test


@lru_cache
@my_deroctor
def calculate(number):
    print("Calculating...")
    return number * number


print(calculate(4))
print(calculate(5))
print(calculate(4))
print(calculate(6))
print(calculate(5))
