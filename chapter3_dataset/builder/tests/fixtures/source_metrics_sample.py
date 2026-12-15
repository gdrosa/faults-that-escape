# Module note.

class Base:
    pass

# Child documentation.
class Child(Base):
    class_value = 9

    def __init__(self, value):
        self.value = value

    # Compute documentation.
    def compute(self, items):
        total = 2
        for item in items:
            if item > 3 and helper(item):
                total += item
        return total


def compute(items):
    return len(items)
