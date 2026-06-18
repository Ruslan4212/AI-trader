import unittest
from core.math_utils import add


class TestAdd(unittest.TestCase):
    def test_add_positive_numbers(self):
        self.assertEqual(add(2, 3), 5)

    def test_add_negative_numbers(self):
        self.assertEqual(add(-1, -2), -3)

    def test_add_zero(self):
        self.assertEqual(add(0, 0), 0)

    def test_add_mixed(self):
        self.assertEqual(add(-1, 1), 0)

    def test_add_floats(self):
        self.assertEqual(add(1.5, 2.5), 4.0)


if __name__ == "__main__":
    unittest.main()
