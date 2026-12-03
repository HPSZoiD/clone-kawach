"""Basic arithmetic helpers and command-line calculator."""

from __future__ import annotations

import argparse


def calculate(first: float, operator: str, second: float) -> float:
    """Apply an arithmetic operator to two numbers."""
    if operator == "+":
        return first + second
    if operator == "-":
        return first - second
    if operator == "*":
        return first * second
    if operator == "/":
        if second == 0:
            raise ValueError("Cannot divide by zero.")
        return first / second
    raise ValueError(f"Unsupported operator: {operator}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate with two numbers.")
    parser.add_argument("first", type=float, help="first number")
    parser.add_argument("operator", choices=["+", "-", "*", "/"], help="arithmetic operation")
    parser.add_argument("second", type=float, help="second number")
    args = parser.parse_args()

    try:
        print(calculate(args.first, args.operator, args.second))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
