"""Built-in operators re-written through the public interface (aritheia.operators).

Each module defines build() -> Operator (named rewrite_<builtin>) and BUILTIN, the built-in operator it re-writes.
tests/test_user_operators.py checks that each produces exactly the same cases (parameters, seeds, input bytes, answers) and the
same verdicts as the built-in operator. Loading a module as a plugin registers its operator.
"""
MODULES = ("gather", "cumsum_cast", "unsigned_compare", "transpose", "reduce", "rmsnorm", "softmax_repeat")
