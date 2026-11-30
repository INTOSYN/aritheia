# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Public interface for user operators (`aritheia.operator.v1`). See agrel_public/operators.py for the contract."""
from agrel_public.operators import (INTERFACE, Axes, Case, Operator, OperatorRejected, bound_case, quantize,  # noqa: F401
                                    exact_matmul_case, register_operator, registered)

__all__ = ["INTERFACE", "Axes", "Case", "Operator", "OperatorRejected", "bound_case", "exact_matmul_case", "quantize",
           "register_operator", "registered"]
