# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Aritheia public entry point. Legacy package imports remain compatible."""
from agrel_public import __version__


def register_operator(op):
    """Register a user operator (aritheia.operators.Operator); see aritheia.operators."""
    from agrel_public.operators import register_operator as _r
    return _r(op)
