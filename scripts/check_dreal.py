#!/usr/bin/env python3
"""Smoke-test the dReal Python binding with SAT and UNSAT formulas."""
from __future__ import annotations

import sys


def main() -> int:
    try:
        from dreal import And, CheckSatisfiability, Variable, sin
    except Exception as exc:  # diagnostic intentionally includes loader errors
        print(f"DREAL_IMPORT_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    x = Variable("x")
    sat_formula = And(x >= 0, x <= 1, sin(x) >= 0)
    sat_result = CheckSatisfiability(sat_formula, 1e-4)
    print(f"SAT_RESULT: {sat_result}")
    if sat_result is None:
        print("ERROR: expected a delta-sat box for the SAT formula", file=sys.stderr)
        return 3

    unsat_formula = And(x >= 1, x <= 0)
    unsat_result = CheckSatisfiability(unsat_formula, 1e-4)
    print(f"UNSAT_RESULT: {unsat_result}")
    if unsat_result is not None:
        print("ERROR: expected None (UNSAT) for the contradictory formula", file=sys.stderr)
        return 4

    print("DREAL_SMOKE_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
