from aritheia import register_operator

from llm_probes import PROBES

for operator in PROBES:
    register_operator(operator)
