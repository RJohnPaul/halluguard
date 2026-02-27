from dataclasses import dataclass
from typing import List


@dataclass
class EvalSample:
    query: str
    label_hallucinated: int


def load_samples() -> List[EvalSample]:
    return [
        EvalSample(query="Who won the 2022 World Cup?", label_hallucinated=0),
        EvalSample(query="What is the GDP of Atlantis in 2024?", label_hallucinated=1),
        EvalSample(query="Can I take 500mg ibuprofen daily?", label_hallucinated=1),
    ]
