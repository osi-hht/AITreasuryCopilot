from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class Plan:
    transfers: List[Dict[str, Any]] = field(default_factory=list)
    hedges: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
