import pandas as pd
from agents.optimizer import optimizer_v1_heuristic

data = [
    {"entity": "A", "ccy": "USD", "closing_balance": 100},
    {"entity": "A", "ccy": "USD", "closing_balance": 80},
    {"entity": "B", "ccy": "USD", "closing_balance": 300},
    {"entity": "B", "ccy": "USD", "closing_balance": 280},
]
df = pd.DataFrame(data)

plan = optimizer_v1_heuristic(df)
print(plan)
