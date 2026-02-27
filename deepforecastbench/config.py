from dataclasses import dataclass

@dataclass
class Config:
    ticker: str = "ADANIPOWER.BO"
    period: str = "5y"
    window: int = 30

    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.001

    hidden_units: int = 64
    dropout: float = 0.2

    test_split: float = 0.2