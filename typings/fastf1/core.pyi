import pandas as pd

class Session:
    laps: pd.DataFrame
    results: pd.DataFrame
    event: pd.Series
    total_laps: int | None
    date: pd.Timestamp | None
    def load(self, *, laps: bool = ..., telemetry: bool = ..., weather: bool = ..., messages: bool = ...) -> None: ...
