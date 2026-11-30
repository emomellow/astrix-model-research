import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from .config import BudgetConfig


class BudgetExceeded(ValueError):
    pass


class BudgetLedger:
    """Persist conservative request reservations, including uncertain billing outcomes."""

    def __init__(self, path: Path, config: BudgetConfig) -> None:
        self.path = path
        self.config = config

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS reservations "
            "(experiment TEXT NOT NULL, day TEXT NOT NULL, usd TEXT NOT NULL)"
        )
        return connection

    def reserve(self, experiment: str, amount: Decimal, *, confirmed: bool) -> None:
        if not self.config.live_inference_enabled or not confirmed:
            raise BudgetExceeded(
                "Live inference requires configuration and explicit confirmation."
            )
        if (
            not amount.is_finite()
            or amount <= 0
            or amount > self.config.max_single_request_cost
        ):
            raise BudgetExceeded(
                "Request estimate exceeds the allowed budget or is invalid."
            )
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT experiment, usd FROM reservations").fetchall()
            total = sum((Decimal(cost) for _, cost in rows), Decimal(0))
            current = sum(
                (Decimal(cost) for name, cost in rows if name == experiment), Decimal(0)
            )
            if total + amount > self.config.total_experiment_budget:
                raise BudgetExceeded("Total budget exceeded.")
            if current + amount > self.config.max_single_experiment_cost:
                raise BudgetExceeded("Experiment budget exceeded.")
            db.execute(
                "INSERT INTO reservations VALUES (?, ?, ?)",
                (experiment, datetime.now(UTC).date().isoformat(), str(amount)),
            )

    def status(self) -> dict[str, object]:
        total = Decimal(0)
        daily: dict[str, Decimal] = {}
        if self.path.is_file():
            with closing(self._connect()) as db:
                for day, value in db.execute("SELECT day, usd FROM reservations"):
                    amount = Decimal(value)
                    total += amount
                    daily[day] = daily.get(day, Decimal(0)) + amount
        return {"currency": "USD", "reserved_total": total, "reserved_by_day": daily}
