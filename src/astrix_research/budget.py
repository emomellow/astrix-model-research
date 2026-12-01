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
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS reservations "
                    "(id INTEGER PRIMARY KEY, experiment TEXT NOT NULL, day TEXT NOT NULL, usd TEXT NOT NULL)"
                )
                columns = {
                    column[1]
                    for column in connection.execute("PRAGMA table_info(reservations)")
                }
                if "id" not in columns:
                    # Preserve existing settlement associations when upgrading the legacy ledger.
                    connection.execute(
                        "ALTER TABLE reservations RENAME TO legacy_reservations"
                    )
                    connection.execute(
                        "CREATE TABLE reservations "
                        "(id INTEGER PRIMARY KEY, experiment TEXT NOT NULL, day TEXT NOT NULL, usd TEXT NOT NULL)"
                    )
                    connection.execute(
                        "INSERT INTO reservations SELECT rowid, experiment, day, usd FROM legacy_reservations"
                    )
                    connection.execute("DROP TABLE legacy_reservations")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS settlements "
                    "(reservation_id INTEGER PRIMARY KEY, actual_usd TEXT NOT NULL)"
                )
        except BaseException:
            connection.close()
            raise
        return connection

    def reserve(self, experiment: str, amount: Decimal, *, confirmed: bool) -> int:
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
            rows = db.execute(
                "SELECT experiment, COALESCE(actual_usd, usd) FROM reservations "
                "LEFT JOIN settlements ON reservation_id = reservations.id"
            ).fetchall()
            total = sum((Decimal(cost) for _, cost in rows), Decimal(0))
            current = sum(
                (Decimal(cost) for name, cost in rows if name == experiment), Decimal(0)
            )
            if total + amount > self.config.total_experiment_budget:
                raise BudgetExceeded("Total budget exceeded.")
            if current + amount > self.config.max_single_experiment_cost:
                raise BudgetExceeded("Experiment budget exceeded.")
            inserted = db.execute(
                "INSERT INTO reservations (experiment, day, usd) VALUES (?, ?, ?)",
                (experiment, datetime.now(UTC).date().isoformat(), str(amount)),
            )

            assert inserted.lastrowid is not None
            return inserted.lastrowid

    def settle(self, reservation_id: int, actual: Decimal) -> None:
        if not actual.is_finite() or actual < 0:
            raise ValueError("Invalid actual usage cost.")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if (
                db.execute(
                    "SELECT 1 FROM reservations WHERE id=?", (reservation_id,)
                ).fetchone()
                is None
            ):
                raise ValueError("Unknown reservation.")
            prior = db.execute(
                "SELECT actual_usd FROM settlements WHERE reservation_id=?",
                (reservation_id,),
            ).fetchone()
            if prior is None:
                db.execute(
                    "INSERT INTO settlements VALUES (?, ?)",
                    (reservation_id, str(actual)),
                )
            elif Decimal(prior[0]) != actual:
                raise ValueError("Reservation already settled with a different amount.")

    def status(self) -> dict[str, object]:
        booked = Decimal(0)
        actual_total = Decimal(0)
        uncertain = Decimal(0)
        daily: dict[str, Decimal] = {}
        if self.path.is_file():
            with closing(self._connect()) as db:
                for day, value, actual in db.execute(
                    "SELECT day, usd, actual_usd FROM reservations "
                    "LEFT JOIN settlements ON reservation_id = reservations.id"
                ):
                    amount = Decimal(actual if actual is not None else value)
                    booked += amount
                    daily[day] = daily.get(day, Decimal(0)) + amount
                    if actual is None:
                        uncertain += amount
                    else:
                        actual_total += amount
        return {
            "currency": "USD",
            "reserved_total": booked,
            "reserved_by_day": daily,
            "settled_actual": actual_total,
            "unsettled_upper_bound": uncertain,
        }
