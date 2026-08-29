from datetime import date
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, ConfigDict


class TransactionBase(BaseModel):
    amount: Decimal
    type: str  # "income" or "expense"
    description: Optional[str] = ""
    txn_date: date
    category_id: Optional[int] = None


class TransactionCreate(TransactionBase):
    pass


class TransactionUpdate(BaseModel):
    amount: Optional[Decimal] = None
    type: Optional[str] = None
    description: Optional[str] = None
    txn_date: Optional[date] = None
    category_id: Optional[int] = None


class TransactionOut(TransactionBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
