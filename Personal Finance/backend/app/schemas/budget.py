from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class BudgetBase(BaseModel):
    category_id: int
    limit_amount: Decimal
    month: int
    year: int


class BudgetCreate(BudgetBase):
    pass


class BudgetOut(BudgetBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
