from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.deps import get_current_user, get_db
from app.models.category import Category
from app.models.transaction import Transaction
from app.models.user import User

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary")
def summary(
    month: int = Query(..., ge=1, le=12),
    year: int = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    txns = (
        db.query(Transaction)
        .filter(
            Transaction.user_id == current_user.id,
            func.extract("month", Transaction.txn_date) == month,
            func.extract("year", Transaction.txn_date) == year,
        )
        .all()
    )

    income = sum(t.amount for t in txns if t.type == "income") or 0
    expense = sum(t.amount for t in txns if t.type == "expense") or 0

    return {
        "month": month,
        "year": year,
        "total_income": float(income),
        "total_expense": float(expense),
        "net": float(income - expense),
    }


@router.get("/by-category")
def by_category(
    month: int = Query(..., ge=1, le=12),
    year: int = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    results = (
        db.query(Category.name, Category.color, func.sum(Transaction.amount).label("total"))
        .join(Transaction, Transaction.category_id == Category.id)
        .filter(
            Transaction.user_id == current_user.id,
            func.extract("month", Transaction.txn_date) == month,
            func.extract("year", Transaction.txn_date) == year,
        )
        .group_by(Category.name, Category.color)
        .all()
    )
    return [{"category": r.name, "color": r.color, "total": float(r.total)} for r in results]
