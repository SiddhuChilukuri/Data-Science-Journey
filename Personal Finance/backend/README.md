# Expense Tracker — Backend (FastAPI)

## What's in here

```
backend/
  app/
    core/       config.py (settings), security.py (JWT + password hashing)
    db/         database.py (SQLAlchemy engine/session setup)
    models/     SQLAlchemy models: User, Category, Transaction, Budget
    schemas/    Pydantic request/response schemas
    routers/    auth, categories, transactions, budgets, analytics
    deps.py     shared dependencies (get_db, get_current_user)
    main.py     app entry point
  requirements.txt
  .env.example
```

It runs on SQLite locally (zero setup, just a file on disk) and switches to
PostgreSQL automatically in production just by changing one environment
variable — no code changes needed.

## 1. Install Python (if you don't have it)

Check if you already have it:
```bash
python3 --version
```
If that fails, install Python 3.11+ from https://www.python.org/downloads/
(Windows/Mac installers are one-click). On Mac you can also use
`brew install python3`.

## 2. Create a virtual environment

A virtual environment keeps this project's packages separate from everything
else on your machine.

```bash
cd backend
python3 -m venv venv

# activate it:
source venv/bin/activate       # Mac/Linux
venv\Scripts\activate          # Windows
```

You'll know it worked because your terminal prompt will show `(venv)` at the
start of the line.

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Set up your environment file

```bash
cp .env.example .env
```

Open `.env` and replace `SECRET_KEY` with a random string (this signs your
JWTs — never share it or commit it to Git). You can generate one with:
```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

## 5. Run the server

```bash
uvicorn app.main:app --reload
```

You should see something like `Uvicorn running on http://127.0.0.1:8000`.

## 6. Try it out

Open **http://127.0.0.1:8000/docs** in your browser. FastAPI auto-generates
an interactive API explorer — you can test every endpoint from there without
writing any frontend code yet.

Try this sequence:
1. `POST /auth/register` — create a user (email + password)
2. `POST /auth/login` — get back an `access_token`
3. Click the "Authorize" button at the top of the docs page, paste in the
   access token
4. `POST /categories` — create a category, e.g. `{"name": "Groceries", "type": "expense"}`
5. `POST /transactions` — log a transaction against that category
6. `GET /analytics/summary?month=1&year=2026` — see it show up in your totals

A file called `expense_tracker.db` will appear in the `backend/` folder —
that's your local SQLite database. Safe to delete anytime to start fresh.

## What's next

- Build the frontend against this API (base URL `http://127.0.0.1:8000`)
- When ready to go live: push this to GitHub, deploy to Render as a web
  service, add a free Render PostgreSQL database, and set `DATABASE_URL` and
  `SECRET_KEY` as environment variables in the Render dashboard — no code
  changes required, since the app already reads both from the environment.
