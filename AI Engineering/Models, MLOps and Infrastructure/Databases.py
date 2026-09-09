"""
DATABASES
===========

1. WHAT IS A DATABASE?
----------------------
A database is an organised collection of data that can be stored, queried,
updated, and retrieved efficiently. In AI Engineering, databases are used to store
training data, predictions, user feedback, model metadata, embeddings, and logs.

2. CORE CONCEPTS
----------------
A. Relational Databases (SQL)
   Data is stored in tables with rows and columns.
   Examples: PostgreSQL, MySQL, SQLite.
   Use ACID transactions and structured schemas.

B. NoSQL Databases
   Flexible schemas for unstructured/semi-structured data.
   Types: document (MongoDB), key-value (Redis), wide-column (Cassandra),
          graph (Neo4j).

C. Vector Databases
   Store embeddings and support similarity search.
   Examples: Pinecone, Weaviate, Chroma, pgvector, Milvus.
   Essential for RAG and semantic search.

D. CRUD Operations
   Create, Read, Update, Delete.

E. Indexing
   Speeds up queries by creating data structures like B-trees and inverted indexes.

F. Normalisation
   Organising data to reduce redundancy and improve integrity.

3. CODE IMPLEMENTATION
----------------------
Use Python's built-in sqlite3 to demonstrate SQL CRUD, queries, and a vector
table concept.
"""

import sqlite3
from typing import List, Dict, Any


# ---------------------------------------------------------------------------
# SQLite database wrapper
# ---------------------------------------------------------------------------
class InMemoryDatabase:
    def __init__(self):
        self.conn = sqlite3.connect(":memory:")
        self.cursor = self.conn.cursor()

    def execute(self, query: str, params: tuple = ()):
        self.cursor.execute(query, params)
        self.conn.commit()

    def query(self, query: str, params: tuple = ()) -> List[tuple]:
        self.cursor.execute(query, params)
        return self.cursor.fetchall()

    def close(self):
        self.conn.close()


# ---------------------------------------------------------------------------
# Demo: Relational SQL operations
# ---------------------------------------------------------------------------
def demo_sql_crud():
    db = InMemoryDatabase()

    # Create table
    db.execute("""
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER,
            role TEXT
        )
    """)

    # Insert
    users = [
        ("Alice", 30, "data_scientist"),
        ("Bob", 25, "engineer"),
        ("Charlie", 35, "manager"),
    ]
    db.executemany = lambda query, seq: [db.execute(query, row) for row in seq]
    for user in users:
        db.execute("INSERT INTO users (name, age, role) VALUES (?, ?, ?)", user)

    # Read
    print("SQL CRUD Demo")
    print("All users:")
    for row in db.query("SELECT * FROM users"):
        print(f"  {row}")

    # Update
    db.execute("UPDATE users SET age = ? WHERE name = ?", (31, "Alice"))
    print("\nAfter updating Alice's age:")
    for row in db.query("SELECT * FROM users WHERE name = 'Alice'"):
        print(f"  {row}")

    # Delete
    db.execute("DELETE FROM users WHERE name = ?", ("Bob",))
    print("\nAfter deleting Bob:")
    for row in db.query("SELECT * FROM users"):
        print(f"  {row}")

    # Aggregation
    print("\nAverage age:")
    avg_age = db.query("SELECT AVG(age) FROM users")[0][0]
    print(f"  {avg_age:.2f}")

    db.close()


# ---------------------------------------------------------------------------
# Demo: Vector database concept
# ---------------------------------------------------------------------------
def demo_vector_table():
    db = InMemoryDatabase()

    db.execute("""
        CREATE TABLE embeddings (
            id INTEGER PRIMARY KEY,
            text TEXT,
            embedding TEXT
        )
    """)

    texts = [
        ("The cat sat on the mat", "[0.1, 0.2, 0.3]"),
        ("Machine learning is powerful", "[0.8, 0.1, 0.5]"),
        ("Python is a programming language", "[0.4, 0.6, 0.2]"),
    ]
    for text, emb in texts:
        db.execute("INSERT INTO embeddings (text, embedding) VALUES (?, ?)", (text, emb))

    print("\nVector Storage Concept")
    print("Stored embeddings:")
    for row in db.query("SELECT text, embedding FROM embeddings"):
        print(f"  {row[0]} → {row[1]}")
    print("  In production, use a vector DB with approximate nearest neighbour search.")

    db.close()


# ---------------------------------------------------------------------------
# Demo: Database types
# ---------------------------------------------------------------------------
def demo_database_types():
    print("\nCommon Database Types in AI Engineering")
    types = [
        ("PostgreSQL + pgvector", "Relational + vector extension for RAG"),
        ("Redis", "Key-value cache and message broker"),
        ("MongoDB", "Document store for flexible metadata and logs"),
        ("Pinecone/Weaviate", "Managed vector databases for semantic search"),
        ("Neo4j", "Graph database for knowledge graphs"),
    ]
    for name, use in types:
        print(f"  {name:<25}: {use}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_sql_crud()
    demo_vector_table()
    demo_database_types()
