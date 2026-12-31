"""Deterministic SQLite database seeder for an E-Commerce & Support analytics schema."""

from datetime import datetime, timedelta
from pathlib import Path
import random
import sqlite3

from app.config import settings


def seed_database(db_path: str | Path | None = None, force: bool = False) -> Path:
    """Create and populate the sample analytics SQLite database deterministically."""
    target = Path(db_path or settings.database_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        return target

    if target.exists() and force:
        target.unlink()

    conn = sqlite3.connect(str(target))
    cur = conn.cursor()

    cur.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL,
            phone TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            city TEXT NOT NULL,
            state TEXT NOT NULL,
            segment TEXT NOT NULL CHECK(segment IN ('Retail', 'SMB', 'Enterprise')),
            signup_date TEXT NOT NULL
        );

        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price REAL NOT NULL,
            cost_price REAL NOT NULL,
            stock_qty INTEGER NOT NULL
        );

        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('completed', 'pending', 'cancelled', 'returned')),
            payment_method TEXT NOT NULL CHECK(payment_method IN ('UPI', 'Credit Card', 'NetBanking', 'COD')),
            total_amount REAL NOT NULL,
            discount_amount REAL NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            line_total REAL NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(order_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );

        CREATE TABLE support_tickets (
            ticket_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_id INTEGER,
            issue_category TEXT NOT NULL,
            priority TEXT NOT NULL CHECK(priority IN ('low', 'medium', 'high', 'critical')),
            status TEXT NOT NULL CHECK(status IN ('open', 'in_progress', 'resolved')),
            created_at TEXT NOT NULL,
            resolution_hours REAL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (order_id) REFERENCES orders(order_id)
        );
        """
    )

    rng = random.Random(42)

    cities = [
        ("Bengaluru", "Karnataka"),
        ("Mumbai", "Maharashtra"),
        ("Hyderabad", "Telangana"),
        ("Pune", "Maharashtra"),
        ("Delhi", "Delhi"),
        ("Chennai", "Tamil Nadu"),
        ("Gurugram", "Haryana"),
        ("Ahmedabad", "Gujarat"),
    ]
    first_names = [
        "Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Priya", "Kabir", "Meera",
        "Arjun", "Sneha", "Siddharth", "Neha", "Aditya", "Kavya", "Rahul", "Ishita",
    ]
    last_names = [
        "Sharma", "Patel", "Reddy", "Nair", "Iyer", "Verma", "Gupta", "Kulkarni",
        "Mehta", "Joshi", "Rao", "Das",
    ]
    segments = ["Retail", "Retail", "Retail", "SMB", "SMB", "Enterprise"]

    base_date = datetime(2026, 1, 1)
    customers = []
    for cid in range(1, 61):
        fname = rng.choice(first_names)
        lname = rng.choice(last_names)
        city, state = rng.choice(cities)
        seg = rng.choice(segments)
        signup = (base_date + timedelta(days=rng.randint(0, 220))).strftime("%Y-%m-%d")
        customers.append(
            (
                cid,
                f"{fname} {lname}",
                f"{fname.lower()}.{lname.lower()}{cid}@example.in",
                f"+91-98{rng.randint(10000000, 99999999)}",
                f"sha256$demo_hash_{cid:04d}",
                city,
                state,
                seg,
                signup,
            )
        )
    cur.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        customers,
    )

    catalog = [
        (1, "Noise-Canceling Wireless Headphones", "Electronics", 6999.0, 4200.0, 85),
        (2, "Mechanical Coding Keyboard", "Electronics", 4499.0, 2600.0, 120),
        (3, "27-inch 4K IPS Monitor", "Electronics", 24999.0, 17500.0, 32),
        (4, "USB-C Multiport Hub", "Accessories", 1899.0, 900.0, 210),
        (5, "Ergonomic Laptop Stand", "Accessories", 1499.0, 650.0, 180),
        (6, "Webcam 1080p Pro", "Electronics", 3299.0, 1800.0, 95),
        (7, "Standing Desk Mat", "Office", 2199.0, 1100.0, 64),
        (8, "Mesh Ergonomic Chair", "Office", 14999.0, 9800.0, 22),
        (9, "1TB NVMe Portable SSD", "Storage", 7999.0, 5400.0, 74),
        (10, "65W GaN Fast Charger", "Accessories", 2299.0, 1150.0, 160),
        (11, "Smart Desk Lamp", "Office", 1799.0, 850.0, 110),
        (12, "Wireless Vertical Mouse", "Accessories", 2599.0, 1300.0, 135),
    ]
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)", catalog)

    statuses = ["completed", "completed", "completed", "completed", "pending", "cancelled", "returned"]
    payment_methods = ["UPI", "UPI", "Credit Card", "NetBanking", "COD"]

    orders = []
    order_items = []
    item_id = 1
    for oid in range(1, 241):
        cid = rng.randint(1, 60)
        odate = (datetime(2026, 4, 1) + timedelta(days=rng.randint(0, 270))).strftime("%Y-%m-%d")
        status = rng.choice(statuses)
        pay_method = rng.choice(payment_methods)

        n_items = rng.randint(1, 3)
        chosen_products = rng.sample(catalog, k=n_items)
        subtotal = 0.0
        for prod in chosen_products:
            qty = rng.randint(1, 3)
            line_total = round(prod[3] * qty, 2)
            subtotal += line_total
            order_items.append((item_id, oid, prod[0], qty, line_total))
            item_id += 1

        discount = round(subtotal * rng.choice([0.0, 0.0, 0.05, 0.10]), 2)
        total = round(subtotal - discount, 2)
        orders.append((oid, cid, odate, status, pay_method, total, discount))

    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders)
    cur.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", order_items)

    issue_cats = [
        "Late Delivery",
        "Damaged Item",
        "Refund Request",
        "Payment Failure",
        "Warranty Claim",
        "Invoice Query",
    ]
    priorities = ["low", "medium", "medium", "high", "critical"]
    ticket_statuses = ["resolved", "resolved", "resolved", "in_progress", "open"]

    tickets = []
    for tid in range(1, 91):
        oid = rng.randint(1, 240)
        cid = orders[oid - 1][1]
        cat = rng.choice(issue_cats)
        prio = rng.choice(priorities)
        tstatus = rng.choice(ticket_statuses)
        created = (datetime(2026, 5, 1) + timedelta(days=rng.randint(0, 240))).strftime("%Y-%m-%d")
        res_hrs = round(rng.uniform(1.5, 48.0), 1) if tstatus == "resolved" else None
        tickets.append((tid, cid, oid, cat, prio, tstatus, created, res_hrs))

    cur.executemany(
        "INSERT INTO support_tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        tickets,
    )

    conn.commit()
    conn.close()
    return target


if __name__ == "__main__":
    path = seed_database(force=True)
    print(f"Seeded analytics database at: {path}")
