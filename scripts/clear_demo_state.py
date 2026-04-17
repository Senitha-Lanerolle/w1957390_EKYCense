#!/usr/bin/env python3
"""Clear transient demo/test state from the local SQLite database safely."""
import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

# Project structure
ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "ekyc.sqlite3"
BACKUP_DIR = ROOT_DIR / "archived" / "old_debug_assets" / "pre_demo_backup"

def clear_db():
    if not DB_PATH.exists():
        print(f"Database not found at {DB_PATH}, skipping clearance.")
        return

    # 1. Backup
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"ekyc_pre_demo_{timestamp}.sqlite3"
    
    print(f"Backing up database to {backup_path}...")
    shutil.copy2(DB_PATH, backup_path)

    # 2. Clear Tables
    tables_to_clear = [
        "case_notes",
        "case_review",
        "audit_log",
        "verification_cases"
    ]
    
    print(f"Clearing transient data from {DB_PATH}...")
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Disable foreign keys temporarily if needed, though truncation order matters
        cursor.execute("PRAGMA foreign_keys = OFF;")
        
        for table in tables_to_clear:
            # Check if table exists
            cursor.execute(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table}';")
            if cursor.fetchone():
                print(f"  - Truncating {table}")
                cursor.execute(f"DELETE FROM {table};")
                # Reset autoincrement safely
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='sqlite_sequence';")
                if cursor.fetchone():
                    cursor.execute(f"DELETE FROM sqlite_sequence WHERE name='{table}';")
            else:
                print(f"  - Table {table} does not exist, skipping.")
        
        cursor.execute("PRAGMA foreign_keys = ON;")
        conn.commit()
        conn.close()
        print("Database clearance COMPLETE.")
    except Exception as e:
        print(f"ERROR clearing database: {e}")

if __name__ == "__main__":
    clear_db()
