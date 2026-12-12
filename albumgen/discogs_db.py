"""SQLite store of raw Discogs release JSON: table releases(id, jsonData)."""
import json
import sqlite3
import time

from albumgen import config

# multiprocessing.Pool reads iter_releases() from a helper thread, hence check_same_thread=False
con = sqlite3.connect(config.DB_PATH, check_same_thread=False)
cur = con.cursor()


def get_release(release_id):
    row = cur.execute('SELECT jsonData FROM releases WHERE id=?', [release_id]).fetchone()
    return None if row is None else json.loads(row[0])


def all_release_ids():
    return [row[0] for row in cur.execute('SELECT id FROM releases').fetchall()]


def count_releases():
    return cur.execute('SELECT COUNT(*) FROM releases').fetchone()[0]


def iter_releases():
    """Yield (id, release) for every release in one table scan."""
    for release_id, json_data in con.execute('SELECT id, jsonData FROM releases'):
        try:
            yield release_id, json.loads(json_data)
        except json.JSONDecodeError as e:
            print(f'Error parsing JSON for release ID {release_id}: {e}')


def add_release(release_id, data):
    cur.execute('INSERT INTO releases VALUES (?, ?)', (release_id, json.dumps(data)))
    while True:
        try:
            con.commit()
            return
        except sqlite3.OperationalError:
            # Another process holds the write lock
            time.sleep(1)
