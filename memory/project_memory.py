import json
import os

DB = "memory/db.json"

def load():
    if not os.path.exists(DB):
        return {}
    return json.load(open(DB))

def update_project(name, data):
    db = load()
    db[name] = data

    os.makedirs("memory", exist_ok=True)
    json.dump(db, open(DB, "w"), indent=2)
