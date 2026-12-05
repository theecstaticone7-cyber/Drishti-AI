import os
from datetime import datetime

from pymongo import MongoClient

# Set MONGO_URI to keep history in MongoDB. If no server is reachable
# (e.g. on a hosted demo), history is kept in memory until the app restarts.
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")

_memory = []
try:
    _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    _client.admin.command("ping")
    collection = _client["surveillance_db"]["anomalies"]
except Exception:
    collection = None


def store_anomaly(video_path, track_id, image_path=None):
    data = {
        "anomaly": True,
        "timestamp": datetime.now(),
        "video_path": video_path,
        "person_id": int(track_id),
        "snapshot": image_path
    }
    if collection is None:
        _memory.append(data)
    else:
        collection.insert_one(data)


def get_all_anomalies():
    if collection is None:
        return sorted(_memory, key=lambda d: d["timestamp"], reverse=True)
    return list(collection.find().sort("timestamp", -1))
