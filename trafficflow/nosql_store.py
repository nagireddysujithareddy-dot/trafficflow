"""Document (NoSQL) store for semi-structured data: weather, incidents, model runs.

DocumentStore is an abstract interface with two interchangeable implementations:
  JsonDocumentStore  - built in, needs no server; MongoDB-style queries on JSON files
  MongoDocumentStore - a real MongoDB server, used when TRAFFICFLOW_MONGO_URI is set
"""

import json
import operator
import os
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

from .exceptions import StorageError


class DocumentStore(ABC):
    """What the rest of the project may rely on, whichever database is behind it."""

    @abstractmethod
    def insert_many(self, collection: str, docs: list[dict]) -> int: ...

    @abstractmethod
    def find(self, collection: str, query: dict | None = None) -> list[dict]: ...

    @abstractmethod
    def update_many(self, collection: str, query: dict, changes: dict) -> int: ...

    @abstractmethod
    def delete_many(self, collection: str, query: dict | None = None) -> int: ...

    @abstractmethod
    def count_by(self, collection: str, field: str) -> dict: ...

    def insert_one(self, collection: str, doc: dict) -> int:
        return self.insert_many(collection, [doc])

    def close(self):
        """Release connections. Stores that hold none need not override this."""


_MISSING = object()


def get_path(doc: dict, path: str):
    """Follow a dotted path such as 'details.vehicles' into nested documents."""
    for key in path.split("."):
        if not isinstance(doc, dict) or key not in doc:
            return _MISSING
        doc = doc[key]
    return doc


OPERATORS = {
    "$eq": operator.eq, "$ne": operator.ne,
    "$gt": operator.gt, "$gte": operator.ge,
    "$lt": operator.lt, "$lte": operator.le,
    "$in": lambda value, options: value in options,
}


def matches(doc: dict, query: dict) -> bool:
    """True if the document satisfies every condition in the query."""
    for path, condition in query.items():
        value = get_path(doc, path)
        if not isinstance(condition, dict):
            condition = {"$eq": condition}
        for op, operand in condition.items():
            if op == "$exists":
                if (value is not _MISSING) != operand:
                    return False
                continue
            if op not in OPERATORS:
                raise StorageError(f"unsupported query operator: {op}")
            if value is _MISSING:
                if op != "$ne":
                    return False
                continue
            try:
                if not OPERATORS[op](value, operand):
                    return False
            except TypeError:  # e.g. comparing text with a number: no match
                return False
    return True


def describe_fields(docs: list[dict]) -> list[dict]:
    """Fields found in a collection, with their type and how many documents have them.

    Documents have no fixed schema, so the fields are discovered from the data.
    """
    found = {}

    def visit(doc, prefix=""):
        for key, value in doc.items():
            path = prefix + key
            types, count = found.get(path, (set(), 0))
            found[path] = (types | {type(value).__name__}, count + 1)
            if isinstance(value, dict):
                visit(value, path + ".")

    for doc in docs:
        visit(doc)
    return [{"field": path, "data type": " / ".join(sorted(types)),
             "present in": f"{count} of {len(docs)}"} for path, (types, count) in found.items()]


class JsonDocumentStore(DocumentStore):
    """One JSON file per collection."""

    def __init__(self, folder):
        self._folder = Path(folder)
        self._folder.mkdir(parents=True, exist_ok=True)

    def _load(self, collection: str) -> list[dict]:
        path = self._folder / f"{collection}.json"
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:  # bad JSON or bad UTF-8
            raise StorageError(f"{path} is corrupted: {exc}") from exc

    def _save(self, collection: str, docs: list[dict]):
        # Write to a temporary file then swap, so a crash cannot leave half a file.
        path = self._folder / f"{collection}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(docs, indent=1), encoding="utf-8")
        os.replace(temp, path)

    def insert_many(self, collection, docs):
        new = [{"_id": uuid.uuid4().hex, **doc} for doc in docs]
        self._save(collection, self._load(collection) + new)
        return len(new)

    def find(self, collection, query=None):
        return [doc for doc in self._load(collection) if matches(doc, query or {})]

    def update_many(self, collection, query, changes):
        docs = self._load(collection)
        hits = [doc for doc in docs if matches(doc, query)]
        for doc in hits:
            doc.update(changes)
        self._save(collection, docs)
        return len(hits)

    def delete_many(self, collection, query=None):
        docs = self._load(collection)
        keep = [doc for doc in docs if not matches(doc, query or {})]
        self._save(collection, keep)
        return len(docs) - len(keep)

    def count_by(self, collection, field):
        values = (get_path(doc, field) for doc in self._load(collection))
        return dict(Counter(v for v in values if v is not _MISSING).most_common())


class MongoDocumentStore(DocumentStore):
    """The same interface on a real MongoDB server (needs `pip install pymongo`)."""

    def __init__(self, uri: str, database: str = "trafficflow"):
        try:
            import pymongo
        except ImportError as exc:
            raise StorageError("MongoDB selected but pymongo is not installed") from exc
        self._client = None
        try:
            self._client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=3000)
            self._db = self._client[database]
            self._db.command("ping")  # fail now, not in the middle of a prediction
        except Exception as exc:  # pymongo raises several unrelated error types here
            self.close()
            raise StorageError("cannot connect to MongoDB; check the URI and that the "
                               f"server is running ({type(exc).__name__})") from exc

    def close(self):
        if self._client is not None:
            self._client.close()

    def insert_many(self, collection, docs):
        if not docs:
            return 0
        return len(self._db[collection].insert_many([dict(d) for d in docs]).inserted_ids)

    def find(self, collection, query=None):
        return list(self._db[collection].find(query or {}))

    def update_many(self, collection, query, changes):
        return self._db[collection].update_many(query, {"$set": changes}).matched_count

    def delete_many(self, collection, query=None):
        return self._db[collection].delete_many(query or {}).deleted_count

    def count_by(self, collection, field):
        pipeline = [{"$match": {field: {"$exists": True}}},
                    {"$group": {"_id": f"${field}", "n": {"$sum": 1}}},
                    {"$sort": {"n": -1}}]
        return {row["_id"]: row["n"] for row in self._db[collection].aggregate(pipeline)}


def copy_collections(source: DocumentStore, target: DocumentStore, names) -> int:
    """Copy each collection that is still empty in the target. Returns documents copied."""
    copied = 0
    for name in names:
        docs = source.find(name)
        if docs and not target.find(name):
            copied += target.insert_many(name, docs)
    return copied


def open_document_store(folder, uri: str | None = None) -> DocumentStore:
    """Factory: MongoDB if a URI is given or set in TRAFFICFLOW_MONGO_URI, else JSON files."""
    uri = uri or os.environ.get("TRAFFICFLOW_MONGO_URI")
    return MongoDocumentStore(uri) if uri else JsonDocumentStore(folder)
