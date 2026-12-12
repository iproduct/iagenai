import chromadb

db = chromadb.PersistentClient()

print(db.list_collections())

collection = db.get_collection("nvidia")

print(collection.count())

results = collection.get()

print(results)