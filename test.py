import os
import pickle



def load_face_db(path='face_database.pkl'):
    if not os.path.exists(path):
        print(f"No file found at: {path}")
        return None
    with open(path, 'rb') as f:
        db = pickle.load(f)
    return db

if __name__ == "__main__":
    face_db = load_face_db()
    if face_db is not None:
        print("Loaded Face Database:")
        for name in face_db.keys():
            embeddings = face_db[name]
            print(f"Name: {name}, Number of embeddings: {embeddings[0].shape}")