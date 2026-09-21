from cloud.database.db import init_db

if __name__ == "__main__":
    print("Initializing database tables...")
    init_db()
    print("Done.")
