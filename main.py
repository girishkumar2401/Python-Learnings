from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Hello World"}


@app.get("/")
def read():
    return {"message": "Welcome to FastAPI!"}

@app.get("/product/{product_id}")
def get_product(product_id: int):
    return {"product_id": product_id}


@app.get("/items")
def get_items(skip: int = 0, limit: int = 10):
    return {
        "skip": skip,
        "limit": limit
    }

@app.get("/books")
def get_books(skip: int, limit: int):
    return {
        "skip": skip,
        "limit": limit
    }

@app.get("/students/{student_id}")
def get_student(student_id: int, active: bool = True):
    return {
        "student_id": student_id,
        "active": active
    }

@app.get("/search")
def search(q : str = None):
    return {"q": q}
