from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Math Operations API", version="1.0.0")


class Numbers(BaseModel):
    a: float
    b: float


@app.post("/add")
def add(numbers: Numbers):
    """Add two numbers"""
    return {"result": numbers.a + numbers.b}


@app.post("/subtract")
def subtract(numbers: Numbers):
    """Subtract two numbers"""
    return {"result": numbers.a - numbers.b}


@app.post("/multiply")
def multiply(numbers: Numbers):
    """Multiply two numbers"""
    return {"result": numbers.a * numbers.b}


@app.post("/divide")
def divide(numbers: Numbers):
    """Divide two numbers"""
    if numbers.b == 0:
        raise HTTPException(status_code=400, detail="Division by zero is not allowed")
    return {"result": numbers.a / numbers.b}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)