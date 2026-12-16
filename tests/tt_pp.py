
from fastapi import FastAPI

app = FastAPI()

# Temporary database
products: dict[int, dict[str, object]] = {
    1: {"name": "Keyboard", "price": 50},
    2: {"name": "Mouse", "price": 25},
}


# GET: Read all products
@app.get("/products")
def get_products() -> dict[int, dict[str, object]]:
    return products


# GET: Read one product
@app.get("/products/{product_id}")
def get_product(
    product_id: int,
    category: str,
    limit: int = 10
) -> dict[str, str | int]:
    return {
        "product_id": product_id,
        "category": category,
        "limit": limit
    }


# POST: Create a product
@app.post("/products")
def create_product(product: dict[str, object]) -> dict[str, object]:
    new_id = max(products.keys(), default=0) + 1
    products[new_id] = product
    return {"id": new_id, "product": product}


# PUT: Replace a product
@app.put("/products/{product_id}")
def update_product(
    product_id: int,
    product: dict[str, object],
) -> dict[str, object]:
    if product_id not in products:
        return {"error": "Product not found"}

    products[product_id] = product
    return {"message": "Product updated", "product": products[product_id]}


# DELETE: Delete a product
@app.delete("/products/{product_id}")
def delete_product(product_id: int) -> dict[str, object]:
    if product_id not in products:
        return {"error": "Product not found"}

    deleted = products.pop(product_id)
    return {"message": "Product deleted", "product": deleted}
