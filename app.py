# import packages
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from utils import load_config
from utils import load_model_from_path
from utils import load_tokenizer

# instantiate application
app = FastAPI()

# define request model
class Item(BaseModel):
    text: str
    num_words: int

# load assets
params = load_config("configs/params.yaml")
max_sequence_len = params["sequence_length"]
model = load_model_from_path(filepath="models/model.keras")
tokenizer = load_tokenizer(filepath="models/tokenizer.json")

# define endpoints
@app.get("/")
def home():
    return {
        "Health check": "Ok"
    }

@app.post("/generate")
def generate(item: Item):
    seed_text = item.text
    from utils import generate_text
    generated_text = generate_text(
        seed_text=seed_text, model=model,
        tokenizer=tokenizer, max_sequence_len=max_sequence_len,
        next_words=item.num_words, sampling=True, top_k=3
    )
    
    return {
        "generated_text": generated_text
    }

if __name__ == "__main__":
    uvicorn.run("app:app", port=5000, reload=True)