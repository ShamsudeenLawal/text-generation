import json
import requests

seed_text = "help me obi-wan kinobi you are my only hope"
next_words = 100

data_dict = {
    "text": seed_text,
    "num_words": next_words
}

# define prediction url
url = "http://127.0.0.1:5000/generate"

# get response from server
response = requests.post(url, json=data_dict)

json_predictions = response.json()

# convert json to python dict and get predictions
generated_text = json_predictions["generated_text"]
print(generated_text)
