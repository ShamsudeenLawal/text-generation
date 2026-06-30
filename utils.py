import os
from typing import List
import yaml
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def load_config(filepath: str):
    with open(filepath, "r") as f:
        config = yaml.safe_load(f)
    return config

def load_dataset(id: str="15UqmiIm0xwh9mt0IYq2z3jHaauxQSTQT"):
    # Download the dataset
    if not os.path.exists('irish-lyrics-eof.txt'):
        import subprocess
        subprocess.run(args=["gdown", "--id", f"{id}"])
        # subprocess.run(args=["gdown", "--id", f"{id}", "-O", "data/"])
    
    # Load the dataset
    with open('./irish-lyrics-eof.txt') as file:
        data = file.read()
    
    # Lowercase and split the text
    corpus = data.lower().split("\n")

    return corpus

def fit_tokenizer(corpus: List[str]):
    
    # Initialize the Tokenizer class
    tokenizer = Tokenizer()

    # Generate the word index dictionary for the training sentences
    tokenizer.fit_on_texts(corpus)

    # get word counts (added one for padding token)
    total_words = len(tokenizer.word_index) + 1

    return tokenizer, total_words


def generate_dataset(corpus: List[str], tokenizer, total_words, padding="pre"):
    # Initialize the sequences list
    input_sequences = []

    # Loop over every line
    for line in corpus:

        # Tokenize the current line
        token_list = tokenizer.texts_to_sequences([line])[0]

        # Loop over the line several times to generate the subphrases
        for i in range(1, len(token_list)):
            
            # Generate the subphrase
            n_gram_sequence = token_list[:i+1]

            # Append the subphrase to the sequences list
            input_sequences.append(n_gram_sequence)

    # Get the length of the longest line
    max_sequence_len = max([len(x) for x in input_sequences])

    # Pad all sequences
    input_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding=padding)

    # Create inputs and label by splitting the last token in the subphrases
    X, labels = input_sequences[:,:-1],input_sequences[:,-1]

    # Convert the label into one-hot arrays
    y = tf.keras.utils.to_categorical(labels, num_classes=total_words)

    return X, y

def create_model(X, lstm_units, embedding_dim, learning_rate, total_words):

    # get maximum sequence length
    max_sequence_len = X.shape[1]

    # Build the model
    model = tf.keras.Sequential([
            tf.keras.layers.Embedding(total_words, embedding_dim, input_length=max_sequence_len),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units)),
            tf.keras.layers.Dense(total_words, activation='softmax')
    ])

    # Use categorical crossentropy because this is a multi-class problem (with the labels converted to one-hot)
    model.compile(
        loss='categorical_crossentropy', 
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), 
        metrics=['accuracy']
        )

    # Print the model summary
    model.summary()

    return model

def train_model(model, X, y, epochs, batch_size=128):
    history = model.fit(X, y, epochs=epochs, batch_size=batch_size)
    return model, history


def save_tokenizer(tokenizer, filepath="tokenizer.json"):    
    tokenizer_json = tokenizer.to_json()
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(tokenizer_json)


def save_artifacts(model, tokenizer,
                   artifacts_dir="models", model_filename="model.keras",
                   tokenizer_filename="tokenizer.json"
                   ):
    os.makedirs(artifacts_dir, exist_ok=True)
    model_filepath = os.path.join(artifacts_dir, "model.keras")
    tokenizer_filepath = os.path.join(artifacts_dir, "tokenizer.json")
    model.save(model_filepath)
    save_tokenizer(tokenizer=tokenizer, filepath=tokenizer_filepath)


def load_model_from_path(filepath):
    model = load_model(filepath)
    return model


def load_tokenizer(filepath="tokenizer.json"):
    with open(filepath, "r", encoding="utf-8") as f:
        data = f.read()
    tokenizer = tokenizer_from_json(data)    
    return tokenizer


def generate_text(seed_text: str, model, tokenizer, max_sequence_len: int, next_words: int=100, sampling=True, top_k=3):

    # convert seed text to lowercase
    seed_text = seed_text.lower()

    # Loop until desired length is reached
    for _ in range(next_words):

        # Convert the seed text to a token sequence
        token_list = tokenizer.texts_to_sequences([seed_text])[0]

        # Pad the sequence
        token_list = pad_sequences([token_list], maxlen=max_sequence_len, padding='pre')
        
        # Feed to the model and get the probabilities for each index
        probabilities = model.predict(token_list, verbose=0)

        if sampling:
            # Pick a random number from [1,2,3]
            choices = list(range(1, top_k+1))
            choice = np.random.choice(choices)
                
            # Sort the probabilities in ascending order 
            # and get the random choice from the end of the array
            predicted = np.argsort(probabilities)[0][-choice]
            
        else:        
            # Get the index with the highest probability
            predicted = np.argmax(probabilities, axis=-1)[0]


        # Ignore if index is 0 because that is just the padding.
        if predicted != 0:
            
            # Look up the word associated with the index. 
            output_word = tokenizer.index_word[predicted]

            # Combine with the seed text
            seed_text += " " + output_word

    return seed_text
