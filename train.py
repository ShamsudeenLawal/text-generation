from utils import load_config, load_dataset
from utils import fit_tokenizer
from utils import generate_dataset
from utils import train_model
from utils import create_model
from utils import save_artifacts

# load configurations
config = load_config("configs/config.yaml")
params = load_config("configs/params.yaml")

# Load the dataset
data_source_id = config["data_ingestion"]["data_source_id"]
corpus = load_dataset(id=data_source_id)

# Initialize the Tokenizer class
tokenizer, total_words = fit_tokenizer(corpus)

# Preprocess dataset
padding=params["padding"]="pre"
X, y = generate_dataset(corpus, tokenizer=tokenizer, total_words=total_words, padding=padding)

# get maximum sequence length
max_sequence_len = X.shape[1]

# Hyperparameters
embedding_dim = params["embedding_dim"]
lstm_units = params["lstm_units"]
learning_rate = params["learning_rate"]

# Build the model
model = create_model(
    X=X, lstm_units=lstm_units, embedding_dim=embedding_dim,
    learning_rate=learning_rate, total_words=total_words
)

# Train the model
epochs = params["epochs"]

model, history = train_model(
    model=model, X=X, y=y,
    epochs=epochs,
)


# save artifacts
artifacts_config = config["serialization"]
artifacts_dir = artifacts_config["artifacts_dir"]
model_filename = artifacts_config["model_filename"]
tokenizer_filename = artifacts_config["tokenizer_filename"]

save_artifacts(
    model=model,
    tokenizer=tokenizer,
    artifacts_dir=artifacts_dir,
    model_filename=model_filename,
    tokenizer_filename=tokenizer_filename
)
