import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "hf_cache")

os.environ["HF_HOME"] = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = CACHE_DIR


MODEL_NAME = "microsoft/phi-2"

DB_PATH = os.path.join(BASE_DIR, "data", "custom", "academia", "db-teste-inicial", "teste.db")