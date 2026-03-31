import json 
from tqdm import tqdm

from utils import load_tables, build_schema_map, format_schema

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "spider_data"
OUTPUT_DIR = BASE_DIR.parent / "train"


TABLES_PATH = DATA_DIR / "tables.json"
TRAIN_PATH = DATA_DIR / "train_spider.json"
OUTPUT_PATH = OUTPUT_DIR / "train.jsonl"

def main():
    tables = load_tables(TABLES_PATH)
    db_schemas=build_schema_map(tables)

    with open(TRAIN_PATH) as f:
        train_data = json.load(f)
    
    with open(OUTPUT_PATH, "w") as out:
        for item in tqdm(train_data):
            question = item["question"]
            sql = item["query"]
            db_id = item["db_id"]

            schema = db_schemas[db_id]
            schema_text=format_schema(schema)

            text = f"""### Instruction:
Convert the question to SQL based on the schema.

### Input:
Schema:
{schema_text}

Question:
{question}

### Response:
{sql}"""
            out.write(json.dumps({"text":text})+"\n")

if __name__ == "__main__":
    main()

