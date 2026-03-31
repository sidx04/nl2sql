import json
import os

def load_tables(path):
    print(os.path.exists(path))
    with open(path) as f:
        return json.load(f)
    
def build_schema_map(tables):
    db_schemas = {}

    for db in tables:
        db_id = db["db_id"]

        table_names = db["table_names_original"]
        column_names = db["column_names_original"]

        schema = {table : [] for table in table_names}

        for table_idx, col in column_names:
            if table_idx == -1:  # this is select *
                continue
            table = table_names[table_idx]
            schema[table].append(col)
        
        db_schemas[db_id] = schema
    
    return db_schemas

def format_schema(schema):
    lines = []
    for table, cols in schema.items():
        cols_str = ", ".join(cols)
        lines.append(f"Table {table}({cols_str})")
    return "\n".join(lines)