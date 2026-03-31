from utils import load_tables, build_schema_map

TABLES_PATH = "../spider_data/tables.json"

def main():
    tables = load_tables(TABLES_PATH)
    db_schemas = build_schema_map(tables)

    for db_id, schema in list(db_schemas.items())[:3]:
        print(f"\nDB: {db_id}")
        for table, cols in schema.items():
            print(f"  {table}: {cols}")


if __name__ == "__main__":
    main()