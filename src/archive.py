from pathlib import Path
import json

# Load the existing archive. search.py will put selected records into the meta-agent's prompt.
def load_archive(path):

    # Convert a string path to a Path object if needed.
    path = Path(path)

    # A missing archive means there are no records yet.
    if not path.exists():
        return []

    # Read the JSON file as text.
    path_text = path.read_text(encoding='utf-8')

    # Parse the text; the archive is a list of records, one per agent design.
    result = json.loads(path_text)

    if isinstance(result, list):
        return result
    else:
        raise ValueError("Archive JSON must contain a list of agent records")

# Persist the full updated list after evaluating a seed or generated design.
def save_archive(path, records):
    path = Path(path)

    # Ensure the parent folder exists.
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert the list of records into formatted JSON text.
    records_string = json.dumps(records, indent=2)

    # Create the file if needed; otherwise replace it with the full updated list.
    path.write_text(records_string, encoding='utf-8')
