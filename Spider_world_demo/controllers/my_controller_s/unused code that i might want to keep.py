def read_training_genes (filename="good_data.json"):
    try:
        with open(filename, "r", encoding="utf-8") as f:
            records = f.readlines()
    except FileNotFoundError:
        return []

    all_genes = []
    seen = set()

    for line in records:
        try:
            genes = json.loads(line)["genes"]
        except (json.JSONDecodeError, KeyError):
            continue

        marker = json.dumps(genes) 
        if marker not in seen:
            seen.add(marker)
            all_genes.append(genes)

    return all_genes