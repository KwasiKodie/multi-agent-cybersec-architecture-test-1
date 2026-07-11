from pathlib import Path

# Directory containing the files
DIRECTORY = Path("/home/kwasi/recon_critic_experiment/rag/knowledge")


def rename_json_files(directory: Path):
    """
    Rename all *.json files to *.metadata.json,
    skipping files already ending with .metadata.json.
    """

    for json_file in directory.rglob("*.json"):

        # Skip files already renamed
        if json_file.name.endswith(".metadata.json"):
            continue

        new_name = json_file.with_name(
            json_file.stem + ".metadata.json"
        )

        if new_name.exists():
            print(f"[SKIPPED] {new_name} already exists.")
            continue

        json_file.rename(new_name)
        print(f"[RENAMED] {json_file.name} -> {new_name.name}")


if __name__ == "__main__":
    rename_json_files(DIRECTORY)
    print("Done.")
