"""CLI: parse, chunk and upload the manuals to Pinecone.

    uv run python ingest.py                 # all manuals, both strategies, upload
    uv run python ingest.py --dry-run       # chunk + write data/chunks and manifest, no upload
    uv run python ingest.py --manual sop_hvac_001
"""

import argparse
import json

from assistant.config import build_pinecone, get_settings
from assistant.ingestion import IngestionPipeline
from assistant.repositories import ManualRepository, PineconeChunkStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manual", action="append", help="manual id (repeatable); default: all")
    parser.add_argument("--dry-run", action="store_true", help="don't upload to Pinecone")
    args = parser.parse_args()

    settings = get_settings()
    manuals = ManualRepository(settings.data_dir)
    store = PineconeChunkStore(build_pinecone(settings), settings)
    ids = args.manual or [m.id for m in manuals.all()]
    manifest = IngestionPipeline(settings, manuals, store).run(ids, upload=not args.dry_run)
    for manual_id in ids:
        entry = manifest[manual_id]
        print(f"{manual_id}: chunks {entry['counts']}  uploaded {entry.get('uploaded', '-')}")
    if not args.dry_run:
        print("Index namespaces:", json.dumps(store.namespace_counts()))


if __name__ == "__main__":
    main()
