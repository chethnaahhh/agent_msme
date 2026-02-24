#!/usr/bin/env python
"""Utility to reindex all PDFs in ./data into a given collection."""
import os
import argparse
from app.ingest import ingest_pdf_to_chroma


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default="default")
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()

    total = 0
    for fname in os.listdir(args.data_dir):
        if fname.lower().endswith(".pdf"):
            path = os.path.join(args.data_dir, fname)
            print("Ingesting", path)
            total += ingest_pdf_to_chroma(path, args.collection)

    print("Total chunks ingested:", total)


if __name__ == "__main__":
    main()
