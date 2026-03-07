#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Description: Download movie posters directly from movie_mapping.csv (filename = movie_id)

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from Spider import Spider
from setting import Imdb


def download_movie_poster(movie_id, title, output_dir, sleep_sec, retry, index, total):
    """Download one movie poster and save it as <movie_id>.jpg."""
    print(f"Processing [{index + 1}/{total}]: {title} (ID: {movie_id})")

    # Create per-task instances to avoid shared mutable state in multithreading.
    imdb_config = Imdb()
    imdb_config.downpath = os.path.join(output_dir, "")
    spider = Spider(baseurl=imdb_config.baseurl)

    search_key = str(title).strip().replace(" ", "+")

    for attempt in range(retry + 1):
        try:
            imdb_config.search_url = f"https://www.imdb.com/find/?q={search_key}&s=tt"
            spider.download_with_config(imdb_config, uuid=str(movie_id))
            print(f"Downloaded poster successfully: {movie_id}")
            return True
        except Exception as e:
            if attempt < retry:
                print(f"Download failed, retrying ({attempt + 1}/{retry}): {movie_id}, error={e}")
                time.sleep(sleep_sec)
            else:
                print(f"Download failed, reached max retries: {movie_id}, error={e}")
                return False


def parse_args():
    parser = argparse.ArgumentParser(description="Download movie posters from movie_mapping.csv")
    parser.add_argument(
        "--mapping_csv",
        type=str,
        required=True,
        help="Path to the CSV mapping file (must contain movie_id and title columns).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Poster output directory (saved as MOVXXXXX.jpg).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Number of worker threads.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Sleep interval (seconds) between retries.",
    )
    parser.add_argument(
        "--retry",
        type=int,
        default=2,
        help="Retry count per movie on failure.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Download only the first N rows; 0 means all rows.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.mapping_csv):
        raise FileNotFoundError(f"Mapping file not found: {args.mapping_csv}")

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}")

    df = pd.read_csv(args.mapping_csv)
    required_cols = {"movie_id", "title"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV missing required columns: {required_cols}, actual columns: {list(df.columns)}")

    movies = df[["movie_id", "title"]].dropna()
    if args.limit and args.limit > 0:
        movies = movies.head(args.limit)

    total = len(movies)
    print(f"Loaded {args.mapping_csv} successfully, {total} rows to download")
    if total == 0:
        print("No downloadable rows found, exiting.")
        return

    success_count = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_to_movie = {
            executor.submit(
                download_movie_poster,
                row["movie_id"],
                row["title"],
                args.output_dir,
                args.sleep,
                args.retry,
                idx,
                total,
            ): row["movie_id"]
            for idx, (_, row) in enumerate(movies.iterrows())
        }

        for future in as_completed(future_to_movie):
            movie_id = future_to_movie[future]
            try:
                if future.result():
                    success_count += 1
            except Exception as e:
                print(f"Error while processing movie {movie_id}: {e}")

    print(f"Download completed. Successfully downloaded {success_count}/{total} posters.")


if __name__ == "__main__":
    main()