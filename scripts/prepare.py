"""python scripts/prepare.py <wikiart-ukiyo-e parquet> -> data/images, data/meta.json"""
import sys

from sdlora.data import prepare

print(prepare(sys.argv[1], "data"))
