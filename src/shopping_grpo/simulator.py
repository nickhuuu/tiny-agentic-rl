"""Prepare and access the frozen ShopSimulator without opening a network port."""

import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from .data import ROOT
from .environment.client import ShopAgentEnv, ShopProtocolError
from .environment.manifest import sha256_file, shopsimulator_source_commit, validate_manifest

ENV = ROOT / "environments" / "ShopSimulator"
SHOP = ENV / "shop_env"
RUNTIME = ROOT / ".runtime"
PRODUCTS = SHOP / "data" / "items_eval_train.json"
INDEX = RUNTIME / "products.sqlite3"


def manifest():
    return validate_manifest(json.loads((ROOT / "environment.json").read_text(encoding="utf-8")))


def prepare_environment():
    expected = manifest()
    if shopsimulator_source_commit(ENV) != expected["shopsimulator_commit"]:
        raise RuntimeError("ShopSimulator source revision mismatch")
    if not PRODUCTS.is_file():
        archive = PRODUCTS.with_name("fine_items_eval_train_all.json.gz")
        tmp = PRODUCTS.with_suffix(".json.preparing")
        with gzip.open(archive, "rb") as source, tmp.open("wb") as target:
            shutil.copyfileobj(source, target)
        if sha256_file(tmp) != expected["product_data_sha256"]:
            raise RuntimeError("unexpected product archive checksum")
        tmp.replace(PRODUCTS)
    if sha256_file(PRODUCTS) != expected["product_data_sha256"]:
        raise RuntimeError("unexpected extracted product checksum")
    RUNTIME.mkdir(exist_ok=True)
    builder_path = SHOP / "scripts" / "build_index.py"
    spec = importlib.util.spec_from_file_location("_shopping_win_index", builder_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    index_manifest = builder.build_index(builder.iter_json_array(PRODUCTS), INDEX,
                                         product_data_sha256=expected["product_data_sha256"])
    INDEX.with_suffix(".manifest.json").write_text(json.dumps(index_manifest, indent=2), encoding="utf-8")
    print(f"ShopSimulator index ready: {INDEX}")


def embedded_factory():
    if not (PRODUCTS.is_file() and INDEX.is_file()):
        raise RuntimeError("ShopSimulator index missing. Run: python run.py prepare-env")
    expected = manifest()
    for name, checksum in expected["runtime_files_sha256"].items():
        path = next(SHOP.rglob(name))
        source = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != checksum:
            raise RuntimeError(f"frozen ShopSimulator file changed: {name}")
    os.environ.update(SHOP_ENVIRONMENT_VERSION=expected["environment_version"],
                      SHOP_ENV_CONFIG=str(SHOP / "configs" / "environment.json"),
                      SHOP_SEARCH_INDEX=str(INDEX), SHOP_MAX_STEPS=str(expected["max_steps"]),
                      SHOPSIM_ENV_SLOTS="1")
    sys.path[:0] = [str(SHOP / "shop_env"), str(SHOP)]
    # The vendored server opens a relative log file at import time. No server is
    # started: Flask's test client runs the same route in this training process.
    cwd = Path.cwd()
    try:
        os.chdir(RUNTIME)
        import pack_api
        pack_api.initialize_environments()
    finally:
        os.chdir(cwd)
    client = pack_api.app.test_client()

    def transport(endpoint, payload, timeout):
        response = client.post("/api/shop_agent", json=payload)
        if response.status_code != 200:
            raise ShopProtocolError(f"embedded ShopSimulator HTTP status {response.status_code}")
        return response.get_json()

    return lambda: ShopAgentEnv(transport=transport)

