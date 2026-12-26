"""Tes penyimpanan key (tes 11..13)."""

import os
import stat

from xingchi_gateway.keystore import KeyStore

from .helpers import GatewayTestCase


class KeystoreTests(GatewayTestCase):
    def test_102_keystore_handles_non_list_group_keys(self):
        path = os.path.join(self.keys_dir.name, "null-keys.json")
        store = KeyStore(path)
        store.save({
            "groups": [{
                "slug": "rusak",
                "name": "Rusak",
                "protocol": "responses",
                "keys": None,
            }]
        })
        self.assertEqual(store.list_groups()[0]["keys"], [])
        self.assertEqual(store.select_candidates("rusak"), [])
        self.assertIsNone(store.select_key("rusak"))
        added = store.add_key("rusak", "test-key-bukan-asli", "baru")
        self.assertEqual(added["label"], "baru")
        self.assertEqual(len(store.list_groups()[0]["keys"]), 1)
        self.assertTrue(store.remove_group("rusak"))

    def test_11_keystore_save_load_and_permission(self):
        path = os.path.join(self.keys_dir.name, "keystore-test.json")
        store = KeyStore(path)
        data = {
            "groups": [{
                "slug": "gpt",
                "name": "GPT",
                "protocol": "responses",
                "keys": [{
                    "id": "k1",
                    "secret": "test-key-bukan-asli",
                    "label": "utama",
                    "added_at": "2026-11-20T04:00:00Z",
                }],
            }]
        }
        store.save(data)
        self.assertEqual(store.load(), data)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_12_keystore_hot_reload_from_disk(self):
        path = os.path.join(self.keys_dir.name, "hot-reload.json")
        store = KeyStore(path)
        store.save({
            "groups": [{
                "slug": "lama",
                "name": "Lama",
                "protocol": "responses",
                "keys": [],
            }]
        })
        writer = KeyStore(path)
        writer.save({
            "groups": [{
                "slug": "baru",
                "name": "Baru",
                "protocol": "chat",
                "keys": [],
            }]
        })
        loaded = store.load()
        self.assertEqual(loaded["groups"][0]["slug"], "baru")

    def test_13_keystore_round_robin_alternates_keys(self):
        store = KeyStore(os.path.join(self.keys_dir.name, "round-robin.json"))
        store.add_group("gpt", "GPT", "responses")
        first = store.add_key("gpt", "test-key-bukan-asli", "satu")
        second = store.add_key("gpt", "test-key-bukan-asli-2", "dua")
        picked = [
            store.select_key("gpt")["id"],
            store.select_key("gpt")["id"],
        ]
        self.assertEqual(picked, [first["id"], second["id"]])

    def test_43_keystore_cooldown_orders_healthy_first(self):
        store = KeyStore(os.path.join(self.keys_dir.name, "cooldown.json"))
        store.add_group("gpt", "GPT", "responses")
        first = store.add_key("gpt", "test-key-1", "satu")
        second = store.add_key("gpt", "test-key-2", "dua")

        store.mark_key_failed(first["id"], 30.0)
        candidates = store.select_candidates("gpt")
        self.assertEqual([c["id"] for c in candidates], [second["id"], first["id"]])

        groups = store.list_groups()
        cd_map = {k["id"]: k.get("cooldown_remaining_s", 0) for k in groups[0]["keys"]}
        self.assertGreater(cd_map[first["id"]], 0)
        self.assertEqual(cd_map[second["id"]], 0)

        store.mark_key_healthy(first["id"])
        self.assertEqual(store.cooldown_remaining(first["id"]), 0)

    def test_69_resolve_group_for_request_single_pass(self):
        store = KeyStore(os.path.join(self.keys_dir.name, "resolve.json"))
        self.assertEqual(store.resolve_group_for_request("missing"), (None, []))
        store.add_group("gpt", "GPT", "responses")
        k1 = store.add_key("gpt", "sec-1", "k1")
        k2 = store.add_key("gpt", "sec-2", "k2")

        proto1, cands1 = store.resolve_group_for_request("gpt")
        self.assertEqual(proto1, "responses")
        self.assertEqual([c["id"] for c in cands1], [k1["id"], k2["id"]])
        cands1[0]["secret"] = "mutated"

        proto2, cands2 = store.resolve_group_for_request("gpt")
        self.assertEqual(proto2, "responses")
        self.assertEqual([c["id"] for c in cands2], [k2["id"], k1["id"]])
        self.assertEqual(cands2[1]["secret"], "sec-1")
