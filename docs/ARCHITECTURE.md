# Arsitektur xingchi-gateway

Gateway lokal berbahasa Python stdlib yang menerjemahkan klien Chat Completions
ke `POST /v1/responses` milik upstream xingchi, plus passthrough Responses.

## Peta modul

| Modul | Tugas | Batas |
| --- | --- | --- |
| `gateway.py` | Entry point: impor `run` lalu jalankan server. | Tidak berisi logika protokol/konfigurasi. |
| `xingchi_gateway/config.py` | Dataclass `GatewayConfig`, pemuatan `.env`, default env, serta validasi port/timeout, kompakasi input, budget transcript (`compact_max_chars`), batas body, cooldown key, dan env `keys_file`/`admin_token`/`debug_*`/`stats_file`. | Tidak membuka jaringan, tidak menjalankan server. |
| `xingchi_gateway/translate.py` | Fungsi murni terjemahan Chat -> Responses, Responses -> Chat, `tool_choice` objek, `input_image`, `reasoning_effort`, `response_format`, `sanitize_tool_pairs_checked`/`sanitize_tool_pairs`, `derive_prompt_cache_key`, usage, finish_reason, tools, dan re-export `stream_translate`. | Tanpa I/O, tanpa env, tanpa soket. |
| `xingchi_gateway/stream_translate.py` | `ChatStreamState` dan chunk akhir stream (`stream_closed_chunk`/`stream_done_chunk`), termasuk recovery `.done`, resolusi `output_index`, dan `finish_reason="tool_calls"`. | Tanpa I/O, tanpa env, tanpa soket. |
| `xingchi_gateway/compaction.py` | Fungsi murni Smart Folding inkremental (`fold`/`drop`/`off`) dan tool output pruning untuk request agent (`tools`/`function_call`), budget karakter transcript (`compact_max_chars`), penjaga pasangan tool call, serta deteksi `session_turn_limit_exceeded`. | Tanpa I/O, tanpa env, tanpa soket. |
| `xingchi_gateway/upstream.py` | Satu-satunya modul jaringan upstream: pool koneksi keep-alive stdlib (`TCP_NODELAY`, hanya release jika respons habis terbaca, fallback proxy ke `urlopen`), header `Authorization`/UA, pembacaan SSE, dan konversi kegagalan menjadi `UpstreamFailure`. | Tidak menulis respons ke client. |
| `xingchi_gateway/keystore.py` | Penyimpanan JSON atomik 0600, hot reload, lock thread-safe, `resolve_group_for_request` satu-pass, round-robin key per grup, tracking cooldown failover, dan data tampilan masked. | Tidak membuka jaringan. |
| `xingchi_gateway/admin.py` | API grup/key, reset cooldown key, dan `GET /admin/api/stats` dengan auth Bearer admin, validasi upstream, deteksi protokol, serta render data masked; memuat `admin.html` sekali saat impor. | Tidak menulis secret ke log. |
| `xingchi_gateway/admin.html` | Aset satu halaman admin (HTML/CSS/JS inline) yang dibaca `admin.py` dari disk, termasuk bagian Usage (hari ini + 7 hari + model + refresh) dan tombol reset cooldown key; wajib ikut tersalin saat deploy. | Tanpa aset eksternal/framework; hanya bicara ke `/admin/api/*`. |
| `xingchi_gateway/handler_io.py` | Mixin `HandlerIO`: tulis body/JSON/SSE ke client, kirim error standar (`Connection: close`), baca request body (termasuk `Transfer-Encoding: chunked` dan batas ukuran `413`), serta `close_quietly`/`sanitize_json_body`. | Tidak memilih rute, tidak memanggil upstream, tidak memeriksa auth. |
| `xingchi_gateway/proxy.py` | Mixin `ProxyMixin` (gabungan `TraceMixin` + `StreamMixin`): proxy models/responses/chat, kompakasi proaktif + retry 400, failover multi-key grup, dan konversi kegagalan upstream ke respons. | Tidak memilih rute atau memeriksa auth gateway. |
| `xingchi_gateway/trace.py` | `RequestTrace` dan `TraceMixin`: konteks rute, kait dump debug per fase, dan pencatatan statistik usage per request. | Tidak menyentuh soket client maupun jaringan upstream. |
| `xingchi_gateway/stream_proxy.py` | `StreamMixin`: mengalirkan passthrough SSE Responses dan menerjemahkan event SSE Responses menjadi chunk Chat Completions. | Tidak memilih rute atau memeriksa auth gateway. |
| `xingchi_gateway/debugdump.py` | Dump JSON 0600 per request (`inbound`/`upstream`/`response`) saat `GATEWAY_DEBUG_DUMP` nyala, plus clamp teks dan akumulator SSE. | Tidak menyentuh jaringan, tidak mencatat secret, kegagalan hanya ke stderr. |
| `xingchi_gateway/stats.py` | Satu baris JSONL per request model selesai (rotasi 5 MB, stream `.1` + aktif, cache signature + `heapq.nlargest`) dan agregat `today`/`last_7_days`/`recent` (termasuk `cached_tokens`) untuk admin. | Tidak menyentuh jaringan, tidak mencatat secret, kegagalan hanya ke stderr. |
| `xingchi_gateway/server.py` | `ThreadingHTTPServer`, `GatewayHandler` (gabungan `HandlerIO` + `ProxyMixin` + `BaseHTTPRequestHandler`), auth gateway (kecuali `/healthz`), routing, logging, dan re-export helper. | Delegasi I/O ke `handler_io`, jaringan ke `upstream`, key grup ke `keystore`, dan GUI/API ke `admin`. |
| `tests/` | `helpers.py` (upstream palsu + base test case) dan file tes per area: `test_translate_proxy.py`, `test_tool_calling.py`, `test_upstream_pool.py`, `test_keystore.py`, `test_group_routing.py`, `test_admin.py`, `test_debugdump.py`, `test_stats.py`, `test_compaction.py`. | Hanya untuk repo; tidak ikut dideploy. |

## Alur

1. Client memanggil gateway di `127.0.0.1:8789`.
2. `server.GatewayHandler` memvalidasi auth gateway lalu memilih endpoint.
3. Untuk `/v1/chat/completions`, `translate.translate_chat_request` mengubah body
   ke format Responses; `proxy.ProxyMixin` mengirim via `upstream.request_upstream`.
4. Respons upstream diterjemahkan kembali oleh `translate` (non-stream) atau
   dipetakan per event SSE oleh `ChatStreamState` (stream).
5. `instructions` dari upstream selalu dibuang (`strip_instructions`) agar prompt
   injeksi akun tidak bocor ke client.
