# Sample keys

Test keys for the walkthroughs of [docs/guide.md](../../docs/guide.md) without Docker, and for exercises. They were generated only for this purpose and protect nothing. All are unencrypted RSA private keys of 2048 bits in PKCS#1 PEM, one key per file.

| Directory | Keys | Source |
|---|---|---|
| `openssl-1.0.2g/` | 10 | OpenSSL 1.0.2g (Ubuntu 16.04), a version whose keys are in the model (group 24) |
| `set-a/` | 10 | one source, deliberately not named here: an exercise in finding the source of a key set, as in walkthrough 2. The answer is at the end of this file |

`openssl-1.0.2g/` was generated with:

```bash
docker run --rm -v "$PWD/datasets/sample_keys/openssl-1.0.2g:/o" ubuntu:16.04 sh -c '
  apt-get update -qq >/dev/null && apt-get install -y -qq openssl >/dev/null 2>&1 &&
  for i in $(seq 1 10); do openssl genrsa -out /o/key$i.pem 2048 2>/dev/null; done'
```

<br><br><br><br>

**Source of `set-a`:** OpenSSL 1.0.2g, generated in the same way as `openssl-1.0.2g/` (separate keys). The current classifier puts 9 of the 10 keys first into group 24 and one into group 26; combined, group 24 leads clearly.
