# RSABias: a practical guide for testing RSA key generation

This guide shows how to use RSABias to examine RSA keys produced by your own key generation: which known library or device they resemble, whether two sets of keys differ, and whether your keys show anomalies compared with the datasets the tool was built from.

This guide is a set of walkthroughs; the reference for every command and option is the [README](../README.md).

## 1. What RSABias does

RSABias accompanies the paper [Biased RSA private keys: Origin attribution of GCD-factorable keys](https://arxiv.org/abs/2009.06700) (ESORICS 2020). Implementations generate RSA primes in different ways, and those choices leave statistical traces in the keys. The tool measures five of them on every private key:

| Feature | What it measures |
|---|---|
| msb5 of p, msb5 of q | the 5 most significant bits of each prime, read separately |
| Blum | whether both primes are 3 mod 4 |
| modular fingerprint | the smallest small-prime bound up to which p-1 and q-1 have no small odd divisors: 1 (none), 5, 251 or 17863 |
| ROCA | whether the modulus has the structure of the Infineon ROCA vulnerability (CVE-2017-15361) |

From more than 150 million keys of 70 sources (libraries, smartcards, HSMs) collected until 2020, the sources were clustered into **26 groups** of sources whose keys are indistinguishable by these features. A shipped model (a Bayes classifier) then estimates which group a key most likely comes from.

What follows from this:

- **The answer is a group, not a library version.** Group 24, for example, holds OpenSSL 0.9.7 to 1.1.0e, including FIPS builds.
- **The tool needs private keys.** p and q are required; public keys and certificates cannot be analysed.
- **One key says little.** For a single key the model is right in 47.7% of cases on average (a random guess: 4%). With 10 keys from one source, it is right in about 89%.
- **The model only knows sources until 2020.** Keys from other or newer implementations are still assigned the closest group. For example, OpenSSL 3 keys are not recognised as OpenSSL: their modular fingerprint is mostly 1, while the OpenSSL versions in the model always give 17863. Comparing distributions (walkthrough 3) shows such differences directly.
- **Only these five features are compared.** A change in key generation that leaves them unchanged is not visible to the tool.

## 2. Handling keys

Everything in this guide runs on your machines; private keys never need to leave them. What you may share with us when reporting results or problems:

| Shareable | Not shareable |
|---|---|
| `dist.json` and `meta.json` from `dist` (counts of feature values) | key files, `keys.json` dataset files |
| `evaluate` outputs (`n_*_results.json`, `confusion_matrix.*`) | anything containing p, q, d or n |
| `key_classification.json` reports (scores per group, no key material) | |

Work on copies of the keys, never on the originals.

## 3. Setup

Clone the repository, run every command in this guide from its root, and create `work/` for keys and outputs (git ignores it):

```bash
git clone https://github.com/crocs-muni/RSABias.git
cd RSABias
mkdir -p work
```

The guide uses two commands:

- `rsabias` runs the tool itself, e.g. `rsabias -a classify ...`.
- `rsabias-tool <name>` runs one of the helper scripts in `tools/`, e.g. `rsabias-tool compare_dist ...` runs `tools/compare_dist.py`. The helpers are Python scripts that need the tool's dependencies.

Set them up for Docker or for a local install. The definitions below are for bash and zsh.

Docker is the most reliable setup: the image has a fixed Python and the exact dependency versions of `uv.lock`, so results do not depend on what is installed on your machine. A local install runs faster because no container starts on each call, and paths can lie anywhere, but `pip` installs whatever current versions fit `pyproject.toml`.

**Docker.** Build the image once and define both commands as shell functions. They mount the repository root, so all paths must lie inside it (hence `work/`). The helper scripts run inside the image, so nothing else needs to be installed:

```bash
docker build -t rsabias .
rsabias() { docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" rsabias "$@"; }
rsabias-tool() { docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" --entrypoint python rsabias "tools/$1.py" "${@:2}"; }
```

**Local install** (Python 3.11 or newer). Installing the package provides `rsabias`; `rsabias-tool` runs the helpers with the Python of the virtual environment:

```bash
python3 -m venv venv && source venv/bin/activate && pip install .
rsabias-tool() { python "tools/$1.py" "${@:2}"; }
```

Check the setup with `rsabias -h`.

**Without the `rsabias-tool` function**, call the script directly. For example, `rsabias-tool compare_dist work/dist-v1 work/dist-v2` is, with a local install,

```bash
python tools/compare_dist.py work/dist-v1 work/dist-v2
```

and with Docker

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
    --entrypoint python rsabias tools/compare_dist.py work/dist-v1 work/dist-v2
```

**Output directories must exist** before `classify`, `evaluate` and `group` run; only `dist` creates its own. Each walkthrough creates them with `mkdir -p`.

**The transformation.** `dist` and `group` take a transformation with `-t`: a JSON file that says which features to compute from every key. Use the one the model was built with, so that your results can be compared with the model's sources. The walkthroughs refer to it as `$TRANS`; set it in every new shell, from the repository root:

```bash
TRANS=rsabias/model/transformations/5p_5q_blum_mod_roca.json
```

`classify` needs no `-t`: it always uses this transformation and the model shipped in `rsabias/model/`.

**The copy-paste path.** In each walkthrough, the code blocks labelled **[W1-1]**, **[W2-1]**, **[W2-2]**, … are the shortest path through it. Paste them into the terminal in this order, in the same shell where you defined the commands and `$TRANS` above, and they run on generated test keys. Unlabelled code blocks are alternatives (other key formats, your own keys, the sample keys) and can be skipped.

**Test keys.** The walkthroughs generate test keys with OpenSSL 1.0.2g in a Docker container, a version whose keys are in the model. The OpenSSL installed on current systems (3.x) is newer than the model's sources and its keys are not recognised as OpenSSL (section 1); walkthrough 3 uses it for comparison. Without Docker, use the pregenerated keys in [datasets/sample_keys](../datasets/sample_keys) instead: each walkthrough shows the command.

## 4. Walkthrough 1: classify one key

**[W1-1]** Generate a test key with OpenSSL 1.0.2g. The container installs OpenSSL first, which takes a few seconds, writes the key into `work/w1` and hands it over to your user:

```bash
mkdir -p work/w1
docker run --rm -v "$PWD/work/w1:/o" ubuntu:16.04 sh -c '
  apt-get update -qq >/dev/null && apt-get install -y -qq openssl >/dev/null 2>&1 &&
  openssl genrsa -out /o/key.pem 2048 2>/dev/null &&
  chown -R '"$(id -u):$(id -g)"' /o'
```

Without Docker, copy a pregenerated key of the same version instead:

```bash
mkdir -p work/w1
cp datasets/sample_keys/openssl-1.0.2g/key1.pem work/w1/key.pem
```

**[W1-2]** Classify it:

```bash
rsabias -a classify -i work/w1/key.pem -o work/w1
```

The output names the most likely group, its precision ("if a key is marked as coming from group X, the model is right in Y% of cases"), its recall, and the sources in the group. `work/w1/key_classification.json` holds the same for all 26 groups, ordered by score. A score of 0 means the group has never produced this combination of features: such groups are ruled out, which for a single key is often the most solid result.

Key formats: the file must hold one unencrypted RSA private key in PEM (PKCS#1 or PKCS#8). The generated key already is; convert keys in other formats first, on a copy. A DER key:

```bash
openssl rsa -inform DER -in key.der -out key.pem
```

A key with a passphrase:

```bash
openssl rsa -in encrypted.pem -out key.pem
```

A key in OpenSSH format:

```bash
cp id_rsa key.pem && ssh-keygen -p -m PEM -N "" -f key.pem
```

Do not classify OpenSSH-formatted keys directly: they are read with p and q swapped, which changes the result without an error.

## 5. Walkthrough 2: which known source do my keys resemble?

With several keys **from one source**, combine their results: the scores of each group are multiplied over all keys, as the model's own evaluation does.

Put copies of the keys into `work/mykeys`, one key per `.pem` file, in the format of walkthrough 1.

**[W2-1]** To try it out first, generate 10 test keys with OpenSSL 1.0.2g (skip this with your own keys):

```bash
mkdir -p work/mykeys
docker run --rm -v "$PWD/work/mykeys:/o" ubuntu:16.04 sh -c '
  apt-get update -qq >/dev/null && apt-get install -y -qq openssl >/dev/null 2>&1 &&
  for i in $(seq 1 10); do openssl genrsa -out /o/key$i.pem 2048 2>/dev/null; done &&
  chown -R '"$(id -u):$(id -g)"' /o'
```

Without Docker, copy the 10 pregenerated keys of `set-a` instead. They come from one source that is not named, so you can find it with this walkthrough; [the readme](../datasets/sample_keys/readme.md) gives the answer at its end:

```bash
mkdir -p work/mykeys
cp datasets/sample_keys/set-a/*.pem work/mykeys/
```

For contrast, keys from OpenSSL 3 (`openssl genrsa` on a current system) fit no group well: their per-key top groups scatter over several groups.

**[W2-2]** Classify each key into its own directory (every run overwrites `key_classification.json`), then summarise:

```bash
for f in work/mykeys/*.pem; do
    n=$(basename "$f" .pem); mkdir -p "work/w2/$n"
    rsabias -a classify -i "$f" -o "work/w2/$n" > /dev/null
done
rsabias-tool summarize_classification work/w2/*/key_classification.json
```

The summary lists the top group of every key, how often each group came first, and the combined ranking with the sources of the top three groups. Groups that any key rules out are excluded.

Reading it:

- Agreement between the per-key top groups and the combined ranking supports the verdict. A combined winner that few keys picked individually means the keys fit no group well.
- If **every** group is ruled out, the keys either come from several sources or from a source the model does not know.
- Only combine keys from one source. Keys from different sources rule out each other's groups.

Each `classify` run takes a few seconds, so this suits up to a few hundred keys. For large sets, use walkthrough 3.

## 6. Walkthrough 3: compare key sets

This is the main tool for comparing two sets of your keys (for example two versions of your library), or your keys with the sources the model was built from. It works with any number of keys: `dist` processes about 1 million keys in 5 minutes.

### No keys yet?

**[W3-1] Generate two sets.** The examples treat two OpenSSL versions as two versions of your library: set 1 from OpenSSL 1.0.2g, whose keys are in the model, and set 2 from the OpenSSL of your system (3.x, check with `openssl version`). Each set of 1,000 keys takes about a minute:

```bash
mkdir -p work/keys-v1 work/keys-v2
docker run --rm -v "$PWD/work/keys-v1:/o" ubuntu:16.04 sh -c '
  apt-get update -qq >/dev/null && apt-get install -y -qq openssl >/dev/null 2>&1 &&
  for i in $(seq 1 1000); do openssl genrsa -out /o/key$i.pem 2048 2>/dev/null; done &&
  chown -R '"$(id -u):$(id -g)"' /o'
for i in $(seq 1 1000); do openssl genrsa -out work/keys-v2/key$i.pem 2048 2>/dev/null; done
```

Without Docker, copy the 10 pregenerated OpenSSL 1.0.2g keys as set 1 instead of running the `docker` command. Ten keys make the comparison noisy, but the main difference, in the modular fingerprint, still shows clearly:

```bash
mkdir -p work/keys-v1
cp datasets/sample_keys/openssl-1.0.2g/*.pem work/keys-v1/
```

Then follow steps 1 to 3. Step 3 shows a large difference, because OpenSSL 3 generates its primes differently. Two sets from the same version differ by a few percentage points per feature at most; to see that, generate set 2 with the same command as set 1.

**Or use the sample keys in the repository.** [datasets/baby_dataset](../datasets/baby_dataset) holds 10 keys from each of 7 smartcards whose sources are in the model. They are already packed as datasets, so skip step 1. Compute their distributions:

```bash
rsabias -a dist -i datasets/baby_dataset -o work/dist-baby -t $TRANS
```

Compare a sample with the model's distribution of the same card:

```bash
rsabias-tool compare_dist "rsabias/model/distributions/Card/G&D/SmartCafe 6.0/512/dist.json" "work/dist-baby/Card/G&D/SmartCafe 6.0/512/dist.json"
```

Compare two different cards:

```bash
rsabias-tool compare_dist "work/dist-baby/Card/Athena/IDProtect/512/dist.json" "work/dist-baby/Card/G&D/SmartCafe 6.0/512/dist.json"
```

The SmartCafe sample matches its source (overall p = 0.999), while the two cards differ in every feature except ROCA, for example all SmartCafe keys have modular fingerprint 5 and 90% of the Athena keys have 1. Ten keys are too few for the clustering at the end of this walkthrough: each sample forms a group of its own.

### Step 1: pack the keys into a dataset

`dist` does not read loose key files but datasets. A dataset is a directory with the keys of one source in a key file (here a concatenation of PEM keys) and a `meta.json` that describes the source (category, name, version, key length) and lists the key files with their number of keys:

```json
{
  "type": "reference",
  "files": [{"name": "keys.pem", "records": 1000000}],
  "details": {"category": "Library", "name": "MyLib", "version": "1.0", "bitlen": 2048,
              "format": "pem", "compressed": false, "fips_mode": false}
}
```

`dist` searches its input directory for all `meta.json` files, so one input directory can hold several sources. Other key file formats (JSON lines, CSV) are described in [datasets/baby_dataset/readme.md](../datasets/baby_dataset/readme.md).

`tools/pem2dataset.py` creates a dataset from PEM files. Arguments: output directory, source name, version, key files. The examples below take the keys of two versions of your library from `work/keys-v1` and `work/keys-v2`, one key per `.pem` file as in walkthrough 2.

**[W3-2]** Pack both sets:

```bash
rsabias-tool pem2dataset work/datasets/v1/mylib-v1 MyLib 1.0 work/keys-v1/*.pem
rsabias-tool pem2dataset work/datasets/v2/mylib-v2 MyLib 2.0 work/keys-v2/*.pem
```

It skips files it cannot read and keys of a different length than the first, with a warning.

Or, instead of [W3-2], create it with the following script, which also works when there are too many keys for one `*.pem` argument list. Set the source details and the key length in `meta.json` to your keys:

```bash
src=work/keys-v1; out=work/datasets/v1/mylib-v1
mkdir -p "$out"
find "$src" -name '*.pem' -exec cat {} + > "$out/keys.pem"
n=$(grep -c -- '-----BEGIN .*PRIVATE KEY-----' "$out/keys.pem")
cat > "$out/meta.json" <<EOF
{
  "type": "reference",
  "files": [{"name": "keys.pem", "records": $n}],
  "details": {"category": "Library", "name": "MyLib", "version": "1.0", "bitlen": 2048,
              "format": "pem", "compressed": false, "fips_mode": false}
}
EOF
```

### Step 2: compute the distributions

**[W3-3]** Compute both distributions (`$TRANS` is set in the setup, section 3):

```bash
rsabias -a dist -i work/datasets/v1 -o work/dist-v1 -t $TRANS
rsabias -a dist -i work/datasets/v2 -o work/dist-v2 -t $TRANS
```

Each source gets a `dist.json` with the count of every combination of feature values, under `<output>/<category>/<name>/<version>/<bitlen>/`.

### Step 3: compare

**[W3-4]** Compare the two sets:

```bash
rsabias-tool compare_dist work/dist-v1 work/dist-v2
```

For each feature, it prints the share of every value in both sets, the difference in percentage points, and a chi-square test; then the total variation distance over all features together, the combinations that differ most, and combinations seen in only one set. An excerpt, comparing the two sets above (OpenSSL 1.0.2g as A, OpenSSL 3 as B):

```
modular fingerprint (chi-square p = 0)
     value      A %      B %    B-A pp
         1     0.00    84.20    +84.20
         5     0.00    14.30    +14.30
       251     0.00     1.00     +1.00
     17863   100.00     0.50    -99.50
```

Reading it: with many keys, even negligible differences are statistically significant, so judge them by the size in percentage points. For scale, the model's OpenSSL 1.1.0e keys of 1024 and 2048 bits, which come from the same implementation, differ by a total variation distance of 1.2 pp. With few keys, the total variation distance is inflated by noise, because the keys spread over hundreds of combinations: two sets of 1,000 OpenSSL keys differ by about 20 pp in total, but by less than 4 pp in every single feature. Judge small sets by the per-feature tables.

### Comparing with the sources of the model

The distributions of all 184 sources (source, version and key length) the model was built from are in `rsabias/model/distributions/`. Either side of `compare_dist.py` can be a single `dist.json` or a directory, whose distributions are summed.

**[W3-5]** Compare the second set (OpenSSL 3) with one known OpenSSL version, then with all OpenSSL versions of the model together:

```bash
rsabias-tool compare_dist rsabias/model/distributions/Library/OpenSSL/1.1.0e/2048/dist.json work/dist-v2
rsabias-tool compare_dist rsabias/model/distributions/Library/OpenSSL work/dist-v2
```

Both differ in the modular fingerprint above all. The difference from all versions together is smaller, because the model's OpenSSL FIPS builds also produce fingerprint 1.

To see which known sources are closest overall, cluster your distribution together with all of them. Your source either joins an existing group or forms its own.

**[W3-6]** Cluster the second set with all known sources:

```bash
mkdir -p work/cluster/in work/cluster/out
cp -r rsabias/model/distributions/* work/cluster/in/
cp -r work/dist-v2/* work/cluster/in/
rsabias -a group -i work/cluster/in -o work/cluster/out -t $TRANS > work/cluster/out/groups.txt
```

`groups.txt` lists the resulting groups as JSON: a group number, then the sources in the group. Each source is named `<category> <name> <version> <key length>` from its `meta.json`, so the second set packed in step 1 appears as `Library MyLib 2.0 2048` (`pem2dataset.py` sets the category to `Library` unless you pass `--category`). Find that name:

```
"13": [
    "Library MyLib 2.0 2048"
],
```

- **Alone in its group**, as above: your keys match no known source closely enough. Keys from OpenSSL 3 end up like this.
- **Together with known sources**: your keys behave like those sources.

With small sets, being alone means less: a source joins a group only if it differs from it by less than 5 pp in total, and 1,000 keys differ from their own source by about 10 pp from sampling noise alone. Even 1,000 keys of OpenSSL 1.0.2g form their own group; it takes several thousand keys to join.

The group numbers are assigned anew in every run and need not match the numbers in `rsabias/model/groups/groups.json` or in `classify` results: identify a group by its sources, not by its number. The dendrogram PDF in `work/cluster/out` (its name starts with `dendogram_`) shows how far each source is from the others: the smaller the distance at which your source joins the tree, the closer it is to the sources it joins. The 1,000 OpenSSL 3 keys join Bouncy Castle 1.54 first, well beyond the threshold line; 1,000 OpenSSL 1.0.2g keys would join the OpenSSL sources first, at a smaller distance.

### Limitations

- `compare_dist.py` is text only. A visual comparison of two distributions is on the potential roadmap of [scrutiny-viz](https://github.com/crocs-muni/scrutiny-viz).
- `group` prints its groups instead of saving them, and its dendrogram file has a long, generated name.
- `dist+plot` draws nothing for the model's transformation (its feature space is too large to plot).

## 7. Advanced usage

The walkthroughs above look at your keys: `classify` scores them against the model, and `dist`, `compare_dist.py` and `group` compare the feature distributions of your key set directly with other key sets. The remaining tasks take a different approach and are documented in the [README](../README.md#advanced-usage) and the code rather than here.

**Evaluating the model.** `evaluate` does not describe keys; it measures the model. It takes keys whose true group is known (the ground truth, `group` in each `meta.json`), classifies them alone and in batches of 10 to 100 keys, and counts how often the model names the true group. The paper used it to measure the accuracy of the model on the test part of the dataset. Run on your keys labelled with the group you expect, it shows how well the classification built into the model recognises them as that group. This differs from comparing with `dist`: it does not compare your keys with other keys, only with the model's 26 groups, so a difference in the features shows only where it changes the classification. It is also slow (about 5 hours per million keys). See [Evaluating keys against a group](../README.md#evaluating-keys-against-a-group) in the README.

**Building a model.** The model was built by computing the distributions of all sources (`dist`), clustering them into groups (`group`), and building the classification tables from a training part of the dataset (`split`, `filter`, `build`), see the pipeline in the README. Adding your own implementation as a new group means repeating these steps with your keys added; contact us if you need it.

## 8. Interpreting results

- **Report a group, not a library.** "Most consistent with group 24 (OpenSSL 0.9.7 to 1.1.0e); the model is right 90% of the time when it predicts group 24; 13 groups are ruled out" is the right register.
- **Precision varies a lot between groups** (`rsabias/model/precision_recall.json`). Some groups are almost never predicted correctly; quote the precision of the top group.
- **Ruled-out groups are the most reliable single-key result.**
- **Unknown sources are assigned anyway.** If the summary of walkthrough 2 rules out every group, or `compare_dist.py` shows large differences from every known source, your keys come from a source the model does not know. That is a finding in itself.
- **Differences between two of your sets** in walkthrough 3 show a change in how the primes are generated. Small differences in percentage points can be sampling noise even if the p-value is tiny.

## 9. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `rsabias: command not found` or `rsabias-tool: command not found` | The functions of section 3 are defined only in the shell where you ran them. Define them again in every new terminal (or add them to `~/.bashrc`); for a local install, also activate the virtual environment again with `source venv/bin/activate` |
| `argument -t/--trans: expected one argument` | `$TRANS` is not set in this shell: set it again (section 3) |
| Syntax errors when defining the functions, e.g. in fish | The commands are for bash and zsh: start `bash` first |
| `FileNotFoundError` at the end of `classify`, `evaluate` or `group` (`classify` prints its result first, then fails writing the report) | The output directory does not exist: `mkdir -p` it first |
| `Permission denied` when writing outputs in Docker | The output directory was created by Docker as root. Remove it, create it yourself, and run with `--user "$(id -u):$(id -g)"` (the `rsabias` function above does) |
| Docker cannot find a file | Paths must lie inside the directory you run from (it is mounted as `/work`); use relative paths |
| `Failed to read key-data from file, 'utf-8' codec can't decode` | DER key, convert it to PEM |
| `The private key is encrypted: a passphrase is required` | Remove the passphrase from a copy |
| `TypeError ... 'NoneType'` in `count_records` during `evaluate` | `records` is missing in `meta.json` |
| `KeyError` in `evaluate` | `details.group` is missing in `meta.json`, or names a group that is not in `rsabias/model/groups/groups.json` |

When something fails, send us: the command, the full error output, the `meta.json` files involved, `git rev-parse --short HEAD` of your checkout, and whether you used Docker or a local install. Never send keys.
