# The release key

Every Tender binary has the public half of one release key built in, and it only installs updates signed with the private half. Whoever holds the private key can push code to every node. It lives in two places only: an offline copy you keep safe, and the `TENDER_RELEASE_KEY` secret in the Tender repository, which the release workflow uses to sign. Never put it on the Roundhouse server or in a file in the repository.

Until this key exists, builds are signed with the dev key and their version ends in `+dev`, which is what those nodes show in Roundhouse. They run and join fine, but a node must never take updates signed with it.

## Make the key, once

1. On a computer with Go and this repository, run:

   ```sh
   go run ./cmd/tender-release keygen /path/on/usb/tender-release.key
   ```

   It writes the private key, one line of text, to the file and prints the public key. The public key is not secret.

2. Copy the key file to a second USB stick and keep both somewhere safe. If the key is lost, nodes can't take console updates any more and each has to be reinstalled with the install line.

3. Put the private key in the repository: on GitHub, **Settings → Secrets and variables → Actions → New repository secret**, name `TENDER_RELEASE_KEY`, value the one line in the key file. From a terminal, `gh secret set TENDER_RELEASE_KEY --repo hickoryflow/tender < /path/on/usb/tender-release.key` does the same.

4. Put the public key in Roundhouse: set `TENDER_RELEASE_PUBLIC_KEY=<the printed public key>` in Roundhouse's `.env`. `tender:release` then refuses any release not signed with this key.

Nothing in Tender's source changes: `scripts/release.sh` reads the public half from the private key and builds it into every binary.

Anyone who can push a `v` tag, or change the workflow on `main`, can sign a release. Limit who can push tags matching `v*` (a tag ruleset on GitHub) to the people you trust with the key.

## Make a release

Tag the commit and push the tag:

```sh
git tag v1.0.0
git push origin v1.0.0
```

The release workflow builds and signs the binaries and publishes a release named `v1.0.0` with all the files attached. Roundhouse takes it from there. If the workflow fails partway, delete the draft release it left and run it again.

To build by hand instead, with the key file:

```sh
RELEASE_KEY=/path/on/usb/tender-release.key sh scripts/release.sh 1.0.0
```

and load `dist/` on the Roundhouse server with `php artisan tender:release 1.0.0 /path/to/dist`.

From then on, new machines install this version with the line shown under **Add a machine**. Existing machines get it with **Update Tender** on their page, if they run a build with the same key. A machine on a dev-key build needs the install line run once more; it keeps its identity and models. The install line won't replace a release-key build with one carrying another key.
