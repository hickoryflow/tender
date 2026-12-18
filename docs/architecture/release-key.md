# The release key

Every Tender binary has the public half of one release key built in, and it only installs updates signed with the private half. Whoever holds the private key can push code to every node, so it lives on one offline machine or USB stick and nowhere else, never on the Roundhouse server or in the repository.

Until this key exists, builds are signed with the dev key and their version ends in `+dev`, which is what those nodes show in Roundhouse. They run and join fine, but a node must never take updates signed with it.

## Make the key, once

On a computer with Go and this repository, preferably one you then keep offline:

```sh
go run ./cmd/tender-release keygen /path/on/usb/tender-release.key
```

It prints the public key. Write it down; it is not secret. Make one backup copy of the key file on a second USB stick and keep both somewhere safe. If the key is lost, nodes can't take console updates any more and each has to be reinstalled with the install line.

## Make a release

```sh
RELEASE_KEY=/path/on/usb/tender-release.key sh scripts/release.sh 1.0.0
```

Then load the files in `dist/` into Roundhouse, on the Roundhouse server:

```sh
php artisan tender:release 1.0.0 /path/to/dist
```

From then on, new machines install this version with the line shown under **Add a machine**. Existing machines get it with **Update Tender** on their page, if they run a build with the same key. A machine on a dev-key build needs the install line run once more; it keeps its identity and models. The install line won't replace a release-key build with one carrying another key.
