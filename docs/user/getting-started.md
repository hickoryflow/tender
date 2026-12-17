# Getting started

Tender lets a computer run Roundhouse's AI models. You set it up once, and after that Roundhouse decides which models the computer runs.

## Before you start

- This computer can reach Roundhouse's address.
- If the computer has an NVIDIA graphics card, its driver is installed.
- In the Roundhouse console, open **Nodes**, press **Add a machine** and copy the line it shows. It works once, for one hour.

## Mac (M1 or newer) or Linux

1. Open a terminal (on a Mac, the **Terminal** app).
2. Paste the line you copied and press Enter. It looks like this, and asks for your computer password:

   ```sh
   curl -fsSL https://your-roundhouse/tender/install.sh | sudo sh -s -- https://your-roundhouse your-join-code
   ```

3. Check it: `tender status` should say the computer is connected.

If the line starts with `sudo tender join` instead, Roundhouse has no Tender release loaded yet. Ask your admin to load one, or see [Without a release](#without-a-release) below.

## Windows (through WSL)

Tender runs inside WSL, which is Linux inside Windows.

1. Open **PowerShell as administrator** and install Ubuntu. Restart if it asks, then open **Ubuntu** from the Start menu and pick a username and password.

   ```powershell
   wsl --install -d Ubuntu
   ```

2. Paste the line from Roundhouse into Ubuntu, as in the Mac and Linux steps above. Tender sets up Windows and Ubuntu so that the computer keeps working with no window open and starts again when you sign in to Windows.

3. The first time, it usually stops and asks you to restart WSL. Open PowerShell (not as administrator), run `wsl --shutdown`, open Ubuntu again and paste the same line again. The join code still works, as long as the hour isn't up.

On Windows 10, other computers can't reach Ubuntu directly, so Tender says to install [Tailscale](https://tailscale.com/download/linux) inside Ubuntu (not only in Windows). Do that before you paste the line the second time.

For an NVIDIA card, install the driver in Windows only, not inside Ubuntu.

## Afterwards

- Tender starts by itself when the computer turns on.
- To give the computer a model, use the Roundhouse console: open **Nodes**, click the computer and choose a model.
- Everyday commands are in [Everyday use](everyday-use.md).

## Without a release

Until your admin loads a Tender release into Roundhouse, you can build Tender yourself. This needs a GitHub account with access to Tender's code.

```sh
# Mac: brew install go gh git      Ubuntu or Debian: sudo apt install -y golang-go gh git
gh auth login
gh repo clone hickoryflow/tender && cd tender
sh scripts/install.sh
```

Then paste the `sudo tender join ...` line from Roundhouse.
