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

Tender runs inside WSL, which is Linux inside Windows. Do this once in Windows first.

1. Open **PowerShell as administrator** and install Ubuntu. Restart if it asks, then open **Ubuntu** from the Start menu and pick a username and password.

   ```powershell
   wsl --install -d Ubuntu
   ```

2. Keep Linux running and reachable from your network. In PowerShell, run `notepad $HOME\.wslconfig`, paste this, and save:

   ```ini
   [general]
   instanceIdleTimeout=-1

   [wsl2]
   vmIdleTimeout=-1
   networkingMode=mirrored
   ```

   `networkingMode=mirrored` needs Windows 11. On Windows 10, leave that line out and connect the PC to Roundhouse with Tailscale inside Ubuntu instead.

3. Turn on Linux's service manager. In Ubuntu, run:

   ```sh
   printf '[boot]\nsystemd=true\n' | sudo tee /etc/wsl.conf
   ```

   Then in PowerShell run `wsl --shutdown`, and open Ubuntu again.

4. Start Linux whenever you sign in to Windows. In PowerShell:

   ```powershell
   schtasks /create /tn "Start WSL for Tender" /sc onlogon /tr "wsl.exe -d Ubuntu --exec /bin/true"
   ```

5. Now paste the line from Roundhouse into Ubuntu, as in the Mac and Linux steps above.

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
